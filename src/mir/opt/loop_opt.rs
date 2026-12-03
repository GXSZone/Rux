//! Loop and branch optimizations for `mir::opt`:
//! - Constant short loop unrolling (`<= 40` iterations, `<= 450` expanded insts)
//! - Loop-invariant code motion (LICM) for `LoadImm`, `LoadImm64`, and unmodified `StackLoad`
//! - Bounds-check elimination (BCE): `MirVecOp::{Get, Set}` -> `{GetUnchecked, SetUnchecked}`
//! - Branchless `MirInst::Select` conversion for small pure 32-bit ALU if/if-else diamonds

use super::a3_opt::{compute_live_out, find_max_vreg, inst_defined_vregs, visit_inst_uses};
use crate::core::BinaryOp;
use crate::mir::vm::MirVm;
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, MirAsmSpec, MirFloatOp, MirInst,
    MirIntrinsicOp, MirOptStats, MirPtrOffsetSpec, MirPtrOp, MirVecOp,
};
use std::collections::{HashMap, HashSet};

const MAX_UNROLL_ITERS: usize = 40;
const MAX_UNROLL_EXPANDED_INSTS: usize = 450;
const MAX_FN_INSTS_AFTER_UNROLL: usize = 2_000;
const MAX_LICM_CONSTS_PER_LOOP: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AffVal {
    Unknown,
    Const(i32),
    IvPlus(i32),
}

fn label_positions_and_refs(mir: &[MirInst]) -> (Vec<usize>, Vec<usize>) {
    let mut max_lbl = 0u16;
    for &inst in mir {
        match inst {
            MirInst::Label(l) | MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                max_lbl = max_lbl.max(l);
            }
            _ => {}
        }
    }
    let cap = max_lbl as usize + 1;
    let mut pos = vec![usize::MAX; cap];
    let mut refs = vec![0usize; cap];
    for (idx, &inst) in mir.iter().enumerate() {
        match inst {
            MirInst::Label(l) => pos[l as usize] = idx,
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                refs[l as usize] += 1;
            }
            _ => {}
        }
    }
    (pos, refs)
}

fn find_natural_loops(mir: &[MirInst], lbl_pos: &[usize]) -> Vec<(usize, usize, u16)> {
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

fn has_external_jump_into_loop(
    mir: &[MirInst],
    lbl_pos: &[usize],
    head: usize,
    back: usize,
) -> bool {
    for (idx, &inst) in mir.iter().enumerate() {
        let is_outside = idx < head || idx > back;
        if !is_outside {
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

fn collect_block_entry_consts(mir: &[MirInst], before_idx: usize) -> HashMap<u16, i32> {
    let mut start = 0usize;
    for i in (0..before_idx).rev() {
        if matches!(
            mir[i],
            MirInst::Label(_)
                | MirInst::Jump(_)
                | MirInst::JumpIfZero { .. }
                | MirInst::Ret { .. }
                | MirInst::InlineAsm { .. }
                | MirInst::Intrinsic(MirIntrinsicOp::Abort)
        ) {
            start = i + 1;
            break;
        }
    }
    let mut consts = HashMap::new();
    for &inst in &mir[start..before_idx] {
        match inst {
            MirInst::LoadImm { dst, imm } => {
                consts.insert(dst, imm);
            }
            MirInst::MoveReg { dst, src } => {
                if let Some(&v) = consts.get(&src) {
                    consts.insert(dst, v);
                } else {
                    consts.remove(&dst);
                }
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                if let (Some(&lv), Some(&rv)) = (consts.get(&lhs), consts.get(&rhs)) {
                    consts.insert(dst, MirVm::eval_binop(op, lv, rv));
                } else {
                    consts.remove(&dst);
                }
            }
            other => {
                for d in inst_defined_vregs(other, None) {
                    consts.remove(&d);
                }
            }
        }
    }
    consts
}

fn inst_safe_for_unroll(inst: MirInst) -> bool {
    match inst {
        MirInst::LoadImm { .. }
        | MirInst::MoveReg { .. }
        | MirInst::Select { .. }
        | MirInst::BinOp { .. }
        | MirInst::LoadImm64 { .. }
        | MirInst::BinOp64 { .. }
        | MirInst::IntCvt { .. } => true,
        MirInst::StackLoad { has_index, .. }
        | MirInst::StackStore { has_index, .. }
        | MirInst::StackLoad64 { has_index, .. }
        | MirInst::StackStore64 { has_index, .. } => !has_index,
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::Print { .. } => false,
            MirFloatOp::StackLoad { has_index, .. } | MirFloatOp::StackStore { has_index, .. } => {
                !has_index
            }
            _ => true,
        },
        _ => false,
    }
}

fn collect_modified_vregs(slice: &[MirInst]) -> HashSet<u16> {
    let mut mods = HashSet::new();
    for &inst in slice {
        for d in inst_defined_vregs(inst, None) {
            mods.insert(d);
        }
    }
    mods
}

fn try_analyze_short_loop(
    mir: &[MirInst],
    lbl_pos: &[usize],
    lbl_refs: &[usize],
    head: usize,
    back: usize,
    l_head: u16,
) -> Option<(usize, usize, u16, usize)> {
    if lbl_refs.get(l_head as usize).copied().unwrap_or(0) != 1 {
        return None;
    }
    if has_external_jump_into_loop(mir, lbl_pos, head, back) {
        return None;
    }

    let mut exit_jz_idx = None;
    let mut l_exit = 0u16;
    for (idx, &inst) in mir.iter().enumerate().take(back).skip(head + 1) {
        match inst {
            MirInst::Label(_) | MirInst::Jump(_) | MirInst::Ret { .. } => return None,
            MirInst::JumpIfZero { target_label, .. } => {
                if exit_jz_idx.is_some() {
                    return None;
                }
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

    let cond_block = &mir[head + 1..jz_idx];
    let body_block = &mir[jz_idx + 1..back];
    let MirInst::JumpIfZero { cond_reg, .. } = mir[jz_idx] else {
        return None;
    };

    let loop_mods = collect_modified_vregs(&mir[head + 1..back]);
    let entry_consts = collect_block_entry_consts(mir, head);

    let mut cond_consts: HashMap<u16, i32> = HashMap::new();
    for (&r, &v) in &entry_consts {
        if !loop_mods.contains(&r) {
            cond_consts.insert(r, v);
        }
    }

    let mut cmp_inst: Option<(usize, BinaryOp, u16, u16)> = None;
    for (ci, &inst) in cond_block.iter().enumerate() {
        match inst {
            MirInst::LoadImm { dst, imm } => {
                cond_consts.insert(dst, imm);
            }
            MirInst::MoveReg { dst, src } => {
                if let Some(&v) = cond_consts.get(&src) {
                    cond_consts.insert(dst, v);
                } else {
                    cond_consts.remove(&dst);
                }
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                if dst == cond_reg
                    && matches!(
                        op,
                        BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::ULt
                            | BinaryOp::ULe
                            | BinaryOp::UGt
                            | BinaryOp::UGe
                            | BinaryOp::Ne
                            | BinaryOp::Eq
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
                for d in inst_defined_vregs(other, None) {
                    cond_consts.remove(&d);
                }
            }
        }
    }

    let (cmp_ci, cmp_op, lhs, rhs) = cmp_inst?;
    // Ensure `cond_reg` is not overwritten after `cmp_ci` in `cond_block`.
    if cond_block[cmp_ci + 1..]
        .iter()
        .any(|&i| inst_defined_vregs(i, None).contains(&cond_reg))
    {
        return None;
    }

    let (iv_reg, iv_is_lhs, limit_val) = if let Some(&rv) = cond_consts.get(&rhs) {
        if loop_mods.contains(&lhs) && entry_consts.contains_key(&lhs) {
            (lhs, true, rv)
        } else {
            return None;
        }
    } else if let Some(&lv) = cond_consts.get(&lhs) {
        if loop_mods.contains(&rhs) && entry_consts.contains_key(&rhs) {
            (rhs, false, lv)
        } else {
            return None;
        }
    } else {
        return None;
    };

    // Induction variable must not be overwritten inside `cond_block` before `cmp_ci`.
    if cond_block
        .iter()
        .any(|&i| inst_defined_vregs(i, None).contains(&iv_reg))
    {
        return None;
    }

    // Track affine update of `iv_reg` across `body_block`.
    let mut aff: HashMap<u16, AffVal> = HashMap::new();
    for (&r, &v) in &entry_consts {
        if !loop_mods.contains(&r) {
            aff.insert(r, AffVal::Const(v));
        }
    }
    for (&r, &v) in &cond_consts {
        if !body_block
            .iter()
            .any(|&i| inst_defined_vregs(i, None).contains(&r))
        {
            aff.insert(r, AffVal::Const(v));
        }
    }
    aff.insert(iv_reg, AffVal::IvPlus(0));

    for &inst in body_block {
        match inst {
            MirInst::LoadImm { dst, imm } => {
                aff.insert(dst, AffVal::Const(imm));
            }
            MirInst::MoveReg { dst, src } => {
                let v = aff.get(&src).copied().unwrap_or(AffVal::Unknown);
                aff.insert(dst, v);
            }
            MirInst::BinOp { op, dst, lhs: l, rhs: r } => {
                let al = aff.get(&l).copied().unwrap_or(AffVal::Unknown);
                let ar = aff.get(&r).copied().unwrap_or(AffVal::Unknown);
                let res = match (op, al, ar) {
                    (BinaryOp::Add, AffVal::IvPlus(d), AffVal::Const(c))
                    | (BinaryOp::Add, AffVal::Const(c), AffVal::IvPlus(d)) => {
                        AffVal::IvPlus(d.wrapping_add(c))
                    }
                    (BinaryOp::Sub, AffVal::IvPlus(d), AffVal::Const(c)) => {
                        AffVal::IvPlus(d.wrapping_sub(c))
                    }
                    (_, AffVal::Const(a), AffVal::Const(b)) => {
                        AffVal::Const(MirVm::eval_binop(op, a, b))
                    }
                    _ => AffVal::Unknown,
                };
                aff.insert(dst, res);
            }
            other => {
                for d in inst_defined_vregs(other, None) {
                    aff.insert(d, AffVal::Unknown);
                }
            }
        }
    }

    let AffVal::IvPlus(step) = aff.get(&iv_reg).copied().unwrap_or(AffVal::Unknown) else {
        return None;
    };
    if step == 0 {
        return None;
    }

    let init_val = entry_consts.get(&iv_reg).copied()?;
    let mut cur = init_val;
    let mut iters = 0usize;
    while iters <= MAX_UNROLL_ITERS {
        let (lval, rval) = if iv_is_lhs {
            (cur, limit_val)
        } else {
            (limit_val, cur)
        };
        if MirVm::eval_binop(cmp_op, lval, rval) == 0 {
            break;
        }
        cur = cur.wrapping_add(step);
        iters += 1;
    }
    if iters > MAX_UNROLL_ITERS {
        return None;
    }

    let expanded_len = iters * (cond_block.len() + body_block.len()) + cond_block.len() + 1;
    if expanded_len > MAX_UNROLL_EXPANDED_INSTS {
        return None;
    }

    Some((jz_idx, back, l_exit, iters))
}

/// Unrolls small scalar constant-trip-count loops (`<= 40` iterations, `<= 450` expanded insts).
pub(super) fn pass_short_loop_unroll(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);
    let loops = find_natural_loops(mir, &lbl_pos);
    if loops.is_empty() {
        return mir.to_vec();
    }

    let mut replacements: Vec<(usize, usize, usize, u16, usize)> = Vec::new();
    let mut covered_until = 0usize;
    let mut total_len = mir.len();
    for (head, back, l_head) in loops {
        if head < covered_until {
            continue;
        }
        if let Some((jz_idx, _, l_exit, iters)) =
            try_analyze_short_loop(mir, &lbl_pos, &lbl_refs, head, back, l_head)
        {
            let cond_len = jz_idx - (head + 1);
            let body_len = back - (jz_idx + 1);
            let old_len = back - head + 1;
            let new_len = iters * (cond_len + body_len) + cond_len + 1;
            if total_len + new_len.saturating_sub(old_len) > MAX_FN_INSTS_AFTER_UNROLL {
                continue;
            }
            total_len = total_len + new_len - old_len;
            replacements.push((head, jz_idx, back, l_exit, iters));
            covered_until = back + 1;
        }
    }

    if replacements.is_empty() {
        return mir.to_vec();
    }

    let mut out = Vec::with_capacity(total_len + 8);
    let mut cursor = 0usize;
    for (head, jz_idx, back, l_exit, iters) in replacements {
        out.extend_from_slice(&mir[cursor..head]);
        let cond_block = &mir[head + 1..jz_idx];
        let body_block = &mir[jz_idx + 1..back];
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

fn loop_memory_effects(
    slice: &[MirInst],
    ptr_offsets: &[MirPtrOffsetSpec],
) -> (bool, bool, HashSet<u16>) {
    let mut has_opaque_mem = false;
    let mut has_dyn_stack_store = false;
    let mut written_slots = HashSet::new();

    for &inst in slice {
        match inst {
            MirInst::Call { .. }
            | MirInst::SysCall { .. }
            | MirInst::InlineAsm { .. }
            | MirInst::AtomicOp(_)
            | MirInst::Intrinsic(MirIntrinsicOp::MemCopy { .. } | MirIntrinsicOp::MemWriteBytes { .. } | MirIntrinsicOp::Abort) => {
                has_opaque_mem = true;
            }
            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::CopyFromPtr {
                    dst_slot,
                    slot_count,
                    ..
                } => {
                    for s in dst_slot..dst_slot.saturating_add(slot_count.max(1)) {
                        written_slots.insert(s);
                    }
                }
                MirPtrOp::LoadParamPtr { ptr_slot, .. }
                | MirPtrOp::AddrOfSlot { ptr_slot, .. }
                | MirPtrOp::OffsetPtr {
                    dst_ptr_slot: ptr_slot,
                    ..
                }
                | MirPtrOp::AddrOfVecElem { ptr_slot, .. }
                | MirPtrOp::PtrFromInt {
                    dst_ptr_slot: ptr_slot,
                    ..
                }
                | MirPtrOp::CopyPtrSlot {
                    dst_ptr_slot: ptr_slot,
                    ..
                } => {
                    written_slots.insert(ptr_slot);
                    written_slots.insert(ptr_slot + 1);
                    if matches!(pop, MirPtrOp::AddrOfSlot { .. }) {
                        has_opaque_mem = true;
                    }
                }
                MirPtrOp::OffsetBytes { spec_idx, .. } => {
                    if let Some(spec) = ptr_offsets.get(spec_idx as usize) {
                        written_slots.insert(spec.dst_ptr_slot);
                        written_slots.insert(spec.dst_ptr_slot + 1);
                    } else {
                        has_opaque_mem = true;
                    }
                }
                MirPtrOp::CopyToPtr { .. }
                | MirPtrOp::StoreToPtrBytes { .. }
                | MirPtrOp::StoreFloatToPtr { .. } => {
                    has_opaque_mem = true;
                }
                MirPtrOp::StackStoreBytes {
                    base_slot,
                    byte_offset,
                    width_bytes,
                    ..
                } => {
                    let s0 = base_slot.saturating_add((byte_offset / 4) as u16);
                    let eb = byte_offset.saturating_add((width_bytes as u32).max(1));
                    let s1 = base_slot.saturating_add(eb.div_ceil(4) as u16);
                    for s in s0..s1.max(s0 + 1) {
                        written_slots.insert(s);
                    }
                }
                MirPtrOp::LoadFromPtrBytes { .. }
                | MirPtrOp::LoadFloatFromPtr { .. }
                | MirPtrOp::StackLoadBytes { .. }
                | MirPtrOp::PtrToInt { .. } => {}
            },
            MirInst::StackStore {
                base_slot,
                has_index,
                ..
            } => {
                if has_index {
                    has_dyn_stack_store = true;
                } else {
                    written_slots.insert(base_slot);
                }
            }
            MirInst::StackStore64 {
                base_slot,
                has_index,
                ..
            } => {
                if has_index {
                    has_dyn_stack_store = true;
                } else {
                    written_slots.insert(base_slot);
                    written_slots.insert(base_slot + 1);
                }
            }
            MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot,
                has_index,
                is_f64,
                ..
            }) => {
                if has_index {
                    has_dyn_stack_store = true;
                } else {
                    written_slots.insert(base_slot);
                    if is_f64 {
                        written_slots.insert(base_slot + 1);
                    }
                }
            }
            MirInst::VecOp(vop) => match vop {
                MirVecOp::Init { base_slot }
                | MirVecOp::InitStaticStr { base_slot, .. }
                | MirVecOp::Push { base_slot, .. }
                | MirVecOp::PushSlots { base_slot, .. }
                | MirVecOp::PushByte { base_slot, .. }
                | MirVecOp::AllocZero { base_slot, .. }
                | MirVecOp::Free { base_slot, .. } => {
                    for off in 0..4u16 {
                        written_slots.insert(base_slot + off);
                    }
                }
                MirVecOp::PopOption {
                    base_slot,
                    dst_opt_slot,
                } => {
                    for off in 0..4u16 {
                        written_slots.insert(base_slot + off);
                    }
                    written_slots.insert(dst_opt_slot);
                    written_slots.insert(dst_opt_slot + 1);
                }
                MirVecOp::GetSlots {
                    dst_slot,
                    stride_slots,
                    ..
                } => {
                    for off in 0..stride_slots.max(1) {
                        written_slots.insert(dst_slot + off);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    (has_opaque_mem, has_dyn_stack_store, written_slots)
}

/// Hoists loop-invariant `LoadImm`, `LoadImm64`, unmodified `StackLoad` (e.g., `Vec::len`),
/// and pure invariant `BinOp` instructions out of single-entry natural loops.
pub(super) fn pass_licm(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    ptr_offsets: &[MirPtrOffsetSpec],
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);
    let mut loops = find_natural_loops(mir, &lbl_pos);
    if loops.is_empty() {
        return mir.to_vec();
    }
    // Innermost loops first.
    loops.sort_by_key(|&(h, b, _)| b - h);

    let max_v = find_max_vreg(mir, call_args_pool) as usize + 1;
    let mut def_count = vec![0usize; max_v];
    for &inst in mir {
        for d in inst_defined_vregs(inst, inline_asms) {
            def_count[d as usize] += 1;
        }
    }

    let mut hoisted_mask = vec![false; mir.len()];
    let mut insert_before: HashMap<usize, Vec<MirInst>> = HashMap::new();

    for (head, back, l_head) in loops {
        if lbl_refs.get(l_head as usize).copied().unwrap_or(0) != 1 {
            continue;
        }
        if has_external_jump_into_loop(mir, &lbl_pos, head, back) {
            continue;
        }

        let (has_opaque_mem, has_dyn_store, written_slots) =
            loop_memory_effects(&mir[head..=back], ptr_offsets);
        let mem_clean = !has_opaque_mem && !has_dyn_store;

        let mut loop_defs = HashSet::new();
        for (idx, &inst) in mir.iter().enumerate().take(back + 1).skip(head) {
            if !hoisted_mask[idx] {
                for d in inst_defined_vregs(inst, inline_asms) {
                    loop_defs.insert(d);
                }
            }
        }

        let mut const_budget = MAX_LICM_CONSTS_PER_LOOP;
        let mut read_before = vec![false; max_v];
        let mut loop_hoisted = Vec::new();

        for idx in (head + 1)..back {
            let inst = mir[idx];
            if !hoisted_mask[idx] {
                let can_hoist = match inst {
                    MirInst::LoadImm { dst, .. } | MirInst::LoadImm64 { dst, .. } => {
                        if const_budget > 0
                            && def_count[dst as usize] == 1
                            && !read_before[dst as usize]
                        {
                            const_budget -= 1;
                            true
                        } else {
                            false
                        }
                    }
                    MirInst::StackLoad {
                        dst,
                        base_slot,
                        has_index: false,
                        ..
                    } => {
                        mem_clean
                            && !written_slots.contains(&base_slot)
                            && def_count[dst as usize] == 1
                            && !read_before[dst as usize]
                    }
                    MirInst::BinOp { op, dst, lhs, rhs }
                        if !matches!(
                            op,
                            BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem
                        ) =>
                    {
                        def_count[dst as usize] == 1
                            && !read_before[dst as usize]
                            && !loop_defs.contains(&lhs)
                            && !loop_defs.contains(&rhs)
                    }
                    _ => false,
                };

                if can_hoist {
                    hoisted_mask[idx] = true;
                    for d in inst_defined_vregs(inst, inline_asms) {
                        loop_defs.remove(&d);
                    }
                    loop_hoisted.push(inst);
                    stats.copies_propagated += 1;
                    continue;
                }
            }

            visit_inst_uses(inst, inline_asms, call_args_pool, |u| {
                if (u as usize) < read_before.len() {
                    read_before[u as usize] = true;
                }
            });
        }

        if !loop_hoisted.is_empty() {
            insert_before.entry(head).or_default().extend(loop_hoisted);
        }
    }

    if insert_before.is_empty() {
        return mir.to_vec();
    }

    let mut out = Vec::with_capacity(mir.len() + 16);
    for (idx, &inst) in mir.iter().enumerate() {
        if let Some(pre) = insert_before.get(&idx) {
            out.extend_from_slice(pre);
        }
        if !hoisted_mask[idx] {
            out.push(inst);
        }
    }
    out
}

fn prove_reg_non_negative_before(mir: &[MirInst], before_idx: usize, target_reg: u16) -> bool {
    let mut start = 0usize;
    for i in (0..before_idx).rev() {
        if matches!(
            mir[i],
            MirInst::Label(_)
                | MirInst::Jump(_)
                | MirInst::JumpIfZero { .. }
                | MirInst::Ret { .. }
                | MirInst::InlineAsm { .. }
                | MirInst::Intrinsic(MirIntrinsicOp::Abort)
        ) {
            start = i + 1;
            break;
        }
    }
    let mut nonneg: HashMap<u16, bool> = HashMap::new();
    let mut consts: HashMap<u16, i32> = HashMap::new();
    for &inst in &mir[start..before_idx] {
        match inst {
            MirInst::LoadImm { dst, imm } => {
                consts.insert(dst, imm);
                nonneg.insert(dst, imm >= 0);
            }
            MirInst::MoveReg { dst, src } => {
                if let Some(&v) = consts.get(&src) {
                    consts.insert(dst, v);
                } else {
                    consts.remove(&dst);
                }
                nonneg.insert(dst, nonneg.get(&src).copied().unwrap_or(false));
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                let cv = match (consts.get(&lhs), consts.get(&rhs)) {
                    (Some(&l), Some(&r)) => Some(MirVm::eval_binop(op, l, r)),
                    _ => None,
                };
                if let Some(v) = cv {
                    consts.insert(dst, v);
                    nonneg.insert(dst, v >= 0);
                } else {
                    consts.remove(&dst);
                    let nn = match op {
                        BinaryOp::UShr => consts.get(&rhs).is_some_and(|&s| (s & 31) >= 1),
                        BinaryOp::BitAnd => {
                            nonneg.get(&lhs).copied().unwrap_or(false)
                                || nonneg.get(&rhs).copied().unwrap_or(false)
                        }
                        _ => false,
                    };
                    nonneg.insert(dst, nn);
                }
            }
            other => {
                for d in inst_defined_vregs(other, None) {
                    consts.remove(&d);
                    nonneg.remove(&d);
                }
            }
        }
    }
    nonneg.get(&target_reg).copied().unwrap_or(false)
}

fn resolve_vec_len_source(
    mir: &[MirInst],
    at_idx: usize,
    len_reg: u16,
    ptr_offsets: &[MirPtrOffsetSpec],
) -> Option<(usize, u16)> {
    let mut cur = len_reg;
    let mut def_idx = None;
    for i in (0..at_idx).rev() {
        let defs = inst_defined_vregs(mir[i], None);
        if defs.contains(&cur) {
            match mir[i] {
                MirInst::MoveReg { dst, src } if dst == cur => cur = src,
                MirInst::IntCvt {
                    dst,
                    src,
                    src_bits: 32,
                    dst_bits: 64,
                    ..
                } if dst == cur => cur = src,
                MirInst::StackLoad {
                    dst,
                    base_slot,
                    has_index: false,
                    ..
                } if dst == cur && base_slot >= 2 => {
                    def_idx = Some((i, base_slot - 2));
                    break;
                }
                _ => return None,
            }
        }
    }
    let (load_idx, vec_slot) = def_idx?;
    // Ensure no control-flow join or write to `vec_slot..vec_slot+4` occurred between `load_idx` and `at_idx`.
    let (opaque, dyn_st, written) = loop_memory_effects(&mir[load_idx + 1..at_idx], ptr_offsets);
    if opaque || dyn_st || (0..4u16).any(|o| written.contains(&(vec_slot + o))) {
        return None;
    }
    Some((load_idx, vec_slot))
}

/// Eliminates bounds checks on `MirVecOp::Get` and `MirVecOp::Set` inside counted loops
/// where `0 <= i < vec.len` is strictly proven and `vec` length cannot mutate in the loop.
pub(super) fn pass_bce(
    mir: &[MirInst],
    ptr_offsets: &[MirPtrOffsetSpec],
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);
    let loops = find_natural_loops(mir, &lbl_pos);
    if loops.is_empty() {
        return mir.to_vec();
    }

    let mut out = mir.to_vec();
    for (head, back, l_head) in loops {
        if lbl_refs.get(l_head as usize).copied().unwrap_or(0) != 1 {
            continue;
        }
        if has_external_jump_into_loop(&out, &lbl_pos, head, back) {
            continue;
        }

        // Find the loop-header exit guard `JumpIfZero` before any inner `Label`.
        let mut jz_idx = None;
        for (idx, &inst) in out.iter().enumerate().take(back).skip(head + 1) {
            match inst {
                MirInst::Label(_) | MirInst::Jump(_) | MirInst::Ret { .. } => break,
                MirInst::JumpIfZero { .. } => {
                    jz_idx = Some(idx);
                    break;
                }
                _ => {}
            }
        }
        let Some(exit_jz_idx) = jz_idx else {
            continue;
        };
        let MirInst::JumpIfZero { cond_reg, .. } = out[exit_jz_idx] else {
            continue;
        };

        // Locate the comparison defining `cond_reg` in `head+1..exit_jz_idx`.
        let mut cmp_info = None;
        for (idx, &inst) in out.iter().enumerate().take(exit_jz_idx).skip(head + 1) {
            match inst {
                MirInst::BinOp { op, dst, lhs, rhs }
                    if dst == cond_reg
                        && matches!(
                            op,
                            BinaryOp::Lt | BinaryOp::ULt | BinaryOp::Gt | BinaryOp::UGt
                        ) =>
                {
                    cmp_info = Some((idx, op, lhs, rhs));
                }
                MirInst::BinOp64 { op, dst, lhs, rhs }
                    if dst == cond_reg && matches!(op, BinaryOp::ULt | BinaryOp::UGt) =>
                {
                    cmp_info = Some((idx, op, lhs, rhs));
                }
                _ => {}
            }
        }
        let Some((cmp_idx, cmp_op, lhs, rhs)) = cmp_info else {
            continue;
        };
        if out[cmp_idx + 1..exit_jz_idx]
            .iter()
            .any(|&i| inst_defined_vregs(i, None).contains(&cond_reg))
        {
            continue;
        }

        let (i_reg, len_reg, is_unsigned) = match cmp_op {
            BinaryOp::Lt => (lhs, rhs, false),
            BinaryOp::ULt => (lhs, rhs, true),
            BinaryOp::Gt => (rhs, lhs, false),
            BinaryOp::UGt => (rhs, lhs, true),
            _ => continue,
        };
        if out[cmp_idx + 1..exit_jz_idx].iter().any(|&i| {
            let defs = inst_defined_vregs(i, None);
            defs.contains(&i_reg) || defs.contains(&len_reg)
        }) {
            continue;
        }

        let Some((len_def_idx, vec_slot)) =
            resolve_vec_len_source(&out, cmp_idx, len_reg, ptr_offsets)
        else {
            continue;
        };

        // Verify `vec_slot` descriptor cannot be modified anywhere across `[len_def_idx..=back]`.
        let check_start = len_def_idx.min(head);
        let (opaque, dyn_st, written) = loop_memory_effects(&out[check_start..=back], ptr_offsets);
        if opaque || dyn_st || (0..4u16).any(|o| written.contains(&(vec_slot + o))) {
            continue;
        }

        // Mark any instructions inside forward-branch spans within `[exit_jz_idx+1..back]` as conditional.
        let mut has_inner_back_jump = false;
        let mut cond_depth = vec![0i32; back - head + 1];
        for (idx, &inst) in out.iter().enumerate().take(back).skip(exit_jz_idx + 1) {
            if let MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } = inst {
                let target = lbl_pos.get(l as usize).copied().unwrap_or(usize::MAX);
                if target > idx && target < back {
                    cond_depth[idx - head] += 1;
                    cond_depth[target - head] -= 1;
                } else {
                    has_inner_back_jump = true;
                    break;
                }
            }
        }
        if has_inner_back_jump {
            continue;
        }
        let mut is_cond = vec![false; back - head + 1];
        let mut cur_cd = 0i32;
        for (rel, flag) in is_cond.iter_mut().enumerate() {
            cur_cd += cond_depth[rel];
            *flag = cur_cd > 0;
        }

        if !is_unsigned {
            if !prove_reg_non_negative_before(&out, head, i_reg) {
                continue;
            }
            // Require `i_reg` to only advance monotonically by +1 on the unconditional loop path.
            let loop_mods = collect_modified_vregs(&out[head + 1..back]);
            let entry_consts = collect_block_entry_consts(&out, head);
            let mut aff: HashMap<u16, AffVal> = HashMap::new();
            for (&r, &v) in &entry_consts {
                if !loop_mods.contains(&r) {
                    aff.insert(r, AffVal::Const(v));
                }
            }
            aff.insert(i_reg, AffVal::IvPlus(0));
            let mut safe_step = true;
            for (idx, &inst) in out.iter().enumerate().take(back).skip(head + 1) {
                let cond_here = is_cond[idx - head];
                match inst {
                    MirInst::LoadImm { dst, imm } => {
                        if dst == i_reg {
                            safe_step = false;
                            break;
                        }
                        if cond_here {
                            aff.insert(dst, AffVal::Unknown);
                        } else {
                            aff.insert(dst, AffVal::Const(imm));
                        }
                    }
                    MirInst::MoveReg { dst, src } => {
                        if cond_here {
                            if dst == i_reg {
                                safe_step = false;
                                break;
                            }
                            aff.insert(dst, AffVal::Unknown);
                        } else {
                            let v = aff.get(&src).copied().unwrap_or(AffVal::Unknown);
                            aff.insert(dst, v);
                        }
                    }
                    MirInst::BinOp {
                        op: BinaryOp::Add,
                        dst,
                        lhs: l,
                        rhs: r,
                    } => {
                        if cond_here {
                            if dst == i_reg {
                                safe_step = false;
                                break;
                            }
                            aff.insert(dst, AffVal::Unknown);
                        } else {
                            let al = aff.get(&l).copied().unwrap_or(AffVal::Unknown);
                            let ar = aff.get(&r).copied().unwrap_or(AffVal::Unknown);
                            let v = match (al, ar) {
                                (AffVal::IvPlus(d), AffVal::Const(c))
                                | (AffVal::Const(c), AffVal::IvPlus(d)) => {
                                    AffVal::IvPlus(d.wrapping_add(c))
                                }
                                _ => AffVal::Unknown,
                            };
                            aff.insert(dst, v);
                        }
                    }
                    other => {
                        for d in inst_defined_vregs(other, None) {
                            if cond_here && d == i_reg {
                                safe_step = false;
                                break;
                            }
                            aff.insert(d, AffVal::Unknown);
                        }
                        if !safe_step {
                            break;
                        }
                    }
                }
            }
            if !safe_step || aff.get(&i_reg).copied() != Some(AffVal::IvPlus(1)) {
                continue;
            }
        }

        // Any `Get`/`Set` using an alias that still holds the validated loop-entry `i_reg` value is in bounds.
        let mut i_aliases = HashSet::new();
        i_aliases.insert(i_reg);

        for inst in &mut out[exit_jz_idx + 1..back] {
            if matches!(inst, MirInst::Label(_)) {
                i_aliases.retain(|&r| r == i_reg);
            }
            match *inst {
                MirInst::VecOp(MirVecOp::Get { dst, base_slot, index_reg })
                    if base_slot == vec_slot && i_aliases.contains(&index_reg) =>
                {
                    *inst = MirInst::VecOp(MirVecOp::GetUnchecked { dst, base_slot, index_reg });
                    stats.branches_folded += 1;
                }
                MirInst::VecOp(MirVecOp::Set { base_slot, index_reg, val_reg })
                    if base_slot == vec_slot && i_aliases.contains(&index_reg) =>
                {
                    *inst = MirInst::VecOp(MirVecOp::SetUnchecked { base_slot, index_reg, val_reg });
                    stats.branches_folded += 1;
                }
                _ => {}
            }
            match *inst {
                MirInst::MoveReg { dst, src } if i_aliases.contains(&src) => {
                    i_aliases.insert(dst);
                }
                other => {
                    for d in inst_defined_vregs(other, None) {
                        i_aliases.remove(&d);
                    }
                }
            }
        }
    }
    out
}

fn is_pure_32bit_alu_inst(inst: MirInst, non32_vregs: &[bool]) -> bool {
    match inst {
        MirInst::LoadImm { dst, .. } => (dst as usize) < non32_vregs.len() && !non32_vregs[dst as usize],
        MirInst::MoveReg { dst, src } => {
            !non32_vregs.get(dst as usize).copied().unwrap_or(true)
                && !non32_vregs.get(src as usize).copied().unwrap_or(true)
        }
        MirInst::Select {
            dst,
            cond_reg,
            true_val,
            false_val,
        } => {
            !non32_vregs.get(dst as usize).copied().unwrap_or(true)
                && !non32_vregs.get(cond_reg as usize).copied().unwrap_or(true)
                && !non32_vregs.get(true_val as usize).copied().unwrap_or(true)
                && !non32_vregs.get(false_val as usize).copied().unwrap_or(true)
        }
        MirInst::BinOp { op, dst, lhs, rhs } => {
            !matches!(
                op,
                BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem
            ) && !non32_vregs.get(dst as usize).copied().unwrap_or(true)
                && !non32_vregs.get(lhs as usize).copied().unwrap_or(true)
                && !non32_vregs.get(rhs as usize).copied().unwrap_or(true)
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
    let mut mark_wide_or_fp = |r: u16| {
        if (r as usize) < reg_cap {
            non32[r as usize] = true;
        }
    };
    for &inst in mir {
        match inst {
            MirInst::FloatOp(fop) => {
                if let Some(d) = super::float_fold::float_op_dst(fop) {
                    if super::float_fold::float_op_gp_dst(fop).is_none() {
                        mark_wide_or_fp(d);
                    }
                }
                let (u1, u2) = super::float_fold::float_op_uses(fop);
                if let Some(r) = u1 {
                    if !matches!(fop, MirFloatOp::Cvt { kind, .. } if super::float_fold::cvt_src_is_gp(kind))
                        && !matches!(fop, MirFloatOp::StackLoad { .. } | MirFloatOp::StackStore { .. })
                    {
                        mark_wide_or_fp(r);
                    }
                }
                if let Some(r) = u2 {
                    if !matches!(fop, MirFloatOp::StackStore { .. }) {
                        mark_wide_or_fp(r);
                    }
                }
                if let MirFloatOp::StackStore { src, .. } = fop {
                    mark_wide_or_fp(src);
                }
            }
            MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr { dst, .. }) => mark_wide_or_fp(dst),
            MirInst::PtrOp(MirPtrOp::StoreFloatToPtr { src, .. }) => mark_wide_or_fp(src),
            MirInst::Call {
                dst,
                arg_start,
                arg_count,
                ret_flags,
                ..
            } => {
                if (ret_flags & (CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64)) != 0 {
                    mark_wide_or_fp(dst);
                }
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if !entry.is_ptr() && (entry.is_fp() || entry.is_wide64()) {
                        mark_wide_or_fp(entry.reg_or_slot);
                    }
                }
            }
            MirInst::LoadImm64 { dst, .. }
            | MirInst::LoadParam64 { dst, .. }
            | MirInst::StackLoad64 { dst, .. } => mark_wide_or_fp(dst),
            MirInst::StackStore64 { src, .. } | MirInst::PrintInt64 { src, .. } => {
                mark_wide_or_fp(src)
            }
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                mark_wide_or_fp(lhs);
                mark_wide_or_fp(rhs);
                if !matches!(
                    op,
                    BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le
                        | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::ULt | BinaryOp::ULe
                        | BinaryOp::UGt | BinaryOp::UGe
                ) {
                    mark_wide_or_fp(dst);
                }
            }
            MirInst::IntCvt { dst, src, src_bits, dst_bits, .. } => {
                if src_bits == 64 { mark_wide_or_fp(src); }
                if dst_bits == 64 { mark_wide_or_fp(dst); }
            }
            MirInst::InlineAsm { spec_idx } => {
                if let Some(spec) = inline_asms.get(spec_idx as usize) {
                    for op in &spec.operands { mark_wide_or_fp(op.vreg); }
                }
            }
            MirInst::Intrinsic(iop) => match iop {
                MirIntrinsicOp::MemCopy { count_reg, .. } | MirIntrinsicOp::MemWriteBytes { count_reg, .. } => mark_wide_or_fp(count_reg),
                MirIntrinsicOp::BitOp { op, is_64: true, dst, src, .. } => {
                    mark_wide_or_fp(src);
                    if matches!(op, BitIntrinsicKind::Bswap | BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) { mark_wide_or_fp(dst); }
                }
                MirIntrinsicOp::BlackBox { dst, src, is_64: true } => { mark_wide_or_fp(src); mark_wide_or_fp(dst); }
                _ => {}
            },
            _ => {}
        }
    }
    loop {
        let mut changed = false;
        for &inst in mir {
            match inst {
                MirInst::MoveReg { dst, src } => {
                    if non32[src as usize] && !non32[dst as usize] {
                        non32[dst as usize] = true;
                        changed = true;
                    }
                }
                MirInst::Select {
                    dst,
                    true_val,
                    false_val,
                    ..
                } => {
                    if (non32[true_val as usize] || non32[false_val as usize])
                        && !non32[dst as usize]
                    {
                        non32[dst as usize] = true;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    non32
}

fn remap_branch_slice(
    slice: &[MirInst],
    next_reg: &mut u16,
    out: &mut Vec<MirInst>,
) -> HashMap<u16, u16> {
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
                let ns = get(src, &map);
                let nd = def(dst, &mut map);
                out.push(MirInst::MoveReg { dst: nd, src: ns });
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                let nc = get(cond_reg, &map);
                let nt = get(true_val, &map);
                let nf = get(false_val, &map);
                let nd = def(dst, &mut map);
                out.push(MirInst::Select {
                    dst: nd,
                    cond_reg: nc,
                    true_val: nt,
                    false_val: nf,
                });
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                let nl = get(lhs, &map);
                let nr = get(rhs, &map);
                let nd = def(dst, &mut map);
                out.push(MirInst::BinOp {
                    op,
                    dst: nd,
                    lhs: nl,
                    rhs: nr,
                });
            }
            _ => {}
        }
    }
    map
}

/// Converts small pure 32-bit ALU `if`/`if-else` diamonds into branchless `MirInst::Select` (`cmov`/`csel`).
pub(super) fn pass_branchless_select(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    if mir.len() < 3 {
        return mir.to_vec();
    }
    let max_v = find_max_vreg(mir, call_args_pool);
    if max_v >= 64_000 {
        return mir.to_vec();
    }
    let non32 = collect_non32_vregs(
        mir,
        inline_asms.unwrap_or(&[]),
        call_args_pool,
        (max_v as usize) + 1,
    );
    let live_out = compute_live_out(mir, inline_asms, call_args_pool);
    let (lbl_pos, lbl_refs) = label_positions_and_refs(mir);

    let mut next_reg = max_v.saturating_add(1);
    let mut out = Vec::with_capacity(mir.len() + 16);
    let mut i = 0usize;

    while i < mir.len() {
        if next_reg >= 64_000 {
            out.extend_from_slice(&mir[i..]);
            break;
        }
        if let MirInst::JumpIfZero {
            cond_reg,
            target_label,
        } = mir[i]
        {
            if non32.get(cond_reg as usize).copied().unwrap_or(true) {
                out.push(mir[i]);
                i += 1;
                continue;
            }
            let target_pos = lbl_pos
                .get(target_label as usize)
                .copied()
                .unwrap_or(usize::MAX);

            // Case A: two-sided diamond `JumpIfZero(L_else); <then>; Jump(L_done); Label(L_else); <else>; Label(L_done)`
            if target_pos > i + 1
                && target_pos < mir.len()
                && lbl_refs.get(target_label as usize).copied().unwrap_or(0) == 1
            {
                if let MirInst::Jump(l_done) = mir[target_pos - 1] {
                    let done_pos = lbl_pos.get(l_done as usize).copied().unwrap_or(usize::MAX);
                    if done_pos > target_pos
                        && done_pos < mir.len()
                        && (target_pos - 1 - (i + 1)) <= 4
                        && (done_pos - (target_pos + 1)) <= 4
                    {
                        let then_slice = &mir[i + 1..target_pos - 1];
                        let else_slice = &mir[target_pos + 1..done_pos];
                        if then_slice
                            .iter()
                            .all(|&x| is_pure_32bit_alu_inst(x, &non32))
                            && else_slice
                                .iter()
                                .all(|&x| is_pure_32bit_alu_inst(x, &non32))
                        {
                            let mut live_defs = HashSet::new();
                            for &x in then_slice.iter().chain(else_slice.iter()) {
                                for d in inst_defined_vregs(x, None) {
                                    if live_out[done_pos].contains(d) {
                                        live_defs.insert(d);
                                    }
                                }
                            }
                            if live_defs.len() == 1 {
                                let out_d = *live_defs.iter().next().unwrap();
                                let t_map = remap_branch_slice(then_slice, &mut next_reg, &mut out);
                                let e_map = remap_branch_slice(else_slice, &mut next_reg, &mut out);
                                let true_val = t_map.get(&out_d).copied().unwrap_or(out_d);
                                let false_val = e_map.get(&out_d).copied().unwrap_or(out_d);
                                out.push(MirInst::Select {
                                    dst: out_d,
                                    cond_reg,
                                    true_val,
                                    false_val,
                                });
                                stats.branches_folded += 1;
                                i = done_pos;
                                continue;
                            }
                        }
                    }
                }
            }

            // Case B: single-sided `JumpIfZero(L_done); <then>; Label(L_done)` (e.g. `if cond { acc += v; }`)
            if target_pos > i + 1
                && target_pos < mir.len()
                && (target_pos - (i + 1)) <= 4
            {
                let then_slice = &mir[i + 1..target_pos];
                if then_slice
                    .iter()
                    .all(|&x| is_pure_32bit_alu_inst(x, &non32))
                {
                    let mut live_defs = HashSet::new();
                    for &x in then_slice {
                        for d in inst_defined_vregs(x, None) {
                            if live_out[target_pos].contains(d) {
                                live_defs.insert(d);
                            }
                        }
                    }
                    if live_defs.len() == 1 {
                        let out_d = *live_defs.iter().next().unwrap();
                        let t_map = remap_branch_slice(then_slice, &mut next_reg, &mut out);
                        let true_val = t_map.get(&out_d).copied().unwrap_or(out_d);
                        out.push(MirInst::Select {
                            dst: out_d,
                            cond_reg,
                            true_val,
                            false_val: out_d,
                        });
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
