//! Loop bounds-check elimination (BCE) pass for `mir::opt`.

use super::a3_opt::inst_defined_vregs;
use super::loop_opt::{
    collect_block_entry_consts, collect_modified_vregs, find_natural_loops,
    has_external_jump_into_loop, label_positions_and_refs, loop_memory_effects, AffVal,
};
use crate::core::BinaryOp;
use crate::mir::vm::MirVm;
use crate::mir::{MirInst, MirIntrinsicOp, MirOptStats, MirPtrOffsetSpec, MirVecOp};
use std::collections::{HashMap, HashSet};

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
                | MirInst::StdRt {
                    op: crate::mir::StdRtOp::PanicAbort | crate::mir::StdRtOp::UnwindRaise,
                    ..
                }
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

