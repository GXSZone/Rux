//! Jump-threading, local common subexpression elimination (CSE), and canonical vreg/label
//! renumbering passes for [`super::opt::MirOptimizer`].

use crate::core::BinaryOp;
use super::flat::FlatEpochTable;
use super::float_fold::{
    float_op_dst, float_op_gp_dst, remap_float_op_vregs, rewrite_float_op_gp_uses,
};
use crate::mir::{
    call_args_slice_mut, CallArgEntry, MirAsmSpec, MirInst, MirOptStats, MirVecOp, SysIntrinsic,
};
use std::collections::HashMap;

/// Threads jumps directly through trivial boolean join labels (`Label(L); JumpIfZero(r, L_false)`
/// or `Label(L); Jump(L_next)`), collapsing short-circuit `&&`/`||` and inlined predicate diamonds.
pub(super) fn pass_jump_threading_into(
    mir: &[MirInst],
    out: &mut Vec<MirInst>,
    stats: &mut MirOptStats,
) {
    let mut max_lbl = 0u16;
    let mut has_any_lbl = false;
    for &inst in mir {
        match inst {
            MirInst::Label(l) => {
                has_any_lbl = true;
                max_lbl = max_lbl.max(l);
            }
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                max_lbl = max_lbl.max(l);
            }
            _ => {}
        }
    }
    if !has_any_lbl {
        out.clear();
        out.extend_from_slice(mir);
        return;
    }

    let lbl_cap = max_lbl as usize + 1;
    let mut label_pos = vec![usize::MAX; lbl_cap];
    for (idx, &inst) in mir.iter().enumerate() {
        if let MirInst::Label(l) = inst {
            label_pos[l as usize] = idx;
        }
    }

    // 1. Thread trivial empty forwarding blocks: `Label(A); Jump(B)` -> redirect jumps to `A` straight to `B`.
    let mut forward_lbl: Vec<Option<u16>> = vec![None; lbl_cap];
    // 2. Identify join blocks starting with `Label(L_join); JumpIfZero { cond_reg, target_label: L_false }`.
    let mut cond_joins: Vec<Option<(u16, u16, usize)>> = vec![None; lbl_cap];
    for (lbl_usize, &pos) in label_pos.iter().enumerate() {
        if pos == usize::MAX {
            continue;
        }
        let lbl = lbl_usize as u16;
        match mir.get(pos + 1) {
            Some(&MirInst::Jump(next_lbl)) if next_lbl != lbl => {
                forward_lbl[lbl_usize] = Some(next_lbl);
            }
            Some(&MirInst::JumpIfZero {
                cond_reg,
                target_label,
            }) if target_label != lbl => {
                cond_joins[lbl_usize] = Some((cond_reg, target_label, pos + 2));
            }
            _ => {}
        }
    }

    let mut fallthrough_labels: Vec<Option<u16>> = vec![None; mir.len() + 1];
    let mut has_fallthrough = false;
    out.clear();
    out.extend_from_slice(mir);

    for i in 0..out.len() {
        match out[i] {
            MirInst::Jump(target) => {
                if let Some(&Some(fwd)) = forward_lbl.get(target as usize) {
                    out[i] = MirInst::Jump(fwd);
                    stats.branches_folded += 1;
                    continue;
                }
                if i > 0 {
                    if let Some(&Some((cond_reg, false_lbl, fallthrough_idx))) =
                        cond_joins.get(target as usize)
                    {
                        if let MirInst::LoadImm { dst, imm } = out[i - 1] {
                            if dst == cond_reg {
                                if imm == 0 {
                                    out[i] = MirInst::Jump(false_lbl);
                                    stats.branches_folded += 1;
                                } else if fallthrough_idx <= mir.len() {
                                    let ft_lbl = if let Some(existing) =
                                        fallthrough_labels[fallthrough_idx]
                                    {
                                        existing
                                    } else {
                                        let assigned = if let Some(&MirInst::Label(existing)) =
                                            mir.get(fallthrough_idx)
                                        {
                                            existing
                                        } else {
                                            max_lbl = max_lbl.saturating_add(1);
                                            max_lbl
                                        };
                                        fallthrough_labels[fallthrough_idx] = Some(assigned);
                                        has_fallthrough = true;
                                        assigned
                                    };
                                    if ft_lbl != target {
                                        out[i] = MirInst::Jump(ft_lbl);
                                        stats.branches_folded += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                if let Some(&Some(fwd)) = forward_lbl.get(target_label as usize) {
                    out[i] = MirInst::JumpIfZero {
                        cond_reg,
                        target_label: fwd,
                    };
                    stats.branches_folded += 1;
                }
            }
            _ => {}
        }
    }

    if !has_fallthrough {
        return;
    }

    let mut spliced = Vec::with_capacity(out.len() + 8);
    for (idx, inst) in out.drain(..).enumerate() {
        if let Some(new_lbl) = fallthrough_labels[idx] {
            if !matches!(mir.get(idx), Some(MirInst::Label(l)) if *l == new_lbl) {
                spliced.push(MirInst::Label(new_lbl));
            }
        }
        spliced.push(inst);
    }
    if let Some(end_lbl) = fallthrough_labels[mir.len()] {
        spliced.push(MirInst::Label(end_lbl));
    }
    *out = spliced;
}

pub(super) fn pass_local_cse_into(
    mir: &[MirInst],
    out: &mut Vec<MirInst>,
    call_args_pool: &mut [CallArgEntry],
    stats: &mut MirOptStats,
) {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum CseKey {
        Imm(i32),
        ByteSlice(u16),
        SliceLen(u16),
        BinOp(u8, u16, u16),
    }

    out.clear();
    if out.capacity() < mir.len() {
        out.reserve(mir.len() - out.capacity());
    }
    let mut expr_map: HashMap<CseKey, u16> = HashMap::new();
    let mut alias = FlatEpochTable::<u16>::with_capacity(128);

    let canon = |mut r: u16, al: &FlatEpochTable<u16>| -> u16 {
        for _ in 0..16 {
            let Some(next) = al.get(r) else {
                break;
            };
            if next == r {
                break;
            }
            r = next;
        }
        r
    };

    let kill_reg = |d: u16, em: &mut HashMap<CseKey, u16>, al: &mut FlatEpochTable<u16>| {
        al.remove(d);
        al.remove_if_val_eq(d);
        em.retain(|k, &mut v| {
            if v == d {
                return false;
            }
            match *k {
                CseKey::SliceLen(s) => s != d,
                CseKey::BinOp(_, l, r) => l != d && r != d,
                CseKey::Imm(_) | CseKey::ByteSlice(_) => true,
            }
        });
    };

    for &inst in mir {
        match inst {
            MirInst::Label(l) => {
                expr_map.clear();
                alias.clear();
                out.push(MirInst::Label(l));
            }
            MirInst::Jump(l) => {
                expr_map.clear();
                alias.clear();
                out.push(MirInst::Jump(l));
            }
            MirInst::Ret { src } => {
                let s = canon(src, &alias);
                expr_map.clear();
                alias.clear();
                out.push(MirInst::Ret { src: s });
            }
            MirInst::LoadImm { dst, imm } => {
                if let Some(&prev_r) = expr_map.get(&CseKey::Imm(imm)) {
                    if prev_r == dst {
                        stats.dead_insts_removed += 1;
                        continue;
                    }
                    kill_reg(dst, &mut expr_map, &mut alias);
                    alias.insert(dst, prev_r);
                    out.push(MirInst::LoadImm { dst, imm });
                } else {
                    kill_reg(dst, &mut expr_map, &mut alias);
                    expr_map.insert(CseKey::Imm(imm), dst);
                    out.push(MirInst::LoadImm { dst, imm });
                }
            }
            MirInst::LoadByteSlice { dst, str_idx } => {
                if let Some(&prev_r) = expr_map.get(&CseKey::ByteSlice(str_idx)) {
                    if prev_r == dst {
                        stats.dead_insts_removed += 1;
                        continue;
                    }
                    kill_reg(dst, &mut expr_map, &mut alias);
                    alias.insert(dst, prev_r);
                    stats.copies_propagated += 1;
                    out.push(MirInst::MoveReg { dst, src: prev_r });
                } else {
                    kill_reg(dst, &mut expr_map, &mut alias);
                    expr_map.insert(CseKey::ByteSlice(str_idx), dst);
                    out.push(MirInst::LoadByteSlice { dst, str_idx });
                }
            }
            MirInst::SliceLen { dst, src } => {
                let s = canon(src, &alias);
                let key = CseKey::SliceLen(s);
                if let Some(&prev_r) = expr_map.get(&key) {
                    if prev_r == dst {
                        stats.dead_insts_removed += 1;
                        continue;
                    }
                    kill_reg(dst, &mut expr_map, &mut alias);
                    alias.insert(dst, prev_r);
                    stats.copies_propagated += 1;
                    out.push(MirInst::MoveReg { dst, src: prev_r });
                } else {
                    kill_reg(dst, &mut expr_map, &mut alias);
                    if dst != s {
                        expr_map.insert(key, dst);
                    }
                    out.push(MirInst::SliceLen { dst, src: s });
                }
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                let l = canon(lhs, &alias);
                let r = canon(rhs, &alias);
                let key = if matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Mul
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Eq
                        | BinaryOp::Ne
                ) {
                    CseKey::BinOp(op as u8, l.min(r), l.max(r))
                } else {
                    CseKey::BinOp(op as u8, l, r)
                };
                if let Some(&prev_r) = expr_map.get(&key) {
                    if prev_r == dst {
                        stats.dead_insts_removed += 1;
                        continue;
                    }
                    kill_reg(dst, &mut expr_map, &mut alias);
                    alias.insert(dst, prev_r);
                    stats.copies_propagated += 1;
                    out.push(MirInst::MoveReg { dst, src: prev_r });
                } else {
                    kill_reg(dst, &mut expr_map, &mut alias);
                    if dst != l && dst != r {
                        expr_map.insert(key, dst);
                    }
                    out.push(MirInst::BinOp {
                        op,
                        dst,
                        lhs: l,
                        rhs: r,
                    });
                }
            }
            MirInst::MoveReg { dst, src } => {
                let s = canon(src, &alias);
                if dst == s {
                    stats.dead_insts_removed += 1;
                    continue;
                }
                kill_reg(dst, &mut expr_map, &mut alias);
                alias.insert(dst, s);
                out.push(MirInst::MoveReg { dst, src: s });
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                let c = canon(cond_reg, &alias);
                let t = canon(true_val, &alias);
                let f = canon(false_val, &alias);
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::Select {
                    dst,
                    cond_reg: c,
                    true_val: t,
                    false_val: f,
                });
            }
            MirInst::LoadParam { dst, param_idx } => {
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::LoadParam { dst, param_idx });
            }
            MirInst::SliceLoadByte { dst, slice, index } => {
                let s = canon(slice, &alias);
                let idx = canon(index, &alias);
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::SliceLoadByte {
                    dst,
                    slice: s,
                    index: idx,
                });
            }
            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let ir = if has_index {
                    canon(index_reg, &alias)
                } else {
                    0
                };
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::StackLoad {
                    dst,
                    base_slot,
                    index_reg: ir,
                    has_index,
                });
            }
            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let ir = if has_index {
                    canon(index_reg, &alias)
                } else {
                    0
                };
                let sr = canon(src, &alias);
                out.push(MirInst::StackStore {
                    base_slot,
                    index_reg: ir,
                    has_index,
                    src: sr,
                });
            }
            MirInst::Call {
                dst,
                callee_idx,
                arg_start,
                arg_count,
                ret_flags,
            } => {
                for entry in call_args_slice_mut(call_args_pool, arg_start, arg_count) {
                    entry.rewrite_vreg(|r| canon(r, &alias));
                }
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::Call {
                    dst,
                    callee_idx,
                    arg_start,
                    arg_count,
                    ret_flags,
                });
            }
            MirInst::PtrOp(mut pop) => {
                match &mut pop {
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
                    | crate::mir::MirPtrOp::OffsetBytes {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                        *index_reg = canon(*index_reg, &alias);
                    }
                    crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                    | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                        kill_reg(*dst, &mut expr_map, &mut alias);
                    }
                    crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                    | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                    | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                    | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                        *src = canon(*src, &alias);
                    }
                    _ => {}
                }
                out.push(MirInst::PtrOp(pop));
            }
            MirInst::SysCall { dst, mut op } => {
                match &mut op {
                    SysIntrinsic::FsReadByte { index_reg, .. } => {
                        *index_reg = canon(*index_reg, &alias);
                    }
                    SysIntrinsic::OsAllocPage { size_reg } => {
                        *size_reg = canon(*size_reg, &alias);
                    }
                    SysIntrinsic::CliArgAt { idx_reg, .. } => {
                        *idx_reg = canon(*idx_reg, &alias);
                    }
                    _ => {}
                }
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::SysCall { dst, op });
            }
            MirInst::VecOp(vop) => match vop {
                MirVecOp::Push { base_slot, val_reg } => {
                    out.push(MirInst::VecOp(MirVecOp::Push {
                        base_slot,
                        val_reg: canon(val_reg, &alias),
                    }));
                }
                MirVecOp::PushByte {
                    base_slot,
                    byte_reg,
                } => {
                    out.push(MirInst::VecOp(MirVecOp::PushByte {
                        base_slot,
                        byte_reg: canon(byte_reg, &alias),
                    }));
                }
                MirVecOp::Get {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let ir = canon(index_reg, &alias);
                    kill_reg(dst, &mut expr_map, &mut alias);
                    out.push(MirInst::VecOp(MirVecOp::Get {
                        dst,
                        base_slot,
                        index_reg: ir,
                    }));
                }
                MirVecOp::GetUnchecked {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let ir = canon(index_reg, &alias);
                    kill_reg(dst, &mut expr_map, &mut alias);
                    out.push(MirInst::VecOp(MirVecOp::GetUnchecked {
                        dst,
                        base_slot,
                        index_reg: ir,
                    }));
                }
                MirVecOp::GetSlotField {
                    dst,
                    base_slot,
                    index_reg,
                    stride_slots,
                    field_offset_slots,
                } => {
                    let ir = canon(index_reg, &alias);
                    kill_reg(dst, &mut expr_map, &mut alias);
                    out.push(MirInst::VecOp(MirVecOp::GetSlotField {
                        dst,
                        base_slot,
                        index_reg: ir,
                        stride_slots,
                        field_offset_slots,
                    }));
                }
                MirVecOp::GetByte {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let ir = canon(index_reg, &alias);
                    kill_reg(dst, &mut expr_map, &mut alias);
                    out.push(MirInst::VecOp(MirVecOp::GetByte {
                        dst,
                        base_slot,
                        index_reg: ir,
                    }));
                }
                MirVecOp::Set {
                    base_slot,
                    index_reg,
                    val_reg,
                } => {
                    out.push(MirInst::VecOp(MirVecOp::Set {
                        base_slot,
                        index_reg: canon(index_reg, &alias),
                        val_reg: canon(val_reg, &alias),
                    }));
                }
                MirVecOp::SetUnchecked {
                    base_slot,
                    index_reg,
                    val_reg,
                } => {
                    out.push(MirInst::VecOp(MirVecOp::SetUnchecked {
                        base_slot,
                        index_reg: canon(index_reg, &alias),
                        val_reg: canon(val_reg, &alias),
                    }));
                }
                MirVecOp::SetSlotField {
                    base_slot,
                    index_reg,
                    src,
                    stride_slots,
                    field_offset_slots,
                } => {
                    out.push(MirInst::VecOp(MirVecOp::SetSlotField {
                        base_slot,
                        index_reg: canon(index_reg, &alias),
                        src: canon(src, &alias),
                        stride_slots,
                        field_offset_slots,
                    }));
                }
                MirVecOp::GetSlots {
                    dst_slot,
                    base_slot,
                    index_reg,
                    stride_slots,
                } => {
                    out.push(MirInst::VecOp(MirVecOp::GetSlots {
                        dst_slot,
                        base_slot,
                        index_reg: canon(index_reg, &alias),
                        stride_slots,
                    }));
                }
                MirVecOp::SetSlots {
                    base_slot,
                    index_reg,
                    src_slot,
                    stride_slots,
                } => {
                    out.push(MirInst::VecOp(MirVecOp::SetSlots {
                        base_slot,
                        index_reg: canon(index_reg, &alias),
                        src_slot,
                        stride_slots,
                    }));
                }
                other => out.push(MirInst::VecOp(other)),
            },
            MirInst::PrintInt { src, newline } => {
                out.push(MirInst::PrintInt {
                    src: canon(src, &alias),
                    newline,
                });
            }
            MirInst::PrintStr { str_idx, newline } => {
                out.push(MirInst::PrintStr { str_idx, newline });
            }
            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                out.push(MirInst::JumpIfZero {
                    cond_reg: canon(cond_reg, &alias),
                    target_label,
                });
            }
            MirInst::FloatOp(fop) => {
                let rewritten = rewrite_float_op_gp_uses(fop, &mut |r| canon(r, &alias));
                if let Some(dst) = float_op_gp_dst(rewritten).or_else(|| float_op_dst(rewritten)) {
                    kill_reg(dst, &mut expr_map, &mut alias);
                }
                out.push(MirInst::FloatOp(rewritten));
            }
            MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(inst);
            }
            MirInst::BinOp64 { dst, .. }
            | MirInst::IntCvt { dst, .. }
            | MirInst::StackLoad64 { dst, .. } => {
                let rewritten = super::a3_opt::rewrite_a3_inst_uses(inst, &mut |r| canon(r, &alias));
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(rewritten);
            }
            MirInst::StackStore64 { .. } | MirInst::PrintInt64 { .. } => {
                out.push(super::a3_opt::rewrite_a3_inst_uses(inst, &mut |r| canon(r, &alias)));
            }
            MirInst::AtomicOp(aop) => {
                let rewritten = super::a3_opt::rewrite_a3_inst_uses(inst, &mut |r| canon(r, &alias));
                match aop {
                    crate::mir::MirAtomicOp::Load { dst, .. }
                    | crate::mir::MirAtomicOp::Swap { dst, .. }
                    | crate::mir::MirAtomicOp::Rmw { dst_old: dst, .. } => {
                        kill_reg(dst, &mut expr_map, &mut alias);
                    }
                    crate::mir::MirAtomicOp::Cas { dst_old, dst_ok, .. } => {
                        kill_reg(dst_old, &mut expr_map, &mut alias);
                        kill_reg(dst_ok, &mut expr_map, &mut alias);
                    }
                    crate::mir::MirAtomicOp::Store { .. }
                    | crate::mir::MirAtomicOp::Fence { .. } => {}
                }
                out.push(rewritten);
            }
            MirInst::InlineAsm { .. } => {
                expr_map.clear();
                alias.clear();
                out.push(inst);
            }
            MirInst::Intrinsic(mut iop) => {
                iop.rewrite_vregs(false, |r| canon(r, &alias));
                if let Some(dst) = iop.dst_vreg() {
                    kill_reg(dst, &mut expr_map, &mut alias);
                } else {
                    expr_map.clear();
                    alias.clear();
                }
                out.push(MirInst::Intrinsic(iop));
            }
        }
    }
}

/// Densely renumbers virtual registers (`0..N`) and basic-block labels (`0..M`) in order of
/// first appearance so structurally isomorphic monomorphized functions emit identical MIR/ISA bytes.
pub(super) fn pass_canonical_renumber(mir: &[MirInst]) -> Vec<MirInst> {
    pass_canonical_renumber_with_pools(mir, None, &mut [])
}

pub(super) fn pass_canonical_renumber_with_pools(
    mir: &[MirInst],
    mut inline_asms: Option<&mut [MirAsmSpec]>,
    call_args_pool: &mut [CallArgEntry],
) -> Vec<MirInst> {
    let mut vreg_map: Vec<u32> = Vec::with_capacity(64);
    let mut lbl_map: Vec<u32> = Vec::with_capacity(32);
    let mut next_v = 0u16;
    let mut next_l = 0u16;

    let mut map_v = |v: u16| -> u16 {
        let idx = v as usize;
        if idx >= vreg_map.len() {
            vreg_map.resize(idx + 1, u32::MAX);
        }
        let existing = vreg_map[idx];
        if existing != u32::MAX {
            existing as u16
        } else {
            let id = next_v;
            next_v = next_v.saturating_add(1);
            vreg_map[idx] = id as u32;
            id
        }
    };
    let mut map_l = |l: u16| -> u16 {
        let idx = l as usize;
        if idx >= lbl_map.len() {
            lbl_map.resize(idx + 1, u32::MAX);
        }
        let existing = lbl_map[idx];
        if existing != u32::MAX {
            existing as u16
        } else {
            let id = next_l;
            next_l = next_l.saturating_add(1);
            lbl_map[idx] = id as u32;
            id
        }
    };

    let mut out = Vec::with_capacity(mir.len());
    for &inst in mir {
        let mapped = match inst {
            MirInst::LoadImm { dst, imm } => MirInst::LoadImm {
                dst: map_v(dst),
                imm,
            },
            MirInst::LoadParam { dst, param_idx } => MirInst::LoadParam {
                dst: map_v(dst),
                param_idx,
            },
            MirInst::LoadByteSlice { dst, str_idx } => MirInst::LoadByteSlice {
                dst: map_v(dst),
                str_idx,
            },
            MirInst::SliceLen { dst, src } => {
                let s = map_v(src);
                let d = map_v(dst);
                MirInst::SliceLen { dst: d, src: s }
            }
            MirInst::SliceLoadByte { dst, slice, index } => {
                let s = map_v(slice);
                let i = map_v(index);
                let d = map_v(dst);
                MirInst::SliceLoadByte {
                    dst: d,
                    slice: s,
                    index: i,
                }
            }
            MirInst::MoveReg { dst, src } => {
                let s = map_v(src);
                let d = map_v(dst);
                MirInst::MoveReg { dst: d, src: s }
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                let c = map_v(cond_reg);
                let t = map_v(true_val);
                let f = map_v(false_val);
                let d = map_v(dst);
                MirInst::Select {
                    dst: d,
                    cond_reg: c,
                    true_val: t,
                    false_val: f,
                }
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                let l = map_v(lhs);
                let r = map_v(rhs);
                let d = map_v(dst);
                MirInst::BinOp {
                    op,
                    dst: d,
                    lhs: l,
                    rhs: r,
                }
            }
            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let ir = if has_index { map_v(index_reg) } else { 0 };
                let d = map_v(dst);
                MirInst::StackLoad {
                    dst: d,
                    base_slot,
                    index_reg: ir,
                    has_index,
                }
            }
            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let s = map_v(src);
                let ir = if has_index { map_v(index_reg) } else { 0 };
                MirInst::StackStore {
                    base_slot,
                    index_reg: ir,
                    has_index,
                    src: s,
                }
            }
            MirInst::Call {
                dst,
                callee_idx,
                arg_start,
                arg_count,
                ret_flags,
            } => {
                for entry in call_args_slice_mut(call_args_pool, arg_start, arg_count) {
                    entry.rewrite_vreg(&mut map_v);
                }
                let d = map_v(dst);
                MirInst::Call {
                    dst: d,
                    callee_idx,
                    arg_start,
                    arg_count,
                    ret_flags,
                }
            }
            MirInst::PtrOp(mut pop) => {
                match &mut pop {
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
                    | crate::mir::MirPtrOp::OffsetBytes {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | crate::mir::MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                        *index_reg = map_v(*index_reg);
                    }
                    crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                    | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                        *dst = map_v(*dst);
                    }
                    crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                    | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                    | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                    | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                        *src = map_v(*src);
                    }
                    _ => {}
                }
                MirInst::PtrOp(pop)
            }
            MirInst::SysCall { dst, mut op } => {
                let d = map_v(dst);
                match &mut op {
                    SysIntrinsic::FsReadByte { index_reg, .. } => {
                        *index_reg = map_v(*index_reg);
                    }
                    SysIntrinsic::OsAllocPage { size_reg } => {
                        *size_reg = map_v(*size_reg);
                    }
                    SysIntrinsic::CliArgAt { idx_reg, .. } => {
                        *idx_reg = map_v(*idx_reg);
                    }
                    SysIntrinsic::CliArgCount { dst: inner_dst } => {
                        *inner_dst = d;
                    }
                    _ => {}
                }
                MirInst::SysCall { dst: d, op }
            }
            MirInst::VecOp(vop) => MirInst::VecOp(match vop {
                MirVecOp::Push { base_slot, val_reg } => MirVecOp::Push {
                    base_slot,
                    val_reg: map_v(val_reg),
                },
                MirVecOp::PushByte {
                    base_slot,
                    byte_reg,
                } => MirVecOp::PushByte {
                    base_slot,
                    byte_reg: map_v(byte_reg),
                },
                MirVecOp::Get {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let ir = map_v(index_reg);
                    let d = map_v(dst);
                    MirVecOp::Get {
                        dst: d,
                        base_slot,
                        index_reg: ir,
                    }
                }
                MirVecOp::GetUnchecked {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let ir = map_v(index_reg);
                    let d = map_v(dst);
                    MirVecOp::GetUnchecked {
                        dst: d,
                        base_slot,
                        index_reg: ir,
                    }
                }
                MirVecOp::GetSlotField {
                    dst,
                    base_slot,
                    index_reg,
                    stride_slots,
                    field_offset_slots,
                } => {
                    let ir = map_v(index_reg);
                    let d = map_v(dst);
                    MirVecOp::GetSlotField {
                        dst: d,
                        base_slot,
                        index_reg: ir,
                        stride_slots,
                        field_offset_slots,
                    }
                }
                MirVecOp::GetByte {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let ir = map_v(index_reg);
                    let d = map_v(dst);
                    MirVecOp::GetByte {
                        dst: d,
                        base_slot,
                        index_reg: ir,
                    }
                }
                MirVecOp::Set {
                    base_slot,
                    index_reg,
                    val_reg,
                } => MirVecOp::Set {
                    base_slot,
                    index_reg: map_v(index_reg),
                    val_reg: map_v(val_reg),
                },
                MirVecOp::SetUnchecked {
                    base_slot,
                    index_reg,
                    val_reg,
                } => MirVecOp::SetUnchecked {
                    base_slot,
                    index_reg: map_v(index_reg),
                    val_reg: map_v(val_reg),
                },
                MirVecOp::SetSlotField {
                    base_slot,
                    index_reg,
                    src,
                    stride_slots,
                    field_offset_slots,
                } => MirVecOp::SetSlotField {
                    base_slot,
                    index_reg: map_v(index_reg),
                    src: map_v(src),
                    stride_slots,
                    field_offset_slots,
                },
                MirVecOp::GetSlots {
                    dst_slot,
                    base_slot,
                    index_reg,
                    stride_slots,
                } => MirVecOp::GetSlots {
                    dst_slot,
                    base_slot,
                    index_reg: map_v(index_reg),
                    stride_slots,
                },
                MirVecOp::SetSlots {
                    base_slot,
                    index_reg,
                    src_slot,
                    stride_slots,
                } => MirVecOp::SetSlots {
                    base_slot,
                    index_reg: map_v(index_reg),
                    src_slot,
                    stride_slots,
                },
                other => other,
            }),
            MirInst::PrintInt { src, newline } => MirInst::PrintInt {
                src: map_v(src),
                newline,
            },
            MirInst::PrintStr { str_idx, newline } => MirInst::PrintStr { str_idx, newline },
            MirInst::Label(l) => MirInst::Label(map_l(l)),
            MirInst::Jump(l) => MirInst::Jump(map_l(l)),
            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => MirInst::JumpIfZero {
                cond_reg: map_v(cond_reg),
                target_label: map_l(target_label),
            },
            MirInst::Ret { src } => MirInst::Ret { src: map_v(src) },
            MirInst::FloatOp(fop) => MirInst::FloatOp(remap_float_op_vregs(fop, &mut map_v)),
            MirInst::LoadImm64 { dst, lo, hi } => MirInst::LoadImm64 { dst: map_v(dst), lo, hi },
            MirInst::LoadParam64 { dst, param_idx } => MirInst::LoadParam64 { dst: map_v(dst), param_idx },
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                let l = map_v(lhs);
                let r = map_v(rhs);
                MirInst::BinOp64 { op, dst: map_v(dst), lhs: l, rhs: r }
            }
            MirInst::IntCvt { dst, src, src_bits, dst_bits, signed } => {
                let s = map_v(src);
                MirInst::IntCvt { dst: map_v(dst), src: s, src_bits, dst_bits, signed }
            }
            MirInst::StackLoad64 { dst, base_slot, index_reg, has_index } => {
                let ir = if has_index { map_v(index_reg) } else { 0 };
                MirInst::StackLoad64 { dst: map_v(dst), base_slot, index_reg: ir, has_index }
            }
            MirInst::StackStore64 { base_slot, index_reg, has_index, src } => {
                let s = map_v(src);
                let ir = if has_index { map_v(index_reg) } else { 0 };
                MirInst::StackStore64 { base_slot, index_reg: ir, has_index, src: s }
            }
            MirInst::PrintInt64 { src, signed, newline } => {
                MirInst::PrintInt64 { src: map_v(src), signed, newline }
            }
            MirInst::AtomicOp(mut aop) => {
                match &mut aop {
                    crate::mir::MirAtomicOp::Load { dst, .. } => *dst = map_v(*dst),
                    crate::mir::MirAtomicOp::Store { val_reg, .. } => *val_reg = map_v(*val_reg),
                    crate::mir::MirAtomicOp::Swap { dst, val_reg, .. }
                    | crate::mir::MirAtomicOp::Rmw { dst_old: dst, val_reg, .. } => {
                        *val_reg = map_v(*val_reg);
                        *dst = map_v(*dst);
                    }
                    crate::mir::MirAtomicOp::Cas { dst_old, dst_ok, expected_reg, new_reg, .. } => {
                        *expected_reg = map_v(*expected_reg);
                        *new_reg = map_v(*new_reg);
                        *dst_old = map_v(*dst_old);
                        *dst_ok = map_v(*dst_ok);
                    }
                    crate::mir::MirAtomicOp::Fence { .. } => {}
                }
                MirInst::AtomicOp(aop)
            }
            MirInst::InlineAsm { spec_idx } => MirInst::InlineAsm { spec_idx },
            MirInst::Intrinsic(mut iop) => {
                iop.rewrite_vregs(true, &mut map_v);
                MirInst::Intrinsic(iop)
            }
        };
        out.push(mapped);
    }
    if let Some(asms) = inline_asms.as_deref_mut() {
        for spec in asms.iter_mut() {
            for op in &mut spec.operands {
                op.vreg = map_v(op.vreg);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{IsaKind, SymbolId};
    use crate::mir::opt::MirOptimizer;
    use crate::mir::regalloc::LinearScanRegAlloc;
    use crate::mir::vm::MirVm;
    use crate::mir::{MirFunction, MirModule};

    fn run_single_fn(insts: Vec<MirInst>, strings: Vec<String>, args: &[i32]) -> (i32, String) {
        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 16,
            strings,
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(), is_cold: false,
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        let module = MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        };
        MirVm::execute(&module, args)
    }

    #[test]
    fn test_opt_local_cse_eliminates_duplicate_pure_ops_and_preserves_self_update() {
        let raw = vec![
            MirInst::LoadParam { dst: 10, param_idx: 0 },
            MirInst::LoadParam { dst: 11, param_idx: 1 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 10,
                rhs: 11,
            },
            // Commutative duplicate (b + a)
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 13,
                lhs: 11,
                rhs: 10,
            },
            MirInst::LoadByteSlice {
                dst: 14,
                str_idx: 0,
            },
            MirInst::LoadByteSlice {
                dst: 15,
                str_idx: 0,
            },
            MirInst::SliceLen { dst: 16, src: 14 },
            MirInst::SliceLen { dst: 17, src: 15 },
            MirInst::LoadImm { dst: 18, imm: 7 },
            MirInst::LoadImm { dst: 19, imm: 7 },
            // Self-update: must NOT be treated as CSE equivalent
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 10,
                lhs: 10,
                rhs: 18,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 20,
                lhs: 10,
                rhs: 19,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 21,
                lhs: 12,
                rhs: 13,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 22,
                lhs: 16,
                rhs: 17,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 23,
                lhs: 21,
                rhs: 22,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 24,
                lhs: 23,
                rhs: 20,
            },
            MirInst::Ret { src: 24 },
        ];

        let (opt, _) = MirOptimizer::optimize(&raw);
        let load_imm_7 = opt
            .iter()
            .filter(|i| matches!(i, MirInst::LoadImm { imm: 7, .. }))
            .count();
        let load_slices = opt
            .iter()
            .filter(|i| matches!(i, MirInst::LoadByteSlice { .. }))
            .count();
        let slice_lens = opt
            .iter()
            .filter(|i| matches!(i, MirInst::SliceLen { .. }))
            .count();
        assert_eq!(load_imm_7, 1, "duplicate LoadImm 7 should be eliminated: {:?}", opt);
        assert_eq!(load_slices, 1, "duplicate LoadByteSlice should be eliminated: {:?}", opt);
        assert_eq!(slice_lens, 1, "duplicate SliceLen should be eliminated: {:?}", opt);

        let r0 = run_single_fn(raw, vec!["abc".to_string()], &[3, 4]);
        let r2 = run_single_fn(opt, vec!["abc".to_string()], &[3, 4]);
        assert_eq!(r0, r2);
        // (3+4) + (3+4) + 3 + 3 + ((3+7)+7) = 14 + 6 + 17 = 37
        assert_eq!(r0.0, 37);
    }

    #[test]
    fn test_opt_canonical_renumber_makes_isomorphic_generics_identical() {
        let insts_a = vec![
            MirInst::LoadParam { dst: 40, param_idx: 0 },
            MirInst::LoadImm { dst: 41, imm: 10 },
            MirInst::BinOp {
                op: BinaryOp::Lt,
                dst: 42,
                lhs: 40,
                rhs: 41,
            },
            MirInst::JumpIfZero {
                cond_reg: 42,
                target_label: 77,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 43,
                lhs: 40,
                rhs: 41,
            },
            MirInst::Ret { src: 43 },
            MirInst::Label(77),
            MirInst::Ret { src: 40 },
        ];
        let insts_b = vec![
            MirInst::LoadParam { dst: 5, param_idx: 0 },
            MirInst::LoadImm { dst: 120, imm: 10 },
            MirInst::BinOp {
                op: BinaryOp::Lt,
                dst: 99,
                lhs: 5,
                rhs: 120,
            },
            MirInst::JumpIfZero {
                cond_reg: 99,
                target_label: 305,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 201,
                lhs: 5,
                rhs: 120,
            },
            MirInst::Ret { src: 201 },
            MirInst::Label(305),
            MirInst::Ret { src: 5 },
        ];

        let (opt_a, _) = MirOptimizer::optimize(&insts_a);
        let (opt_b, _) = MirOptimizer::optimize(&insts_b);
        assert_eq!(opt_a, opt_b, "Canonical renumbering must produce identical MIR");
        assert_eq!(
            LinearScanRegAlloc::allocate(&opt_a, IsaKind::X86_64).locations,
            LinearScanRegAlloc::allocate(&opt_b, IsaKind::X86_64).locations
        );
        // Verify dense 0..N vreg and 0..M label numbering
        assert_eq!(opt_a[0], MirInst::LoadParam { dst: 0, param_idx: 0 });
        assert_eq!(opt_a[1], MirInst::LoadImm { dst: 1, imm: 10 });
        assert!(opt_a.iter().any(|i| matches!(i, MirInst::Label(0))));
    }
}
