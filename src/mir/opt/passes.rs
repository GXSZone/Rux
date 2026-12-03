//! Jump-threading, local common subexpression elimination (CSE), and canonical vreg/label
//! renumbering passes for [`super::opt::MirOptimizer`].

use crate::core::BinaryOp;
use super::float_fold::{
    float_op_dst, float_op_gp_dst, remap_float_op_vregs, rewrite_float_op_gp_uses,
};
use crate::mir::{MirAtomicOp, MirInst, MirOptStats, MirVecOp, SysIntrinsic, MAX_CALL_ARGS};
use std::collections::HashMap;

/// Returns `([def0, def1], [use0, use1])` GP VRegs for Wave A3 64-bit, atomic, and inline-asm instructions.
pub(super) fn wave_a3_defs_uses(inst: MirInst) -> ([Option<u16>; 2], [Option<u16>; 2]) {
    match inst {
        MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
            ([Some(dst), None], [None, None])
        }
        MirInst::BinOp64 { dst, lhs, rhs, .. } => ([Some(dst), None], [Some(lhs), Some(rhs)]),
        MirInst::IntCvt { dst, src, .. } => ([Some(dst), None], [Some(src), None]),
        MirInst::StackLoad64 {
            dst,
            index_reg,
            has_index,
            ..
        } => (
            [Some(dst), None],
            [if has_index { Some(index_reg) } else { None }, None],
        ),
        MirInst::StackStore64 {
            index_reg,
            has_index,
            src,
            ..
        } => (
            [None, None],
            [Some(src), if has_index { Some(index_reg) } else { None }],
        ),
        MirInst::PrintInt64 { src, .. } => ([None, None], [Some(src), None]),
        MirInst::AtomicOp(aop) => match aop {
            MirAtomicOp::Load { dst, .. } => ([Some(dst), None], [None, None]),
            MirAtomicOp::Store { val_reg, .. } => ([None, None], [Some(val_reg), None]),
            MirAtomicOp::Swap { dst, val_reg, .. }
            | MirAtomicOp::Rmw {
                dst_old: dst,
                val_reg,
                ..
            } => ([Some(dst), None], [Some(val_reg), None]),
            MirAtomicOp::Cas {
                dst_old,
                dst_ok,
                expected_reg,
                new_reg,
                ..
            } => ([Some(dst_old), Some(dst_ok)], [Some(expected_reg), Some(new_reg)]),
            MirAtomicOp::Fence { .. } => ([None, None], [None, None]),
        },
        MirInst::InlineAsm { .. } => ([None, None], [None, None]),
        _ => ([None, None], [None, None]),
    }
}

/// Threads jumps directly through trivial boolean join labels (`Label(L); JumpIfZero(r, L_false)`
/// or `Label(L); Jump(L_next)`), collapsing short-circuit `&&`/`||` and inlined predicate diamonds.
pub(super) fn pass_jump_threading(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
    let mut label_pos: HashMap<u16, usize> = HashMap::new();
    let mut max_lbl = 0u16;
    for (idx, &inst) in mir.iter().enumerate() {
        match inst {
            MirInst::Label(l) => {
                label_pos.insert(l, idx);
                max_lbl = max_lbl.max(l);
            }
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                max_lbl = max_lbl.max(l);
            }
            _ => {}
        }
    }

    // 1. Thread trivial empty forwarding blocks: `Label(A); Jump(B)` -> redirect jumps to `A` straight to `B`.
    let mut forward_lbl: HashMap<u16, u16> = HashMap::new();
    for (&lbl, &pos) in &label_pos {
        if let Some(&MirInst::Jump(next_lbl)) = mir.get(pos + 1) {
            if next_lbl != lbl {
                forward_lbl.insert(lbl, next_lbl);
            }
        }
    }

    // 2. Identify join blocks starting with `Label(L_join); JumpIfZero { cond_reg, target_label: L_false }`.
    let mut cond_joins: HashMap<u16, (u16, u16, usize)> = HashMap::new();
    for (&lbl, &pos) in &label_pos {
        if let Some(&MirInst::JumpIfZero {
            cond_reg,
            target_label,
        }) = mir.get(pos + 1)
        {
            if target_label != lbl {
                cond_joins.insert(lbl, (cond_reg, target_label, pos + 2));
            }
        }
    }

    let mut fallthrough_labels: HashMap<usize, u16> = HashMap::new();
    let mut out = mir.to_vec();

    for i in 0..out.len() {
        match out[i] {
            MirInst::Jump(target) => {
                if let Some(&fwd) = forward_lbl.get(&target) {
                    out[i] = MirInst::Jump(fwd);
                    stats.branches_folded += 1;
                    continue;
                }
                if i > 0 {
                    if let Some(&(cond_reg, false_lbl, fallthrough_idx)) = cond_joins.get(&target) {
                        if let MirInst::LoadImm { dst, imm } = out[i - 1] {
                            if dst == cond_reg {
                                if imm == 0 {
                                    out[i] = MirInst::Jump(false_lbl);
                                    stats.branches_folded += 1;
                                } else if fallthrough_idx <= mir.len() {
                                    let ft_lbl = *fallthrough_labels
                                        .entry(fallthrough_idx)
                                        .or_insert_with(|| {
                                            if let Some(&MirInst::Label(existing)) =
                                                mir.get(fallthrough_idx)
                                            {
                                                existing
                                            } else {
                                                max_lbl = max_lbl.saturating_add(1);
                                                max_lbl
                                            }
                                        });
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
                if let Some(&fwd) = forward_lbl.get(&target_label) {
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

    if fallthrough_labels.is_empty() {
        return out;
    }

    let mut spliced = Vec::with_capacity(out.len() + fallthrough_labels.len());
    for (idx, inst) in out.into_iter().enumerate() {
        if let Some(&new_lbl) = fallthrough_labels.get(&idx) {
            if !matches!(mir.get(idx), Some(MirInst::Label(l)) if *l == new_lbl) {
                spliced.push(MirInst::Label(new_lbl));
            }
        }
        spliced.push(inst);
    }
    if let Some(&end_lbl) = fallthrough_labels.get(&mir.len()) {
        spliced.push(MirInst::Label(end_lbl));
    }
    spliced
}

pub(super) fn pass_local_cse(mir: &[MirInst], stats: &mut MirOptStats) -> Vec<MirInst> {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum CseKey {
        Imm(i32),
        ByteSlice(u16),
        SliceLen(u16),
        BinOp(u8, u16, u16),
    }

    let mut out = Vec::with_capacity(mir.len());
    let mut expr_map: HashMap<CseKey, u16> = HashMap::new();
    let mut alias: HashMap<u16, u16> = HashMap::new();

    let canon = |mut r: u16, al: &HashMap<u16, u16>| -> u16 {
        for _ in 0..16 {
            let Some(&next) = al.get(&r) else {
                break;
            };
            if next == r {
                break;
            }
            r = next;
        }
        r
    };

    let kill_reg = |d: u16, em: &mut HashMap<CseKey, u16>, al: &mut HashMap<u16, u16>| {
        al.remove(&d);
        al.retain(|_, &mut v| v != d);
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
                mut args,
                arg_count,
                ptr_arg_mask,
                deref_arg_mask,
            } => {
                for (idx, a) in args
                    .iter_mut()
                    .take((arg_count as usize).min(MAX_CALL_ARGS))
                    .enumerate()
                {
                    if (ptr_arg_mask & (1u16 << idx)) == 0 {
                        *a = canon(*a, &alias);
                    }
                }
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(MirInst::Call {
                    dst,
                    callee_idx,
                    args,
                    arg_count,
                    ptr_arg_mask,
                    deref_arg_mask,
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
            MirInst::LoadImm64 { dst, .. }
            | MirInst::LoadParam64 { dst, .. }
            | MirInst::BinOp64 { dst, .. }
            | MirInst::IntCvt { dst, .. }
            | MirInst::StackLoad64 { dst, .. } => {
                kill_reg(dst, &mut expr_map, &mut alias);
                out.push(inst);
            }
            MirInst::StackStore64 { .. } | MirInst::PrintInt64 { .. } => out.push(inst),
            MirInst::AtomicOp(aop) => {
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
                out.push(inst);
            }
            MirInst::InlineAsm { .. } => {
                expr_map.clear();
                alias.clear();
                out.push(inst);
            }
        }
    }
    out
}

/// Densely renumbers virtual registers (`0..N`) and basic-block labels (`0..M`) in order of
/// first appearance so structurally isomorphic monomorphized functions emit identical MIR/ISA bytes.
pub(super) fn pass_canonical_renumber(mir: &[MirInst]) -> Vec<MirInst> {
    let mut vreg_map: HashMap<u16, u16> = HashMap::new();
    let mut lbl_map: HashMap<u16, u16> = HashMap::new();
    let mut next_v = 0u16;
    let mut next_l = 0u16;

    let mut map_v = |v: u16| -> u16 {
        *vreg_map.entry(v).or_insert_with(|| {
            let id = next_v;
            next_v = next_v.saturating_add(1);
            id
        })
    };
    let mut map_l = |l: u16| -> u16 {
        *lbl_map.entry(l).or_insert_with(|| {
            let id = next_l;
            next_l = next_l.saturating_add(1);
            id
        })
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
                args,
                arg_count,
                ptr_arg_mask,
                deref_arg_mask,
            } => {
                let mut new_args = [0u16; MAX_CALL_ARGS];
                for i in 0..(arg_count as usize).min(MAX_CALL_ARGS) {
                    new_args[i] = if (ptr_arg_mask & (1u16 << i)) == 0 {
                        map_v(args[i])
                    } else {
                        args[i]
                    };
                }
                let d = map_v(dst);
                MirInst::Call {
                    dst: d,
                    callee_idx,
                    args: new_args,
                    arg_count,
                    ptr_arg_mask,
                    deref_arg_mask,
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
        };
        out.push(mapped);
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
            insts,
            opt_stats: MirOptStats::default(),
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
