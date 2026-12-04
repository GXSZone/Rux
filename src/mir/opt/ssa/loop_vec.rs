//! Controlled 4-lane SIMD loop vectorization over SSA natural loops.
//!
//! Recognizes unit-stride innermost `i32` loops (sum/dot reductions and alias-free
//! elementwise maps) and lowers them to `MirInst::SimdOp` with 4-slot aligned frame
//! allocation and a preserved scalar tail loop, gated strictly by [`OptCostBudget`].

use super::super::{OptCostBudget, SsaOptReport};
use super::cfg::{visit_inst_vregs, BlockId};
use super::dom::{DomTree, NaturalLoop};
use super::licm_ssa::{ensure_loop_preheader, ssa_blocks_as_mir, summarize_loop};
use super::ssa_build::{SsaBlock, SsaPhi, SsaProgram, SsaTerminator};
use crate::core::BinaryOp;
use crate::mir::{MirInst, MirSimdKind, MirSimdOp, MirVecOp};
use std::collections::{HashMap, HashSet};

const EST_REDUCTION_GROWTH: usize = 24;
const EST_DOT_GROWTH: usize = 32;
const EST_MAP_GROWTH: usize = 34;

#[derive(Debug, Clone, Copy)]
struct VecLoadSrc {
    base_slot: u16,
    unchecked: bool,
}

#[derive(Debug, Clone, Copy)]
enum MapRhs {
    Vec(VecLoadSrc),
    Scalar(u16),
}

#[derive(Debug, Clone, Copy)]
enum VecPattern {
    SumReduction { acc_phi_idx: usize, acc_init: u16, src: VecLoadSrc },
    DotReduction { acc_phi_idx: usize, acc_init: u16, src_a: VecLoadSrc, src_b: VecLoadSrc },
    ElementwiseMap { op: BinaryOp, dst_slot: u16, dst_unchecked: bool, src_a: VecLoadSrc, rhs: MapRhs },
}

struct VectorizableLoop {
    header: BlockId,
    iv_phi_idx: usize,
    iv_init: u16,
    bound_reg: u16,
    is_le: bool,
    static_trip: Option<usize>,
    init_non_neg_const: Option<i32>,
    pattern: VecPattern,
}

fn collect_dom_consts(ssa: &SsaProgram, dom: &DomTree, bb: BlockId) -> HashMap<u16, i32> {
    let mut chain = Vec::new();
    let mut cur = Some(bb);
    while let Some(b) = cur {
        chain.push(b);
        let parent = dom.idom(b);
        if parent == Some(b) { break; }
        cur = parent;
    }
    let mut consts = HashMap::new();
    for &b in chain.iter().rev() {
        for &inst in &ssa.blocks[b].insts {
            if let MirInst::LoadImm { dst, imm } = inst {
                consts.insert(dst, imm);
            }
        }
    }
    consts
}

fn alloc_vec4_slot(agg_slots: &mut usize) -> Option<u16> {
    let aligned = (*agg_slots + 3) & !3;
    let end = aligned.checked_add(4)?;
    if end > u16::MAX as usize { return None; }
    *agg_slots = end;
    Some(aligned as u16)
}

fn has_escaped_vregs(ssa: &SsaProgram, lp: &NaturalLoop, allowed: &HashSet<u16>) -> bool {
    let mut loop_defs = HashSet::new();
    for &bb in &lp.body_sorted {
        for phi in &ssa.blocks[bb].phis { loop_defs.insert(phi.dst); }
        for &inst in &ssa.blocks[bb].insts {
            visit_inst_vregs(inst, |r, is_def| if is_def { loop_defs.insert(r); });
        }
    }
    for (bb, blk) in ssa.blocks.iter().enumerate() {
        if lp.body.contains(&bb) || !ssa.reachable.get(bb).copied().unwrap_or(false) { continue; }
        if blk.phis.iter().any(|p| p.args.iter().any(|&(_, a)| loop_defs.contains(&a) && !allowed.contains(&a))) {
            return true;
        }
        for &inst in &blk.insts {
            let mut escaped = false;
            visit_inst_vregs(inst, |r, is_def| {
                if !is_def && loop_defs.contains(&r) && !allowed.contains(&r) { escaped = true; }
            });
            if escaped { return true; }
        }
        match blk.term {
            SsaTerminator::BranchIfZero { cond, .. } if loop_defs.contains(&cond) && !allowed.contains(&cond) => return true,
            SsaTerminator::Return { src } if loop_defs.contains(&src) && !allowed.contains(&src) => return true,
            _ => {}
        }
    }
    false
}

fn as_vec_get_at(inst: MirInst, iv: u16) -> Option<(u16, VecLoadSrc)> {
    match inst {
        MirInst::VecOp(MirVecOp::Get { dst, base_slot, index_reg }) if index_reg == iv => {
            Some((dst, VecLoadSrc { base_slot, unchecked: false }))
        }
        MirInst::VecOp(MirVecOp::GetUnchecked { dst, base_slot, index_reg }) if index_reg == iv => {
            Some((dst, VecLoadSrc { base_slot, unchecked: true }))
        }
        _ => None,
    }
}

fn match_reduction_body(
    body: &[MirInst],
    iv_step_pos: usize,
    iv: u16,
    acc: u16,
    acc_phi_idx: usize,
    acc_init: u16,
    acc_next: u16,
) -> Option<VecPattern> {
    let rest: Vec<MirInst> = body
        .iter()
        .enumerate()
        .filter_map(|(i, &inst)| (i != iv_step_pos).then_some(inst))
        .collect();

    // Pattern A1: `v = VecGet(a, iv); acc_next = acc + v`.
    if rest.len() == 2 {
        let (v_reg, src) = as_vec_get_at(rest[0], iv)?;
        if let MirInst::BinOp { op: BinaryOp::Add, dst, lhs, rhs } = rest[1] {
            if dst == acc_next && ((lhs == acc && rhs == v_reg) || (lhs == v_reg && rhs == acc)) {
                return Some(VecPattern::SumReduction { acc_phi_idx, acc_init, src });
            }
        }
    }

    // Pattern A2: `va = VecGet(a, iv); vb = VecGet(b, iv); p = va * vb; acc_next = acc + p`.
    if rest.len() == 4 {
        let (va, src_a) = as_vec_get_at(rest[0], iv)?;
        let (vb, src_b) = as_vec_get_at(rest[1], iv)?;
        if let (
            MirInst::BinOp { op: BinaryOp::Mul, dst: prod, lhs: ml, rhs: mr },
            MirInst::BinOp { op: BinaryOp::Add, dst: adst, lhs: al, rhs: ar },
        ) = (rest[2], rest[3])
        {
            let mul_ok = (ml == va && mr == vb) || (ml == vb && mr == va);
            let add_ok = adst == acc_next && ((al == acc && ar == prod) || (al == prod && ar == acc));
            if mul_ok && add_ok {
                return Some(VecPattern::DotReduction { acc_phi_idx, acc_init, src_a, src_b });
            }
        }
    }
    None
}

fn match_map_body(
    body: &[MirInst],
    iv_step_pos: usize,
    iv: u16,
    loop_defs: &HashSet<u16>,
) -> Option<VecPattern> {
    let rest: Vec<MirInst> = body
        .iter()
        .enumerate()
        .filter_map(|(i, &inst)| (i != iv_step_pos).then_some(inst))
        .collect();

    let parse_store = |inst: MirInst, val: u16| match inst {
        MirInst::VecOp(MirVecOp::Set { base_slot, index_reg, val_reg }) if index_reg == iv && val_reg == val => {
            Some((base_slot, false))
        }
        MirInst::VecOp(MirVecOp::SetUnchecked { base_slot, index_reg, val_reg }) if index_reg == iv && val_reg == val => {
            Some((base_slot, true))
        }
        _ => None,
    };

    // Pattern B1: `va = VecGet(a, iv); res = va op scalar; VecSet(dst, iv, res)`.
    if rest.len() == 3 {
        let (va, src_a) = as_vec_get_at(rest[0], iv)?;
        let MirInst::BinOp { op, dst: res, lhs, rhs } = rest[1] else { return None; };
        if !matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) { return None; }
        let scalar = if lhs == va && !loop_defs.contains(&rhs) {
            rhs
        } else if rhs == va && !loop_defs.contains(&lhs) && matches!(op, BinaryOp::Add | BinaryOp::Mul) {
            lhs
        } else {
            return None;
        };
        let (dst_slot, dst_unchecked) = parse_store(rest[2], res)?;
        if dst_slot == src_a.base_slot { return None; }
        return Some(VecPattern::ElementwiseMap {
            op, dst_slot, dst_unchecked, src_a, rhs: MapRhs::Scalar(scalar),
        });
    }

    // Pattern B2: `va = VecGet(a, iv); vb = VecGet(b, iv); res = va op vb; VecSet(dst, iv, res)`.
    if rest.len() == 4 {
        let (va, src_a) = as_vec_get_at(rest[0], iv)?;
        let (vb, src_b) = as_vec_get_at(rest[1], iv)?;
        let MirInst::BinOp { op, dst: res, lhs, rhs } = rest[2] else { return None; };
        if !matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) { return None; }
        let (ordered_a, ordered_b) = if lhs == va && rhs == vb {
            (src_a, src_b)
        } else if lhs == vb && rhs == va {
            (src_b, src_a)
        } else {
            return None;
        };
        let (dst_slot, dst_unchecked) = parse_store(rest[3], res)?;
        if dst_slot == ordered_a.base_slot || dst_slot == ordered_b.base_slot { return None; }
        return Some(VecPattern::ElementwiseMap {
            op, dst_slot, dst_unchecked, src_a: ordered_a, rhs: MapRhs::Vec(ordered_b),
        });
    }
    None
}

fn analyze_loop(
    ssa: &SsaProgram,
    dom: &DomTree,
    lp: &NaturalLoop,
    pre_id: BlockId,
    budget: &OptCostBudget,
) -> Option<VectorizableLoop> {
    if lp.backedges.len() != 1 || lp.body.len() != 2 || lp.exits.len() != 1 {
        return None;
    }
    let (header, back_bb) = (lp.header, lp.backedges[0]);
    if back_bb == header
        || !lp.body.contains(&back_bb)
        || !matches!(ssa.blocks[back_bb].term, SsaTerminator::Jump { target } if target == header)
        || !ssa.blocks[back_bb].phis.is_empty()
    {
        return None;
    }
    let SsaTerminator::BranchIfZero { cond: cond_reg, zero_target: exit_bb, fallthrough: body_bb } =
        ssa.blocks[header].term
    else {
        return None;
    };
    if body_bb != back_bb || exit_bb != lp.exits[0] || lp.body.contains(&exit_bb) {
        return None;
    }
    if lp.body_sorted.iter().any(|&bb| ssa.blocks[bb].insts.iter().any(|i| matches!(i, MirInst::SimdOp(_)))) {
        return None;
    }
    if ssa.blocks[header].insts.len() != 1 { return None; }
    let MirInst::BinOp { op: cmp_op, dst: cmp_dst, lhs: cmp_lhs, rhs: cmp_rhs } = ssa.blocks[header].insts[0] else {
        return None;
    };
    if cmp_dst != cond_reg || !matches!(cmp_op, BinaryOp::Lt | BinaryOp::Le) { return None; }
    let is_le = cmp_op == BinaryOp::Le;
    let summary = summarize_loop(ssa, lp);
    if !summary.mem_clean || summary.loop_defs.contains(&cmp_rhs) { return None; }

    let iv_phi_idx = ssa.blocks[header].phis.iter().position(|p| p.dst == cmp_lhs)?;
    let iv_phi = &ssa.blocks[header].phis[iv_phi_idx];
    if !ssa.is_i32_scalar(iv_phi.dst) || iv_phi.args.len() != 2 { return None; }
    let iv_init = iv_phi.args.iter().find(|&&(p, _)| p == pre_id).map(|&(_, v)| v)?;
    let iv_next = iv_phi.args.iter().find(|&&(p, _)| p == back_bb).map(|&(_, v)| v)?;

    let known_consts = collect_dom_consts(ssa, dom, pre_id);
    let iv_step_pos = ssa.blocks[body_bb].insts.iter().position(|&inst| {
        if let MirInst::BinOp { op: BinaryOp::Add, dst, lhs, rhs } = inst {
            if dst == iv_next {
                let step = if lhs == iv_phi.dst { Some(rhs) } else if rhs == iv_phi.dst { Some(lhs) } else { None };
                return step.and_then(|r| known_consts.get(&r).copied()) == Some(1);
            }
        }
        false
    })?;

    let min_trip = budget.vectorize_min_trip.max(4);
    let init_const = known_consts.get(&iv_init).copied();
    let static_trip = match (init_const, known_consts.get(&cmp_rhs).copied()) {
        (Some(lo), Some(hi)) => {
            let diff = (hi as i64) - (lo as i64) + i64::from(is_le);
            if diff < min_trip as i64 { return None; }
            Some(diff as usize)
        }
        _ => {
            if init_const.is_none_or(|v| v < 0) { return None; }
            None
        }
    };

    let (body_insts, phis) = (&ssa.blocks[body_bb].insts, &ssa.blocks[header].phis);
    let pattern = if phis.len() == 2 && summary.written_slots.is_empty() {
        let acc_phi_idx = 1 - iv_phi_idx;
        let acc_phi = &phis[acc_phi_idx];
        if !ssa.is_i32_scalar(acc_phi.dst) || acc_phi.args.len() != 2 { return None; }
        let acc_init = acc_phi.args.iter().find(|&&(p, _)| p == pre_id).map(|&(_, v)| v)?;
        let acc_next = acc_phi.args.iter().find(|&&(p, _)| p == back_bb).map(|&(_, v)| v)?;
        let allowed: HashSet<u16> = [iv_phi.dst, acc_phi.dst].into_iter().collect();
        if has_escaped_vregs(ssa, lp, &allowed) { return None; }
        match_reduction_body(body_insts, iv_step_pos, iv_phi.dst, acc_phi.dst, acc_phi_idx, acc_init, acc_next)?
    } else if phis.len() == 1 {
        let allowed: HashSet<u16> = [iv_phi.dst].into_iter().collect();
        if has_escaped_vregs(ssa, lp, &allowed) { return None; }
        match_map_body(body_insts, iv_step_pos, iv_phi.dst, &summary.loop_defs)?
    } else {
        return None;
    };

    Some(VectorizableLoop {
        header, iv_phi_idx, iv_init, bound_reg: cmp_rhs, is_le, static_trip,
        init_non_neg_const: init_const, pattern,
    })
}

fn emit_vec4_load(ssa: &mut SsaProgram, insts: &mut Vec<MirInst>, src: VecLoadSrc, idxs: [u16; 4], dst_slot: u16) -> Option<()> {
    for (lane, &index_reg) in idxs.iter().enumerate() {
        let tmp = ssa.alloc_vreg(index_reg, false)?;
        let vop = if src.unchecked {
            MirVecOp::GetUnchecked { dst: tmp, base_slot: src.base_slot, index_reg }
        } else {
            MirVecOp::Get { dst: tmp, base_slot: src.base_slot, index_reg }
        };
        insts.push(MirInst::VecOp(vop));
        insts.push(MirInst::StackStore { base_slot: dst_slot + lane as u16, index_reg: 0, has_index: false, src: tmp });
    }
    Some(())
}

fn emit_vec4_store(ssa: &mut SsaProgram, insts: &mut Vec<MirInst>, dst_slot: u16, unchecked: bool, idxs: [u16; 4], src_slot: u16) -> Option<()> {
    for (lane, &index_reg) in idxs.iter().enumerate() {
        let tmp = ssa.alloc_vreg(index_reg, false)?;
        insts.push(MirInst::StackLoad { dst: tmp, base_slot: src_slot + lane as u16, index_reg: 0, has_index: false });
        let vop = if unchecked {
            MirVecOp::SetUnchecked { base_slot: dst_slot, index_reg, val_reg: tmp }
        } else {
            MirVecOp::Set { base_slot: dst_slot, index_reg, val_reg: tmp }
        };
        insts.push(MirInst::VecOp(vop));
    }
    Some(())
}

fn pattern_est_growth(pattern: VecPattern) -> usize {
    match pattern {
        VecPattern::SumReduction { .. } => EST_REDUCTION_GROWTH,
        VecPattern::DotReduction { .. } => EST_DOT_GROWTH,
        VecPattern::ElementwiseMap { .. } => EST_MAP_GROWTH,
    }
}

fn apply_vectorization(
    ssa: &mut SsaProgram,
    cand: &VectorizableLoop,
    pre_id: BlockId,
    agg_slots: &mut usize,
    budget: &OptCostBudget,
) -> Option<()> {
    let saved_agg = *agg_slots;
    let slot_a = alloc_vec4_slot(agg_slots)?;
    let slot_b = alloc_vec4_slot(agg_slots)?;
    let slot_c = match cand.pattern {
        VecPattern::DotReduction { .. } | VecPattern::ElementwiseMap { .. } => Some(alloc_vec4_slot(agg_slots)?),
        VecPattern::SumReduction { .. } => None,
    };
    let fail = |agg: &mut usize| -> Option<()> { *agg = saved_agg; None };

    let (Some(vp_lbl), Some(vh_lbl), Some(vb_lbl), Some(ve_lbl)) =
        (ssa.alloc_label(), ssa.alloc_label(), ssa.alloc_label(), ssa.alloc_label())
    else { return fail(agg_slots); };

    let (vp_id, vh_id, vb_id, ve_id) = (ssa.blocks.len(), ssa.blocks.len() + 1, ssa.blocks.len() + 2, ssa.blocks.len() + 3);
    let iv_orig = ssa.blocks[cand.header].phis[cand.iv_phi_idx].orig_reg;
    let alloc_iv = |s: &mut SsaProgram| s.alloc_vreg(iv_orig, false);
    let (Some(c1), Some(c2), Some(c3), Some(c4), Some(vec_lim)) = (
        alloc_iv(ssa), alloc_iv(ssa), alloc_iv(ssa), alloc_iv(ssa), alloc_iv(ssa),
    ) else { return fail(agg_slots); };
    let (Some(iv_v), Some(iv_v_next), Some(cond_v)) = (alloc_iv(ssa), alloc_iv(ssa), alloc_iv(ssa))
        else { return fail(agg_slots); };
    let (Some(idx1), Some(idx2), Some(idx3)) = (alloc_iv(ssa), alloc_iv(ssa), alloc_iv(ssa))
        else { return fail(agg_slots); };

    // 1) Vector preheader: runtime trip-count guard (if dynamic), stride constants, SIMD init.
    let mut vp_insts = Vec::with_capacity(14);
    let vp_term = if cand.static_trip.is_none() {
        let min_trip = budget.vectorize_min_trip.max(4) as i32;
        let req_bound = cand.init_non_neg_const.unwrap_or(0).saturating_add(min_trip - i32::from(cand.is_le));
        let (Some(min_b), Some(guard)) = (alloc_iv(ssa), alloc_iv(ssa)) else { return fail(agg_slots); };
        vp_insts.push(MirInst::LoadImm { dst: min_b, imm: req_bound });
        vp_insts.push(MirInst::BinOp { op: BinaryOp::Ge, dst: guard, lhs: cand.bound_reg, rhs: min_b });
        SsaTerminator::BranchIfZero { cond: guard, zero_target: cand.header, fallthrough: vh_id }
    } else {
        SsaTerminator::Jump { target: vh_id }
    };

    vp_insts.extend_from_slice(&[
        MirInst::LoadImm { dst: c1, imm: 1 },
        MirInst::LoadImm { dst: c2, imm: 2 },
        MirInst::LoadImm { dst: c3, imm: 3 },
        MirInst::LoadImm { dst: c4, imm: 4 },
        MirInst::BinOp { op: BinaryOp::Sub, dst: vec_lim, lhs: cand.bound_reg, rhs: if cand.is_le { c2 } else { c3 } },
    ]);
    match cand.pattern {
        VecPattern::SumReduction { .. } | VecPattern::DotReduction { .. } => {
            let Some(zreg) = alloc_iv(ssa) else { return fail(agg_slots); };
            vp_insts.push(MirInst::LoadImm { dst: zreg, imm: 0 });
            vp_insts.push(MirInst::SimdOp(MirSimdOp { kind: MirSimdKind::Splat4I32, lane_mask: 0xF, dst: slot_a, a: zreg, b: 0, c: 0 }));
        }
        VecPattern::ElementwiseMap { rhs: MapRhs::Scalar(sreg), .. } => {
            vp_insts.push(MirInst::SimdOp(MirSimdOp { kind: MirSimdKind::Splat4I32, lane_mask: 0xF, dst: slot_b, a: sreg, b: 0, c: 0 }));
        }
        VecPattern::ElementwiseMap { rhs: MapRhs::Vec(_), .. } => {}
    }

    // 2) Vector body: 4-lane loads, SIMD op, optional 4-lane stores, iv += 4.
    let mut vb_insts = Vec::with_capacity(24);
    vb_insts.extend_from_slice(&[
        MirInst::BinOp { op: BinaryOp::Add, dst: idx1, lhs: iv_v, rhs: c1 },
        MirInst::BinOp { op: BinaryOp::Add, dst: idx2, lhs: iv_v, rhs: c2 },
        MirInst::BinOp { op: BinaryOp::Add, dst: idx3, lhs: iv_v, rhs: c3 },
    ]);
    let idxs = [iv_v, idx1, idx2, idx3];
    match cand.pattern {
        VecPattern::SumReduction { src, .. } => {
            if emit_vec4_load(ssa, &mut vb_insts, src, idxs, slot_b).is_none() { return fail(agg_slots); }
            vb_insts.push(MirInst::SimdOp(MirSimdOp { kind: MirSimdKind::Add4I32, lane_mask: 0xF, dst: slot_a, a: slot_a, b: slot_b, c: 0 }));
        }
        VecPattern::DotReduction { src_a, src_b, .. } => {
            let slot_tb = slot_c?;
            if emit_vec4_load(ssa, &mut vb_insts, src_a, idxs, slot_b).is_none()
                || emit_vec4_load(ssa, &mut vb_insts, src_b, idxs, slot_tb).is_none()
            { return fail(agg_slots); }
            vb_insts.push(MirInst::SimdOp(MirSimdOp { kind: MirSimdKind::Dot4I32, lane_mask: 1, dst: slot_a, a: slot_b, b: slot_tb, c: 0 }));
        }
        VecPattern::ElementwiseMap { op, dst_slot, dst_unchecked, src_a, rhs } => {
            let out_slot = slot_c?;
            if emit_vec4_load(ssa, &mut vb_insts, src_a, idxs, slot_a).is_none() { return fail(agg_slots); }
            if let MapRhs::Vec(src_b) = rhs {
                if emit_vec4_load(ssa, &mut vb_insts, src_b, idxs, slot_b).is_none() { return fail(agg_slots); }
            }
            let kind = match op {
                BinaryOp::Add => MirSimdKind::Add4I32,
                BinaryOp::Sub => MirSimdKind::Sub4I32,
                BinaryOp::Mul => MirSimdKind::Mul4I32,
                _ => return fail(agg_slots),
            };
            vb_insts.push(MirInst::SimdOp(MirSimdOp { kind, lane_mask: 0xF, dst: out_slot, a: slot_a, b: slot_b, c: 0 }));
            if emit_vec4_store(ssa, &mut vb_insts, dst_slot, dst_unchecked, idxs, out_slot).is_none() { return fail(agg_slots); }
        }
    }
    vb_insts.push(MirInst::BinOp { op: BinaryOp::Add, dst: iv_v_next, lhs: iv_v, rhs: c4 });

    // 3) Vector exit: horizontal sum into scalar tail loop.
    let mut ve_insts = Vec::with_capacity(2);
    let mut acc_join: Option<(usize, u16, u16)> = None;
    if let VecPattern::SumReduction { acc_phi_idx, acc_init, .. }
    | VecPattern::DotReduction { acc_phi_idx, acc_init, .. } = cand.pattern
    {
        let acc_orig = ssa.blocks[cand.header].phis[acc_phi_idx].orig_reg;
        let (Some(hsum), Some(joined)) = (ssa.alloc_vreg(acc_orig, false), ssa.alloc_vreg(acc_orig, false))
            else { return fail(agg_slots); };
        ve_insts.push(MirInst::SimdOp(MirSimdOp { kind: MirSimdKind::Sum4I32, lane_mask: 0xF, dst: hsum, a: slot_a, b: 0, c: 0 }));
        ve_insts.push(MirInst::BinOp { op: BinaryOp::Add, dst: joined, lhs: acc_init, rhs: hsum });
        acc_join = Some((acc_phi_idx, acc_init, joined));
    }

    // 4) Splice `pre_id -> vp_id -> vh_id -> ve_id -> cand.header` and update scalar tail Phis.
    match &mut ssa.blocks[pre_id].term {
        SsaTerminator::Fallthrough { next } if *next == cand.header => *next = vp_id,
        SsaTerminator::Jump { target } if *target == cand.header => *target = vp_id,
        _ => return fail(agg_slots),
    }
    let has_bypass = cand.static_trip.is_none();
    let iv_phi = &mut ssa.blocks[cand.header].phis[cand.iv_phi_idx];
    iv_phi.args.retain(|&(p, _)| p != pre_id);
    iv_phi.args.push((ve_id, iv_v));
    if has_bypass { iv_phi.args.push((vp_id, cand.iv_init)); }

    if let Some((acc_phi_idx, acc_init, joined)) = acc_join {
        let acc_phi = &mut ssa.blocks[cand.header].phis[acc_phi_idx];
        acc_phi.args.retain(|&(p, _)| p != pre_id);
        acc_phi.args.push((ve_id, joined));
        if has_bypass { acc_phi.args.push((vp_id, acc_init)); }
    }

    ssa.blocks.extend([
        SsaBlock {
            id: vp_id, label: Some(vp_lbl), phis: Vec::new(), insts: vp_insts, term: vp_term,
            preds: vec![pre_id], succs: if has_bypass { vec![cand.header, vh_id] } else { vec![vh_id] },
        },
        SsaBlock {
            id: vh_id, label: Some(vh_lbl),
            phis: vec![SsaPhi { dst: iv_v, orig_reg: iv_orig, args: vec![(vp_id, cand.iv_init), (vb_id, iv_v_next)] }],
            insts: vec![MirInst::BinOp { op: BinaryOp::Lt, dst: cond_v, lhs: iv_v, rhs: vec_lim }],
            term: SsaTerminator::BranchIfZero { cond: cond_v, zero_target: ve_id, fallthrough: vb_id },
            preds: vec![vp_id, vb_id], succs: vec![ve_id, vb_id],
        },
        SsaBlock {
            id: vb_id, label: Some(vb_lbl), phis: Vec::new(), insts: vb_insts,
            term: SsaTerminator::Jump { target: vh_id }, preds: vec![vh_id], succs: vec![vh_id],
        },
        SsaBlock {
            id: ve_id, label: Some(ve_lbl), phis: Vec::new(), insts: ve_insts,
            term: SsaTerminator::Jump { target: cand.header }, preds: vec![vh_id], succs: vec![cand.header],
        },
    ]);
    ssa.reachable.extend_from_slice(&[true, true, true, true]);
    Some(())
}

/// Runs budget-gated 4-lane SIMD loop vectorization over innermost SSA natural loops.
pub(super) fn run_loop_vec(
    ssa: &mut SsaProgram,
    dom: &mut DomTree,
    agg_slots: &mut usize,
    budget: &OptCostBudget,
    report: &mut SsaOptReport,
) {
    if budget.max_fn_growth_insts == 0 {
        return;
    }
    let mut processed_headers = HashSet::new();
    let mut accumulated_growth = 0usize;

    loop {
        let loops = dom.find_natural_loops(&ssa_blocks_as_mir(ssa));
        let Some(lp) = loops.into_iter().find(|l| !processed_headers.contains(&l.header)) else { break; };
        processed_headers.insert(lp.header);

        let Some((pre_id, created_pre)) = ensure_loop_preheader(ssa, &lp) else { continue; };
        if created_pre { *dom = ssa.rebuild_cfg_and_dom(); }

        let Some(cand) = analyze_loop(ssa, dom, &lp, pre_id, budget) else { continue; };
        let est_growth = pattern_est_growth(cand.pattern);
        if accumulated_growth.saturating_add(est_growth) > budget.max_fn_growth_insts { continue; }

        if apply_vectorization(ssa, &cand, pre_id, agg_slots, budget).is_some() {
            accumulated_growth = accumulated_growth.saturating_add(est_growth);
            report.vectorized_loops += 1;
            *dom = ssa.rebuild_cfg_and_dom();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::super::phi_elim::eliminate_phis;
    use super::super::ssa_build::build_ssa;
    use super::*;
    use crate::mir::vm::MirVm;

    fn eval_with_simd(insts: &[MirInst], args: &[i32], vecs: &mut HashMap<u16, Vec<i32>>, agg_slots: usize) -> i32 {
        let mut regs = vec![0i32; 512];
        let mut stack = vec![0i32; agg_slots.max(32)];
        let labels: HashMap<u16, usize> = insts
            .iter()
            .enumerate()
            .filter_map(|(i, &inst)| match inst { MirInst::Label(l) => Some((l, i)), _ => None })
            .collect();
        let (mut pc, mut steps) = (0usize, 0usize);
        while pc < insts.len() {
            steps += 1;
            assert!(steps < 50_000, "infinite loop in vectorized MIR");
            match insts[pc] {
                MirInst::Label(_) => {}
                MirInst::LoadParam { dst, param_idx } => regs[dst as usize] = args[param_idx as usize],
                MirInst::LoadImm { dst, imm } => regs[dst as usize] = imm,
                MirInst::MoveReg { dst, src } => regs[dst as usize] = regs[src as usize],
                MirInst::BinOp { op, dst, lhs, rhs } => {
                    regs[dst as usize] = MirVm::eval_binop(op, regs[lhs as usize], regs[rhs as usize]);
                }
                MirInst::StackLoad { dst, base_slot, has_index: false, .. } => regs[dst as usize] = stack[base_slot as usize],
                MirInst::StackStore { base_slot, has_index: false, src, .. } => stack[base_slot as usize] = regs[src as usize],
                MirInst::VecOp(MirVecOp::Get { dst, base_slot, index_reg })
                | MirInst::VecOp(MirVecOp::GetUnchecked { dst, base_slot, index_reg }) => {
                    let i = regs[index_reg as usize];
                    regs[dst as usize] = if i >= 0 {
                        vecs.get(&base_slot).and_then(|v| v.get(i as usize).copied()).unwrap_or(0)
                    } else { 0 };
                }
                MirInst::VecOp(MirVecOp::Set { base_slot, index_reg, val_reg })
                | MirInst::VecOp(MirVecOp::SetUnchecked { base_slot, index_reg, val_reg }) => {
                    let i = regs[index_reg as usize];
                    if i >= 0 {
                        if let Some(v) = vecs.get_mut(&base_slot) {
                            if (i as usize) < v.len() { v[i as usize] = regs[val_reg as usize]; }
                        }
                    }
                }
                MirInst::SimdOp(sop) => match sop.kind {
                    MirSimdKind::Splat4I32 => {
                        let v = regs[sop.a as usize];
                        stack[sop.dst as usize..sop.dst as usize + 4].fill(v);
                    }
                    MirSimdKind::Add4I32 | MirSimdKind::Sub4I32 | MirSimdKind::Mul4I32 => {
                        for k in 0..4 {
                            let (a, b) = (stack[sop.a as usize + k], stack[sop.b as usize + k]);
                            stack[sop.dst as usize + k] = match sop.kind {
                                MirSimdKind::Add4I32 => a.wrapping_add(b),
                                MirSimdKind::Sub4I32 => a.wrapping_sub(b),
                                _ => a.wrapping_mul(b),
                            };
                        }
                    }
                    MirSimdKind::Dot4I32 => {
                        for k in 0..4 {
                            let prod = stack[sop.a as usize + k].wrapping_mul(stack[sop.b as usize + k]);
                            let base = if (sop.lane_mask & 1) != 0 { stack[sop.dst as usize + k] } else { 0 };
                            stack[sop.dst as usize + k] = base.wrapping_add(prod);
                        }
                    }
                    MirSimdKind::Sum4I32 => {
                        regs[sop.dst as usize] = stack[sop.a as usize..sop.a as usize + 4]
                            .iter().copied().fold(0i32, i32::wrapping_add);
                    }
                    other => panic!("unexpected SIMD op: {:?}", other),
                },
                MirInst::Jump(l) => { pc = labels[&l]; continue; }
                MirInst::JumpIfZero { cond_reg, target_label } if regs[cond_reg as usize] == 0 => {
                    pc = labels[&target_label]; continue;
                }
                MirInst::JumpIfZero { .. } => {}
                MirInst::Ret { src } => return regs[src as usize],
                other => panic!("unexpected inst: {:?}", other),
            }
            pc += 1;
        }
        0
    }

    fn make_sum_loop(n_inst: MirInst, init_sum: i32) -> Vec<MirInst> {
        vec![
            MirInst::LoadImm { dst: 0, imm: init_sum },
            MirInst::LoadImm { dst: 1, imm: 0 },
            n_inst,
            MirInst::LoadImm { dst: 3, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 4, lhs: 1, rhs: 2 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 1 },
            MirInst::VecOp(MirVecOp::Get { dst: 5, base_slot: 0, index_reg: 1 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 0, lhs: 0, rhs: 5 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 1, lhs: 1, rhs: 3 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 0 },
        ]
    }

    #[test]
    fn test_loop_vec_sum_reduction_static_and_dynamic_tails() {
        for n in [8, 9, 10, 11, 12, 15] {
            let raw = make_sum_loop(MirInst::LoadImm { dst: 2, imm: n }, 7);
            let cfg = CfgGraph::build(&raw);
            let mut dom = DomTree::build(&cfg.blocks);
            let mut ssa = build_ssa(&raw, &cfg, &dom).unwrap();
            let mut agg = 5usize;
            let mut rep = SsaOptReport::default();
            run_loop_vec(&mut ssa, &mut dom, &mut agg, &OptCostBudget::release_default(), &mut rep);
            assert_eq!(rep.vectorized_loops, 1);
            assert_eq!(agg % 4, 0);
            let opt = eliminate_phis(ssa, true).unwrap();
            assert!(opt.iter().any(|i| matches!(i, MirInst::SimdOp(s) if s.kind == MirSimdKind::Add4I32)));
            let data: Vec<i32> = (1..=n).map(|x| x * 3 - 5).collect();
            let (mut vr, mut vo) = (HashMap::from([(0u16, data.clone())]), HashMap::from([(0u16, data)]));
            assert_eq!(eval_with_simd(&raw, &[], &mut vr, 16), eval_with_simd(&opt, &[], &mut vo, agg));
        }

        // Dynamic trip count: runtime guard handles `n < min_trip` AND `n >= min_trip`.
        let raw_dyn = make_sum_loop(MirInst::LoadParam { dst: 2, param_idx: 0 }, 11);
        let cfg = CfgGraph::build(&raw_dyn);
        let mut dom = DomTree::build(&cfg.blocks);
        let mut ssa = build_ssa(&raw_dyn, &cfg, &dom).unwrap();
        let mut agg = 4usize;
        let mut rep = SsaOptReport::default();
        run_loop_vec(&mut ssa, &mut dom, &mut agg, &OptCostBudget::release_default(), &mut rep);
        assert_eq!(rep.vectorized_loops, 1);
        let opt_dyn = eliminate_phis(ssa, true).unwrap();
        for n in [-3, 0, 1, 3, 7, 8, 9, 13, 20] {
            let data: Vec<i32> = (1..=25).map(|x| x * 5 - 2).collect();
            let (mut vr, mut vo) = (HashMap::from([(0u16, data.clone())]), HashMap::from([(0u16, data)]));
            assert_eq!(eval_with_simd(&raw_dyn, &[n], &mut vr, 16), eval_with_simd(&opt_dyn, &[n], &mut vo, agg));
        }
    }

    #[test]
    fn test_loop_vec_dot_map_alias_and_budget_guards() {
        // Dot product -> Dot4I32.
        let dot_raw = vec![
            MirInst::LoadImm { dst: 0, imm: 5 },
            MirInst::LoadImm { dst: 1, imm: 0 },
            MirInst::LoadImm { dst: 2, imm: 11 },
            MirInst::LoadImm { dst: 3, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 4, lhs: 1, rhs: 2 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 1 },
            MirInst::VecOp(MirVecOp::Get { dst: 5, base_slot: 0, index_reg: 1 }),
            MirInst::VecOp(MirVecOp::Get { dst: 6, base_slot: 4, index_reg: 1 }),
            MirInst::BinOp { op: BinaryOp::Mul, dst: 7, lhs: 5, rhs: 6 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 0, lhs: 0, rhs: 7 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 1, lhs: 1, rhs: 3 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 0 },
        ];
        let cfg = CfgGraph::build(&dot_raw);
        let mut dom = DomTree::build(&cfg.blocks);
        let mut ssa = build_ssa(&dot_raw, &cfg, &dom).unwrap();
        let (mut agg, mut rep) = (8usize, SsaOptReport::default());
        run_loop_vec(&mut ssa, &mut dom, &mut agg, &OptCostBudget::release_default(), &mut rep);
        assert_eq!(rep.vectorized_loops, 1);
        let dot_opt = eliminate_phis(ssa, true).unwrap();
        assert!(dot_opt.iter().any(|i| matches!(i, MirInst::SimdOp(s) if s.kind == MirSimdKind::Dot4I32)));
        let (a, b): (Vec<i32>, Vec<i32>) = ((1..=11).collect(), (1..=11).map(|x| 20 - x).collect());
        let (mut vr, mut vo) = (
            HashMap::from([(0, a.clone()), (4, b.clone())]),
            HashMap::from([(0, a), (4, b)]),
        );
        assert_eq!(eval_with_simd(&dot_raw, &[], &mut vr, 16), eval_with_simd(&dot_opt, &[], &mut vo, agg));

        // Elementwise map: disjoint succeeds (`Mul4I32`), aliased (`dst == src`) is rejected.
        let make_map = |dst_slot: u16| vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::LoadImm { dst: 1, imm: 10 },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::LoadImm { dst: 3, imm: 3 },
            MirInst::Label(0),
            MirInst::BinOp { op: BinaryOp::Lt, dst: 4, lhs: 0, rhs: 1 },
            MirInst::JumpIfZero { cond_reg: 4, target_label: 1 },
            MirInst::VecOp(MirVecOp::Get { dst: 5, base_slot: 0, index_reg: 0 }),
            MirInst::BinOp { op: BinaryOp::Mul, dst: 6, lhs: 5, rhs: 3 },
            MirInst::VecOp(MirVecOp::Set { base_slot: dst_slot, index_reg: 0, val_reg: 6 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 0, lhs: 0, rhs: 2 },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::Ret { src: 0 },
        ];
        let map_ok = make_map(4);
        let cfg_m = CfgGraph::build(&map_ok);
        let mut dom_m = DomTree::build(&cfg_m.blocks);
        let mut ssa_m = build_ssa(&map_ok, &cfg_m, &dom_m).unwrap();
        let (mut agg_m, mut rep_m) = (8usize, SsaOptReport::default());
        run_loop_vec(&mut ssa_m, &mut dom_m, &mut agg_m, &OptCostBudget::release_default(), &mut rep_m);
        assert_eq!(rep_m.vectorized_loops, 1);
        let opt_m = eliminate_phis(ssa_m, true).unwrap();
        assert!(opt_m.iter().any(|i| matches!(i, MirInst::SimdOp(s) if s.kind == MirSimdKind::Mul4I32)));
        let src_d: Vec<i32> = (1..=10).collect();
        let (mut mr, mut mo) = (
            HashMap::from([(0, src_d.clone()), (4, vec![0; 10])]),
            HashMap::from([(0, src_d), (4, vec![0; 10])]),
        );
        eval_with_simd(&map_ok, &[], &mut mr, 16);
        eval_with_simd(&opt_m, &[], &mut mo, agg_m);
        assert_eq!(mr[&4], mo[&4]);

        let map_alias = make_map(0);
        let cfg_a = CfgGraph::build(&map_alias);
        let mut dom_a = DomTree::build(&cfg_a.blocks);
        let mut ssa_a = build_ssa(&map_alias, &cfg_a, &dom_a).unwrap();
        let (mut agg_a, mut rep_a) = (8usize, SsaOptReport::default());
        run_loop_vec(&mut ssa_a, &mut dom_a, &mut agg_a, &OptCostBudget::release_default(), &mut rep_a);
        assert_eq!(rep_a.vectorized_loops, 0);
        assert_eq!(agg_a, 8);

        // Budget guards: trip < vectorize_min_trip AND size_strict().
        for (n, b) in [(6, OptCostBudget::release_default()), (32, OptCostBudget::size_strict())] {
            let raw = make_sum_loop(MirInst::LoadImm { dst: 2, imm: n }, 0);
            let cfg_b = CfgGraph::build(&raw);
            let mut dom_b = DomTree::build(&cfg_b.blocks);
            let mut ssa_b = build_ssa(&raw, &cfg_b, &dom_b).unwrap();
            let (mut agg_b, mut rep_b) = (4usize, SsaOptReport::default());
            run_loop_vec(&mut ssa_b, &mut dom_b, &mut agg_b, &b, &mut rep_b);
            assert_eq!(rep_b.vectorized_loops, 0);
            assert_eq!(agg_b, 4);
        }
    }
}
