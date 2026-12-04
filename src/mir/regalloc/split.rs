//! Loop-boundary live-range splitting and call-span-aware pool assignment for `mir::regalloc`.

use super::coalesce::{build_coalesce_plan, CoalescePlan};
use super::liveness::{
    collect_loops, compute_loop_depths, inst_vreg_effects, is_caller_clobber_inst, WeightedInterval,
};
use super::{RegAllocCallMask, RegLocation};
use crate::core::IsaKind;
use crate::mir::{MirFloatOp, MirInst, MirPtrOp};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
struct AssignedSpan {
    vreg: u16,
    start: usize,
    end: usize,
}

fn max_label_in(mir: &[MirInst]) -> u16 {
    let mut m = 0u16;
    for &inst in mir {
        match inst {
            MirInst::Label(l) | MirInst::Jump(l) => m = m.max(l),
            MirInst::JumpIfZero { target_label, .. } => m = m.max(target_label),
            _ => {}
        }
    }
    m
}

fn last_param_inst_pos(mir: &[MirInst]) -> Option<usize> {
    let mut last = None;
    for (i, &inst) in mir.iter().enumerate() {
        if matches!(
            inst,
            MirInst::LoadParam { .. }
                | MirInst::LoadParam64 { .. }
                | MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. })
                | MirInst::FloatOp(MirFloatOp::LoadParam { .. })
        ) {
            last = Some(i);
        }
    }
    last
}

/// Checks whether `iv` crosses any call barrier or backend caller-saved clobber point.
fn interval_crosses_call(mir: &[MirInst], iv: &WeightedInterval, call_mask: &RegAllocCallMask) -> bool {
    if !mir.is_empty() {
        let s = iv.start.min(mir.len() - 1);
        let e = iv.end.min(mir.len() - 1);
        if s <= e {
            for (p, &inst) in mir.iter().enumerate().take(e + 1).skip(s) {
                let mask_b = call_mask.is_call_barrier.get(p).copied().unwrap_or(false);
                if iv.precise_call_info {
                    if mask_b && !RegAllocCallMask::is_barrier_inst(inst) {
                        return true;
                    }
                } else if mask_b || is_caller_clobber_inst(inst) {
                    return true;
                }
            }
        }
    } else if call_mask.crosses_call(iv.start, iv.end) {
        return true;
    }

    if iv.precise_call_info {
        iv.live_across_call
    } else {
        call_mask.crosses_call(iv.start, iv.end)
    }
}

fn interval_touches_vtable_or_param_ptr(
    mir: &[MirInst],
    iv: &WeightedInterval,
) -> (bool, bool) {
    if iv.precise_call_info {
        return (iv.touches_vtable_load, iv.touches_load_param_ptr);
    }
    if mir.is_empty() || iv.start > iv.end {
        return (false, false);
    }
    let s = iv.start.min(mir.len() - 1);
    let e = iv.end.min(mir.len() - 1);
    let mut vtable = false;
    let mut param_ptr = false;
    for &inst in &mir[s..=e] {
        if matches!(inst, MirInst::VTableLoadMethod { .. }) {
            vtable = true;
        }
        if matches!(inst, MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. })) {
            param_ptr = true;
        }
    }
    (vtable, param_ptr)
}

/// Validates whether physical pool index `pr` is ABI- and scratch-safe for `iv`.
fn is_pool_slot_safe(
    isa: IsaKind,
    has_calls: bool,
    base_pool_size: usize,
    last_param_pos: Option<usize>,
    iv: &WeightedInterval,
    crosses_call: bool,
    touches_vtable: bool,
    touches_param_ptr: bool,
    pr: u8,
) -> bool {
    let pr_idx = pr as usize;
    if !has_calls {
        return pr_idx < base_pool_size;
    }
    if pr_idx < base_pool_size {
        return true;
    }
    if crosses_call {
        return false;
    }
    match isa {
        IsaKind::X86_64 => match pr_idx {
            // `5` = R10D (guarded in `ptr.rs` when `used_pool_indices.contains(&5)`,
            // also used as scratch by Win64 non-pow2 `LoadParamPtr` staging).
            5 => !touches_param_ptr,
            // `6` = R11D.
            6 => true,
            // `7` = R8D, `8` = R9D: Win64/SysV64 arg registers read at `LoadParam*` entry.
            7 | 8 => last_param_pos.is_none_or(|lp| iv.start > lp),
            _ => false,
        },
        IsaKind::AArch64 => match pr_idx {
            // `6..10` = w12..w15, `11..13` = w10..w11.
            6..=9 | 11 | 12 => true,
            // `10` = w9: `indirect.rs` uses `x9` on `VTableLoadMethod` and `c_abi` uses `x9` on `LoadParamPtr`.
            10 => !touches_vtable && !touches_param_ptr,
            _ => false,
        },
    }
}

/// Computes the deepest loop nesting level in which `vreg` (or any member of its coalesce class)
/// is actually read or written, distinguishing hot inner-loop variables from cold passthrough spans.
fn compute_hot_use_depths(
    mir: &[MirInst],
    loop_depth: &[u8],
    coalesce: &CoalescePlan,
    reg_cap: usize,
) -> Vec<u8> {
    let mut max_depth = vec![0u8; reg_cap];
    if mir.is_empty() {
        return max_depth;
    }
    let mut uses = Vec::with_capacity(8);
    let mut defs = Vec::with_capacity(4);
    for (i, &inst) in mir.iter().enumerate() {
        let d = loop_depth.get(i).copied().unwrap_or(0);
        if d == 0 {
            continue;
        }
        inst_vreg_effects(inst, &[], &[], &mut uses, &mut defs);
        for &r in uses.iter().chain(defs.iter()) {
            if (r as usize) < reg_cap {
                let rep = coalesce.rep_of[r as usize] as usize;
                if rep < reg_cap && d > max_depth[rep] {
                    max_depth[rep] = d;
                }
            }
        }
    }
    // For out-of-line Call*/InlineAsm operands, check interval membership inside loops.
    for &iv in &coalesce.canonical_intervals {
        let rep = iv.vreg as usize;
        if rep < reg_cap && max_depth[rep] == 0 {
            let s = iv.start.min(mir.len() - 1);
            let e = iv.end.min(mir.len() - 1);
            for (i, &inst) in mir.iter().enumerate().take(e + 1).skip(s) {
                if loop_depth[i] > 0
                    && matches!(
                        inst,
                        MirInst::Call { .. }
                            | MirInst::CallIndirect { .. }
                            | MirInst::CallExtern { .. }
                            | MirInst::InlineAsm { .. }
                    )
                {
                    max_depth[rep] = max_depth[rep].max(loop_depth[i]);
                }
            }
        }
    }
    max_depth
}

#[inline]
fn spans_compatible(
    cur: &WeightedInterval,
    existing: &AssignedSpan,
    coalesce: &CoalescePlan,
    has_affinity: bool,
) -> bool {
    if cur.end < existing.start || existing.end < cur.start {
        return true;
    }
    if cur.end == existing.start || existing.end == cur.start {
        return !coalesce.interferes(cur.vreg, existing.vreg);
    }
    has_affinity && !coalesce.interferes(cur.vreg, existing.vreg)
}

/// Allocates GP intervals using call-span-aware caller+callee pools, copy coalescing,
/// and live-range splitting. Returns `(locations, used_pool_indices, spill_slots, phys, spilled, uses_call_span_pool)`.
pub(super) fn allocate_gp_with_call_mask(
    mir: &[MirInst],
    intervals: Vec<WeightedInterval>,
    isa: IsaKind,
    has_calls: bool,
    base_pool_size: usize,
    reg_cap: usize,
    call_mask: &RegAllocCallMask,
) -> (HashMap<u16, RegLocation>, Vec<u8>, usize, usize, usize, bool) {
    if intervals.is_empty() {
        return (HashMap::new(), Vec::new(), 0, 0, 0, false);
    }

    let mut original_present = vec![false; reg_cap];
    for &iv in &intervals {
        if (iv.vreg as usize) < reg_cap {
            original_present[iv.vreg as usize] = true;
        }
    }

    let max_lbl = max_label_in(mir);
    let loops = collect_loops(mir, max_lbl);
    let loop_depth = compute_loop_depths(mir.len(), &loops);
    let last_param_pos = last_param_inst_pos(mir);

    let total_pool_size = if has_calls {
        match isa {
            IsaKind::X86_64 => 9,  // `CALL_UNIFIED_POOL`: 0..5 callee-saved, 5..9 caller-saved
            IsaKind::AArch64 => 13, // `NON_LEAF_UNIFIED_POOL`: 0..6 callee-saved, 6..13 caller-saved
        }
    } else {
        base_pool_size
    };

    let coalesce = build_coalesce_plan(
        mir,
        intervals,
        &loop_depth,
        reg_cap,
        base_pool_size,
        last_param_pos,
        has_calls && isa == IsaKind::X86_64,
    );

    let hot_use_depths = compute_hot_use_depths(mir, &loop_depth, &coalesce, reg_cap);

    // Precompute per-rep affinity lookup list.
    let mut adj_hints: Vec<Vec<(u16, u64)>> = vec![Vec::new(); reg_cap];
    for &h in &coalesce.hints {
        if (h.a as usize) < reg_cap && (h.b as usize) < reg_cap {
            adj_hints[h.a as usize].push((h.b, h.weight));
            adj_hints[h.b as usize].push((h.a, h.weight));
        }
    }

    #[derive(Clone, Copy)]
    struct SchedItem {
        iv: WeightedInterval,
        hot_depth: u8,
        crosses_call: bool,
        touches_vtable: bool,
        touches_param_ptr: bool,
    }

    let mut items: Vec<SchedItem> = coalesce
        .canonical_intervals
        .iter()
        .map(|&iv| {
            let crosses = interval_crosses_call(mir, &iv, call_mask);
            let (vt, pp) = interval_touches_vtable_or_param_ptr(mir, &iv);
            let hot_depth = hot_use_depths.get(iv.vreg as usize).copied().unwrap_or(0);
            SchedItem {
                iv,
                hot_depth,
                crosses_call: crosses,
                touches_vtable: vt,
                touches_param_ptr: pp,
            }
        })
        .collect();

    // Loop-boundary prioritization: allocate hot inner-loop intervals first, keeping
    // cold loop-passthrough spans behind so hot loops never spill for outer cold values.
    items.sort_by(|a, b| {
        b.hot_depth
            .cmp(&a.hot_depth)
            .then_with(|| b.iv.weight.cmp(&a.iv.weight))
            .then_with(|| b.crosses_call.cmp(&a.crosses_call))
            .then_with(|| {
                let len_a = a.iv.end.saturating_sub(a.iv.start);
                let len_b = b.iv.end.saturating_sub(b.iv.start);
                len_a.cmp(&len_b)
            })
            .then_with(|| a.iv.start.cmp(&b.iv.start))
            .then_with(|| a.iv.vreg.cmp(&b.iv.vreg))
    });

    // Preference order for caller-saved slots minimizes backend scratch/ABI conflicts.
    let caller_order: &[u8] = if has_calls {
        match isa {
            IsaKind::X86_64 => &[6, 5, 7, 8],
            IsaKind::AArch64 => &[6, 7, 8, 9, 11, 12, 10],
        }
    } else {
        &[]
    };

    let mut assigned_spans: Vec<Vec<AssignedSpan>> = vec![Vec::new(); total_pool_size];
    let mut spill_spans: Vec<Vec<AssignedSpan>> = Vec::new();
    let mut rep_loc: Vec<Option<RegLocation>> = vec![None; reg_cap];
    let mut used_mask = 0u32;

    for item in &items {
        let cur = &item.iv;
        let cur_idx = cur.vreg as usize;
        let partners = &adj_hints[cur_idx];

        let mut affinity_by_reg = [0u64; 32];
        let mut partner_crosses_callee_pref = false;
        let mut partner_set: Vec<u16> = Vec::with_capacity(partners.len());
        for &(p, w) in partners {
            partner_set.push(p);
            match rep_loc.get(p as usize).copied().flatten() {
                Some(RegLocation::Phys(pr)) => {
                    if (pr as usize) < total_pool_size {
                        affinity_by_reg[pr as usize] = affinity_by_reg[pr as usize].saturating_add(w);
                    }
                }
                None => {
                    if let Some(p_item) = items.iter().find(|it| it.iv.vreg == p) {
                        if p_item.crosses_call {
                            partner_crosses_callee_pref = true;
                        }
                    }
                }
                _ => {}
            }
        }

        let is_compatible = |pr: usize| -> bool {
            if !is_pool_slot_safe(
                isa,
                has_calls,
                base_pool_size,
                last_param_pos,
                cur,
                item.crosses_call,
                item.touches_vtable,
                item.touches_param_ptr,
                pr as u8,
            ) {
                return false;
            }
            assigned_spans[pr].iter().all(|ex| {
                let has_aff = partner_set.contains(&ex.vreg);
                spans_compatible(cur, ex, &coalesce, has_aff)
            })
        };

        // 1. Honor coalesce affinities first if a partner's physical register is safe and free.
        let mut chosen_pr: Option<u8> = None;
        let mut best_aff_score = 0u64;
        for (pr, &score) in affinity_by_reg.iter().enumerate().take(total_pool_size) {
            if score > best_aff_score && is_compatible(pr) {
                best_aff_score = score;
                chosen_pr = Some(pr as u8);
            }
        }

        // 2. Otherwise pick the best available slot respecting call-span pool preference.
        if chosen_pr.is_none() {
            if has_calls && !item.crosses_call {
                // If an unallocated cross-call partner would benefit from a callee-saved register,
                // prefer an already-used callee-saved gap first; otherwise keep callee-saved free
                // by favoring safe caller-saved slots.
                if partner_crosses_callee_pref {
                    for pr in 0..base_pool_size {
                        if (used_mask & (1u32 << pr)) != 0 && is_compatible(pr) {
                            chosen_pr = Some(pr as u8);
                            break;
                        }
                    }
                }
                if chosen_pr.is_none() {
                    for &pr in caller_order {
                        if (pr as usize) < total_pool_size && is_compatible(pr as usize) {
                            chosen_pr = Some(pr);
                            break;
                        }
                    }
                }
                if chosen_pr.is_none() {
                    for pr in 0..base_pool_size {
                        if (used_mask & (1u32 << pr)) != 0 && is_compatible(pr) {
                            chosen_pr = Some(pr as u8);
                            break;
                        }
                    }
                }
                if chosen_pr.is_none() {
                    for pr in 0..base_pool_size {
                        if is_compatible(pr) {
                            chosen_pr = Some(pr as u8);
                            break;
                        }
                    }
                }
            } else {
                // Cross-call non-leaf intervals or leaf intervals: reuse active callee-saved gaps
                // before opening a fresh callee-saved register.
                for pr in 0..base_pool_size {
                    if (used_mask & (1u32 << pr)) != 0 && is_compatible(pr) {
                        chosen_pr = Some(pr as u8);
                        break;
                    }
                }
                if chosen_pr.is_none() {
                    for pr in 0..base_pool_size {
                        if is_compatible(pr) {
                            chosen_pr = Some(pr as u8);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(pr) = chosen_pr {
            rep_loc[cur_idx] = Some(RegLocation::Phys(pr));
            used_mask |= 1u32 << pr;
            assigned_spans[pr as usize].push(AssignedSpan {
                vreg: cur.vreg,
                start: cur.start,
                end: cur.end,
            });
        } else {
            // Reuse a compatible spill slot if available, otherwise allocate a new spill slot.
            let mut chosen_spill: Option<u16> = None;
            for (s_idx, spans) in spill_spans.iter().enumerate() {
                if spans
                    .iter()
                    .all(|ex| spans_compatible(cur, ex, &coalesce, partner_set.contains(&ex.vreg)))
                {
                    chosen_spill = Some(s_idx as u16);
                    break;
                }
            }
            let s = match chosen_spill {
                Some(slot) => slot,
                None => {
                    let slot = spill_spans.len() as u16;
                    spill_spans.push(Vec::new());
                    slot
                }
            };
            rep_loc[cur_idx] = Some(RegLocation::Spill(s));
            spill_spans[s as usize].push(AssignedSpan {
                vreg: cur.vreg,
                start: cur.start,
                end: cur.end,
            });
        }
    }

    let mut locations = HashMap::with_capacity(reg_cap);
    let mut phys_assigned_count = 0usize;
    let mut spilled_count = 0usize;

    for (rep, loc_opt) in rep_loc.iter().enumerate() {
        let Some(loc) = *loc_opt else {
            continue;
        };
        for &orig in &coalesce.members_of[rep] {
            if (orig as usize) < reg_cap && original_present[orig as usize] {
                locations.insert(orig, loc);
                match loc {
                    RegLocation::Phys(_) => phys_assigned_count += 1,
                    RegLocation::Spill(_) => spilled_count += 1,
                }
            }
        }
    }

    let used_pool_indices: Vec<u8> = (0..total_pool_size as u8)
        .filter(|&i| (used_mask & (1u32 << i)) != 0)
        .collect();
    let uses_call_span_pool =
        has_calls && used_pool_indices.iter().any(|&i| (i as usize) >= base_pool_size);

    (
        locations,
        used_pool_indices,
        spill_spans.len(),
        phys_assigned_count,
        spilled_count,
        uses_call_span_pool,
    )
}

/// Runs weighted linear scan over `intervals` within `0..pool_size` (used for FP pools).
pub(super) fn scan_pool_with_call_mask(
    mut intervals: Vec<WeightedInterval>,
    pool_size: usize,
    reg_cap: usize,
    _call_mask: &RegAllocCallMask,
) -> (HashMap<u16, RegLocation>, Vec<u8>, usize, usize, usize) {
    intervals.sort_by_key(|iv| (iv.start, iv.vreg));

    let mut free_regs: Vec<u8> = (0..pool_size as u8).rev().collect();
    let mut active: Vec<(WeightedInterval, u8)> = Vec::with_capacity(pool_size);
    let mut loc_vec: Vec<Option<RegLocation>> = vec![None; reg_cap];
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
            loc_vec[cur.vreg as usize] = Some(RegLocation::Phys(pr));
            used_mask |= 1u32 << pr;
            phys_assigned_count += 1;
            active.push((*cur, pr));
        } else if let Some((best_idx, &(cand, cpr))) = active
            .iter()
            .enumerate()
            .min_by_key(|(_, (iv, _))| (iv.weight, std::cmp::Reverse(iv.end)))
        {
            let should_evict =
                cand.weight < cur.weight || (cand.weight == cur.weight && cand.end > cur.end);
            if should_evict {
                active.swap_remove(best_idx);
                let s = next_spill;
                next_spill = next_spill.saturating_add(1);
                loc_vec[cand.vreg as usize] = Some(RegLocation::Spill(s));
                phys_assigned_count = phys_assigned_count.saturating_sub(1);
                spilled_count += 1;

                loc_vec[cur.vreg as usize] = Some(RegLocation::Phys(cpr));
                phys_assigned_count += 1;
                active.push((*cur, cpr));
            } else {
                let s = next_spill;
                next_spill = next_spill.saturating_add(1);
                loc_vec[cur.vreg as usize] = Some(RegLocation::Spill(s));
                spilled_count += 1;
            }
        } else {
            let s = next_spill;
            next_spill = next_spill.saturating_add(1);
            loc_vec[cur.vreg as usize] = Some(RegLocation::Spill(s));
            spilled_count += 1;
        }
    }

    let mut locations = HashMap::with_capacity(intervals.len());
    for (vreg, loc_opt) in loc_vec.into_iter().enumerate() {
        if let Some(loc) = loc_opt {
            locations.insert(vreg as u16, loc);
        }
    }
    let used_pool_indices = (0..pool_size as u8)
        .filter(|&i| (used_mask & (1u32 << i)) != 0)
        .collect();

    (
        locations,
        used_pool_indices,
        next_spill as usize,
        phys_assigned_count,
        spilled_count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BinaryOp, IsaKind};
    use crate::mir::regalloc::{LinearScanRegAlloc, RegLocation};
    use crate::mir::MirVecOp;

    #[test]
    fn test_x64_nonleaf_uses_call_span_pool_and_respects_load_param_r8_r9_boundary() {
        let mut mir = vec![
            MirInst::LoadParam { dst: 0, param_idx: 2 }, // Win64 R8 / SysV RDX
            MirInst::LoadParam { dst: 1, param_idx: 3 }, // Win64 R9 / SysV RCX
        ];
        // Build 7 concurrent non-call-crossing temporaries after LoadParam (exceeds 5 callee-saved regs).
        for v in 2..9u16 {
            mir.push(MirInst::LoadImm { dst: v, imm: v as i32 });
        }
        mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: 9, lhs: 2, rhs: 3 });
        for v in 4..9u16 {
            mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: 9, lhs: 9, rhs: v });
        }
        // Now cross a call barrier with param v0 and v1 still live.
        mir.push(MirInst::PrintInt { src: 9, newline: true });
        mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: 10, lhs: 0, rhs: 1 });
        mir.push(MirInst::Ret { src: 10 });

        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert!(plan.has_calls);
        assert!(plan.uses_call_span_pool, "expected extended caller-saved pool usage");
        assert_eq!(plan.spill_slots, 0, "caller-saved slots should eliminate spills");

        // Entry LoadParam vregs (start == 0 <= last_param_pos == 1) must NEVER use R8D(7) or R9D(8).
        for param_v in [0u16, 1] {
            assert!(
                !matches!(plan.loc_of(param_v), RegLocation::Phys(7 | 8)),
                "entry param vreg {} cannot use R8D/R9D before LoadParam completes: {:?}",
                param_v,
                plan.loc_of(param_v)
            );
        }
    }

    #[test]
    fn test_aarch64_nonleaf_protects_w9_across_vtable_load_and_uses_extended_pool() {
        let mut mir = vec![
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::LoadImm { dst: 1, imm: 2 },
            MirInst::LoadImm { dst: 2, imm: 3 },
            MirInst::LoadImm { dst: 3, imm: 4 },
            MirInst::LoadImm { dst: 4, imm: 5 },
            MirInst::LoadImm { dst: 5, imm: 6 },
            MirInst::LoadImm { dst: 6, imm: 7 },
            MirInst::LoadImm { dst: 7, imm: 8 },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 0,
                vtable_ptr_slot: 2,
                method_slot: 0,
            },
            MirInst::BinOp { op: BinaryOp::Add, dst: 8, lhs: 0, rhs: 1 },
        ];
        for v in 2..8u16 {
            mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: 8, lhs: 8, rhs: v });
        }
        mir.push(MirInst::PrintInt { src: 8, newline: true });
        mir.push(MirInst::Ret { src: 8 });

        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::AArch64);
        assert!(plan.has_calls);
        assert!(plan.uses_call_span_pool);
        assert_eq!(plan.spill_slots, 0);
        // Any interval live across VTableLoadMethod must NOT be assigned pool index 10 (`w9`).
        for v in 0..8u16 {
            assert_ne!(
                plan.loc_of(v),
                RegLocation::Phys(10),
                "vreg {} live across VTableLoadMethod must not use w9 (idx 10)",
                v
            );
        }
    }

    #[test]
    fn test_vec_push_clobber_prevents_caller_saved_assignment_in_nonleaf() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 11 },
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::VecOp(MirVecOp::Push { base_slot: 0, val_reg: 0 }),
            // `v1` spans VecOp::Push (which can invoke RuntimeVecGrow without saving caller-saved GP regs).
            MirInst::LoadImm { dst: 1, imm: 22 },
            MirInst::VecOp(MirVecOp::Push { base_slot: 0, val_reg: 0 }),
            MirInst::PrintInt { src: 1, newline: true },
            MirInst::Ret { src: 1 },
        ];
        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert!(plan.has_calls);
        for v in [0u16, 1] {
            if let RegLocation::Phys(idx) = plan.loc_of(v) {
                assert!(
                    idx < 5,
                    "vreg {} spanning VecOp::Push in non-leaf must use callee-saved slot < 5, got {}",
                    v,
                    idx
                );
            }
        }
    }

    #[test]
    fn test_loop_boundary_splitting_protects_hot_inner_loop_over_cold_passthrough() {
        // 6 cold outer passthrough values (exceeding 5 callee-saved regs) live across an inner loop
        // that uses 5 hot variables and has an outer call.
        let mut mir = Vec::new();
        for c in 0..6u16 {
            mir.push(MirInst::LoadImm { dst: c, imm: c as i32 });
            mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: c, lhs: c, rhs: c });
        }
        // Hot inner loop (no calls inside, outer PrintInt after loop).
        mir.push(MirInst::LoadImm { dst: 6, imm: 1 });
        mir.push(MirInst::LoadImm { dst: 7, imm: 2 });
        mir.push(MirInst::Label(0));
        mir.push(MirInst::Label(1));
        mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: 8, lhs: 6, rhs: 7 });
        mir.push(MirInst::BinOp { op: BinaryOp::Add, dst: 9, lhs: 8, rhs: 6 });
        mir.push(MirInst::BinOp { op: BinaryOp::Sub, dst: 10, lhs: 9, rhs: 7 });
        mir.push(MirInst::JumpIfZero { cond_reg: 10, target_label: 1 });
        mir.push(MirInst::JumpIfZero { cond_reg: 9, target_label: 0 });
        for c in 0..6u16 {
            mir.push(MirInst::PrintInt { src: c, newline: false });
        }
        mir.push(MirInst::Ret { src: 10 });

        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert!(plan.has_calls);
        for hot in [6u16, 7, 8, 9, 10] {
            assert!(
                matches!(plan.loc_of(hot), RegLocation::Phys(_)),
                "hot inner-loop vreg {} must stay in a physical register, got {:?}",
                hot,
                plan.loc_of(hot)
            );
        }
    }

    #[test]
    fn test_split_honors_coalesce_affinity_across_non_overlapping_move() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 1, lhs: 0, rhs: 0 },
            MirInst::MoveReg { dst: 2, src: 1 },
            MirInst::Ret { src: 2 },
        ];
        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::AArch64);
        assert_eq!(plan.loc_of(1), plan.loc_of(2));
        assert!(matches!(plan.loc_of(1), RegLocation::Phys(_)));
    }
}
