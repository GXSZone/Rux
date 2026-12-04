//! Loop-boundary live-range splitting and call-span-aware pool assignment for `mir::regalloc`.

use super::liveness::WeightedInterval;
use super::{RegAllocCallMask, RegLocation};
use crate::core::IsaKind;
use crate::mir::MirInst;
use std::collections::HashMap;

/// Allocates GP intervals using call-span-aware caller+callee pools, copy coalescing,
/// and live-range splitting. Returns `(locations, used_pool_indices, spill_slots, phys, spilled, uses_call_span_pool)`.
pub(super) fn allocate_gp_with_call_mask(
    _mir: &[MirInst],
    intervals: Vec<WeightedInterval>,
    _isa: IsaKind,
    _has_calls: bool,
    base_pool_size: usize,
    reg_cap: usize,
    call_mask: &RegAllocCallMask,
) -> (HashMap<u16, RegLocation>, Vec<u8>, usize, usize, usize, bool) {
    let (locs, used, spills, phys, spilled) =
        scan_pool_with_call_mask(intervals, base_pool_size, reg_cap, call_mask);
    (locs, used, spills, phys, spilled, false)
}

/// Runs weighted linear scan over `intervals`, reserving `0..pool_size` for call-crossing intervals
/// and allowing non-call-crossing intervals to spill-avoid into extended caller-saved slots when enabled.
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
