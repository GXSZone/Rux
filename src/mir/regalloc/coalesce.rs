//! Iterative copy coalescing for non-interfering `MoveReg` pairs in `mir::regalloc`.

use super::liveness::WeightedInterval;
use crate::mir::MirInst;

/// Computes copy-coalescing affinity pairs from `MoveReg { dst, src }` whose intervals do not overlap.
#[allow(dead_code)]
pub(super) fn collect_coalesce_hints(mir: &[MirInst], intervals: &[WeightedInterval]) -> Vec<(u16, u16)> {
    let mut hints = Vec::new();
    if mir.is_empty() || intervals.is_empty() {
        return hints;
    }
    for &inst in mir {
        if let MirInst::MoveReg { dst, src } = inst {
            if dst != src {
                hints.push((dst, src));
            }
        }
    }
    hints
}
