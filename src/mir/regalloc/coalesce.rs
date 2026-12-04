//! Iterative copy coalescing for non-interfering `MoveReg` pairs in `mir::regalloc`.

use super::liveness::{
    clear_bit, compute_cfg_liveness, inst_vreg_effects, set_bit, test_bit, WeightedInterval,
    LOOP_POW10,
};
use crate::core::BinaryOp;
use crate::mir::{
    BitIntrinsicKind, MirAtomicOp, MirInst, MirIntrinsicOp, MirPtrOp,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CoalesceHint {
    pub(super) a: u16,
    pub(super) b: u16,
    pub(super) weight: u64,
}

pub(super) struct CoalescePlan {
    pub(super) canonical_intervals: Vec<WeightedInterval>,
    pub(super) rep_of: Vec<u16>,
    pub(super) members_of: Vec<Vec<u16>>,
    pub(super) hints: Vec<CoalesceHint>,
    words: usize,
    adj_bits: Vec<u64>,
}

impl CoalescePlan {
    #[inline]
    pub(super) fn interferes(&self, u: u16, v: u16) -> bool {
        if u == v {
            return false;
        }
        let ru = self.rep_of.get(u as usize).copied().unwrap_or(u) as usize;
        let rv = self.rep_of.get(v as usize).copied().unwrap_or(v) as usize;
        if ru == rv {
            return false;
        }
        let base = ru * self.words;
        if base + self.words > self.adj_bits.len() {
            return true;
        }
        test_bit(&self.adj_bits[base..base + self.words], rv as u16)
    }
}

fn collect_wide_flags(mir: &[MirInst], reg_cap: usize) -> Vec<bool> {
    let mut wide = vec![false; reg_cap];
    let mut any = false;
    for &inst in mir {
        match inst {
            MirInst::LoadImm64 { dst, .. }
            | MirInst::LoadParam64 { dst, .. }
            | MirInst::StackLoad64 { dst, .. } => {
                if (dst as usize) < reg_cap {
                    wide[dst as usize] = true;
                    any = true;
                }
            }
            MirInst::StackStore64 { src, .. } | MirInst::PrintInt64 { src, .. } => {
                if (src as usize) < reg_cap {
                    wide[src as usize] = true;
                    any = true;
                }
            }
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                if (lhs as usize) < reg_cap {
                    wide[lhs as usize] = true;
                }
                if (rhs as usize) < reg_cap {
                    wide[rhs as usize] = true;
                }
                any = true;
                if !matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::ULt
                        | BinaryOp::ULe
                        | BinaryOp::UGt
                        | BinaryOp::UGe
                ) && (dst as usize) < reg_cap
                {
                    wide[dst as usize] = true;
                }
            }
            MirInst::IntCvt {
                dst,
                src,
                src_bits,
                dst_bits,
                ..
            } => {
                if src_bits == 64 && (src as usize) < reg_cap {
                    wide[src as usize] = true;
                    any = true;
                }
                if dst_bits == 64 && (dst as usize) < reg_cap {
                    wide[dst as usize] = true;
                    any = true;
                }
            }
            MirInst::PtrOp(
                MirPtrOp::PtrToInt { dst: r, .. } | MirPtrOp::PtrFromInt { addr_reg: r, .. },
            ) => {
                if (r as usize) < reg_cap {
                    wide[r as usize] = true;
                    any = true;
                }
            }
            MirInst::AtomicOp(aop) => match aop {
                MirAtomicOp::Load {
                    dst: r,
                    width_bytes: 8,
                    ..
                }
                | MirAtomicOp::Store {
                    val_reg: r,
                    width_bytes: 8,
                    ..
                } => {
                    if (r as usize) < reg_cap {
                        wide[r as usize] = true;
                        any = true;
                    }
                }
                MirAtomicOp::Swap {
                    dst,
                    val_reg,
                    width_bytes: 8,
                    ..
                }
                | MirAtomicOp::Rmw {
                    dst_old: dst,
                    val_reg,
                    width_bytes: 8,
                    ..
                } => {
                    if (dst as usize) < reg_cap {
                        wide[dst as usize] = true;
                    }
                    if (val_reg as usize) < reg_cap {
                        wide[val_reg as usize] = true;
                    }
                    any = true;
                }
                MirAtomicOp::Cas {
                    dst_old,
                    expected_reg,
                    new_reg,
                    width_bytes: 8,
                    ..
                } => {
                    for r in [dst_old, expected_reg, new_reg] {
                        if (r as usize) < reg_cap {
                            wide[r as usize] = true;
                        }
                    }
                    any = true;
                }
                _ => {}
            },
            MirInst::Intrinsic(iop) => match iop {
                MirIntrinsicOp::MemCopy { count_reg, .. }
                | MirIntrinsicOp::MemWriteBytes { count_reg, .. } => {
                    if (count_reg as usize) < reg_cap {
                        wide[count_reg as usize] = true;
                        any = true;
                    }
                }
                MirIntrinsicOp::BitOp {
                    op,
                    is_64: true,
                    dst,
                    src,
                    ..
                } => {
                    if (src as usize) < reg_cap {
                        wide[src as usize] = true;
                    }
                    if matches!(
                        op,
                        BitIntrinsicKind::Bswap | BitIntrinsicKind::Rol | BitIntrinsicKind::Ror
                    ) && (dst as usize) < reg_cap
                    {
                        wide[dst as usize] = true;
                    }
                    any = true;
                }
                MirIntrinsicOp::BlackBox {
                    dst,
                    src,
                    is_64: true,
                } => {
                    if (src as usize) < reg_cap {
                        wide[src as usize] = true;
                    }
                    if (dst as usize) < reg_cap {
                        wide[dst as usize] = true;
                    }
                    any = true;
                }
                _ => {}
            },
            MirInst::StdRt { op, dst, a, b, c } => {
                op.visit_vregs(dst, a, b, c, |r, _| {
                    if (r as usize) < reg_cap {
                        wide[r as usize] = true;
                        any = true;
                    }
                });
            }
            _ => {}
        }
    }
    if any {
        loop {
            let mut changed = false;
            for &inst in mir {
                match inst {
                    MirInst::MoveReg { dst, src } => {
                        if (src as usize) < reg_cap
                            && (dst as usize) < reg_cap
                            && wide[src as usize]
                            && !wide[dst as usize]
                        {
                            wide[dst as usize] = true;
                            changed = true;
                        }
                    }
                    MirInst::Select {
                        dst,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let tw = (true_val as usize) < reg_cap && wide[true_val as usize];
                        let fw = (false_val as usize) < reg_cap && wide[false_val as usize];
                        if (tw || fw) && (dst as usize) < reg_cap && !wide[dst as usize] {
                            wide[dst as usize] = true;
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
    }
    wide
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

/// Builds the exact GP interference matrix using CFG liveness augmented with interval bounds
/// for out-of-line call-argument and inline-asm operands.
fn build_interference(
    mir: &[MirInst],
    intervals: &[WeightedInterval],
    reg_cap: usize,
) -> (usize, Vec<u64>, Vec<bool>) {
    let words = reg_cap.div_ceil(64).max(1);
    let mut adj = vec![0u64; reg_cap * words];
    let mut is_gp = vec![false; reg_cap];
    for &iv in intervals {
        let idx = iv.vreg as usize;
        if idx < reg_cap {
            is_gp[idx] = true;
        }
    }

    if mir.is_empty() || intervals.is_empty() {
        return (words, adj, is_gp);
    }

    let max_lbl = max_label_in(mir);
    let cfg = compute_cfg_liveness(mir, &[], &[], reg_cap, max_lbl);

    let add_edge = |adj: &mut [u64], u: u16, v: u16| {
        if u == v || (u as usize) >= reg_cap || (v as usize) >= reg_cap {
            return;
        }
        if !is_gp[u as usize] || !is_gp[v as usize] {
            return;
        }
        set_bit(&mut adj[(u as usize) * words..(u as usize + 1) * words], v);
        set_bit(&mut adj[(v as usize) * words..(v as usize + 1) * words], u);
    };

    let mut uses = Vec::with_capacity(8);
    let mut defs = Vec::with_capacity(4);
    let mut live = vec![0u64; cfg.words];
    let mut has_def = vec![false; reg_cap];
    let mut entry_params: Vec<u16> = Vec::new();
    let mut in_entry = true;

    for &inst in mir {
        match inst {
            MirInst::LoadParam { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                if in_entry && (dst as usize) < reg_cap && is_gp[dst as usize] {
                    entry_params.push(dst);
                }
            }
            MirInst::FloatOp(crate::mir::MirFloatOp::LoadParam { .. })
            | MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. }) => {}
            _ => in_entry = false,
        }
    }
    for i in 0..entry_params.len() {
        for j in (i + 1)..entry_params.len() {
            add_edge(&mut adj, entry_params[i], entry_params[j]);
        }
    }

    // Collect vregs whose intervals span out-of-line operand sites (`Call*` / `InlineAsm`),
    // since `coalesce` does not receive `call_args_pool` or `inline_asms` directly.
    let mut out_of_line_pcs: Vec<usize> = Vec::new();
    for (pc, &inst) in mir.iter().enumerate() {
        if matches!(
            inst,
            MirInst::Call { .. }
                | MirInst::CallIndirect { .. }
                | MirInst::CallExtern { .. }
                | MirInst::InlineAsm { .. }
        ) {
            out_of_line_pcs.push(pc);
        }
    }
    let mut out_of_line_spans: Vec<WeightedInterval> = Vec::new();
    if !out_of_line_pcs.is_empty() {
        for &iv in intervals {
            if out_of_line_pcs.iter().any(|&pc| iv.start <= pc && pc <= iv.end) {
                out_of_line_spans.push(iv);
            }
        }
    }

    for (b_idx, blk) in cfg.blocks.iter().enumerate() {
        let out_base = b_idx * cfg.words;
        live.copy_from_slice(&cfg.block_live_out[out_base..out_base + cfg.words]);
        for &iv in &out_of_line_spans {
            if iv.start <= blk.end && blk.end < iv.end {
                set_bit(&mut live, iv.vreg);
            }
        }

        for i in (blk.start..=blk.end).rev() {
            let inst = mir[i];
            inst_vreg_effects(inst, &[], &[], &mut uses, &mut defs);

            // Conservatively include GP vregs whose intervals span an indirect/out-of-line
            // operand instruction (`Call*` args pool / `InlineAsm` operands).
            if matches!(
                inst,
                MirInst::Call { .. }
                    | MirInst::CallIndirect { .. }
                    | MirInst::CallExtern { .. }
            ) {
                let single_dst = defs.first().copied();
                for &iv in intervals {
                    if iv.start <= i && i <= iv.end && Some(iv.vreg) != single_dst {
                        set_bit(&mut live, iv.vreg);
                    }
                }
            } else if matches!(inst, MirInst::InlineAsm { .. }) {
                let mut asm_vregs: Vec<u16> = Vec::new();
                for &iv in intervals {
                    if iv.start <= i && i <= iv.end {
                        set_bit(&mut live, iv.vreg);
                        asm_vregs.push(iv.vreg);
                    }
                }
                for a_i in 0..asm_vregs.len() {
                    for b_i in (a_i + 1)..asm_vregs.len() {
                        add_edge(&mut adj, asm_vregs[a_i], asm_vregs[b_i]);
                    }
                }
            }

            let move_pair = match inst {
                MirInst::MoveReg { dst, src }
                    if (dst as usize) < reg_cap
                        && (src as usize) < reg_cap
                        && is_gp[dst as usize]
                        && is_gp[src as usize] =>
                {
                    Some((dst, src))
                }
                _ => None,
            };

            for &d in &defs {
                if (d as usize) < reg_cap && is_gp[d as usize] {
                    has_def[d as usize] = true;
                    for w in 0..words {
                        let mut word = live[w];
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            let v = ((w << 6) + bit) as u16;
                            if Some((d, v)) != move_pair {
                                add_edge(&mut adj, d, v);
                            }
                            word &= word - 1;
                        }
                    }
                }
            }
            for a_i in 0..defs.len() {
                for b_i in (a_i + 1)..defs.len() {
                    add_edge(&mut adj, defs[a_i], defs[b_i]);
                }
            }

            for &d in &defs {
                clear_bit(&mut live, d);
            }
            for &u in &uses {
                if (u as usize) < reg_cap && is_gp[u as usize] {
                    set_bit(&mut live, u);
                }
            }
        }
    }

    // Undef-read vregs are zero-initialized in the prologue before pc=0.
    let mut undef_reads: Vec<u16> = Vec::new();
    for &iv in intervals {
        if !has_def[iv.vreg as usize] {
            undef_reads.push(iv.vreg);
        }
    }
    for i in 0..undef_reads.len() {
        let u = undef_reads[i];
        for j in (i + 1)..undef_reads.len() {
            add_edge(&mut adj, u, undef_reads[j]);
        }
        if !cfg.block_live_in.is_empty() {
            for w in 0..words {
                let mut word = cfg.block_live_in[w];
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let v = ((w << 6) + bit) as u16;
                    add_edge(&mut adj, u, v);
                    word &= word - 1;
                }
            }
        }
    }

    (words, adj, is_gp)
}

#[inline]
fn find_rep(parent: &mut [u16], mut x: u16) -> u16 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

fn degree_in_adj(adj_row: &[u64]) -> usize {
    adj_row.iter().map(|w| w.count_ones() as usize).sum()
}

/// Computes iterative copy coalescing for non-interfering `MoveReg { dst, src }` pairs
/// and returns a coalescing plan with merged classes, weighted hints, and interference queries.
pub(super) fn build_coalesce_plan(
    mir: &[MirInst],
    intervals: Vec<WeightedInterval>,
    loop_depth: &[u8],
    reg_cap: usize,
    base_pool_size: usize,
    last_param_pos: Option<usize>,
    enable_param_reg_split: bool,
) -> CoalescePlan {
    let (words, mut adj, is_gp) = build_interference(mir, &intervals, reg_cap);
    let mut rep_of: Vec<u16> = (0..reg_cap as u16).collect();
    let mut members_of: Vec<Vec<u16>> = (0..reg_cap).map(|i| vec![i as u16]).collect();
    let mut rep_iv: Vec<Option<WeightedInterval>> = vec![None; reg_cap];
    for &iv in &intervals {
        if (iv.vreg as usize) < reg_cap {
            rep_iv[iv.vreg as usize] = Some(iv);
        }
    }

    if mir.is_empty() || intervals.is_empty() {
        return CoalescePlan {
            canonical_intervals: intervals,
            rep_of,
            members_of,
            hints: Vec::new(),
            words,
            adj_bits: adj,
        };
    }

    let wide = collect_wide_flags(mir, reg_cap);
    let mut moves: Vec<(u16, u16, u64)> = Vec::new();
    for (i, &inst) in mir.iter().enumerate() {
        if let MirInst::MoveReg { dst, src } = inst {
            if dst != src
                && (dst as usize) < reg_cap
                && (src as usize) < reg_cap
                && is_gp[dst as usize]
                && is_gp[src as usize]
            {
                let d = loop_depth.get(i).copied().unwrap_or(0).min(6) as usize;
                moves.push((dst, src, LOOP_POW10[d]));
            }
        }
    }
    moves.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let k_conserv = base_pool_size.max(1);
    let mut degrees: Vec<usize> = (0..reg_cap)
        .map(|r| degree_in_adj(&adj[r * words..(r + 1) * words]))
        .collect();

    loop {
        let mut changed = false;
        for &(dst, src, _) in &moves {
            let ru = find_rep(&mut rep_of, dst);
            let rv = find_rep(&mut rep_of, src);
            if ru == rv {
                continue;
            }
            let ru_idx = ru as usize;
            let rv_idx = rv as usize;
            if test_bit(&adj[ru_idx * words..(ru_idx + 1) * words], rv) {
                continue;
            }
            let (Some(iu), Some(iv)) = (rep_iv[ru_idx], rep_iv[rv_idx]) else {
                continue;
            };
            // Never merge across call-span class, width class, or ABI param boundary.
            if iu.live_across_call != iv.live_across_call
                || iu.touches_vtable_load != iv.touches_vtable_load
                || iu.touches_load_param_ptr != iv.touches_load_param_ptr
                || iu.precise_call_info != iv.precise_call_info
                || wide[ru_idx] != wide[rv_idx]
            {
                continue;
            }
            if enable_param_reg_split {
                if let Some(lp) = last_param_pos {
                    if (iu.start > lp) != (iv.start > lp) {
                        continue;
                    }
                }
            }
            // Only hard-coalesce contiguous/overlapping intervals (no artificial lifetime hole).
            if iu.start.max(iv.start) > iu.end.min(iv.end).saturating_add(1) {
                continue;
            }
            // Briggs conservative coalescing criterion to prevent merge-induced spills.
            let mut high_deg = 0usize;
            for w in 0..words {
                let mut union_w = adj[ru_idx * words + w] | adj[rv_idx * words + w];
                while union_w != 0 {
                    let bit = union_w.trailing_zeros() as usize;
                    let nb = (w << 6) + bit;
                    if nb < reg_cap && nb != ru_idx && nb != rv_idx {
                        let in_both = test_bit(&adj[ru_idx * words..(ru_idx + 1) * words], nb as u16)
                            && test_bit(&adj[rv_idx * words..(rv_idx + 1) * words], nb as u16);
                        let eff_deg = degrees[nb].saturating_sub(usize::from(in_both));
                        if eff_deg >= k_conserv {
                            high_deg += 1;
                            if high_deg >= k_conserv {
                                break;
                            }
                        }
                    }
                    union_w &= union_w - 1;
                }
                if high_deg >= k_conserv {
                    break;
                }
            }
            if high_deg >= k_conserv {
                continue;
            }

            // Merge `rv` into `ru` (or keep smaller canonical vreg ID for determinism).
            let (keep, drop) = if iu.vreg <= iv.vreg {
                (ru_idx, rv_idx)
            } else {
                (rv_idx, ru_idx)
            };
            rep_of[drop] = keep as u16;
            let dropped_members = std::mem::take(&mut members_of[drop]);
            members_of[keep].extend(dropped_members);

            let (k_iv, d_iv) = (rep_iv[keep].unwrap(), rep_iv[drop].take().unwrap());
            rep_iv[keep] = Some(WeightedInterval {
                vreg: keep as u16,
                start: k_iv.start.min(d_iv.start),
                end: k_iv.end.max(d_iv.end),
                weight: k_iv.weight.saturating_add(d_iv.weight),
                live_across_call: k_iv.live_across_call || d_iv.live_across_call,
                touches_vtable_load: k_iv.touches_vtable_load || d_iv.touches_vtable_load,
                touches_load_param_ptr: k_iv.touches_load_param_ptr || d_iv.touches_load_param_ptr,
                precise_call_info: k_iv.precise_call_info && d_iv.precise_call_info,
            });

            // Redirect all edges from `drop` to `keep`.
            for w in 0..words {
                let mut drop_w = adj[drop * words + w];
                adj[drop * words + w] = 0;
                while drop_w != 0 {
                    let bit = drop_w.trailing_zeros() as usize;
                    let nb = (w << 6) + bit;
                    if nb < reg_cap && nb != keep {
                        clear_bit(&mut adj[nb * words..(nb + 1) * words], drop as u16);
                        if !test_bit(&adj[keep * words..(keep + 1) * words], nb as u16) {
                            set_bit(&mut adj[keep * words..(keep + 1) * words], nb as u16);
                            set_bit(&mut adj[nb * words..(nb + 1) * words], keep as u16);
                            degrees[keep] += 1;
                            degrees[nb] = degrees[nb].saturating_sub(1).saturating_add(1);
                        } else {
                            degrees[nb] = degrees[nb].saturating_sub(1);
                        }
                    }
                    drop_w &= drop_w - 1;
                }
            }
            degrees[drop] = 0;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    for r in 0..reg_cap {
        let rep = find_rep(&mut rep_of, r as u16);
        rep_of[r] = rep;
    }

    let mut canonical_intervals = Vec::with_capacity(intervals.len());
    for opt in rep_iv {
        if let Some(iv) = opt {
            canonical_intervals.push(iv);
        }
    }

    // Aggregate remaining non-interfering move pairs as soft affinity hints.
    let mut hints: Vec<CoalesceHint> = Vec::new();
    for &(dst, src, w) in &moves {
        let ru = rep_of[dst as usize];
        let rv = rep_of[src as usize];
        if ru == rv {
            continue;
        }
        if test_bit(&adj[(ru as usize) * words..(ru as usize + 1) * words], rv) {
            continue;
        }
        let (a, b) = if ru < rv { (ru, rv) } else { (rv, ru) };
        if let Some(existing) = hints.iter_mut().find(|h| h.a == a && h.b == b) {
            existing.weight = existing.weight.saturating_add(w);
        } else {
            hints.push(CoalesceHint { a, b, weight: w });
        }
    }
    hints.sort_by(|x, y| y.weight.cmp(&x.weight).then_with(|| x.a.cmp(&y.a)));

    CoalescePlan {
        canonical_intervals,
        rep_of,
        members_of,
        hints,
        words,
        adj_bits: adj,
    }
}

/// Computes copy-coalescing affinity pairs from `MoveReg { dst, src }` whose live ranges do not interfere.
#[allow(dead_code)]
pub(super) fn collect_coalesce_hints(
    mir: &[MirInst],
    intervals: &[WeightedInterval],
) -> Vec<(u16, u16)> {
    if mir.is_empty() || intervals.is_empty() {
        return Vec::new();
    }
    let max_vreg = intervals.iter().map(|iv| iv.vreg).max().unwrap_or(0) as usize;
    let reg_cap = max_vreg + 1;
    let (words, adj, is_gp) = build_interference(mir, intervals, reg_cap);
    let mut hints = Vec::new();
    for &inst in mir {
        if let MirInst::MoveReg { dst, src } = inst {
            if dst != src
                && (dst as usize) < reg_cap
                && (src as usize) < reg_cap
                && is_gp[dst as usize]
                && is_gp[src as usize]
                && !test_bit(
                    &adj[(dst as usize) * words..(dst as usize + 1) * words],
                    src,
                )
            {
                hints.push((dst, src));
            }
        }
    }
    hints
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BinaryOp, IsaKind};
    use crate::mir::regalloc::{LinearScanRegAlloc, RegLocation};

    #[test]
    fn test_iterative_coalescing_merges_chain_and_eliminates_moves() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::MoveReg { dst: 1, src: 0 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 2,
                lhs: 1,
                rhs: 1,
            },
            MirInst::MoveReg { dst: 3, src: 2 },
            MirInst::Ret { src: 3 },
        ];
        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert_eq!(plan.loc_of(0), plan.loc_of(1));
        assert!(matches!(plan.loc_of(0), RegLocation::Phys(_)));
        assert_eq!(plan.loc_of(2), plan.loc_of(3));
        assert!(matches!(plan.loc_of(2), RegLocation::Phys(_)));
    }

    #[test]
    fn test_interfering_moves_and_swap_cycle_never_coalesce() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::MoveReg { dst: 2, src: 0 },
            MirInst::MoveReg { dst: 0, src: 1 },
            MirInst::MoveReg { dst: 1, src: 2 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 3,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 3 },
        ];
        let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
        assert_ne!(plan.loc_of(0), plan.loc_of(1));
        assert_ne!(plan.loc_of(0), plan.loc_of(2));
        assert_ne!(plan.loc_of(1), plan.loc_of(2));

        let hints = collect_coalesce_hints(
            &mir,
            &[
                WeightedInterval::simple(0, 0, 5, 1),
                WeightedInterval::simple(1, 1, 5, 1),
                WeightedInterval::simple(2, 2, 4, 1),
                WeightedInterval::simple(3, 5, 6, 1),
            ],
        );
        assert!(
            !hints.contains(&(0, 1)) && !hints.contains(&(1, 2)) && !hints.contains(&(2, 0)),
            "swap-cycle registers must interfere: {:?}",
            hints
        );
    }
}
