//! Loop-aware CFG liveness analysis and weighted interval construction for [`super::LinearScanRegAlloc`].

use super::{LinearScanRegAlloc, RegAllocCallMask};
use crate::core::cold_meta::AsmDir;
use crate::mir::{
    call_args_slice, CallArgEntry, MirAsmSpec, MirAtomicOp, MirFloatOp, MirInst, MirIntrinsicOp,
    MirPtrOp, MirVecOp, SysIntrinsic,
};

pub(super) const LOOP_POW10: [u64; 7] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WeightedInterval {
    pub(super) vreg: u16,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) weight: u64,
    pub(super) live_across_call: bool,
    pub(super) touches_vtable_load: bool,
    pub(super) touches_load_param_ptr: bool,
    pub(super) precise_call_info: bool,
}

impl WeightedInterval {
    #[allow(dead_code)]
    pub(super) fn simple(vreg: u16, start: usize, end: usize, weight: u64) -> Self {
        Self {
            vreg,
            start,
            end,
            weight,
            live_across_call: false,
            touches_vtable_load: false,
            touches_load_param_ptr: false,
            precise_call_info: false,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct BasicBlock {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) succs: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct CfgLiveness {
    pub(super) words: usize,
    pub(super) blocks: Vec<BasicBlock>,
    pub(super) block_live_in: Vec<u64>,
    pub(super) block_live_out: Vec<u64>,
}

#[inline]
pub(super) fn set_bit(bits: &mut [u64], reg: u16) {
    let idx = (reg as usize) >> 6;
    if idx < bits.len() {
        bits[idx] |= 1u64 << ((reg as usize) & 63);
    }
}

#[inline]
pub(super) fn clear_bit(bits: &mut [u64], reg: u16) {
    let idx = (reg as usize) >> 6;
    if idx < bits.len() {
        bits[idx] &= !(1u64 << ((reg as usize) & 63));
    }
}

#[inline]
pub(super) fn test_bit(bits: &[u64], reg: u16) -> bool {
    let idx = (reg as usize) >> 6;
    idx < bits.len() && (bits[idx] & (1u64 << ((reg as usize) & 63))) != 0
}

/// Returns `true` if `inst` may clobber caller-saved GP registers in a non-leaf function.
///
/// Beyond `RegAllocCallMask::is_barrier_inst`, `VecOp::Push*` invokes `RuntimeVecGrow` in
/// non-leaf functions without shrink-wrap caller saves, and `InlineAsm` may clobber caller-saved
/// scratch registers.
#[inline]
pub(super) fn is_caller_clobber_inst(inst: MirInst) -> bool {
    RegAllocCallMask::is_barrier_inst(inst)
        || matches!(
            inst,
            MirInst::VecOp(
                MirVecOp::Push { .. } | MirVecOp::PushByte { .. } | MirVecOp::PushSlots { .. }
            ) | MirInst::InlineAsm { .. }
        )
}

/// Returns `true` if `inst` may overwrite caller-saved GP registers while marshalling its own
/// arguments or before consuming its input operands.
#[inline]
fn inst_clobbers_own_uses_in_caller_pool(inst: MirInst) -> bool {
    matches!(
        inst,
        MirInst::Call { .. }
            | MirInst::CallIndirect { .. }
            | MirInst::CallExtern { .. }
            | MirInst::StdRt { .. }
            | MirInst::VecOp(
                MirVecOp::Push { .. } | MirVecOp::PushByte { .. } | MirVecOp::PushSlots { .. }
            )
            | MirInst::InlineAsm { .. }
    )
}

/// Collects loop back-edge ranges `(header_pc, latch_pc)` from backward branches in `mir`.
pub(super) fn collect_loops(mir: &[MirInst], max_lbl: u16) -> Vec<(usize, usize)> {
    let mut lbl_pos = vec![usize::MAX; max_lbl as usize + 1];
    let mut loops = Vec::new();
    for (i, &inst) in mir.iter().enumerate() {
        match inst {
            MirInst::Label(l) => {
                if (l as usize) < lbl_pos.len() {
                    lbl_pos[l as usize] = i;
                }
            }
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                if let Some(&t) = lbl_pos.get(l as usize) {
                    if t <= i {
                        loops.push((t, i));
                    }
                }
            }
            _ => {}
        }
    }
    loops
}

/// Computes saturated loop nesting depth (0..=6) per instruction using a difference array.
pub(super) fn compute_loop_depths(len: usize, loops: &[(usize, usize)]) -> Vec<u8> {
    let mut depth_diff = vec![0i32; len + 1];
    for &(ls, le) in loops {
        if ls < len {
            depth_diff[ls] += 1;
            let end_next = le.saturating_add(1).min(len);
            depth_diff[end_next] -= 1;
        }
    }
    let mut loop_depth = vec![0u8; len];
    let mut cur_depth = 0i32;
    for i in 0..len {
        cur_depth += depth_diff[i];
        loop_depth[i] = cur_depth.clamp(0, 6) as u8;
    }
    loop_depth
}

/// Populates `uses` (read VRegs) and `defs` (written VRegs) for a single MIR instruction.
pub(super) fn inst_vreg_effects(
    inst: MirInst,
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
    uses: &mut Vec<u16>,
    defs: &mut Vec<u16>,
) {
    uses.clear();
    defs.clear();
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. }
        | MirInst::LoadImm64 { dst, .. }
        | MirInst::LoadParam64 { dst, .. } => defs.push(dst),
        MirInst::MoveReg { dst, src }
        | MirInst::SliceLen { dst, src }
        | MirInst::IntCvt { dst, src, .. } => {
            uses.push(src);
            defs.push(dst);
        }
        MirInst::Select {
            dst,
            cond_reg,
            true_val,
            false_val,
        } => {
            uses.push(cond_reg);
            uses.push(true_val);
            uses.push(false_val);
            defs.push(dst);
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            uses.push(slice);
            uses.push(index);
            defs.push(dst);
        }
        MirInst::BinOp { dst, lhs, rhs, .. } | MirInst::BinOp64 { dst, lhs, rhs, .. } => {
            uses.push(lhs);
            uses.push(rhs);
            defs.push(dst);
        }
        MirInst::StackLoad {
            dst,
            index_reg,
            has_index,
            ..
        }
        | MirInst::StackLoad64 {
            dst,
            index_reg,
            has_index,
            ..
        } => {
            if has_index {
                uses.push(index_reg);
            }
            defs.push(dst);
        }
        MirInst::StackStore {
            index_reg,
            has_index,
            src,
            ..
        }
        | MirInst::StackStore64 {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                uses.push(index_reg);
            }
            uses.push(src);
        }
        MirInst::Call {
            dst,
            arg_start,
            arg_count,
            ..
        }
        | MirInst::CallIndirect {
            dst,
            arg_start,
            arg_count,
            ..
        }
        | MirInst::CallExtern {
            dst,
            arg_start,
            arg_count,
            ..
        } => {
            for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                if entry.is_vreg() {
                    uses.push(entry.reg_or_slot);
                }
            }
            defs.push(dst);
        }
        MirInst::FnAddr { .. }
        | MirInst::VTableAddr { .. }
        | MirInst::VTableLoadMethod { .. }
        | MirInst::PrintStr { .. }
        | MirInst::Label(_)
        | MirInst::Jump(_) => {}
        MirInst::JumpIfZero { cond_reg, .. } => uses.push(cond_reg),
        MirInst::PrintInt { src, .. } | MirInst::PrintInt64 { src, .. } | MirInst::Ret { src } => {
            uses.push(src);
        }
        MirInst::PtrOp(pop) => match pop {
            MirPtrOp::AddrOfSlot {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::OffsetPtr {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::OffsetBytes {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::AddrOfVecElem { index_reg, .. } => uses.push(index_reg),
            MirPtrOp::LoadFromPtrBytes { dst, .. }
            | MirPtrOp::LoadFloatFromPtr { dst, .. }
            | MirPtrOp::StackLoadBytes { dst, .. }
            | MirPtrOp::PtrToInt { dst, .. } => defs.push(dst),
            MirPtrOp::StoreToPtrBytes { src, .. }
            | MirPtrOp::StoreFloatToPtr { src, .. }
            | MirPtrOp::StackStoreBytes { src, .. }
            | MirPtrOp::PtrFromInt { addr_reg: src, .. } => uses.push(src),
            _ => {}
        },
        MirInst::SysCall { dst, op } => {
            match op {
                SysIntrinsic::FsReadByte { index_reg, .. } => uses.push(index_reg),
                SysIntrinsic::OsAllocPage { size_reg } => uses.push(size_reg),
                SysIntrinsic::CliArgAt { idx_reg, .. } => uses.push(idx_reg),
                _ => {}
            }
            defs.push(dst);
        }
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Init { .. }
            | MirVecOp::InitStaticStr { .. }
            | MirVecOp::PopOption { .. }
            | MirVecOp::PushSlots { .. }
            | MirVecOp::PrintDynStr { .. }
            | MirVecOp::AllocZero { .. }
            | MirVecOp::Free { .. } => {}
            MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                uses.push(val_reg);
            }
            MirVecOp::Get { dst, index_reg, .. }
            | MirVecOp::GetUnchecked { dst, index_reg, .. }
            | MirVecOp::GetSlotField { dst, index_reg, .. }
            | MirVecOp::GetByte { dst, index_reg, .. } => {
                uses.push(index_reg);
                defs.push(dst);
            }
            MirVecOp::Set {
                index_reg, val_reg, ..
            }
            | MirVecOp::SetUnchecked {
                index_reg, val_reg, ..
            }
            | MirVecOp::SetSlotField {
                index_reg,
                src: val_reg,
                ..
            } => {
                uses.push(index_reg);
                uses.push(val_reg);
            }
            MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                uses.push(index_reg);
            }
        },
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => defs.push(dst),
            MirFloatOp::Bin { dst, lhs, rhs, .. } | MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
                uses.push(lhs);
                uses.push(rhs);
                defs.push(dst);
            }
            MirFloatOp::Neg { dst, src, .. } | MirFloatOp::Cvt { dst, src, .. } => {
                uses.push(src);
                defs.push(dst);
            }
            MirFloatOp::StackLoad {
                dst,
                index_reg,
                has_index,
                ..
            } => {
                if has_index {
                    uses.push(index_reg);
                }
                defs.push(dst);
            }
            MirFloatOp::StackStore {
                index_reg,
                has_index,
                src,
                ..
            } => {
                if has_index {
                    uses.push(index_reg);
                }
                uses.push(src);
            }
            MirFloatOp::Print { src, .. } => uses.push(src),
        },
        MirInst::AtomicOp(aop) => match aop {
            MirAtomicOp::Load { dst, .. } => defs.push(dst),
            MirAtomicOp::Store { val_reg, .. } => uses.push(val_reg),
            MirAtomicOp::Swap { dst, val_reg, .. }
            | MirAtomicOp::Rmw {
                dst_old: dst,
                val_reg,
                ..
            } => {
                uses.push(val_reg);
                defs.push(dst);
            }
            MirAtomicOp::Cas {
                dst_old,
                dst_ok,
                expected_reg,
                new_reg,
                ..
            } => {
                uses.push(expected_reg);
                uses.push(new_reg);
                defs.push(dst_old);
                defs.push(dst_ok);
            }
            MirAtomicOp::Fence { .. } => {}
        },
        MirInst::InlineAsm { spec_idx } => {
            if let Some(spec) = inline_asms.get(spec_idx as usize) {
                for op in &spec.operands {
                    match op.dir {
                        AsmDir::In => uses.push(op.vreg),
                        AsmDir::Out | AsmDir::LateOut => defs.push(op.vreg),
                        AsmDir::InOut => {
                            uses.push(op.vreg);
                            defs.push(op.vreg);
                        }
                    }
                }
            }
        }
        MirInst::Intrinsic(iop) => iop.visit_vregs(|r, is_def| {
            if is_def {
                defs.push(r);
            } else {
                uses.push(r);
            }
        }),
        MirInst::StdRt { op, dst, a, b, c } => op.visit_vregs(dst, a, b, c, |r, is_def| {
            if is_def {
                defs.push(r);
            } else {
                uses.push(r);
            }
        }),
        MirInst::SimdOp(sop) => sop.visit_vregs(|r, is_def| {
            if is_def {
                defs.push(r);
            } else {
                uses.push(r);
            }
        }),
    }
}

/// Computes backward bitset dataflow liveness (`live_in` / `live_out`) over MIR basic blocks.
pub(super) fn compute_cfg_liveness(
    mir: &[MirInst],
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
    reg_cap: usize,
    max_lbl: u16,
) -> CfgLiveness {
    let words = reg_cap.div_ceil(64).max(1);
    if mir.is_empty() {
        return CfgLiveness {
            words,
            blocks: Vec::new(),
            block_live_in: Vec::new(),
            block_live_out: Vec::new(),
        };
    }

    let n = mir.len();
    let mut is_leader = vec![false; n];
    is_leader[0] = true;
    for (i, &inst) in mir.iter().enumerate() {
        match inst {
            MirInst::Label(_) => is_leader[i] = true,
            MirInst::Jump(_)
            | MirInst::JumpIfZero { .. }
            | MirInst::Ret { .. }
            | MirInst::Intrinsic(MirIntrinsicOp::Abort) => {
                if i + 1 < n {
                    is_leader[i + 1] = true;
                }
            }
            _ => {}
        }
    }

    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut lbl_to_blk = vec![usize::MAX; max_lbl as usize + 1];
    let mut i = 0usize;
    while i < n {
        let start = i;
        if let MirInst::Label(l) = mir[start] {
            if (l as usize) < lbl_to_blk.len() {
                lbl_to_blk[l as usize] = blocks.len();
            }
        }
        i += 1;
        while i < n && !is_leader[i] {
            i += 1;
        }
        blocks.push(BasicBlock {
            start,
            end: i - 1,
            succs: Vec::new(),
        });
    }

    let num_blocks = blocks.len();
    for b in 0..num_blocks {
        let last = mir[blocks[b].end];
        match last {
            MirInst::Jump(l) => {
                if let Some(&target) = lbl_to_blk.get(l as usize) {
                    if target != usize::MAX {
                        blocks[b].succs.push(target);
                    }
                }
            }
            MirInst::JumpIfZero { target_label, .. } => {
                if b + 1 < num_blocks {
                    blocks[b].succs.push(b + 1);
                }
                if let Some(&target) = lbl_to_blk.get(target_label as usize) {
                    if target != usize::MAX && !blocks[b].succs.contains(&target) {
                        blocks[b].succs.push(target);
                    }
                }
            }
            MirInst::Ret { .. } | MirInst::Intrinsic(MirIntrinsicOp::Abort) => {}
            _ => {
                if b + 1 < num_blocks {
                    blocks[b].succs.push(b + 1);
                }
            }
        }
    }

    let mut ue_var = vec![0u64; num_blocks * words];
    let mut var_kill = vec![0u64; num_blocks * words];
    let mut uses = Vec::with_capacity(8);
    let mut defs = Vec::with_capacity(4);

    for (b, blk) in blocks.iter().enumerate() {
        let base = b * words;
        for pc in blk.start..=blk.end {
            inst_vreg_effects(mir[pc], inline_asms, call_args_pool, &mut uses, &mut defs);
            for &u in &uses {
                if (u as usize) < reg_cap && !test_bit(&var_kill[base..base + words], u) {
                    set_bit(&mut ue_var[base..base + words], u);
                }
            }
            for &d in &defs {
                if (d as usize) < reg_cap {
                    set_bit(&mut var_kill[base..base + words], d);
                }
            }
        }
    }

    let mut block_live_in = ue_var.clone();
    let mut block_live_out = vec![0u64; num_blocks * words];
    let mut new_out = vec![0u64; words];

    loop {
        let mut changed = false;
        for b in (0..num_blocks).rev() {
            new_out.fill(0);
            for &s in &blocks[b].succs {
                let s_base = s * words;
                for w in 0..words {
                    new_out[w] |= block_live_in[s_base + w];
                }
            }
            let base = b * words;
            for w in 0..words {
                let out_w = new_out[w];
                let in_w = ue_var[base + w] | (out_w & !var_kill[base + w]);
                if block_live_out[base + w] != out_w || block_live_in[base + w] != in_w {
                    block_live_out[base + w] = out_w;
                    block_live_in[base + w] = in_w;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    CfgLiveness {
        words,
        blocks,
        block_live_in,
        block_live_out,
    }
}

impl LinearScanRegAlloc {
    pub(super) fn extend_loop_intervals(
        bounds: &[(usize, usize)],
        weights: &[u64],
        loops: &[(usize, usize)],
        live_across_call: &[bool],
        touches_vtable_load: &[bool],
        touches_load_param_ptr: &[bool],
    ) -> Vec<WeightedInterval> {
        let mut out = Vec::new();
        for (vreg, &(start, end)) in bounds.iter().enumerate() {
            if start == usize::MAX {
                continue;
            }
            let mut iv = WeightedInterval {
                vreg: vreg as u16,
                start,
                end,
                weight: weights[vreg].max(1),
                live_across_call: live_across_call.get(vreg).copied().unwrap_or(false),
                touches_vtable_load: touches_vtable_load.get(vreg).copied().unwrap_or(false),
                touches_load_param_ptr: touches_load_param_ptr.get(vreg).copied().unwrap_or(false),
                precise_call_info: true,
            };
            loop {
                let mut ext = false;
                for &(ls, le) in loops {
                    if iv.start <= ls && iv.end >= ls && iv.end < le {
                        iv.end = le;
                        ext = true;
                    }
                }
                if !ext {
                    break;
                }
            }
            out.push(iv);
        }
        out
    }

    pub(super) fn live_intervals(
        mir: &[MirInst],
        inline_asms: &[MirAsmSpec],
        call_args_pool: &[CallArgEntry],
        fp_kind_vec: &[Option<bool>],
        reg_cap: usize,
        max_lbl: u16,
    ) -> (Vec<WeightedInterval>, Vec<WeightedInterval>) {
        let mut gp_bounds = vec![(usize::MAX, 0usize); reg_cap];
        let mut fp_bounds = vec![(usize::MAX, 0usize); reg_cap];
        let mut gp_weights = vec![0u64; reg_cap];
        let mut fp_weights = vec![0u64; reg_cap];
        let mut asm_positions: Vec<(usize, u32)> = Vec::new();
        let mut param_defs: Vec<(u16, bool)> = Vec::new();
        let mut last_param_pos: usize = 0;
        let mut has_param_ptr_in_entry = false;

        let loops = collect_loops(mir, max_lbl);
        let loop_depth = compute_loop_depths(mir.len(), &loops);

        for (i, &inst) in mir.iter().enumerate() {
            match inst {
                MirInst::LoadParam { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                    param_defs.push((dst, false));
                    last_param_pos = i;
                }
                MirInst::FloatOp(MirFloatOp::LoadParam { dst, .. }) => {
                    param_defs.push((dst, true));
                    last_param_pos = i;
                }
                MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. }) => {
                    last_param_pos = i;
                    has_param_ptr_in_entry = true;
                }
                MirInst::InlineAsm { spec_idx } => asm_positions.push((i, spec_idx)),
                _ => {}
            }
        }

        let touch_in = |bounds: &mut [(usize, usize)],
                        weights: &mut [u64],
                        r: u16,
                        p: usize,
                        w: u64| {
            let idx = r as usize;
            if idx >= bounds.len() {
                return;
            }
            let (s, e) = &mut bounds[idx];
            if *s == usize::MAX {
                *s = p;
                *e = p;
            } else {
                if p < *s {
                    *s = p;
                }
                if p > *e {
                    *e = p;
                }
            }
            weights[idx] = weights[idx].saturating_add(w);
        };

        let mut uses = Vec::with_capacity(8);
        let mut defs = Vec::with_capacity(4);
        let mut has_def = vec![false; reg_cap];

        for (i, &inst) in mir.iter().enumerate() {
            let w = LOOP_POW10[loop_depth[i].min(6) as usize];
            inst_vreg_effects(inst, inline_asms, call_args_pool, &mut uses, &mut defs);
            for &r in &uses {
                if (r as usize) < reg_cap {
                    if fp_kind_vec[r as usize].is_some() {
                        touch_in(&mut fp_bounds, &mut fp_weights, r, i, w);
                    } else {
                        touch_in(&mut gp_bounds, &mut gp_weights, r, i, w);
                    }
                }
            }
            for &r in &defs {
                if (r as usize) < reg_cap {
                    has_def[r as usize] = true;
                    if fp_kind_vec[r as usize].is_some() {
                        touch_in(&mut fp_bounds, &mut fp_weights, r, i, w);
                    } else {
                        touch_in(&mut gp_bounds, &mut gp_weights, r, i, w);
                    }
                }
            }
        }

        if inline_asms.is_empty() && !asm_positions.is_empty() {
            for &(asm_i, _) in &asm_positions {
                for (s, e) in gp_bounds.iter_mut() {
                    if *s == usize::MAX {
                        continue;
                    }
                    // Extend unconsumed temporaries defined just before inline asm up to `asm_i`.
                    if *s < asm_i && *e == *s {
                        *e = asm_i;
                    }
                    // Attribute immediate post-asm reads with no prior def to `asm_i`.
                    if *s > asm_i && *s == asm_i + 1 {
                        *s = asm_i;
                    }
                }
            }
        }

        for (dst, is_fp) in &param_defs {
            let d = *dst as usize;
            if d >= reg_cap {
                continue;
            }
            let bounds = if *is_fp || fp_kind_vec[d].is_some() {
                &mut fp_bounds[d]
            } else {
                &mut gp_bounds[d]
            };
            if bounds.0 != usize::MAX {
                bounds.0 = 0;
                bounds.1 = bounds.1.max(last_param_pos);
            }
        }

        // Exact backward CFG liveness to compute `live_across_call`, `touches_vtable_load`,
        // `touches_load_param_ptr`, and entry-initialized undef-read spans.
        let cfg = compute_cfg_liveness(mir, inline_asms, call_args_pool, reg_cap, max_lbl);
        let mut live_across_call = vec![false; reg_cap];
        let mut touches_vtable_load = vec![false; reg_cap];
        let mut touches_load_param_ptr = vec![false; reg_cap];

        if !cfg.blocks.is_empty() {
            // Undef-read GP vregs are zero-initialized in the prologue before pc=0, so their
            // live range begins at pc=0.
            for r in 0..reg_cap {
                if !has_def[r]
                    && fp_kind_vec[r].is_none()
                    && gp_bounds[r].0 != usize::MAX
                    && test_bit(&cfg.block_live_in[..cfg.words], r as u16)
                {
                    gp_bounds[r].0 = 0;
                }
            }

            let mut live = vec![0u64; cfg.words];
            for (b_idx, blk) in cfg.blocks.iter().enumerate() {
                let out_base = b_idx * cfg.words;
                live.copy_from_slice(&cfg.block_live_out[out_base..out_base + cfg.words]);

                for pc in (blk.start..=blk.end).rev() {
                    let inst = mir[pc];
                    inst_vreg_effects(inst, inline_asms, call_args_pool, &mut uses, &mut defs);

                    if is_caller_clobber_inst(inst) {
                        for w in 0..cfg.words {
                            let mut word = live[w];
                            while word != 0 {
                                let bit = word.trailing_zeros() as usize;
                                let v = (w << 6) + bit;
                                if v < reg_cap && !defs.contains(&(v as u16)) {
                                    live_across_call[v] = true;
                                }
                                word &= word - 1;
                            }
                        }
                        if inst_clobbers_own_uses_in_caller_pool(inst) {
                            for &u in &uses {
                                if (u as usize) < reg_cap {
                                    live_across_call[u as usize] = true;
                                }
                            }
                        }
                        if matches!(inst, MirInst::InlineAsm { .. }) && inline_asms.is_empty() {
                            for (v, &(s, e)) in gp_bounds.iter().enumerate() {
                                if s != usize::MAX && s <= pc && pc <= e {
                                    live_across_call[v] = true;
                                }
                            }
                        }
                    }

                    if matches!(inst, MirInst::VTableLoadMethod { .. }) {
                        for w in 0..cfg.words {
                            let mut word = live[w];
                            while word != 0 {
                                let bit = word.trailing_zeros() as usize;
                                let v = (w << 6) + bit;
                                if v < reg_cap {
                                    touches_vtable_load[v] = true;
                                }
                                word &= word - 1;
                            }
                        }
                    }

                    if matches!(inst, MirInst::PtrOp(MirPtrOp::LoadParamPtr { .. })) {
                        for w in 0..cfg.words {
                            let mut word = live[w];
                            while word != 0 {
                                let bit = word.trailing_zeros() as usize;
                                let v = (w << 6) + bit;
                                if v < reg_cap {
                                    touches_load_param_ptr[v] = true;
                                }
                                word &= word - 1;
                            }
                        }
                    }

                    for &d in &defs {
                        clear_bit(&mut live, d);
                    }
                    for &u in &uses {
                        if (u as usize) < reg_cap {
                            set_bit(&mut live, u);
                        }
                    }
                }
            }
        }

        if has_param_ptr_in_entry {
            for &(dst, is_fp) in &param_defs {
                if !is_fp && (dst as usize) < reg_cap {
                    touches_load_param_ptr[dst as usize] = true;
                }
            }
        }

        (
            Self::extend_loop_intervals(
                &gp_bounds,
                &gp_weights,
                &loops,
                &live_across_call,
                &touches_vtable_load,
                &touches_load_param_ptr,
            ),
            Self::extend_loop_intervals(
                &fp_bounds,
                &fp_weights,
                &loops,
                &live_across_call,
                &touches_vtable_load,
                &touches_load_param_ptr,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::BinaryOp;

    #[test]
    fn test_cfg_liveness_separates_call_crossing_from_local_temp() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::PrintInt {
                src: 2,
                newline: false,
            },
            MirInst::Ret { src: 0 },
        ];
        let fp_kind = vec![None; 3];
        let (gp, _) = LinearScanRegAlloc::live_intervals(&mir, &[], &[], &fp_kind, 3, 0);
        let iv0 = gp.iter().find(|iv| iv.vreg == 0).unwrap();
        let iv1 = gp.iter().find(|iv| iv.vreg == 1).unwrap();
        let iv2 = gp.iter().find(|iv| iv.vreg == 2).unwrap();
        assert!(iv0.live_across_call, "v0 survives PrintInt");
        assert!(!iv1.live_across_call, "v1 dies before PrintInt");
        assert!(!iv2.live_across_call, "v2 dies at PrintInt input");
    }

    #[test]
    fn test_cfg_liveness_marks_vec_push_use_and_live_across_call() {
        let mir = vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::LoadImm { dst: 1, imm: 9 },
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::Ret { src: 1 },
        ];
        let fp_kind = vec![None; 2];
        let (gp, _) = LinearScanRegAlloc::live_intervals(&mir, &[], &[], &fp_kind, 2, 0);
        let iv0 = gp.iter().find(|iv| iv.vreg == 0).unwrap();
        let iv1 = gp.iter().find(|iv| iv.vreg == 1).unwrap();
        assert!(
            iv0.live_across_call,
            "VecOp::Push val_reg must survive RuntimeVecGrow before store"
        );
        assert!(iv1.live_across_call, "v1 spans VecOp::Push");
    }
}
