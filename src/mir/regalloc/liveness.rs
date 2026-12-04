//! Loop-aware liveness analysis and weighted interval construction for [`super::LinearScanRegAlloc`].

use super::LinearScanRegAlloc;
use crate::core::cold_meta::AsmDir;
use crate::mir::{
    call_args_slice, CallArgEntry, MirAsmSpec, MirAtomicOp, MirFloatOp, MirInst, MirVecOp,
    SysIntrinsic,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WeightedInterval {
    pub(super) vreg: u16,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) weight: u64,
}

impl LinearScanRegAlloc {
    pub(super) fn extend_loop_intervals(
        bounds: &[(usize, usize)],
        weights: &[u64],
        loops: &[(usize, usize)],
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
        const POW10: [u64; 7] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000];
        let mut gp_bounds = vec![(usize::MAX, 0usize); reg_cap];
        let mut fp_bounds = vec![(usize::MAX, 0usize); reg_cap];
        let mut gp_weights = vec![0u64; reg_cap];
        let mut fp_weights = vec![0u64; reg_cap];
        let mut lbl_pos = vec![usize::MAX; max_lbl as usize + 1];
        let mut loops = Vec::new();
        let mut asm_positions: Vec<(usize, u32)> = Vec::new();
        let mut param_defs: Vec<(u16, bool)> = Vec::new();
        let mut last_param_pos: usize = 0;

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
                MirInst::Label(l) => {
                    lbl_pos[l as usize] = i;
                }
                MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                    let t = lbl_pos[l as usize];
                    if t <= i {
                        loops.push((t, i));
                    }
                }
                _ => {}
            }
        }

        let mut depth_diff = vec![0i32; mir.len() + 1];
        for &(ls, le) in &loops {
            depth_diff[ls] += 1;
            if le + 1 < depth_diff.len() {
                depth_diff[le + 1] -= 1;
            }
        }
        let mut loop_depth = vec![0u8; mir.len()];
        let mut cur_depth = 0i32;
        for i in 0..mir.len() {
            cur_depth += depth_diff[i];
            loop_depth[i] = cur_depth.clamp(0, 6) as u8;
        }

        let touch_in = |bounds: &mut [(usize, usize)],
                        weights: &mut [u64],
                        r: u16,
                        p: usize,
                        w: u64| {
            let idx = r as usize;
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
        let mut touch = |r: u16, p: usize| {
            let w = POW10[loop_depth[p].min(6) as usize];
            if fp_kind_vec[r as usize].is_some() {
                touch_in(&mut fp_bounds, &mut fp_weights, r, p, w);
            } else {
                touch_in(&mut gp_bounds, &mut gp_weights, r, p, w);
            }
        };

        for (i, &inst) in mir.iter().enumerate() {
            match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. } => touch(dst, i),
                MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                    touch(src, i);
                    touch(dst, i);
                }
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => {
                    touch(cond_reg, i);
                    touch(true_val, i);
                    touch(false_val, i);
                    touch(dst, i);
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    touch(slice, i);
                    touch(index, i);
                    touch(dst, i);
                }
                MirInst::BinOp { dst, lhs, rhs, .. } => {
                    touch(lhs, i);
                    touch(rhs, i);
                    touch(dst, i);
                }
                MirInst::StackLoad {
                    dst,
                    index_reg,
                    has_index,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(dst, i);
                }
                MirInst::StackStore {
                    index_reg,
                    has_index,
                    src,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(src, i);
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
                            touch(entry.reg_or_slot, i);
                        }
                    }
                    touch(dst, i);
                }
                MirInst::FnAddr { .. }
                | MirInst::VTableAddr { .. }
                | MirInst::VTableLoadMethod { .. } => {}
                MirInst::PtrOp(pop) => match pop {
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
                        touch(index_reg, i);
                    }
                    crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                    | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                        touch(dst, i);
                    }
                    crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                    | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                    | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                    | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                        touch(src, i);
                    }
                    _ => {}
                },
                MirInst::SysCall { dst, op } => {
                    match op {
                        SysIntrinsic::FsReadByte { index_reg, .. } => touch(index_reg, i),
                        SysIntrinsic::OsAllocPage { size_reg } => touch(size_reg, i),
                        SysIntrinsic::CliArgAt { idx_reg, .. } => touch(idx_reg, i),
                        _ => {}
                    }
                    touch(dst, i);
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
                        touch(val_reg, i);
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetUnchecked { dst, index_reg, .. }
                    | MirVecOp::GetSlotField { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        touch(index_reg, i);
                        touch(dst, i);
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
                        touch(index_reg, i);
                        touch(val_reg, i);
                    }
                    MirVecOp::GetSlots { index_reg, .. }
                    | MirVecOp::SetSlots { index_reg, .. } => {
                        touch(index_reg, i);
                    }
                },
                MirInst::PrintInt { src, .. } | MirInst::Ret { src } => touch(src, i),
                MirInst::Jump(l) => {
                    let t = lbl_pos[l as usize];
                    if t <= i {
                        // already recorded in pre-scan
                    }
                }
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label: _,
                } => {
                    touch(cond_reg, i);
                }
                MirInst::PrintStr { .. } | MirInst::Label(_) => {}
                MirInst::FloatOp(fop) => match fop {
                    MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => {
                        touch(dst, i);
                    }
                    MirFloatOp::Bin { dst, lhs, rhs, .. } => {
                        touch(lhs, i);
                        touch(rhs, i);
                        touch(dst, i);
                    }
                    MirFloatOp::Neg { dst, src, .. } => {
                        touch(src, i);
                        touch(dst, i);
                    }
                    MirFloatOp::StackLoad {
                        dst,
                        index_reg,
                        has_index,
                        ..
                    } => {
                        if has_index {
                            touch(index_reg, i);
                        }
                        touch(dst, i);
                    }
                    MirFloatOp::StackStore {
                        index_reg,
                        has_index,
                        src,
                        ..
                    } => {
                        if has_index {
                            touch(index_reg, i);
                        }
                        touch(src, i);
                    }
                    MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
                        touch(lhs, i);
                        touch(rhs, i);
                        touch(dst, i);
                    }
                    MirFloatOp::Cvt { dst, src, .. } => {
                        touch(src, i);
                        touch(dst, i);
                    }
                    MirFloatOp::Print { src, .. } => {
                        touch(src, i);
                    }
                },
                MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                    touch(dst, i);
                }
                MirInst::BinOp64 { dst, lhs, rhs, .. } => {
                    touch(lhs, i);
                    touch(rhs, i);
                    touch(dst, i);
                }
                MirInst::IntCvt { dst, src, .. } => {
                    touch(src, i);
                    touch(dst, i);
                }
                MirInst::StackLoad64 {
                    dst,
                    index_reg,
                    has_index,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(dst, i);
                }
                MirInst::StackStore64 {
                    index_reg,
                    has_index,
                    src,
                    ..
                } => {
                    if has_index {
                        touch(index_reg, i);
                    }
                    touch(src, i);
                }
                MirInst::PrintInt64 { src, .. } => {
                    touch(src, i);
                }
                MirInst::AtomicOp(aop) => match aop {
                    MirAtomicOp::Load { dst, .. } => touch(dst, i),
                    MirAtomicOp::Store { val_reg, .. } => touch(val_reg, i),
                    MirAtomicOp::Swap { dst, val_reg, .. }
                    | MirAtomicOp::Rmw {
                        dst_old: dst,
                        val_reg,
                        ..
                    } => {
                        touch(val_reg, i);
                        touch(dst, i);
                    }
                    MirAtomicOp::Cas {
                        dst_old,
                        dst_ok,
                        expected_reg,
                        new_reg,
                        ..
                    } => {
                        touch(expected_reg, i);
                        touch(new_reg, i);
                        touch(dst_old, i);
                        touch(dst_ok, i);
                    }
                    MirAtomicOp::Fence { .. } => {}
                },
                MirInst::InlineAsm { spec_idx } => {
                    asm_positions.push((i, spec_idx));
                    if let Some(spec) = inline_asms.get(spec_idx as usize) {
                        for op in &spec.operands {
                            let _ = matches!(
                                op.dir,
                                AsmDir::In | AsmDir::InOut | AsmDir::Out | AsmDir::LateOut
                            );
                            touch(op.vreg, i);
                        }
                    }
                }
                MirInst::Intrinsic(iop) => iop.visit_vregs(|r, _| touch(r, i)),
                MirInst::StdRt { op, dst, a, b, c } => {
                    op.visit_vregs(dst, a, b, c, |r, _| touch(r, i))
                }
                MirInst::SimdOp(sop) => sop.visit_vregs(|r, _| touch(r, i)),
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

        for (dst, is_fp) in param_defs {
            let bounds = if is_fp || fp_kind_vec[dst as usize].is_some() {
                &mut fp_bounds[dst as usize]
            } else {
                &mut gp_bounds[dst as usize]
            };
            if bounds.0 != usize::MAX {
                bounds.0 = 0;
                bounds.1 = bounds.1.max(last_param_pos);
            }
        }

        (
            Self::extend_loop_intervals(&gp_bounds, &gp_weights, &loops),
            Self::extend_loop_intervals(&fp_bounds, &fp_weights, &loops),
        )
    }
}
