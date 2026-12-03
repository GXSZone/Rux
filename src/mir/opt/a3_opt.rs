//! Wave A3 MIR optimizer support: 64-bit/atomic/inline-asm copy resolution,
//! memory-barrier classification, and vreg scanning/remapping helpers.

use super::flat::RegBitSet;
use super::float_fold::{float_op_dst, float_op_max_vreg, float_op_uses};
use crate::core::cold_meta::AsmDir;
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, MirAsmSpec, MirAtomicOp, MirInst,
    MirIntrinsicOp, MirPtrOp, MirVecOp, StdRtOp, SysIntrinsic,
};

/// Returns `([def0, def1], [use0, use1, use2])` GP VRegs for Wave A3 64-bit, atomic, and inline-asm instructions.
pub(super) fn wave_a3_defs_uses(inst: MirInst) -> ([Option<u16>; 2], [Option<u16>; 3]) {
    match inst {
        MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
            ([Some(dst), None], [None, None, None])
        }
        MirInst::BinOp64 { dst, lhs, rhs, .. } => ([Some(dst), None], [Some(lhs), Some(rhs), None]),
        MirInst::IntCvt { dst, src, .. } => ([Some(dst), None], [Some(src), None, None]),
        MirInst::StackLoad64 {
            dst,
            index_reg,
            has_index,
            ..
        } => (
            [Some(dst), None],
            [if has_index { Some(index_reg) } else { None }, None, None],
        ),
        MirInst::StackStore64 {
            index_reg,
            has_index,
            src,
            ..
        } => (
            [None, None],
            [Some(src), if has_index { Some(index_reg) } else { None }, None],
        ),
        MirInst::PrintInt64 { src, .. } => ([None, None], [Some(src), None, None]),
        MirInst::AtomicOp(aop) => match aop {
            MirAtomicOp::Load { dst, .. } => ([Some(dst), None], [None, None, None]),
            MirAtomicOp::Store { val_reg, .. } => ([None, None], [Some(val_reg), None, None]),
            MirAtomicOp::Swap { dst, val_reg, .. }
            | MirAtomicOp::Rmw {
                dst_old: dst,
                val_reg,
                ..
            } => ([Some(dst), None], [Some(val_reg), None, None]),
            MirAtomicOp::Cas {
                dst_old,
                dst_ok,
                expected_reg,
                new_reg,
                ..
            } => (
                [Some(dst_old), Some(dst_ok)],
                [Some(expected_reg), Some(new_reg), None],
            ),
            MirAtomicOp::Fence { .. } => ([None, None], [None, None, None]),
        },
        MirInst::Intrinsic(iop) => match iop {
            MirIntrinsicOp::MemCopy { count_reg, .. } => ([None, None], [Some(count_reg), None, None]),
            MirIntrinsicOp::MemWriteBytes {
                byte_reg,
                count_reg,
                ..
            } => ([None, None], [Some(byte_reg), Some(count_reg), None]),
            MirIntrinsicOp::BitOp {
                op,
                dst,
                src,
                shift_reg,
                ..
            } => (
                [Some(dst), None],
                [
                    Some(src),
                    if matches!(op, BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) {
                        Some(shift_reg)
                    } else {
                        None
                    },
                    None,
                ],
            ),
            MirIntrinsicOp::BlackBox { dst, src, .. } => ([Some(dst), None], [Some(src), None, None]),
            MirIntrinsicOp::Abort => ([None, None], [None, None, None]),
        },
        MirInst::StdRt { op, dst, a, b, c } => {
            let mut u = [None; 3];
            let mut idx = 0usize;
            op.visit_vregs(dst, a, b, c, |r, is_def| {
                if !is_def && idx < 3 {
                    u[idx] = Some(r);
                    idx += 1;
                }
            });
            ([op.dst_vreg(dst), None], u)
        }
        MirInst::InlineAsm { .. } => ([None, None], [None, None, None]),
        _ => ([None, None], [None, None, None]),
    }
}

/// Returns the highest virtual register ID referenced by a Wave A3 instruction.
pub(super) fn wave_a3_max_vreg(inst: MirInst) -> u16 {
    let (defs, uses) = wave_a3_defs_uses(inst);
    defs.into_iter()
        .chain(uses)
        .flatten()
        .max()
        .unwrap_or(0)
}

/// Rewrites only input (use) VRegs of Wave A3 instructions via `map_use`.
pub(super) fn rewrite_a3_inst_uses(
    inst: MirInst,
    map_use: &mut dyn FnMut(u16) -> u16,
) -> MirInst {
    match inst {
        MirInst::BinOp64 { op, dst, lhs, rhs } => MirInst::BinOp64 {
            op,
            dst,
            lhs: map_use(lhs),
            rhs: map_use(rhs),
        },
        MirInst::IntCvt {
            dst,
            src,
            src_bits,
            dst_bits,
            signed,
        } => MirInst::IntCvt {
            dst,
            src: map_use(src),
            src_bits,
            dst_bits,
            signed,
        },
        MirInst::StackLoad64 {
            dst,
            base_slot,
            index_reg,
            has_index,
        } => MirInst::StackLoad64 {
            dst,
            base_slot,
            index_reg: if has_index { map_use(index_reg) } else { 0 },
            has_index,
        },
        MirInst::StackStore64 {
            base_slot,
            index_reg,
            has_index,
            src,
        } => MirInst::StackStore64 {
            base_slot,
            index_reg: if has_index { map_use(index_reg) } else { 0 },
            has_index,
            src: map_use(src),
        },
        MirInst::PrintInt64 {
            src,
            signed,
            newline,
        } => MirInst::PrintInt64 {
            src: map_use(src),
            signed,
            newline,
        },
        MirInst::AtomicOp(mut aop) => {
            match &mut aop {
                MirAtomicOp::Store { val_reg, .. } => *val_reg = map_use(*val_reg),
                MirAtomicOp::Swap { val_reg, .. } | MirAtomicOp::Rmw { val_reg, .. } => {
                    *val_reg = map_use(*val_reg);
                }
                MirAtomicOp::Cas {
                    expected_reg,
                    new_reg,
                    ..
                } => {
                    *expected_reg = map_use(*expected_reg);
                    *new_reg = map_use(*new_reg);
                }
                MirAtomicOp::Load { .. } | MirAtomicOp::Fence { .. } => {}
            }
            MirInst::AtomicOp(aop)
        }
        MirInst::Intrinsic(mut iop) => {
            iop.rewrite_vregs(false, |r| map_use(r));
            MirInst::Intrinsic(iop)
        }
        MirInst::StdRt {
            op,
            mut dst,
            mut a,
            mut b,
            mut c,
        } => {
            op.rewrite_vregs(&mut dst, &mut a, &mut b, &mut c, false, |r| map_use(r));
            MirInst::StdRt { op, dst, a, b, c }
        }
        other => other,
    }
}

/// Returns `(clear_consts_copies, clear_mem_slots)` for Wave A3 barrier instructions.
pub(super) fn wave_a3_barrier_flags(
    inst: MirInst,
    inline_asms: Option<&[MirAsmSpec]>,
) -> (bool, bool) {
    match inst {
        MirInst::StackStore64 { .. }
        | MirInst::AtomicOp(_)
        | MirInst::Intrinsic(
            MirIntrinsicOp::MemCopy { .. } | MirIntrinsicOp::MemWriteBytes { .. },
        ) => (false, true),
        MirInst::Intrinsic(MirIntrinsicOp::Abort) => (true, true),
        MirInst::StdRt { op, .. } => (
            matches!(
                op,
                StdRtOp::PanicAbort | StdRtOp::UnwindRaise | StdRtOp::CatchUnwind
            ),
            true,
        ),
        MirInst::InlineAsm { spec_idx } => {
            if let Some(spec) = inline_asms.and_then(|s| s.get(spec_idx as usize)) {
                if spec.options.nomem && spec.options.pure {
                    return (false, false);
                }
                if spec.options.nomem {
                    return (true, false);
                }
            }
            (true, true)
        }
        _ => (false, false),
    }
}

/// Collects output VRegs written by `InlineAsm { spec_idx }`.
pub(super) fn inline_asm_out_vregs(
    spec_idx: u32,
    inline_asms: Option<&[MirAsmSpec]>,
) -> Vec<u16> {
    let mut out = Vec::new();
    if let Some(spec) = inline_asms.and_then(|s| s.get(spec_idx as usize)) {
        for op in &spec.operands {
            if matches!(op.dir, AsmDir::Out | AsmDir::InOut | AsmDir::LateOut) {
                out.push(op.vreg);
            }
        }
    }
    out
}

pub(super) fn inline_asm_in_vregs(spec_idx: u32, inline_asms: Option<&[MirAsmSpec]>) -> Vec<u16> {
    let mut out = Vec::new();
    if let Some(spec) = inline_asms.and_then(|s| s.get(spec_idx as usize)) {
        for op in &spec.operands {
            if matches!(op.dir, AsmDir::In | AsmDir::InOut) {
                out.push(op.vreg);
            }
        }
    }
    out
}

pub(super) fn find_max_vreg(mir: &[MirInst], call_args_pool: &[CallArgEntry]) -> u16 {
    let mut max_r = 0u16;
    for &inst in mir {
        match inst {
            MirInst::LoadImm { dst, .. }
            | MirInst::LoadParam { dst, .. }
            | MirInst::LoadByteSlice { dst, .. }
            | MirInst::SysCall { dst, .. } => max_r = max_r.max(dst),
            MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                max_r = max_r.max(dst).max(src);
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                max_r = max_r.max(dst).max(cond_reg).max(true_val).max(false_val);
            }
            MirInst::SliceLoadByte { dst, slice, index } => {
                max_r = max_r.max(dst).max(slice).max(index);
            }
            MirInst::BinOp { dst, lhs, rhs, .. } => {
                max_r = max_r.max(dst).max(lhs).max(rhs);
            }
            MirInst::StackLoad { dst, index_reg, .. } => max_r = max_r.max(dst).max(index_reg),
            MirInst::StackStore { index_reg, src, .. } => max_r = max_r.max(index_reg).max(src),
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
                max_r = max_r.max(dst);
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if entry.is_vreg() {
                        max_r = max_r.max(entry.reg_or_slot);
                    }
                }
            }
            MirInst::PrintInt { src, .. }
            | MirInst::Ret { src }
            | MirInst::JumpIfZero { cond_reg: src, .. } => max_r = max_r.max(src),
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
                | MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                    max_r = max_r.max(index_reg);
                }
                MirPtrOp::LoadFromPtrBytes { dst, .. }
                | MirPtrOp::LoadFloatFromPtr { dst, .. }
                | MirPtrOp::StackLoadBytes { dst, .. }
                | MirPtrOp::PtrToInt { dst, .. } => {
                    max_r = max_r.max(dst);
                }
                MirPtrOp::StoreToPtrBytes { src, .. }
                | MirPtrOp::StoreFloatToPtr { src, .. }
                | MirPtrOp::StackStoreBytes { src, .. }
                | MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                    max_r = max_r.max(src);
                }
                _ => {}
            },
            MirInst::VecOp(vop) => match vop {
                MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                    max_r = max_r.max(val_reg);
                }
                MirVecOp::Get { dst, index_reg, .. }
                | MirVecOp::GetUnchecked { dst, index_reg, .. }
                | MirVecOp::GetSlotField { dst, index_reg, .. }
                | MirVecOp::GetByte { dst, index_reg, .. } => {
                    max_r = max_r.max(dst).max(index_reg);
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
                } => max_r = max_r.max(index_reg).max(val_reg),
                MirVecOp::GetSlots { index_reg, .. }
                | MirVecOp::SetSlots { index_reg, .. } => max_r = max_r.max(index_reg),
                MirVecOp::Init { .. }
                | MirVecOp::InitStaticStr { .. }
                | MirVecOp::PopOption { .. }
                | MirVecOp::PushSlots { .. }
                | MirVecOp::PrintDynStr { .. }
                | MirVecOp::AllocZero { .. }
                | MirVecOp::Free { .. } => {}
            },
            MirInst::FloatOp(fop) => max_r = max_r.max(float_op_max_vreg(fop)),
            other => max_r = max_r.max(wave_a3_max_vreg(other)),
        }
    }
    max_r
}

pub(super) fn inst_defined_vregs(
    inst: MirInst,
    inline_asms: Option<&[MirAsmSpec]>,
) -> Vec<u16> {
    let mut out = Vec::with_capacity(2);
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. }
        | MirInst::SliceLen { dst, .. }
        | MirInst::SliceLoadByte { dst, .. }
        | MirInst::MoveReg { dst, .. }
        | MirInst::Select { dst, .. }
        | MirInst::BinOp { dst, .. }
        | MirInst::StackLoad { dst, .. }
        | MirInst::Call { dst, .. }
        | MirInst::CallIndirect { dst, .. }
        | MirInst::CallExtern { dst, .. }
        | MirInst::SysCall { dst, .. } => out.push(dst),
        MirInst::PtrOp(pop) => match pop {
            MirPtrOp::LoadFromPtrBytes { dst, .. }
            | MirPtrOp::LoadFloatFromPtr { dst, .. }
            | MirPtrOp::StackLoadBytes { dst, .. }
            | MirPtrOp::PtrToInt { dst, .. } => out.push(dst),
            _ => {}
        },
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Get { dst, .. }
            | MirVecOp::GetUnchecked { dst, .. }
            | MirVecOp::GetSlotField { dst, .. }
            | MirVecOp::GetByte { dst, .. } => out.push(dst),
            _ => {}
        },
        MirInst::FloatOp(fop) => {
            if let Some(dst) = float_op_dst(fop) {
                out.push(dst);
            }
        }
        MirInst::InlineAsm { spec_idx } => {
            out.extend(inline_asm_out_vregs(spec_idx, inline_asms));
        }
        other => {
            for d in wave_a3_defs_uses(other).0.into_iter().flatten() {
                out.push(d);
            }
        }
    }
    out
}

/// Visits every GP/FP vreg read by `inst`.
pub(super) fn visit_inst_uses(
    inst: MirInst,
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    mut f: impl FnMut(u16),
) {
    match inst {
        MirInst::MoveReg { src, .. }
        | MirInst::SliceLen { src, .. }
        | MirInst::PrintInt { src, .. }
        | MirInst::Ret { src }
        | MirInst::JumpIfZero { cond_reg: src, .. } => f(src),
        MirInst::Select {
            cond_reg,
            true_val,
            false_val,
            ..
        } => {
            f(cond_reg);
            f(true_val);
            f(false_val);
        }
        MirInst::SliceLoadByte { slice, index, .. } => {
            f(slice);
            f(index);
        }
        MirInst::BinOp { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        MirInst::StackLoad {
            index_reg,
            has_index: true,
            ..
        } => f(index_reg),
        MirInst::StackStore {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                f(index_reg);
            }
            f(src);
        }
        MirInst::Call {
            arg_start,
            arg_count,
            ..
        }
        | MirInst::CallIndirect {
            arg_start,
            arg_count,
            ..
        }
        | MirInst::CallExtern {
            arg_start,
            arg_count,
            ..
        } => {
            for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                if entry.is_vreg() {
                    f(entry.reg_or_slot);
                }
            }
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
            | MirPtrOp::AddrOfVecElem { index_reg, .. } => f(index_reg),
            MirPtrOp::StoreToPtrBytes { src, .. }
            | MirPtrOp::StoreFloatToPtr { src, .. }
            | MirPtrOp::StackStoreBytes { src, .. }
            | MirPtrOp::PtrFromInt { addr_reg: src, .. } => f(src),
            _ => {}
        },
        MirInst::SysCall { op, .. } => match op {
            SysIntrinsic::FsReadByte { index_reg, .. } => f(index_reg),
            SysIntrinsic::OsAllocPage { size_reg } => f(size_reg),
            SysIntrinsic::CliArgAt { idx_reg, .. } => f(idx_reg),
            _ => {}
        },
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                f(val_reg)
            }
            MirVecOp::Get { index_reg, .. }
            | MirVecOp::GetUnchecked { index_reg, .. }
            | MirVecOp::GetSlotField { index_reg, .. }
            | MirVecOp::GetByte { index_reg, .. }
            | MirVecOp::GetSlots { index_reg, .. }
            | MirVecOp::SetSlots { index_reg, .. } => f(index_reg),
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
                f(index_reg);
                f(val_reg);
            }
            _ => {}
        },
        MirInst::FloatOp(fop) => {
            let (u1, u2) = float_op_uses(fop);
            if let Some(r1) = u1 {
                f(r1);
            }
            if let Some(r2) = u2 {
                f(r2);
            }
        }
        MirInst::InlineAsm { spec_idx } => {
            for u in inline_asm_in_vregs(spec_idx, inline_asms) {
                f(u);
            }
        }
        MirInst::StdRt { op, dst, a, b, c } => {
            op.visit_vregs(dst, a, b, c, |r, is_def| {
                if !is_def {
                    f(r);
                }
            });
        }
        other => {
            for u in wave_a3_defs_uses(other).1.into_iter().flatten() {
                f(u);
            }
        }
    }
}

pub(super) fn compute_live_out(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
) -> Vec<RegBitSet> {
    let n = mir.len();
    if n == 0 {
        return Vec::new();
    }
    let mut max_lbl = 0u16;
    for &inst in mir {
        match inst {
            MirInst::Label(l) | MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                max_lbl = max_lbl.max(l);
            }
            _ => {}
        }
    }
    let mut lbl_idx = vec![usize::MAX; max_lbl as usize + 1];
    for (i, &inst) in mir.iter().enumerate() {
        if let MirInst::Label(l) = inst {
            lbl_idx[l as usize] = i;
        }
    }
    let word_len = (find_max_vreg(mir, call_args_pool) as usize / 64) + 1;
    let mut live_in = vec![RegBitSet::new(word_len); n];
    let mut live_out = vec![RegBitSet::new(word_len); n];
    let mut om = RegBitSet::new(word_len);
    let mut im = RegBitSet::new(word_len);

    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            om.clear();
            match mir[i] {
                MirInst::Ret { .. } => {}
                MirInst::Jump(l) => {
                    let t = lbl_idx[l as usize];
                    if t != usize::MAX {
                        om.or_from(&live_in[t]);
                    }
                }
                MirInst::JumpIfZero { target_label, .. } => {
                    let t = lbl_idx[target_label as usize];
                    if t != usize::MAX {
                        om.or_from(&live_in[t]);
                    }
                    if i + 1 < n {
                        om.or_from(&live_in[i + 1]);
                    }
                }
                _ => {
                    if i + 1 < n {
                        om.or_from(&live_in[i + 1]);
                    }
                }
            }

            im.words.copy_from_slice(&om.words);
            for d in inst_defined_vregs(mir[i], inline_asms) {
                im.remove(d);
            }
            visit_inst_uses(mir[i], inline_asms, call_args_pool, |u| im.insert(u));

            if om != live_out[i] || im != live_in[i] {
                live_out[i].words.copy_from_slice(&om.words);
                live_in[i].words.copy_from_slice(&im.words);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live_out
}
