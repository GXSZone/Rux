//! Control-Flow Graph (CFG) construction and instruction def/use/effect classification
//! for the Wave D1 SSA middle-end.

use crate::core::BinaryOp;
use crate::mir::{
    BitIntrinsicKind, MirAtomicOp, MirFloatOp, MirInst, MirIntrinsicOp, MirPtrOp, MirVecOp,
    SysIntrinsic,
};
use std::collections::HashMap;

/// Dense zero-based basic-block index inside a CFG.
pub type BlockId = usize;

/// Control-flow terminator deduced at the end of a MIR basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTerminator {
    Fallthrough { next: BlockId },
    Jump { target: BlockId },
    BranchIfZero { cond_reg: u16, zero_target: BlockId, fallthrough: BlockId },
    Return,
}

/// Contiguous slice `inst_start..inst_end` of [`MirInst`] forming one basic block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirBasicBlock {
    pub(super) id: BlockId,
    pub(super) entry_label: Option<u16>,
    pub(super) inst_start: usize,
    pub(super) inst_end: usize,
    pub(super) preds: Vec<BlockId>,
    pub(super) succs: Vec<BlockId>,
    pub(super) terminator: MirTerminator,
}

impl MirBasicBlock {
    pub fn id(&self) -> BlockId { self.id }
    pub fn entry_label(&self) -> Option<u16> { self.entry_label }
    pub fn inst_range(&self) -> std::ops::Range<usize> { self.inst_start..self.inst_end }
    pub fn preds(&self) -> &[BlockId] { &self.preds }
    pub fn succs(&self) -> &[BlockId] { &self.succs }
    pub fn terminator(&self) -> MirTerminator { self.terminator }
}

/// Pure structural CFG partitioned from a flat slice of [`MirInst`].
#[derive(Debug, Clone)]
pub(super) struct CfgGraph {
    pub(super) blocks: Vec<MirBasicBlock>,
}

impl CfgGraph {
    pub(super) fn build(insts: &[MirInst]) -> Self {
        if insts.is_empty() {
            return Self { blocks: Vec::new() };
        }
        let mut starts = vec![false; insts.len()];
        starts[0] = true;
        for (idx, &inst) in insts.iter().enumerate() {
            if matches!(inst, MirInst::Label(_)) {
                starts[idx] = true;
            }
            if matches!(
                inst,
                MirInst::Jump(_) | MirInst::JumpIfZero { .. } | MirInst::Ret { .. }
            ) && idx + 1 < insts.len()
            {
                starts[idx + 1] = true;
            }
        }
        let mut ranges = Vec::new();
        let mut cur = 0usize;
        for idx in 1..insts.len() {
            if starts[idx] {
                ranges.push((cur, idx));
                cur = idx;
            }
        }
        ranges.push((cur, insts.len()));

        let mut lbl_map: HashMap<u16, BlockId> = HashMap::new();
        for (bb_id, &(s, _)) in ranges.iter().enumerate() {
            if let MirInst::Label(lbl) = insts[s] {
                lbl_map.insert(lbl, bb_id);
            }
        }
        let n = ranges.len();
        let mut blocks: Vec<MirBasicBlock> = ranges
            .iter()
            .enumerate()
            .map(|(id, &(inst_start, inst_end))| {
                let entry_label = match insts[inst_start] {
                    MirInst::Label(l) => Some(l),
                    _ => None,
                };
                let fall = (id + 1 < n).then_some(id + 1);
                let (terminator, succs) = match insts[inst_end - 1] {
                    MirInst::Jump(l) => lbl_map
                        .get(&l)
                        .copied()
                        .map_or((MirTerminator::Return, Vec::new()), |t| {
                            (MirTerminator::Jump { target: t }, vec![t])
                        }),
                    MirInst::JumpIfZero {
                        cond_reg,
                        target_label,
                    } => match (lbl_map.get(&target_label).copied(), fall) {
                        (Some(z), Some(f)) if z != f => (
                            MirTerminator::BranchIfZero {
                                cond_reg,
                                zero_target: z,
                                fallthrough: f,
                            },
                            vec![z, f],
                        ),
                        (Some(z), _) => (MirTerminator::Jump { target: z }, vec![z]),
                        (None, Some(f)) => (MirTerminator::Fallthrough { next: f }, vec![f]),
                        (None, None) => (MirTerminator::Return, Vec::new()),
                    },
                    MirInst::Ret { .. } => (MirTerminator::Return, Vec::new()),
                    _ => fall.map_or((MirTerminator::Return, Vec::new()), |next| {
                        (MirTerminator::Fallthrough { next }, vec![next])
                    }),
                };
                MirBasicBlock {
                    id,
                    entry_label,
                    inst_start,
                    inst_end,
                    preds: Vec::new(),
                    succs,
                    terminator,
                }
            })
            .collect();

        for bb in 0..n {
            for s in blocks[bb].succs.clone() {
                blocks[s].preds.push(bb);
            }
        }
        Self { blocks }
    }
}

/// Memory and control side-effect summary for an instruction inside SSA passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemEffect {
    None,
    ReadSlot(u16),
    WriteSlot(u16),
    WriteSlotRange(u16, u16),
    ReadVec(u16),
    WriteVec(u16),
    OpaqueMem,
    CallOrBarrier,
}

/// Returns true when `mir` contains instructions with out-of-band vreg pools that are
/// invisible to `optimize_ssa` (`InlineAsm` or `Call*` with `arg_count > 0`).
pub(super) fn has_opaque_vreg_pools(mir: &[MirInst]) -> bool {
    mir.iter().any(|&inst| {
        matches!(inst, MirInst::InlineAsm { .. })
            || matches!(
                inst,
                MirInst::Call { arg_count, .. }
                    | MirInst::CallIndirect { arg_count, .. }
                    | MirInst::CallExtern { arg_count, .. }
                    if arg_count > 0
            )
    })
}

/// Visits every GP/FP vreg defined or used by `inst`: `f(vreg, is_def)`.
pub(super) fn visit_inst_vregs(inst: MirInst, mut f: impl FnMut(u16, bool)) {
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. }
        | MirInst::LoadImm64 { dst, .. }
        | MirInst::LoadParam64 { dst, .. } => f(dst, true),
        MirInst::MoveReg { dst, src }
        | MirInst::SliceLen { dst, src }
        | MirInst::IntCvt { dst, src, .. } => {
            f(src, false);
            f(dst, true);
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            f(slice, false);
            f(index, false);
            f(dst, true);
        }
        MirInst::Select {
            dst,
            cond_reg,
            true_val,
            false_val,
        } => {
            f(cond_reg, false);
            f(true_val, false);
            f(false_val, false);
            f(dst, true);
        }
        MirInst::BinOp { dst, lhs, rhs, .. } | MirInst::BinOp64 { dst, lhs, rhs, .. } => {
            f(lhs, false);
            f(rhs, false);
            f(dst, true);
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
                f(index_reg, false);
            }
            f(dst, true);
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
                f(index_reg, false);
            }
            f(src, false);
        }
        MirInst::Call { dst, .. }
        | MirInst::CallIndirect { dst, .. }
        | MirInst::CallExtern { dst, .. } => f(dst, true),
        MirInst::PrintInt { src, .. }
        | MirInst::PrintInt64 { src, .. }
        | MirInst::JumpIfZero { cond_reg: src, .. }
        | MirInst::Ret { src } => f(src, false),
        MirInst::SysCall { dst, op } => {
            match op {
                SysIntrinsic::FsReadByte { index_reg, .. } => f(index_reg, false),
                SysIntrinsic::OsAllocPage { size_reg } => f(size_reg, false),
                SysIntrinsic::CliArgAt { idx_reg, .. } => f(idx_reg, false),
                _ => {}
            }
            f(dst, true);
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
            | MirPtrOp::AddrOfVecElem { index_reg, .. } => f(index_reg, false),
            MirPtrOp::LoadFromPtrBytes { dst, .. }
            | MirPtrOp::LoadFloatFromPtr { dst, .. }
            | MirPtrOp::StackLoadBytes { dst, .. }
            | MirPtrOp::PtrToInt { dst, .. } => f(dst, true),
            MirPtrOp::StoreToPtrBytes { src, .. }
            | MirPtrOp::StoreFloatToPtr { src, .. }
            | MirPtrOp::StackStoreBytes { src, .. }
            | MirPtrOp::PtrFromInt { addr_reg: src, .. } => f(src, false),
            _ => {}
        },
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                f(val_reg, false)
            }
            MirVecOp::Get { dst, index_reg, .. }
            | MirVecOp::GetUnchecked { dst, index_reg, .. }
            | MirVecOp::GetSlotField { dst, index_reg, .. }
            | MirVecOp::GetByte { dst, index_reg, .. } => {
                f(index_reg, false);
                f(dst, true);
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
                f(index_reg, false);
                f(val_reg, false);
            }
            MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                f(index_reg, false)
            }
            _ => {}
        },
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => f(dst, true),
            MirFloatOp::Bin { dst, lhs, rhs, .. } | MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
                f(lhs, false);
                f(rhs, false);
                f(dst, true);
            }
            MirFloatOp::Neg { dst, src, .. } | MirFloatOp::Cvt { dst, src, .. } => {
                f(src, false);
                f(dst, true);
            }
            MirFloatOp::StackLoad {
                dst,
                index_reg,
                has_index,
                ..
            } => {
                if has_index {
                    f(index_reg, false);
                }
                f(dst, true);
            }
            MirFloatOp::StackStore {
                index_reg,
                has_index,
                src,
                ..
            } => {
                if has_index {
                    f(index_reg, false);
                }
                f(src, false);
            }
            MirFloatOp::Print { src, .. } => f(src, false),
        },
        MirInst::SimdOp(sop) => sop.visit_vregs(f),
        MirInst::AtomicOp(aop) => match aop {
            MirAtomicOp::Load { dst, .. } => f(dst, true),
            MirAtomicOp::Store { val_reg, .. } => f(val_reg, false),
            MirAtomicOp::Swap { dst, val_reg, .. }
            | MirAtomicOp::Rmw {
                dst_old: dst,
                val_reg,
                ..
            } => {
                f(val_reg, false);
                f(dst, true);
            }
            MirAtomicOp::Cas {
                dst_old,
                dst_ok,
                expected_reg,
                new_reg,
                ..
            } => {
                f(expected_reg, false);
                f(new_reg, false);
                f(dst_old, true);
                f(dst_ok, true);
            }
            MirAtomicOp::Fence { .. } => {}
        },
        MirInst::Intrinsic(iop) => iop.visit_vregs(f),
        MirInst::StdRt { op, dst, a, b, c } => op.visit_vregs(dst, a, b, c, f),
        MirInst::FnAddr { .. }
        | MirInst::VTableAddr { .. }
        | MirInst::VTableLoadMethod { .. }
        | MirInst::InlineAsm { .. }
        | MirInst::PrintStr { .. }
        | MirInst::Label(_)
        | MirInst::Jump(_) => {}
    }
}

/// Rewrites use and optionally def virtual registers of `inst`.
pub(super) fn rewrite_inst_vregs(
    inst: MirInst,
    mut map_use: impl FnMut(u16) -> u16,
    mut map_def: impl FnMut(u16) -> u16,
) -> MirInst {
    match inst {
        MirInst::LoadImm { dst, imm } => MirInst::LoadImm { dst: map_def(dst), imm },
        MirInst::LoadParam { dst, param_idx } => MirInst::LoadParam { dst: map_def(dst), param_idx },
        MirInst::LoadByteSlice { dst, str_idx } => MirInst::LoadByteSlice { dst: map_def(dst), str_idx },
        MirInst::LoadImm64 { dst, lo, hi } => MirInst::LoadImm64 { dst: map_def(dst), lo, hi },
        MirInst::LoadParam64 { dst, param_idx } => MirInst::LoadParam64 { dst: map_def(dst), param_idx },
        MirInst::MoveReg { dst, src } => {
            let ns = map_use(src);
            MirInst::MoveReg { dst: map_def(dst), src: ns }
        }
        MirInst::SliceLen { dst, src } => {
            let ns = map_use(src);
            MirInst::SliceLen { dst: map_def(dst), src: ns }
        }
        MirInst::IntCvt { dst, src, src_bits, dst_bits, signed } => {
            let ns = map_use(src);
            MirInst::IntCvt { dst: map_def(dst), src: ns, src_bits, dst_bits, signed }
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            let (ns, ni) = (map_use(slice), map_use(index));
            MirInst::SliceLoadByte { dst: map_def(dst), slice: ns, index: ni }
        }
        MirInst::Select { dst, cond_reg, true_val, false_val } => {
            let (nc, nt, nf) = (map_use(cond_reg), map_use(true_val), map_use(false_val));
            MirInst::Select { dst: map_def(dst), cond_reg: nc, true_val: nt, false_val: nf }
        }
        MirInst::BinOp { op, dst, lhs, rhs } => {
            let (nl, nr) = (map_use(lhs), map_use(rhs));
            MirInst::BinOp { op, dst: map_def(dst), lhs: nl, rhs: nr }
        }
        MirInst::BinOp64 { op, dst, lhs, rhs } => {
            let (nl, nr) = (map_use(lhs), map_use(rhs));
            MirInst::BinOp64 { op, dst: map_def(dst), lhs: nl, rhs: nr }
        }
        MirInst::StackLoad { dst, base_slot, index_reg, has_index } => {
            let ni = if has_index { map_use(index_reg) } else { index_reg };
            MirInst::StackLoad { dst: map_def(dst), base_slot, index_reg: ni, has_index }
        }
        MirInst::StackLoad64 { dst, base_slot, index_reg, has_index } => {
            let ni = if has_index { map_use(index_reg) } else { index_reg };
            MirInst::StackLoad64 { dst: map_def(dst), base_slot, index_reg: ni, has_index }
        }
        MirInst::StackStore { base_slot, index_reg, has_index, src } => MirInst::StackStore {
            base_slot,
            index_reg: if has_index { map_use(index_reg) } else { index_reg },
            has_index,
            src: map_use(src),
        },
        MirInst::StackStore64 { base_slot, index_reg, has_index, src } => MirInst::StackStore64 {
            base_slot,
            index_reg: if has_index { map_use(index_reg) } else { index_reg },
            has_index,
            src: map_use(src),
        },
        MirInst::Call { dst, callee_idx, arg_start, arg_count, ret_flags } => MirInst::Call {
            dst: map_def(dst), callee_idx, arg_start, arg_count, ret_flags,
        },
        MirInst::CallIndirect { dst, fn_ptr_slot, arg_start, arg_count, ret_flags } => MirInst::CallIndirect {
            dst: map_def(dst), fn_ptr_slot, arg_start, arg_count, ret_flags,
        },
        MirInst::CallExtern { dst, ext_idx, arg_start, arg_count, ret_flags } => MirInst::CallExtern {
            dst: map_def(dst), ext_idx, arg_start, arg_count, ret_flags,
        },
        MirInst::PrintInt { src, newline } => MirInst::PrintInt { src: map_use(src), newline },
        MirInst::PrintInt64 { src, signed, newline } => {
            MirInst::PrintInt64 { src: map_use(src), signed, newline }
        }
        MirInst::JumpIfZero { cond_reg, target_label } => {
            MirInst::JumpIfZero { cond_reg: map_use(cond_reg), target_label }
        }
        MirInst::Ret { src } => MirInst::Ret { src: map_use(src) },
        MirInst::SysCall { dst, mut op } => {
            match &mut op {
                SysIntrinsic::FsReadByte { index_reg, .. } => *index_reg = map_use(*index_reg),
                SysIntrinsic::OsAllocPage { size_reg } => *size_reg = map_use(*size_reg),
                SysIntrinsic::CliArgAt { idx_reg, .. } => *idx_reg = map_use(*idx_reg),
                _ => {}
            }
            MirInst::SysCall { dst: map_def(dst), op }
        }
        MirInst::PtrOp(mut pop) => {
            match &mut pop {
                MirPtrOp::AddrOfSlot { index_reg, has_index: true, .. }
                | MirPtrOp::OffsetPtr { index_reg, has_index: true, .. }
                | MirPtrOp::OffsetBytes { index_reg, has_index: true, .. }
                | MirPtrOp::AddrOfVecElem { index_reg, .. } => *index_reg = map_use(*index_reg),
                MirPtrOp::LoadFromPtrBytes { dst, .. }
                | MirPtrOp::LoadFloatFromPtr { dst, .. }
                | MirPtrOp::StackLoadBytes { dst, .. }
                | MirPtrOp::PtrToInt { dst, .. } => *dst = map_def(*dst),
                MirPtrOp::StoreToPtrBytes { src, .. }
                | MirPtrOp::StoreFloatToPtr { src, .. }
                | MirPtrOp::StackStoreBytes { src, .. }
                | MirPtrOp::PtrFromInt { addr_reg: src, .. } => *src = map_use(*src),
                _ => {}
            }
            MirInst::PtrOp(pop)
        }
        MirInst::VecOp(mut vop) => {
            match &mut vop {
                MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                    *val_reg = map_use(*val_reg);
                }
                MirVecOp::Get { dst, index_reg, .. }
                | MirVecOp::GetUnchecked { dst, index_reg, .. }
                | MirVecOp::GetSlotField { dst, index_reg, .. }
                | MirVecOp::GetByte { dst, index_reg, .. } => {
                    *index_reg = map_use(*index_reg);
                    *dst = map_def(*dst);
                }
                MirVecOp::Set { index_reg, val_reg, .. }
                | MirVecOp::SetUnchecked { index_reg, val_reg, .. }
                | MirVecOp::SetSlotField { index_reg, src: val_reg, .. } => {
                    *index_reg = map_use(*index_reg);
                    *val_reg = map_use(*val_reg);
                }
                MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                    *index_reg = map_use(*index_reg);
                }
                _ => {}
            }
            MirInst::VecOp(vop)
        }
        MirInst::FloatOp(mut fop) => {
            match &mut fop {
                MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => {
                    *dst = map_def(*dst);
                }
                MirFloatOp::Bin { dst, lhs, rhs, .. } | MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
                    *lhs = map_use(*lhs);
                    *rhs = map_use(*rhs);
                    *dst = map_def(*dst);
                }
                MirFloatOp::Neg { dst, src, .. } | MirFloatOp::Cvt { dst, src, .. } => {
                    *src = map_use(*src);
                    *dst = map_def(*dst);
                }
                MirFloatOp::StackLoad { dst, index_reg, has_index, .. } => {
                    if *has_index {
                        *index_reg = map_use(*index_reg);
                    }
                    *dst = map_def(*dst);
                }
                MirFloatOp::StackStore { index_reg, has_index, src, .. } => {
                    if *has_index {
                        *index_reg = map_use(*index_reg);
                    }
                    *src = map_use(*src);
                }
                MirFloatOp::Print { src, .. } => *src = map_use(*src),
            }
            MirInst::FloatOp(fop)
        }
        MirInst::SimdOp(mut sop) => {
            if matches!(
                sop.kind,
                crate::mir::MirSimdKind::Sum4I32 | crate::mir::MirSimdKind::Sum4F32
            ) {
                sop.dst = map_def(sop.dst);
            } else {
                sop.rewrite_vregs(false, &mut map_use);
            }
            MirInst::SimdOp(sop)
        }
        MirInst::AtomicOp(mut aop) => {
            match &mut aop {
                MirAtomicOp::Load { dst, .. } => *dst = map_def(*dst),
                MirAtomicOp::Store { val_reg, .. } => *val_reg = map_use(*val_reg),
                MirAtomicOp::Swap { dst, val_reg, .. }
                | MirAtomicOp::Rmw { dst_old: dst, val_reg, .. } => {
                    *val_reg = map_use(*val_reg);
                    *dst = map_def(*dst);
                }
                MirAtomicOp::Cas { dst_old, dst_ok, expected_reg, new_reg, .. } => {
                    *expected_reg = map_use(*expected_reg);
                    *new_reg = map_use(*new_reg);
                    *dst_old = map_def(*dst_old);
                    *dst_ok = map_def(*dst_ok);
                }
                MirAtomicOp::Fence { .. } => {}
            }
            MirInst::AtomicOp(aop)
        }
        MirInst::Intrinsic(mut iop) => {
            let (u0, u1) = match iop {
                MirIntrinsicOp::MemCopy { count_reg, .. } => (Some(map_use(count_reg)), None),
                MirIntrinsicOp::MemWriteBytes { byte_reg, count_reg, .. } => {
                    (Some(map_use(byte_reg)), Some(map_use(count_reg)))
                }
                MirIntrinsicOp::BitOp { op, src, shift_reg, .. } => (
                    Some(map_use(src)),
                    matches!(op, BitIntrinsicKind::Rol | BitIntrinsicKind::Ror)
                        .then(|| map_use(shift_reg)),
                ),
                MirIntrinsicOp::BlackBox { src, .. } => (Some(map_use(src)), None),
                MirIntrinsicOp::Abort => (None, None),
            };
            match &mut iop {
                MirIntrinsicOp::MemCopy { count_reg, .. } => *count_reg = u0.unwrap(),
                MirIntrinsicOp::MemWriteBytes { byte_reg, count_reg, .. } => {
                    *byte_reg = u0.unwrap();
                    *count_reg = u1.unwrap();
                }
                MirIntrinsicOp::BitOp { op, dst, src, shift_reg, .. } => {
                    *src = u0.unwrap();
                    if matches!(op, BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) {
                        *shift_reg = u1.unwrap();
                    }
                    *dst = map_def(*dst);
                }
                MirIntrinsicOp::BlackBox { dst, src, .. } => {
                    *src = u0.unwrap();
                    *dst = map_def(*dst);
                }
                MirIntrinsicOp::Abort => {}
            }
            MirInst::Intrinsic(iop)
        }
        MirInst::StdRt { op, mut dst, mut a, mut b, mut c } => {
            op.rewrite_vregs(&mut dst, &mut a, &mut b, &mut c, false, &mut map_use);
            if op.has_dst() && dst != u16::MAX {
                dst = map_def(dst);
            }
            MirInst::StdRt { op, dst, a, b, c }
        }
        other => other,
    }
}

/// Returns `true` when `inst` is a pure scalar operation safe for speculative hoisting/GVN.
pub(super) fn is_pure_speculative_inst(inst: MirInst) -> bool {
    match inst {
        MirInst::LoadImm { .. }
        | MirInst::LoadByteSlice { .. }
        | MirInst::SliceLen { .. }
        | MirInst::MoveReg { .. }
        | MirInst::Select { .. }
        | MirInst::LoadImm64 { .. }
        | MirInst::IntCvt { .. } => true,
        MirInst::BinOp { op, .. } | MirInst::BinOp64 { op, .. } => {
            !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem)
        }
        MirInst::FloatOp(fop) => matches!(
            fop,
            MirFloatOp::LoadConst { .. }
                | MirFloatOp::Bin { op: crate::mir::FloatBinOp::Add | crate::mir::FloatBinOp::Sub | crate::mir::FloatBinOp::Mul, .. }
                | MirFloatOp::Cmp { .. }
                | MirFloatOp::Neg { .. }
                | MirFloatOp::Cvt { .. }
        ),
        _ => false,
    }
}

/// Classifies memory effects of `inst` for SSA GVN and LICM alias safety.
pub(super) fn classify_mem_effect(inst: MirInst) -> MemEffect {
    match inst {
        MirInst::Call { .. }
        | MirInst::CallIndirect { .. }
        | MirInst::CallExtern { .. }
        | MirInst::SysCall { .. }
        | MirInst::InlineAsm { .. }
        | MirInst::AtomicOp(_)
        | MirInst::StdRt { .. }
        | MirInst::Intrinsic(
            MirIntrinsicOp::MemCopy { .. }
                | MirIntrinsicOp::MemWriteBytes { .. }
                | MirIntrinsicOp::Abort,
        )
        | MirInst::PrintInt { .. }
        | MirInst::PrintInt64 { .. }
        | MirInst::PrintStr { .. }
        | MirInst::FloatOp(MirFloatOp::Print { .. })
        | MirInst::SimdOp(_) => MemEffect::CallOrBarrier,
        MirInst::StackLoad { base_slot, has_index: false, .. } => MemEffect::ReadSlot(base_slot),
        MirInst::StackStore { base_slot, has_index: false, .. } => MemEffect::WriteSlot(base_slot),
        MirInst::StackStore64 { base_slot, has_index: false, .. } => {
            MemEffect::WriteSlotRange(base_slot, 2)
        }
        MirInst::FloatOp(MirFloatOp::StackStore { base_slot, has_index: false, is_f64, .. }) => {
            MemEffect::WriteSlotRange(base_slot, if is_f64 { 2 } else { 1 })
        }
        MirInst::StackLoad { has_index: true, .. }
        | MirInst::StackStore { has_index: true, .. }
        | MirInst::StackLoad64 { .. }
        | MirInst::StackStore64 { has_index: true, .. }
        | MirInst::FloatOp(MirFloatOp::StackLoad { .. } | MirFloatOp::StackStore { has_index: true, .. })
        | MirInst::PtrOp(_) => MemEffect::OpaqueMem,
        MirInst::FnAddr { dst_slot, .. }
        | MirInst::VTableAddr { dst_slot, .. }
        | MirInst::VTableLoadMethod { dst_fn_slot: dst_slot, .. } => {
            MemEffect::WriteSlotRange(dst_slot, 2)
        }
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Get { base_slot, .. }
            | MirVecOp::GetUnchecked { base_slot, .. }
            | MirVecOp::GetSlotField { base_slot, .. }
            | MirVecOp::GetByte { base_slot, .. } => MemEffect::ReadVec(base_slot),
            MirVecOp::Set { base_slot, .. }
            | MirVecOp::SetUnchecked { base_slot, .. }
            | MirVecOp::SetSlotField { base_slot, .. }
            | MirVecOp::Init { base_slot }
            | MirVecOp::InitStaticStr { base_slot, .. }
            | MirVecOp::Push { base_slot, .. }
            | MirVecOp::PushByte { base_slot, .. }
            | MirVecOp::AllocZero { base_slot, .. }
            | MirVecOp::Free { base_slot, .. } => MemEffect::WriteVec(base_slot),
            MirVecOp::PopOption { .. }
            | MirVecOp::PushSlots { .. }
            | MirVecOp::GetSlots { .. }
            | MirVecOp::SetSlots { .. }
            | MirVecOp::PrintDynStr { .. } => MemEffect::OpaqueMem,
        },
        _ => MemEffect::None,
    }
}
