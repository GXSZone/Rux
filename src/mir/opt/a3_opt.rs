//! Wave A3 MIR optimizer support: 64-bit/atomic/inline-asm copy resolution,
//! memory-barrier classification, and vreg scanning/remapping helpers.

use crate::core::cold_meta::AsmDir;
use crate::mir::{MirAsmSpec, MirAtomicOp, MirInst};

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
            } => (
                [Some(dst_old), Some(dst_ok)],
                [Some(expected_reg), Some(new_reg)],
            ),
            MirAtomicOp::Fence { .. } => ([None, None], [None, None]),
        },
        MirInst::InlineAsm { .. } => ([None, None], [None, None]),
        _ => ([None, None], [None, None]),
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
        other => other,
    }
}

/// Returns `(clear_consts_copies, clear_mem_slots)` for Wave A3 barrier instructions.
pub(super) fn wave_a3_barrier_flags(
    inst: MirInst,
    inline_asms: Option<&[MirAsmSpec]>,
) -> (bool, bool) {
    match inst {
        MirInst::StackStore64 { .. } | MirInst::AtomicOp(_) => (false, true),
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
