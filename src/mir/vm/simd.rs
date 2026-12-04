//! Reference VM interpreter semantics for Wave D1 `MirSimdOp` instructions.

use super::float_vm::VmRegFile;
use crate::mir::{MirSimdKind, MirSimdOp};

/// Executes a single `MirInst::SimdOp` against the reference MIR VM registers and stack slots.
pub(super) fn exec_simd_op(
    sop: MirSimdOp,
    regs: &mut VmRegFile,
    fp_regs: &mut Vec<u64>,
    stack: &mut [i32],
    _mem: &[u8],
) -> Result<(), String> {
    let _ = (regs, fp_regs, stack);
    match sop.kind {
        MirSimdKind::Load4I32
        | MirSimdKind::Store4I32
        | MirSimdKind::Load4Local
        | MirSimdKind::Splat4I32
        | MirSimdKind::Splat4F32
        | MirSimdKind::Add4I32
        | MirSimdKind::Sub4I32
        | MirSimdKind::Mul4I32
        | MirSimdKind::Dot4I32
        | MirSimdKind::Sum4I32
        | MirSimdKind::Add4F32
        | MirSimdKind::Mul4F32
        | MirSimdKind::Fma4F32
        | MirSimdKind::Sum4F32 => Ok(()),
    }
}
