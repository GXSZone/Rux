//! NEON (`v0.4s`) codegen and peepholes for `MirSimdOp` on `AArch64`.

use crate::mir::regalloc::RegAllocPlan;
use crate::mir::MirSimdOp;

/// Emits AArch64 NEON machine code for `MirInst::SimdOp`.
pub(in crate::isa::aarch64) fn emit_simd_op(
    _code: &mut Vec<u8>,
    _plan: &RegAllocPlan,
    _pool: &[(u8, bool)],
    _spill_word_base: usize,
    _agg_word_base: usize,
    _sop: MirSimdOp,
) {
}
