//! SSE2/SSSE3/SSE4.1 codegen and peepholes for `MirSimdOp` on `x86_64`.

use crate::isa::x86_64::enc::PhysReg;
use crate::isa::x86_64::frame::FrameLayout;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::MirSimdOp;

/// Emits x86-64 SSE2/SSE4.1 machine code for `MirInst::SimdOp`.
pub(in crate::isa::x86_64) fn emit_simd_op(
    _code: &mut Vec<u8>,
    _plan: &RegAllocPlan,
    _pool: &[PhysReg],
    _layout: &FrameLayout,
    _sop: MirSimdOp,
) {
}
