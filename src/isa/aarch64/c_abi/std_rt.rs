//! AAPCS64 C-ABI lowering for Wave C2 `MirInst::StdRt` runtime intrinsics.

use super::super::enc::{enc_bl, push_inst, read_vreg_into_64, write_vreg_from_64};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::StdRtOp;

/// Returns the canonical linker symbol name for `op`.
#[inline]
pub(crate) const fn std_rt_symbol(op: StdRtOp) -> &'static str {
    match op {
        StdRtOp::Alloc => "__rux_rt_alloc",
        StdRtOp::AllocZeroed => "__rux_rt_alloc_zeroed",
        StdRtOp::Realloc => "__rux_rt_realloc",
        StdRtOp::Dealloc => "__rux_rt_dealloc",
        StdRtOp::TlsGet => "__rux_rt_tls_get",
        StdRtOp::PanicAbort => "__rux_rt_panic_abort",
        StdRtOp::CatchUnwind => "__rux_rt_catch_unwind",
        StdRtOp::UnwindPush => "__rux_rt_unwind_push",
        StdRtOp::UnwindPop => "__rux_rt_unwind_pop",
        StdRtOp::UnwindRaise => "__rux_rt_unwind_raise",
    }
}

/// Emits AAPCS64 argument marshaling (`x0..x2`), `BL` relocation, and `x0` return capture.
#[allow(clippy::too_many_arguments)]
pub(in crate::isa::aarch64) fn emit_std_rt_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    op: StdRtOp,
    dst: u16,
    a: u16,
    b: u16,
    c: u16,
) {
    let arg_vregs: &[u16] = match op {
        StdRtOp::UnwindPop | StdRtOp::UnwindRaise => &[a],
        StdRtOp::Realloc | StdRtOp::Dealloc => &[a, b, c],
        StdRtOp::Alloc
        | StdRtOp::AllocZeroed
        | StdRtOp::TlsGet
        | StdRtOp::PanicAbort
        | StdRtOp::CatchUnwind
        | StdRtOp::UnwindPush => &[a, b],
    };

    for (idx, &vreg) in arg_vregs.iter().enumerate() {
        if vreg != u16::MAX {
            read_vreg_into_64(code, plan, pool, spill_word_base, vreg, idx as u8);
        }
    }

    let call_offset = code.len();
    push_inst(code, enc_bl(0));
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::UserFn(std_rt_symbol(op).to_string()),
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });

    if let Some(d) = op.dst_vreg(dst) {
        write_vreg_from_64(code, plan, pool, spill_word_base, d, 0);
    }
}
