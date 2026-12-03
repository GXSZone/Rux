//! x86-64 C-ABI lowering for Wave C2 `MirInst::StdRt` runtime intrinsics.

use super::super::enc::{
    emit_call_rel32, load_vreg_wide, store_vreg_wide, PhysReg, EAX, ECX, EDI, EDX, ESI, R8D,
};
use super::super::fp::{emit_sysv_call_restore_xmms, emit_sysv_call_save_xmms, FrameLayout};
use crate::core::AbiKind;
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

/// Emits C-ABI argument marshaling, call relocation, and return capture for `MirInst::StdRt`.
#[allow(clippy::too_many_arguments)]
pub(in crate::isa::x86_64) fn emit_std_rt_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
    op: StdRtOp,
    dst: u16,
    a: u16,
    b: u16,
    c: u16,
) {
    if abi != AbiKind::Win64 && !call_save_xmms.is_empty() {
        emit_sysv_call_save_xmms(code, layout, call_save_xmms);
    }

    let arg_regs: [PhysReg; 3] = match abi {
        AbiKind::Win64 => [ECX, EDX, R8D],
        _ => [EDI, ESI, EDX],
    };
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
            load_vreg_wide(code, plan, pool, layout.cs_bytes, arg_regs[idx], vreg);
        }
    }

    let call_offset = emit_call_rel32(code);
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::UserFn(std_rt_symbol(op).to_string()),
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });

    if abi != AbiKind::Win64 && !call_save_xmms.is_empty() {
        emit_sysv_call_restore_xmms(code, layout, call_save_xmms);
    }

    if let Some(d) = op.dst_vreg(dst) {
        store_vreg_wide(code, plan, pool, layout.cs_bytes, d, EAX);
    }
}
