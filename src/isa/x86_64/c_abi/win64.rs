//! Win64 C ABI marshaling, call lowering, and callee parameter/return unpacking for `isa::x86_64`.

use super::super::enc::{
    emit_mov_rr64, load_vreg_wide, store_vreg, store_vreg_wide, PhysReg, EAX, ECX, EDX, R10D, R8D,
    R9D,
};
use super::super::fp::{load_fp_vreg, store_fp_vreg, FrameLayout, XMM0, XMM1, XMM2, XMM3};
use super::{
    align_up_u32, emit_load_arg_fp_into, emit_load_arg_gp_into, emit_load_mem_bytes,
    emit_load_src_ptr, emit_memcpy_regs, emit_mov_gp_xmm, emit_sse_load_base, emit_sse_store_base,
    emit_store_gp32_rsp, emit_store_gp64_rsp, emit_store_mem_bytes, emit_unpack_c_ret, AddrBase,
};
use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::isa::CodeReloc;
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{CallArgEntry, MirInst};

pub(super) const WIN64_POS_REGS: [PhysReg; 4] = [ECX, EDX, R8D, R9D];

#[derive(Clone, Copy)]
pub(super) enum Win64ArgDest {
    GpReg(PhysReg),
    FpReg { xmm: u8, mirror_gp: Option<PhysReg> },
    Stack(usize),
    ByValReg { reg: PhysReg, buf_off: usize, size: u32 },
    ByValStack { stack_slot: usize, buf_off: usize, size: u32 },
    Ignore,
}

#[derive(Clone, Copy)]
pub(super) enum Win64ParamLoc {
    GpReg(PhysReg, u8),
    FpReg(u8, bool),
    StackGp(i32, u8),
    StackFp(i32, bool),
    ByValPtrReg(PhysReg),
    ByValPtrStack(i32),
    Ignore,
}

pub(super) struct Win64CallPlan {
    pub(super) sret_dest: Option<Win64ArgDest>,
    pub(super) arg_dests: Vec<Win64ArgDest>,
    pub(super) arg_classes: Vec<CAbiArgClass>,
    pub(super) total_out_bytes: usize,
}

pub(super) fn plan_win64_call(
    sig: &CAbiSignature,
    sret_present: bool,
    user_args: &[CallArgEntry],
) -> Win64CallPlan {
    let has_sret = sig.has_sret() || sret_present;
    let mut pos = 0usize;
    let sret_dest = if has_sret {
        let d = Win64ArgDest::GpReg(WIN64_POS_REGS[0]);
        pos = 1;
        Some(d)
    } else {
        None
    };

    let mut stack_slots = user_args.len().saturating_add(pos).saturating_sub(4);
    let mut byval_off = 32 + stack_slots * 8;
    let mut arg_dests = Vec::with_capacity(user_args.len());
    let mut arg_classes = Vec::with_capacity(user_args.len());

    for (i, &entry) in user_args.iter().enumerate() {
        let cls = sig
            .params
            .get(i)
            .copied()
            .unwrap_or_else(|| super::infer_variadic_arg_class(entry));
        arg_classes.push(cls);

        let dest = match cls {
            CAbiArgClass::Ignore => Win64ArgDest::Ignore,
            CAbiArgClass::IndirectByVal { size, align } => {
                let a = align_up_u32(align.max(8), 8) as usize;
                byval_off = (byval_off + a - 1) & !(a - 1);
                let cur_buf = byval_off;
                byval_off += align_up_u32(size.max(1), 8) as usize;
                let d = if pos < 4 {
                    Win64ArgDest::ByValReg {
                        reg: WIN64_POS_REGS[pos],
                        buf_off: cur_buf,
                        size,
                    }
                } else {
                    Win64ArgDest::ByValStack {
                        stack_slot: pos - 4,
                        buf_off: cur_buf,
                        size,
                    }
                };
                pos += 1;
                d
            }
            CAbiArgClass::DirectFp { .. } => {
                let d = if pos < 4 {
                    let mirror_gp = if sig.is_variadic {
                        Some(WIN64_POS_REGS[pos])
                    } else {
                        None
                    };
                    Win64ArgDest::FpReg {
                        xmm: pos as u8,
                        mirror_gp,
                    }
                } else {
                    Win64ArgDest::Stack(pos - 4)
                };
                pos += 1;
                d
            }
            CAbiArgClass::DirectGp { .. }
            | CAbiArgClass::PairGp { .. }
            | CAbiArgClass::MixedGpFp { .. }
            | CAbiArgClass::Hfa { .. }
            | CAbiArgClass::IndirectSret { .. } => {
                let d = if pos < 4 {
                    Win64ArgDest::GpReg(WIN64_POS_REGS[pos])
                } else {
                    Win64ArgDest::Stack(pos - 4)
                };
                pos += 1;
                d
            }
        };
        arg_dests.push(dest);
    }

    stack_slots = pos.saturating_sub(4);
    let _ = stack_slots;
    Win64CallPlan {
        sret_dest,
        arg_dests,
        arg_classes,
        total_out_bytes: byval_off,
    }
}

pub(super) fn max_win64_out_slots(
    sig: &CAbiSignature,
    sret_present: bool,
    user_args: &[CallArgEntry],
) -> usize {
    let plan = plan_win64_call(sig, sret_present, user_args);
    let above_shadow = plan.total_out_bytes.saturating_sub(32);
    above_shadow.div_ceil(8)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_win64_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    sig: &CAbiSignature,
    sret_entry: Option<CallArgEntry>,
    user_args: &[CallArgEntry],
    dst: u16,
    ret_flags: u8,
    target: super::CCallTarget<'_>,
) {
    let call_plan = plan_win64_call(sig, sret_entry.is_some(), user_args);

    // 1. Copy all `IndirectByVal` structs into outgoing stack temp buffers and write stack slots.
    for (i, &entry) in user_args.iter().enumerate() {
        match call_plan.arg_dests[i] {
            Win64ArgDest::ByValReg { buf_off, size, .. } => {
                emit_load_src_ptr(code, layout, R10D, entry);
                emit_memcpy_regs(code, AddrBase::Rsp, buf_off as i32, AddrBase::Reg(R10D), 0, size);
            }
            Win64ArgDest::ByValStack {
                stack_slot,
                buf_off,
                size,
            } => {
                emit_load_src_ptr(code, layout, R10D, entry);
                emit_memcpy_regs(code, AddrBase::Rsp, buf_off as i32, AddrBase::Reg(R10D), 0, size);
                // lea rax, [rsp + buf_off]
                emit_lea_rsp_off(code, EAX, buf_off);
                emit_store_gp64_rsp(code, 32 + stack_slot * 8, EAX);
            }
            Win64ArgDest::Stack(stack_slot) => {
                let out_off = 32 + stack_slot * 8;
                match call_plan.arg_classes[i] {
                    CAbiArgClass::DirectFp { is_f64 } => {
                        emit_load_arg_fp_into(code, plan, layout, &[], is_f64, XMM0, entry);
                        super::super::fp::emit_sse_store_rsp(code, is_f64, out_off, XMM0);
                    }
                    CAbiArgClass::DirectGp { bytes } => {
                        emit_load_arg_gp_into(code, plan, pool, layout, EAX, entry, bytes);
                        if bytes <= 4 && !entry.is_stack_slot() && !plan.is_wide_vreg(entry.reg_or_slot)
                        {
                            emit_store_gp32_rsp(code, out_off, EAX);
                        } else {
                            emit_store_gp64_rsp(code, out_off, EAX);
                        }
                    }
                    _ => {
                        emit_load_arg_gp_into(code, plan, pool, layout, EAX, entry, 8);
                        emit_store_gp64_rsp(code, out_off, EAX);
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Load register-passed arguments (`rcx/xmm0`, `rdx/xmm1`, `r8/xmm2`, `r9/xmm3`).
    if let (Some(Win64ArgDest::GpReg(sret_reg)), Some(sret)) = (call_plan.sret_dest, sret_entry) {
        emit_load_src_ptr(code, layout, sret_reg, sret);
    }

    for (i, &entry) in user_args.iter().enumerate() {
        match call_plan.arg_dests[i] {
            Win64ArgDest::GpReg(preg) => {
                let bytes = match call_plan.arg_classes[i] {
                    CAbiArgClass::DirectGp { bytes } => bytes,
                    _ => 8,
                };
                emit_load_arg_gp_into(code, plan, pool, layout, preg, entry, bytes);
            }
            Win64ArgDest::FpReg { xmm, mirror_gp } => {
                let is_f64 = match call_plan.arg_classes[i] {
                    CAbiArgClass::DirectFp { is_f64 } => is_f64,
                    _ => true,
                };
                emit_load_arg_fp_into(code, plan, layout, &[], is_f64, xmm, entry);
                if let Some(gp) = mirror_gp {
                    emit_mov_gp_xmm(code, gp, xmm, is_f64);
                }
            }
            Win64ArgDest::ByValReg { reg, buf_off, .. } => {
                emit_lea_rsp_off(code, reg, buf_off);
            }
            Win64ArgDest::ByValStack { .. }
            | Win64ArgDest::Stack(_)
            | Win64ArgDest::Ignore => {}
        }
    }

    // 3. Emit the call instruction.
    super::emit_target_call(code, relocs, layout, crate::core::AbiKind::Win64, target, false, 0);

    // 4. Unpack return value (`rax`/`xmm0`, or leave in `sret` buffer).
    emit_unpack_c_ret(
        code,
        plan,
        pool,
        layout,
        sig.ret,
        sret_entry,
        dst,
        ret_flags,
    );
}

#[inline]
fn emit_lea_rsp_off(code: &mut Vec<u8>, dst: PhysReg, off: usize) {
    let rex = 0x48 | if dst.ext { 0x04 } else { 0 };
    code.extend_from_slice(&[rex, 0x8D]);
    super::emit_rsp_disp(code, dst.hw, off as i32);
}

pub(super) fn compute_win64_param_locs(sig: &CAbiSignature) -> (Vec<Win64ParamLoc>, Option<PhysReg>) {
    let has_sret = sig.has_sret();
    let sret_reg = if has_sret { Some(WIN64_POS_REGS[0]) } else { None };
    let mut pos = usize::from(has_sret);
    let mut locs = Vec::with_capacity(sig.params.len());

    for &cls in &sig.params {
        let loc = match cls {
            CAbiArgClass::Ignore => Win64ParamLoc::Ignore,
            CAbiArgClass::IndirectByVal { .. } => {
                let l = if pos < 4 {
                    Win64ParamLoc::ByValPtrReg(WIN64_POS_REGS[pos])
                } else {
                    Win64ParamLoc::ByValPtrStack(16 + 32 + ((pos - 4) as i32) * 8)
                };
                pos += 1;
                l
            }
            CAbiArgClass::DirectFp { is_f64 } => {
                let l = if pos < 4 {
                    Win64ParamLoc::FpReg(pos as u8, is_f64)
                } else {
                    Win64ParamLoc::StackFp(16 + 32 + ((pos - 4) as i32) * 8, is_f64)
                };
                pos += 1;
                l
            }
            CAbiArgClass::DirectGp { bytes } => {
                let l = if pos < 4 {
                    Win64ParamLoc::GpReg(WIN64_POS_REGS[pos], bytes)
                } else {
                    Win64ParamLoc::StackGp(16 + 32 + ((pos - 4) as i32) * 8, bytes)
                };
                pos += 1;
                l
            }
            _ => {
                let l = if pos < 4 {
                    Win64ParamLoc::GpReg(WIN64_POS_REGS[pos], 8)
                } else {
                    Win64ParamLoc::StackGp(16 + 32 + ((pos - 4) as i32) * 8, 8)
                };
                pos += 1;
                l
            }
        };
        locs.push(loc);
    }

    (locs, sret_reg)
}

pub(super) fn win64_has_stack_params(mir: &[MirInst], locs: &[Win64ParamLoc]) -> bool {
    mir.iter().any(|inst| match *inst {
        MirInst::LoadParam { param_idx, .. }
        | MirInst::LoadParam64 { param_idx, .. }
        | MirInst::PtrOp(crate::mir::MirPtrOp::LoadParamPtr { param_idx, .. })
        | MirInst::FloatOp(crate::mir::MirFloatOp::LoadParam { param_idx, .. }) => matches!(
            locs.get(param_idx as usize),
            Some(Win64ParamLoc::StackGp(..) | Win64ParamLoc::StackFp(..) | Win64ParamLoc::ByValPtrStack(..))
        ),
        _ => false,
    })
}

pub(super) fn emit_win64_load_param_ptr(
    code: &mut Vec<u8>,
    layout: &FrameLayout,
    locs: &[Win64ParamLoc],
    sret_reg: Option<PhysReg>,
    staging_slot: Option<u16>,
    ptr_slot: u16,
    param_idx: u8,
    param_count: usize,
) {
    let ptr_disp = layout.agg_slot_disp(ptr_slot);
    if param_idx as usize == param_count {
        if let Some(sreg) = sret_reg {
            let rex = 0x48 | if sreg.ext { 0x04 } else { 0 };
            code.extend_from_slice(&[rex, 0x89]);
            super::super::enc::emit_rbp_disp(code, sreg.hw, ptr_disp);
            return;
        }
        if let Some(sslot) = staging_slot {
            let sdisp = layout.agg_slot_disp(sslot);
            code.extend_from_slice(&[0x48, 0x8D]);
            super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
            super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            return;
        }
    }

    match locs.get(param_idx as usize).copied() {
        Some(Win64ParamLoc::ByValPtrReg(reg)) | Some(Win64ParamLoc::GpReg(reg, 8)) => {
            let rex = 0x48 | if reg.ext { 0x04 } else { 0 };
            code.extend_from_slice(&[rex, 0x89]);
            super::super::enc::emit_rbp_disp(code, reg.hw, ptr_disp);
        }
        Some(Win64ParamLoc::ByValPtrStack(disp)) | Some(Win64ParamLoc::StackGp(disp, 8)) => {
            super::super::enc::emit_load_rbp64(code, EAX, disp);
            super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
        }
        Some(Win64ParamLoc::GpReg(reg, bytes)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_store_mem_bytes(code, AddrBase::Rbp, sdisp, reg, bytes);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            } else {
                super::super::enc::emit_store_rbp64(code, ptr_disp, reg);
            }
        }
        Some(Win64ParamLoc::StackGp(disp, bytes)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_load_mem_bytes(code, EAX, AddrBase::Rbp, disp, bytes);
                emit_store_mem_bytes(code, AddrBase::Rbp, sdisp, EAX, bytes);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            } else {
                super::super::enc::emit_load_rbp64(code, EAX, disp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            }
        }
        Some(Win64ParamLoc::FpReg(xmm, is_f64)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_sse_store_base(code, is_f64, AddrBase::Rbp, sdisp, xmm);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            }
        }
        Some(Win64ParamLoc::StackFp(disp, is_f64)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_sse_load_base(code, is_f64, XMM0, AddrBase::Rbp, disp);
                emit_sse_store_base(code, is_f64, AddrBase::Rbp, sdisp, XMM0);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            }
        }
        _ => {
            super::super::enc::emit_store_rbp64_zero(code, ptr_disp);
        }
    }
}

pub(super) fn emit_win64_load_scalar(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    locs: &[Win64ParamLoc],
    dst: u16,
    param_idx: u8,
    is_64: bool,
) {
    match locs.get(param_idx as usize).copied() {
        Some(Win64ParamLoc::GpReg(reg, _)) | Some(Win64ParamLoc::ByValPtrReg(reg)) => {
            if is_64 {
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, reg);
            } else {
                store_vreg(code, plan, pool, layout.cs_bytes, dst, reg);
            }
        }
        Some(Win64ParamLoc::StackGp(disp, _)) | Some(Win64ParamLoc::ByValPtrStack(disp)) => {
            if is_64 {
                super::super::enc::emit_load_rbp64(code, EAX, disp);
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            } else {
                super::super::enc::emit_load_rbp(code, EAX, disp);
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        Some(Win64ParamLoc::FpReg(xmm, is_f64)) => {
            emit_mov_gp_xmm(code, EAX, xmm, is_f64);
            if is_64 {
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            } else {
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        Some(Win64ParamLoc::StackFp(disp, _)) => {
            if is_64 {
                super::super::enc::emit_load_rbp64(code, EAX, disp);
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            } else {
                super::super::enc::emit_load_rbp(code, EAX, disp);
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        _ => {
            super::super::enc::emit_mov_reg_imm32(code, EAX, 0);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
    }
}

pub(super) fn emit_win64_load_fp(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    locs: &[Win64ParamLoc],
    dst: u16,
    param_idx: u8,
    is_f64: bool,
) {
    match locs.get(param_idx as usize).copied() {
        Some(Win64ParamLoc::FpReg(xmm, _)) => {
            store_fp_vreg(code, plan, layout, is_f64, dst, xmm);
        }
        Some(Win64ParamLoc::StackFp(disp, _)) | Some(Win64ParamLoc::StackGp(disp, _)) => {
            match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => {
                    let dx = super::super::fp::fp_phys_reg(plan.has_calls, idx);
                    emit_sse_load_base(code, is_f64, dx, AddrBase::Rbp, disp);
                }
                RegLocation::Spill(slot) => {
                    emit_sse_load_base(code, is_f64, XMM0, AddrBase::Rbp, disp);
                    super::super::fp::emit_sse_store_rbp(
                        code,
                        is_f64,
                        layout.fp_spill_disp(slot),
                        XMM0,
                    );
                }
            }
        }
        _ => {
            super::super::fp::emit_sse_rr(code, None, 0x57, XMM0, XMM0, false);
            store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
        }
    }
}

pub(super) fn emit_win64_ret_pack(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    ret_cls: CAbiArgClass,
    sret_ptr_slot: Option<u16>,
    ret_staging_slot: Option<u16>,
    src: u16,
) {
    if let Some(sret_slot) = sret_ptr_slot {
        super::super::enc::emit_load_rbp64(code, EAX, layout.agg_slot_disp(sret_slot));
        return;
    }
    if let Some(sslot) = ret_staging_slot {
        let sdisp = layout.agg_slot_disp(sslot);
        match ret_cls {
            CAbiArgClass::DirectGp { bytes } => {
                emit_load_mem_bytes(code, EAX, AddrBase::Rbp, sdisp, bytes);
            }
            CAbiArgClass::DirectFp { is_f64 } => {
                emit_sse_load_base(code, is_f64, XMM0, AddrBase::Rbp, sdisp);
            }
            _ => {
                super::super::enc::emit_load_rbp64(code, EAX, sdisp);
            }
        }
        return;
    }
    match ret_cls {
        CAbiArgClass::DirectFp { is_f64 } => {
            load_fp_vreg(code, plan, layout, is_f64, XMM0, src);
        }
        _ => {
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
        }
    }
}

// Keep unused imports clean if needed.
const _: fn(&mut Vec<u8>, PhysReg, PhysReg) = emit_mov_rr64;
const _: u8 = XMM1;
const _: u8 = XMM2;
const _: u8 = XMM3;
