//! System V AMD64 C ABI marshaling, call lowering, and callee unpacking for `isa::x86_64`.

use super::super::enc::{
    emit_mov_reg_imm32, load_vreg_wide, store_vreg, store_vreg_wide, PhysReg, EAX, ECX, EDI, EDX,
    ESI, R10D, R11D, R8D, R9D,
};
use super::super::fp::{
    emit_sse_store_rsp, emit_sysv_call_restore_xmms, emit_sysv_call_save_xmms, fp_phys_reg,
    load_fp_vreg, store_fp_vreg, FrameLayout, XMM0, XMM1,
};
use super::{
    align_up_u32, emit_load_arg_fp_into, emit_load_arg_gp_into, emit_load_mem_bytes,
    emit_load_src_ptr, emit_memcpy_regs, emit_mov_gp_xmm, emit_sse_load_base, emit_sse_store_base,
    emit_store_gp32_rsp, emit_store_gp64_rsp, emit_store_mem_bytes, emit_unpack_c_ret, AddrBase,
};
use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::AbiKind;
use crate::isa::CodeReloc;
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{CallArgEntry, MirInst};

pub(super) const SYSV64_GP_REGS: [PhysReg; 6] = [EDI, ESI, EDX, ECX, R8D, R9D];

#[derive(Clone, Copy)]
pub(super) enum EightbyteReg {
    Gp(PhysReg),
    Fp(u8),
}

#[derive(Clone, Copy)]
pub(super) enum SysVArgDest {
    GpReg(PhysReg),
    FpReg(u8),
    PairGpRegs(PhysReg, PhysReg, u8, u8),
    MixedRegs(EightbyteReg, EightbyteReg),
    StackScalar(usize),
    StackMem { stack_off: usize, size: u32 },
    Ignore,
}

#[derive(Clone, Copy)]
pub(super) enum SysVParamLoc {
    GpReg(PhysReg, u8),
    FpReg(u8, bool),
    PairGpRegs(PhysReg, PhysReg, u8, u8),
    MixedRegs(EightbyteReg, EightbyteReg),
    StackGp(i32, u8),
    StackFp(i32),
    StackMem(i32),
    Ignore,
}

pub(super) struct SysVCallPlan {
    pub(super) sret_reg: Option<PhysReg>,
    pub(super) arg_dests: Vec<SysVArgDest>,
    pub(super) arg_classes: Vec<CAbiArgClass>,
    pub(super) xmm_count: u8,
    pub(super) stack_bytes: usize,
}

pub(super) fn plan_sysv64_call(
    sig: &CAbiSignature,
    sret_present: bool,
    user_args: &[CallArgEntry],
) -> SysVCallPlan {
    let has_sret = sig.has_sret() || sret_present;
    let mut gp_idx = usize::from(has_sret);
    let mut fp_idx = 0usize;
    let mut stack_off = 0usize;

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
            CAbiArgClass::Ignore => SysVArgDest::Ignore,
            CAbiArgClass::DirectGp { .. } => {
                if gp_idx < 6 {
                    let r = SYSV64_GP_REGS[gp_idx];
                    gp_idx += 1;
                    SysVArgDest::GpReg(r)
                } else {
                    let off = stack_off;
                    stack_off += 8;
                    SysVArgDest::StackScalar(off)
                }
            }
            CAbiArgClass::DirectFp { .. } => {
                if fp_idx < 8 {
                    let x = fp_idx as u8;
                    fp_idx += 1;
                    SysVArgDest::FpReg(x)
                } else {
                    let off = stack_off;
                    stack_off += 8;
                    SysVArgDest::StackScalar(off)
                }
            }
            CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
                if gp_idx + 2 <= 6 {
                    let r0 = SYSV64_GP_REGS[gp_idx];
                    let r1 = SYSV64_GP_REGS[gp_idx + 1];
                    gp_idx += 2;
                    SysVArgDest::PairGpRegs(r0, r1, lo_bytes, hi_bytes)
                } else {
                    let off = stack_off;
                    stack_off += 16;
                    SysVArgDest::StackMem {
                        stack_off: off,
                        size: lo_bytes as u32 + hi_bytes as u32,
                    }
                }
            }
            CAbiArgClass::MixedGpFp {
                first_is_fp,
                second_is_fp,
            } => {
                let need_gp = usize::from(!first_is_fp) + usize::from(!second_is_fp);
                let need_fp = usize::from(first_is_fp) + usize::from(second_is_fp);
                if gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8 {
                    let eb0 = if first_is_fp {
                        let x = fp_idx as u8;
                        fp_idx += 1;
                        EightbyteReg::Fp(x)
                    } else {
                        let r = SYSV64_GP_REGS[gp_idx];
                        gp_idx += 1;
                        EightbyteReg::Gp(r)
                    };
                    let eb1 = if second_is_fp {
                        let x = fp_idx as u8;
                        fp_idx += 1;
                        EightbyteReg::Fp(x)
                    } else {
                        let r = SYSV64_GP_REGS[gp_idx];
                        gp_idx += 1;
                        EightbyteReg::Gp(r)
                    };
                    SysVArgDest::MixedRegs(eb0, eb1)
                } else {
                    let off = stack_off;
                    stack_off += 16;
                    SysVArgDest::StackMem {
                        stack_off: off,
                        size: 16,
                    }
                }
            }
            CAbiArgClass::IndirectByVal { size, align } => {
                let a = align.max(8).min(16) as usize;
                stack_off = (stack_off + a - 1) & !(a - 1);
                let off = stack_off;
                stack_off += align_up_u32(size.max(1), 8) as usize;
                SysVArgDest::StackMem {
                    stack_off: off,
                    size,
                }
            }
            CAbiArgClass::Hfa { .. } | CAbiArgClass::IndirectSret { .. } => {
                if gp_idx < 6 {
                    let r = SYSV64_GP_REGS[gp_idx];
                    gp_idx += 1;
                    SysVArgDest::GpReg(r)
                } else {
                    let off = stack_off;
                    stack_off += 8;
                    SysVArgDest::StackScalar(off)
                }
            }
        };
        arg_dests.push(dest);
    }

    SysVCallPlan {
        sret_reg: if has_sret { Some(SYSV64_GP_REGS[0]) } else { None },
        arg_dests,
        arg_classes,
        xmm_count: fp_idx.min(8) as u8,
        stack_bytes: stack_off,
    }
}

pub(super) fn max_sysv64_out_slots(
    sig: &CAbiSignature,
    sret_present: bool,
    user_args: &[CallArgEntry],
) -> usize {
    let plan = plan_sysv64_call(sig, sret_present, user_args);
    plan.stack_bytes.div_ceil(8)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sysv64_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
    sig: &CAbiSignature,
    sret_entry: Option<CallArgEntry>,
    user_args: &[CallArgEntry],
    dst: u16,
    ret_flags: u8,
    target: super::CCallTarget<'_>,
) {
    let call_plan = plan_sysv64_call(sig, sret_entry.is_some(), user_args);

    if !call_save_xmms.is_empty() {
        emit_sysv_call_save_xmms(code, layout, call_save_xmms);
    }

    // 1. Emit all stack-passed scalar & MEMORY aggregate copies first.
    for (i, &entry) in user_args.iter().enumerate() {
        match call_plan.arg_dests[i] {
            SysVArgDest::StackScalar(off) => match call_plan.arg_classes[i] {
                CAbiArgClass::DirectFp { is_f64 } => {
                    emit_load_arg_fp_into(code, plan, layout, call_save_xmms, is_f64, XMM0, entry);
                    emit_sse_store_rsp(code, is_f64, off, XMM0);
                }
                CAbiArgClass::DirectGp { bytes } => {
                    emit_load_arg_gp_into(code, plan, pool, layout, EAX, entry, bytes);
                    if bytes <= 4 && !entry.is_stack_slot() && !plan.is_wide_vreg(entry.reg_or_slot) {
                        emit_store_gp32_rsp(code, off, EAX);
                    } else {
                        emit_store_gp64_rsp(code, off, EAX);
                    }
                }
                _ => {
                    emit_load_arg_gp_into(code, plan, pool, layout, EAX, entry, 8);
                    emit_store_gp64_rsp(code, off, EAX);
                }
            },
            SysVArgDest::StackMem { stack_off, size } => {
                emit_load_src_ptr(code, layout, R11D, entry);
                emit_memcpy_regs(
                    code,
                    AddrBase::Rsp,
                    stack_off as i32,
                    AddrBase::Reg(R11D),
                    0,
                    size,
                );
            }
            _ => {}
        }
    }

    // 2. Load register-passed arguments (`rdi..r9` and `xmm0..xmm7`).
    if let (Some(sreg), Some(sret)) = (call_plan.sret_reg, sret_entry) {
        emit_load_src_ptr(code, layout, sreg, sret);
    }

    for (i, &entry) in user_args.iter().enumerate() {
        match call_plan.arg_dests[i] {
            SysVArgDest::GpReg(preg) => {
                let bytes = match call_plan.arg_classes[i] {
                    CAbiArgClass::DirectGp { bytes } => bytes,
                    _ => 8,
                };
                emit_load_arg_gp_into(code, plan, pool, layout, preg, entry, bytes);
            }
            SysVArgDest::FpReg(xmm) => {
                let is_f64 = match call_plan.arg_classes[i] {
                    CAbiArgClass::DirectFp { is_f64 } => is_f64,
                    _ => true,
                };
                emit_load_arg_fp_into(code, plan, layout, call_save_xmms, is_f64, xmm, entry);
            }
            SysVArgDest::PairGpRegs(r0, r1, lo_bytes, hi_bytes) => {
                emit_load_src_ptr(code, layout, R11D, entry);
                emit_load_mem_bytes(code, r0, AddrBase::Reg(R11D), 0, lo_bytes);
                emit_load_mem_bytes(code, r1, AddrBase::Reg(R11D), 8, hi_bytes);
            }
            SysVArgDest::MixedRegs(eb0, eb1) => {
                emit_load_src_ptr(code, layout, R11D, entry);
                emit_load_eightbyte(code, eb0, AddrBase::Reg(R11D), 0);
                emit_load_eightbyte(code, eb1, AddrBase::Reg(R11D), 8);
            }
            SysVArgDest::StackScalar(_) | SysVArgDest::StackMem { .. } | SysVArgDest::Ignore => {}
        }
    }

    // 3. Emit `call` (setting `al = xmm_count` when variadic).
    super::emit_target_call(
        code,
        relocs,
        layout,
        AbiKind::SysV64,
        target,
        sig.is_variadic,
        call_plan.xmm_count,
    );

    // 4. Restore SysV caller-saved XMMs before writing return value into `dst` (which may live in xmm6..15).
    if !call_save_xmms.is_empty() {
        emit_sysv_call_restore_xmms(code, layout, call_save_xmms);
    }

    // 5. Unpack return value.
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

fn emit_load_eightbyte(code: &mut Vec<u8>, eb: EightbyteReg, base: AddrBase, disp: i32) {
    match eb {
        EightbyteReg::Gp(reg) => emit_load_mem_bytes(code, reg, base, disp, 8),
        EightbyteReg::Fp(xmm) => emit_sse_load_base(code, true, xmm, base, disp),
    }
}

fn emit_store_eightbyte(code: &mut Vec<u8>, eb: EightbyteReg, base: AddrBase, disp: i32) {
    match eb {
        EightbyteReg::Gp(reg) => emit_store_mem_bytes(code, base, disp, reg, 8),
        EightbyteReg::Fp(xmm) => emit_sse_store_base(code, true, base, disp, xmm),
    }
}

pub(super) fn compute_sysv64_param_locs(sig: &CAbiSignature) -> (Vec<SysVParamLoc>, Option<PhysReg>) {
    let has_sret = sig.has_sret();
    let sret_reg = if has_sret { Some(SYSV64_GP_REGS[0]) } else { None };
    let mut gp_idx = usize::from(has_sret);
    let mut fp_idx = 0usize;
    let mut stack_off = 0i32;
    let mut locs = Vec::with_capacity(sig.params.len());

    for &cls in &sig.params {
        let loc = match cls {
            CAbiArgClass::Ignore => SysVParamLoc::Ignore,
            CAbiArgClass::DirectGp { bytes } => {
                if gp_idx < 6 {
                    let r = SYSV64_GP_REGS[gp_idx];
                    gp_idx += 1;
                    SysVParamLoc::GpReg(r, bytes)
                } else {
                    let d = 16 + stack_off;
                    stack_off += 8;
                    SysVParamLoc::StackGp(d, bytes)
                }
            }
            CAbiArgClass::DirectFp { is_f64 } => {
                if fp_idx < 8 {
                    let x = fp_idx as u8;
                    fp_idx += 1;
                    SysVParamLoc::FpReg(x, is_f64)
                } else {
                    let d = 16 + stack_off;
                    stack_off += 8;
                    SysVParamLoc::StackFp(d)
                }
            }
            CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
                if gp_idx + 2 <= 6 {
                    let r0 = SYSV64_GP_REGS[gp_idx];
                    let r1 = SYSV64_GP_REGS[gp_idx + 1];
                    gp_idx += 2;
                    SysVParamLoc::PairGpRegs(r0, r1, lo_bytes, hi_bytes)
                } else {
                    let d = 16 + stack_off;
                    stack_off += 16;
                    SysVParamLoc::StackMem(d)
                }
            }
            CAbiArgClass::MixedGpFp {
                first_is_fp,
                second_is_fp,
            } => {
                let need_gp = usize::from(!first_is_fp) + usize::from(!second_is_fp);
                let need_fp = usize::from(first_is_fp) + usize::from(second_is_fp);
                if gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8 {
                    let eb0 = if first_is_fp {
                        let x = fp_idx as u8;
                        fp_idx += 1;
                        EightbyteReg::Fp(x)
                    } else {
                        let r = SYSV64_GP_REGS[gp_idx];
                        gp_idx += 1;
                        EightbyteReg::Gp(r)
                    };
                    let eb1 = if second_is_fp {
                        let x = fp_idx as u8;
                        fp_idx += 1;
                        EightbyteReg::Fp(x)
                    } else {
                        let r = SYSV64_GP_REGS[gp_idx];
                        gp_idx += 1;
                        EightbyteReg::Gp(r)
                    };
                    SysVParamLoc::MixedRegs(eb0, eb1)
                } else {
                    let d = 16 + stack_off;
                    stack_off += 16;
                    SysVParamLoc::StackMem(d)
                }
            }
            CAbiArgClass::IndirectByVal { size, align } => {
                let a = align.max(8).min(16) as i32;
                stack_off = (stack_off + a - 1) & !(a - 1);
                let d = 16 + stack_off;
                stack_off += align_up_u32(size.max(1), 8) as i32;
                SysVParamLoc::StackMem(d)
            }
            _ => {
                if gp_idx < 6 {
                    let r = SYSV64_GP_REGS[gp_idx];
                    gp_idx += 1;
                    SysVParamLoc::GpReg(r, 8)
                } else {
                    let d = 16 + stack_off;
                    stack_off += 8;
                    SysVParamLoc::StackGp(d, 8)
                }
            }
        };
        locs.push(loc);
    }

    (locs, sret_reg)
}

pub(super) fn sysv64_has_stack_params(mir: &[MirInst], locs: &[SysVParamLoc]) -> bool {
    mir.iter().any(|inst| match *inst {
        MirInst::LoadParam { param_idx, .. }
        | MirInst::LoadParam64 { param_idx, .. }
        | MirInst::PtrOp(crate::mir::MirPtrOp::LoadParamPtr { param_idx, .. })
        | MirInst::FloatOp(crate::mir::MirFloatOp::LoadParam { param_idx, .. }) => matches!(
            locs.get(param_idx as usize),
            Some(SysVParamLoc::StackGp(..) | SysVParamLoc::StackFp(..) | SysVParamLoc::StackMem(..))
        ),
        _ => false,
    })
}

pub(super) fn emit_sysv64_load_param_ptr(
    code: &mut Vec<u8>,
    layout: &FrameLayout,
    locs: &[SysVParamLoc],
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
        Some(SysVParamLoc::GpReg(reg, 8)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_store_mem_bytes(code, AddrBase::Rbp, sdisp, reg, 8);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            } else {
                let rex = 0x48 | if reg.ext { 0x04 } else { 0 };
                code.extend_from_slice(&[rex, 0x89]);
                super::super::enc::emit_rbp_disp(code, reg.hw, ptr_disp);
            }
        }
        Some(SysVParamLoc::GpReg(reg, bytes)) => {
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
        Some(SysVParamLoc::StackGp(disp, 8)) if staging_slot.is_none() => {
            super::super::enc::emit_load_rbp64(code, EAX, disp);
            super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
        }
        Some(SysVParamLoc::StackMem(disp)) | Some(SysVParamLoc::StackGp(disp, _)) => {
            code.extend_from_slice(&[0x48, 0x8D]); // lea rax, [rbp + disp]
            super::super::enc::emit_rbp_disp(code, EAX.hw, disp);
            super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
        }
        Some(SysVParamLoc::StackFp(disp)) => {
            code.extend_from_slice(&[0x48, 0x8D]);
            super::super::enc::emit_rbp_disp(code, EAX.hw, disp);
            super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
        }
        Some(SysVParamLoc::FpReg(xmm, is_f64)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_sse_store_base(code, is_f64, AddrBase::Rbp, sdisp, xmm);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            }
        }
        Some(SysVParamLoc::PairGpRegs(r0, r1, lo_bytes, hi_bytes)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_store_mem_bytes(code, AddrBase::Rbp, sdisp, r0, lo_bytes);
                emit_store_mem_bytes(code, AddrBase::Rbp, sdisp + 8, r1, hi_bytes);
                code.extend_from_slice(&[0x48, 0x8D]);
                super::super::enc::emit_rbp_disp(code, EAX.hw, sdisp);
                super::super::enc::emit_store_rbp64(code, ptr_disp, EAX);
            }
        }
        Some(SysVParamLoc::MixedRegs(eb0, eb1)) => {
            if let Some(sslot) = staging_slot {
                let sdisp = layout.agg_slot_disp(sslot);
                emit_store_eightbyte(code, eb0, AddrBase::Rbp, sdisp);
                emit_store_eightbyte(code, eb1, AddrBase::Rbp, sdisp + 8);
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

pub(super) fn emit_sysv64_load_scalar(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    locs: &[SysVParamLoc],
    dst: u16,
    param_idx: u8,
    is_64: bool,
) {
    match locs.get(param_idx as usize).copied() {
        Some(SysVParamLoc::GpReg(reg, _)) => {
            if is_64 {
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, reg);
            } else {
                store_vreg(code, plan, pool, layout.cs_bytes, dst, reg);
            }
        }
        Some(SysVParamLoc::StackGp(disp, _)) => {
            if is_64 {
                super::super::enc::emit_load_rbp64(code, EAX, disp);
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            } else {
                super::super::enc::emit_load_rbp(code, EAX, disp);
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        Some(SysVParamLoc::FpReg(xmm, is_f64)) => {
            emit_mov_gp_xmm(code, EAX, xmm, is_f64);
            if is_64 {
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            } else {
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        _ => {
            emit_mov_reg_imm32(code, EAX, 0);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
    }
}

pub(super) fn emit_sysv64_load_fp(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    locs: &[SysVParamLoc],
    dst: u16,
    param_idx: u8,
    is_f64: bool,
) {
    match locs.get(param_idx as usize).copied() {
        Some(SysVParamLoc::FpReg(xmm, _)) => {
            store_fp_vreg(code, plan, layout, is_f64, dst, xmm);
        }
        Some(SysVParamLoc::StackFp(disp)) | Some(SysVParamLoc::StackGp(disp, _)) => {
            match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => {
                    let dx = fp_phys_reg(plan.has_calls, idx);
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

pub(super) fn emit_sysv64_ret_pack(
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
            CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
                emit_load_mem_bytes(code, EAX, AddrBase::Rbp, sdisp, lo_bytes);
                emit_load_mem_bytes(code, EDX, AddrBase::Rbp, sdisp + 8, hi_bytes);
            }
            CAbiArgClass::MixedGpFp {
                first_is_fp,
                second_is_fp,
            } => {
                let (eb0, eb1) = sysv64_ret_eightbytes(first_is_fp, second_is_fp);
                emit_load_eightbyte(code, eb0, AddrBase::Rbp, sdisp);
                emit_load_eightbyte(code, eb1, AddrBase::Rbp, sdisp + 8);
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

#[inline]
pub(super) fn sysv64_ret_eightbytes(first_is_fp: bool, second_is_fp: bool) -> (EightbyteReg, EightbyteReg) {
    let mut gp_i = 0usize;
    let mut fp_i = 0u8;
    let gp_rets = [EAX, EDX];
    let mut next = |is_fp: bool| {
        if is_fp {
            let r = EightbyteReg::Fp(fp_i);
            fp_i += 1;
            r
        } else {
            let r = EightbyteReg::Gp(gp_rets[gp_i]);
            gp_i += 1;
            r
        }
    };
    (next(first_is_fp), next(second_is_fp))
}

const _: u8 = XMM1;
const _: PhysReg = R10D;
