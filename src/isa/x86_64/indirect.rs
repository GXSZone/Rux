//! Indirect call, function-pointer address, and shared Win64/SysV64 call-marshaling helpers for `isa::x86_64`.

use super::enc::{
    emit_call_rel32, emit_load_rbp64, emit_rbp_disp, emit_store_rbp64, load_vreg, load_vreg_wide,
    store_vreg_wide, PhysReg, EAX, ECX,
};
use super::fp::{
    emit_sse_store_rsp, emit_sysv_call_restore_xmms, emit_sysv_call_save_xmms, load_fp_arg_into,
    store_fp_vreg, FrameLayout, ParamSlotLoc, XMM0,
};
use crate::core::AbiKind;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{call_args_slice, CallArgEntry, MirInst};

/// Emits `MirInst::FnAddr`: PC-relative `lea rax, [rip + disp32]` recorded with
/// `RelocTarget::UserFnAddr` and stores the 64-bit address into `agg_slots[dst_slot..dst_slot+2]`.
pub(super) fn emit_fn_addr(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    layout: &FrameLayout,
    dst_slot: u16,
    fn_name: String,
) {
    let lea_off = code.len();
    code.extend_from_slice(&[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]); // lea rax, [rip + disp32]
    relocs.push(CodeReloc {
        call_offset: lea_off,
        target: RelocTarget::UserFnAddr { fn_name },
        addr_load_offset: Some(lea_off),
        aux_addr_load_offset: None,
    });
    emit_store_rbp64(code, layout.agg_slot_disp(dst_slot), EAX);
}

/// Emits `MirInst::VTableAddr`: PC-relative `lea rax, [rip + disp32]` recorded with
/// `RelocTarget::VTableAddr` and stores the 64-bit address into `agg_slots[dst_slot..dst_slot+2]`.
pub(super) fn emit_vtable_addr(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    layout: &FrameLayout,
    dst_slot: u16,
    vtable_idx: u32,
) {
    let lea_off = code.len();
    code.extend_from_slice(&[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]); // lea rax, [rip + disp32]
    relocs.push(CodeReloc {
        call_offset: lea_off,
        target: RelocTarget::VTableAddr { vtable_idx },
        addr_load_offset: Some(lea_off),
        aux_addr_load_offset: None,
    });
    emit_store_rbp64(code, layout.agg_slot_disp(dst_slot), EAX);
}

/// Emits `MirInst::VTableLoadMethod`: loads `rcx = [vtable_ptr_slot]`, loads the signed
/// 64-bit VTable-Base-Relative offset `[rcx + 24 + method_slot * 8]` into `rax`, adds `rcx`,
/// and stores the resolved function pointer into `agg_slots[dst_fn_slot..dst_fn_slot+2]`.
pub(super) fn emit_vtable_load_method(
    code: &mut Vec<u8>,
    layout: &FrameLayout,
    dst_fn_slot: u16,
    vtable_ptr_slot: u16,
    method_slot: u16,
) {
    emit_load_rbp64(code, ECX, layout.agg_slot_disp(vtable_ptr_slot));
    let byte_off = 24u32 + (method_slot as u32) * 8;
    if byte_off <= 127 {
        code.extend_from_slice(&[0x48, 0x8B, 0x41, byte_off as u8]); // mov rax, [rcx + disp8]
    } else {
        code.extend_from_slice(&[0x48, 0x8B, 0x81]); // mov rax, [rcx + disp32]
        code.extend_from_slice(&(byte_off as i32).to_le_bytes());
    }
    code.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx
    emit_store_rbp64(code, layout.agg_slot_disp(dst_fn_slot), EAX);
}

enum CallTarget {
    Direct(String),
    Indirect { fn_ptr_slot: u16 },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_direct_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    shadow: usize,
    call_save_xmms: &[(u8, u8)],
    callee_name: String,
    dst: u16,
    ret_flags: u8,
    call_args: &[CallArgEntry],
) {
    emit_call_common(
        code,
        relocs,
        abi,
        plan,
        pool,
        layout,
        param_regs,
        shadow,
        call_save_xmms,
        CallTarget::Direct(callee_name),
        dst,
        ret_flags,
        call_args,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_indirect_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    shadow: usize,
    call_save_xmms: &[(u8, u8)],
    fn_ptr_slot: u16,
    dst: u16,
    ret_flags: u8,
    call_args: &[CallArgEntry],
) {
    emit_call_common(
        code,
        relocs,
        abi,
        plan,
        pool,
        layout,
        param_regs,
        shadow,
        call_save_xmms,
        CallTarget::Indirect { fn_ptr_slot },
        dst,
        ret_flags,
        call_args,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_call_common(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    shadow: usize,
    call_save_xmms: &[(u8, u8)],
    target: CallTarget,
    dst: u16,
    ret_flags: u8,
    call_args: &[CallArgEntry],
) {
    let cnt = call_args.len();
    let mut destinations = vec![ParamSlotLoc::Stack(0); cnt];
    let mut arg_fp_kinds = vec![None; cnt];

    let mut gp_rank = 0usize;
    let mut fp_rank = 0usize;
    let mut stack_slot = 0usize;

    for (i, &entry) in call_args.iter().enumerate() {
        let is_ptr = entry.is_ptr();
        let fp_kind = if is_ptr {
            None
        } else if entry.is_fp() {
            Some(entry.is_wide64())
        } else {
            plan.vreg_float_kind(entry.reg_or_slot)
        };
        arg_fp_kinds[i] = fp_kind;

        destinations[i] = match abi {
            AbiKind::Win64 => {
                if i < param_regs.len() {
                    if fp_kind.is_some() {
                        ParamSlotLoc::FpReg(i as u8)
                    } else {
                        ParamSlotLoc::GpReg(param_regs[i])
                    }
                } else {
                    ParamSlotLoc::Stack(i - param_regs.len())
                }
            }
            _ => {
                if fp_kind.is_some() {
                    let loc = if fp_rank < 8 {
                        ParamSlotLoc::FpReg(fp_rank as u8)
                    } else {
                        let s = stack_slot;
                        stack_slot += 1;
                        ParamSlotLoc::Stack(s)
                    };
                    fp_rank += 1;
                    loc
                } else {
                    let loc = if gp_rank < param_regs.len() {
                        ParamSlotLoc::GpReg(param_regs[gp_rank])
                    } else {
                        let s = stack_slot;
                        stack_slot += 1;
                        ParamSlotLoc::Stack(s)
                    };
                    gp_rank += 1;
                    loc
                }
            }
        };
    }

    // SysV64: save active caller-saved XMM pool registers before touching xmm0..xmm7.
    if !call_save_xmms.is_empty() {
        emit_sysv_call_save_xmms(code, layout, call_save_xmms);
    }

    // 1. Store all stack-passed arguments first.
    for (i, &entry) in call_args.iter().enumerate() {
        if let ParamSlotLoc::Stack(slot) = destinations[i] {
            let out_off = shadow + slot * 8;
            if entry.is_ptr() {
                let disp = layout.agg_slot_disp(entry.reg_or_slot);
                let op = if entry.is_deref() { 0x8B } else { 0x8D };
                code.extend_from_slice(&[0x48, op]);
                emit_rbp_disp(code, EAX.hw, disp);
                if out_off <= 127 {
                    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, out_off as u8]);
                } else {
                    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                    code.extend_from_slice(&(out_off as i32).to_le_bytes());
                }
            } else if let Some(is_f64) = arg_fp_kinds[i] {
                load_fp_arg_into(
                    code,
                    plan,
                    layout,
                    call_save_xmms,
                    is_f64,
                    XMM0,
                    entry.reg_or_slot,
                );
                emit_sse_store_rsp(code, is_f64, out_off, XMM0);
            } else if entry.is_wide64() || plan.is_wide_vreg(entry.reg_or_slot) {
                load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, entry.reg_or_slot);
                if out_off <= 127 {
                    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, out_off as u8]);
                } else {
                    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                    code.extend_from_slice(&(out_off as i32).to_le_bytes());
                }
            } else {
                load_vreg(code, plan, pool, layout.cs_bytes, EAX, entry.reg_or_slot);
                if out_off <= 127 {
                    code.extend_from_slice(&[0x89, 0x44, 0x24, out_off as u8]);
                } else {
                    code.extend_from_slice(&[0x89, 0x84, 0x24]);
                    code.extend_from_slice(&(out_off as i32).to_le_bytes());
                }
            }
        }
    }

    // 2. Load all register-passed arguments.
    for (i, &entry) in call_args.iter().enumerate() {
        match destinations[i] {
            ParamSlotLoc::GpReg(preg) => {
                if entry.is_ptr() {
                    let disp = layout.agg_slot_disp(entry.reg_or_slot);
                    let rex = 0x48 | if preg.ext { 0x04 } else { 0 };
                    let op = if entry.is_deref() { 0x8B } else { 0x8D };
                    code.extend_from_slice(&[rex, op]);
                    emit_rbp_disp(code, preg.hw, disp);
                } else {
                    load_vreg_wide(code, plan, pool, layout.cs_bytes, preg, entry.reg_or_slot);
                }
            }
            ParamSlotLoc::FpReg(xmm_arg) => {
                let is_f64 = arg_fp_kinds[i].unwrap_or(true);
                load_fp_arg_into(
                    code,
                    plan,
                    layout,
                    call_save_xmms,
                    is_f64,
                    xmm_arg,
                    entry.reg_or_slot,
                );
            }
            ParamSlotLoc::Stack(_) => {}
        }
    }

    // 3. Emit direct `call rel32` or indirect `mov rax, [fn_ptr_slot]; call rax`.
    //    `RAX` is never an argument register under Win64 or SysV64.
    match target {
        CallTarget::Direct(callee_name) => {
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::UserFn(callee_name),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        CallTarget::Indirect { fn_ptr_slot } => {
            emit_load_rbp64(code, EAX, layout.agg_slot_disp(fn_ptr_slot));
            code.extend_from_slice(&[0xFF, 0xD0]); // call rax
        }
    }

    if !call_save_xmms.is_empty() {
        emit_sysv_call_restore_xmms(code, layout, call_save_xmms);
    }

    let fp_ret = if (ret_flags & CallArgEntry::IS_FP) != 0 {
        Some((ret_flags & CallArgEntry::IS_WIDE64) != 0)
    } else {
        plan.vreg_float_kind(dst)
    };
    if let Some(is_f64) = fp_ret {
        store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
    } else {
        store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
    }
}

pub(super) fn max_call_extra_out_slots(
    mir: &[MirInst],
    call_args_pool: &[CallArgEntry],
    abi: AbiKind,
    param_regs: &[PhysReg],
    plan: &RegAllocPlan,
) -> usize {
    mir.iter()
        .filter_map(|inst| match *inst {
            MirInst::Call {
                arg_start,
                arg_count,
                ..
            }
            | MirInst::CallIndirect {
                arg_start,
                arg_count,
                ..
            } => {
                let entries = call_args_slice(call_args_pool, arg_start, arg_count);
                let eff_entries: Vec<CallArgEntry> = entries
                    .iter()
                    .copied()
                    .filter(|e| e.kind != CallArgEntry::KIND_C_ABI_SIG)
                    .collect();
                if abi == AbiKind::Win64 {
                    Some(eff_entries.len().saturating_sub(param_regs.len()))
                } else {
                    let mut gp_rank = 0usize;
                    let mut fp_rank = 0usize;
                    let mut stack_cnt = 0usize;
                    for entry in &eff_entries {
                        let is_fp = !entry.is_ptr()
                            && (entry.is_fp() || plan.vreg_float_kind(entry.reg_or_slot).is_some());
                        if is_fp {
                            if fp_rank >= 8 {
                                stack_cnt += 1;
                            }
                            fp_rank += 1;
                        } else {
                            if gp_rank >= param_regs.len() {
                                stack_cnt += 1;
                            }
                            gp_rank += 1;
                        }
                    }
                    Some(stack_cnt)
                }
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}
