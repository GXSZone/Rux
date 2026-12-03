//! Target-specific x86-64 C ABI lowering (`Win64` & `SysV64`) for `MirInst::CallExtern`,
//! C-ABI `CallIndirect`, and `extern "C" fn` callee prologue/epilogue unpacking.

mod callee;
mod std_rt;
mod sysv64;
mod win64;

pub(super) use callee::CAbiCalleeState;
pub(super) use std_rt::emit_std_rt_op;

use super::enc::{
    emit_call_rel32, emit_load_rbp64, emit_mov_reg_imm32, emit_mov_rr32, emit_mov_rr64,
    emit_rbp_disp, load_vreg, load_vreg_wide, store_vreg_wide, PhysReg, EAX, EDX, R10D, R11D,
};
use super::fp::{load_fp_arg_into, store_fp_vreg, FrameLayout, XMM0, XMM1};
use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::ext_meta::ExternAbi;
use crate::core::AbiKind;
use crate::isa::{CAbiEmitContext, CodeReloc, RelocTarget};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{call_args_slice, CallArgEntry, MirFunction, MirInst};

pub(super) enum CCallTarget<'a> {
    Extern { ext_idx: u16 },
    Indirect { fn_ptr_slot: u16 },
    #[allow(dead_code)]
    Direct { callee_name: &'a str },
}

#[derive(Clone, Copy)]
pub(super) enum AddrBase {
    Rbp,
    Rsp,
    Reg(PhysReg),
}

impl AddrBase {
    #[inline]
    fn ext(self) -> bool {
        match self {
            Self::Rbp | Self::Rsp => false,
            Self::Reg(r) => r.ext,
        }
    }

    #[inline]
    fn emit_modrm(self, code: &mut Vec<u8>, reg_field: u8, disp: i32) {
        let rf = reg_field & 7;
        match self {
            Self::Rbp => emit_rbp_disp(code, rf, disp),
            Self::Rsp => emit_rsp_disp(code, rf, disp),
            Self::Reg(base) => {
                if base.hw == 4 {
                    emit_rsp_disp(code, rf, disp);
                } else if disp == 0 && base.hw != 5 {
                    code.push((rf << 3) | base.hw);
                } else if (-128..=127).contains(&disp) {
                    code.push(0x40 | (rf << 3) | base.hw);
                    code.push(disp as i8 as u8);
                } else {
                    code.push(0x80 | (rf << 3) | base.hw);
                    code.extend_from_slice(&disp.to_le_bytes());
                }
            }
        }
    }
}

#[inline]
pub(super) const fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        return val;
    }
    let mask = align - 1;
    (val + mask) & !mask
}

#[inline]
pub(super) fn emit_rsp_disp(code: &mut Vec<u8>, reg_field: u8, disp: i32) {
    let rf = (reg_field & 7) << 3;
    if disp == 0 {
        code.extend_from_slice(&[0x04 | rf, 0x24]);
    } else if (-128..=127).contains(&disp) {
        code.extend_from_slice(&[0x44 | rf, 0x24, disp as i8 as u8]);
    } else {
        code.extend_from_slice(&[0x84 | rf, 0x24]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_rex_base(code: &mut Vec<u8>, wide: bool, reg: PhysReg, base: AddrBase) {
    let rex = (if wide { 0x08 } else { 0 })
        | (if reg.ext { 0x04 } else { 0 })
        | (if base.ext() { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
}

#[inline]
fn emit_load_pow2(code: &mut Vec<u8>, dst: PhysReg, base: AddrBase, disp: i32, bytes: u8) {
    match bytes {
        1 => {
            emit_rex_base(code, false, dst, base);
            code.extend_from_slice(&[0x0F, 0xB6]);
            base.emit_modrm(code, dst.hw, disp);
        }
        2 => {
            emit_rex_base(code, false, dst, base);
            code.extend_from_slice(&[0x0F, 0xB7]);
            base.emit_modrm(code, dst.hw, disp);
        }
        4 => {
            emit_rex_base(code, false, dst, base);
            code.push(0x8B);
            base.emit_modrm(code, dst.hw, disp);
        }
        8 => {
            emit_rex_base(code, true, dst, base);
            code.push(0x8B);
            base.emit_modrm(code, dst.hw, disp);
        }
        _ => unreachable!("non-pow2 load width"),
    }
}

#[inline]
fn emit_store_pow2_eax(code: &mut Vec<u8>, base: AddrBase, disp: i32, bytes: u8) {
    match bytes {
        1 => {
            if base.ext() {
                code.push(0x41);
            }
            code.push(0x88);
            base.emit_modrm(code, EAX.hw, disp);
        }
        2 => {
            code.push(0x66);
            if base.ext() {
                code.push(0x41);
            }
            code.push(0x89);
            base.emit_modrm(code, EAX.hw, disp);
        }
        4 => {
            if base.ext() {
                code.push(0x41);
            }
            code.push(0x89);
            base.emit_modrm(code, EAX.hw, disp);
        }
        8 => {
            emit_rex_base(code, true, EAX, base);
            code.push(0x89);
            base.emit_modrm(code, EAX.hw, disp);
        }
        _ => unreachable!("non-pow2 store width"),
    }
}

/// Loads `bytes` (`0..=8`) from `[base + disp]` into `dst`, zero-extending upper bits without over-reading.
/// Uses `EAX` and `R10D` as scratch for non-power-of-2 widths (`3, 5, 6, 7`).
pub(super) fn emit_load_mem_bytes(
    code: &mut Vec<u8>,
    dst: PhysReg,
    base: AddrBase,
    disp: i32,
    bytes: u8,
) {
    match bytes {
        0 => emit_mov_reg_imm32(code, dst, 0),
        1 | 2 | 4 | 8 => emit_load_pow2(code, dst, base, disp, bytes),
        3 => {
            emit_load_pow2(code, EAX, base, disp, 2);
            emit_load_pow2(code, R10D, base, disp + 2, 1);
            code.extend_from_slice(&[0x41, 0xC1, 0xE2, 16]); // shl r10d, 16
            code.extend_from_slice(&[0x44, 0x09, 0xD0]); // or eax, r10d
            emit_mov_rr32(code, dst, EAX);
        }
        5 | 6 | 7 => {
            emit_load_pow2(code, EAX, base, disp, 4);
            let mut off = 4i32;
            let mut rem = bytes - 4;
            let mut shift = 32u8;
            while rem > 0 {
                let chunk = if rem >= 2 { 2 } else { 1 };
                emit_load_pow2(code, R10D, base, disp + off, chunk);
                code.extend_from_slice(&[0x49, 0xC1, 0xE2, shift]); // shl r10, shift
                code.extend_from_slice(&[0x4C, 0x09, 0xD0]); // or rax, r10
                off += chunk as i32;
                rem -= chunk;
                shift += chunk * 8;
            }
            emit_mov_rr64(code, dst, EAX);
        }
        _ => emit_load_pow2(code, dst, base, disp, 8),
    }
}

/// Stores `bytes` (`0..=8`) from `src` to `[base + disp]` without clobbering adjacent bytes.
/// Uses `EAX` as scratch (`base` must not be `EAX`).
pub(super) fn emit_store_mem_bytes(
    code: &mut Vec<u8>,
    base: AddrBase,
    disp: i32,
    src: PhysReg,
    bytes: u8,
) {
    if bytes == 0 {
        return;
    }
    emit_mov_rr64(code, EAX, src);
    let mut off = 0i32;
    let mut rem = bytes.min(8);
    while rem > 0 {
        let chunk = if rem >= 8 {
            8
        } else if rem >= 4 {
            4
        } else if rem >= 2 {
            2
        } else {
            1
        };
        emit_store_pow2_eax(code, base, disp + off, chunk);
        off += chunk as i32;
        rem -= chunk;
        if rem > 0 {
            match chunk {
                4 => code.extend_from_slice(&[0x48, 0xC1, 0xE8, 32]), // shr rax, 32
                2 => code.extend_from_slice(&[0xC1, 0xE8, 16]),       // shr eax, 16
                _ => {}
            }
        }
    }
}

/// Copies `size` bytes from `[src_base + src_disp]` to `[dst_base + dst_disp]` using `EAX` as scratch.
pub(super) fn emit_memcpy_regs(
    code: &mut Vec<u8>,
    dst_base: AddrBase,
    dst_disp: i32,
    src_base: AddrBase,
    src_disp: i32,
    size: u32,
) {
    let mut off = 0i32;
    let mut rem = size;
    while rem > 0 {
        let chunk = if rem >= 8 {
            8
        } else if rem >= 4 {
            4
        } else if rem >= 2 {
            2
        } else {
            1
        };
        emit_load_pow2(code, EAX, src_base, src_disp + off, chunk);
        emit_store_pow2_eax(code, dst_base, dst_disp + off, chunk);
        off += chunk as i32;
        rem -= chunk as u32;
    }
}

#[inline]
pub(super) fn emit_load_src_ptr(
    code: &mut Vec<u8>,
    layout: &FrameLayout,
    dst: PhysReg,
    entry: CallArgEntry,
) {
    let disp = layout.agg_slot_disp(entry.reg_or_slot);
    let rex = 0x48 | if dst.ext { 0x04 } else { 0 };
    let op = if entry.is_deref() { 0x8B } else { 0x8D };
    code.extend_from_slice(&[rex, op]);
    emit_rbp_disp(code, dst.hw, disp);
}

#[inline]
pub(super) fn emit_mov_gp_xmm(code: &mut Vec<u8>, dst_gp: PhysReg, src_xmm: u8, is_f64: bool) {
    code.push(0x66);
    let rex = (if is_f64 { 0x08 } else { 0 })
        | (if src_xmm >= 8 { 0x04 } else { 0 })
        | (if dst_gp.ext { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.extend_from_slice(&[0x0F, 0x7E, 0xC0 | ((src_xmm & 7) << 3) | dst_gp.hw]);
}

#[inline]
pub(super) fn emit_sse_load_base(
    code: &mut Vec<u8>,
    is_f64: bool,
    dst_xmm: u8,
    base: AddrBase,
    disp: i32,
) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    let rex = (if dst_xmm >= 8 { 0x04 } else { 0 }) | (if base.ext() { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.extend_from_slice(&[0x0F, 0x10]);
    base.emit_modrm(code, dst_xmm & 7, disp);
}

#[inline]
pub(super) fn emit_sse_store_base(
    code: &mut Vec<u8>,
    is_f64: bool,
    base: AddrBase,
    disp: i32,
    src_xmm: u8,
) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    let rex = (if src_xmm >= 8 { 0x04 } else { 0 }) | (if base.ext() { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.extend_from_slice(&[0x0F, 0x11]);
    base.emit_modrm(code, src_xmm & 7, disp);
}

#[inline]
pub(super) fn emit_store_gp64_rsp(code: &mut Vec<u8>, off: usize, src: PhysReg) {
    let rex = 0x48 | if src.ext { 0x04 } else { 0 };
    code.extend_from_slice(&[rex, 0x89]);
    emit_rsp_disp(code, src.hw, off as i32);
}

#[inline]
pub(super) fn emit_store_gp32_rsp(code: &mut Vec<u8>, off: usize, src: PhysReg) {
    if src.ext {
        code.push(0x44);
    }
    code.push(0x89);
    emit_rsp_disp(code, src.hw, off as i32);
}

pub(super) fn emit_load_arg_gp_into(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    dst: PhysReg,
    entry: CallArgEntry,
    bytes: u8,
) {
    if entry.kind == CallArgEntry::KIND_C_BYVAL_COPY || (entry.is_ptr() && bytes < 8) {
        if entry.is_deref() {
            emit_load_src_ptr(code, layout, R11D, entry);
            emit_load_mem_bytes(code, dst, AddrBase::Reg(R11D), 0, bytes);
        } else {
            let disp = layout.agg_slot_disp(entry.reg_or_slot);
            emit_load_mem_bytes(code, dst, AddrBase::Rbp, disp, bytes);
        }
    } else if entry.is_ptr() {
        emit_load_src_ptr(code, layout, dst, entry);
    } else if entry.is_wide64() || plan.is_wide_vreg(entry.reg_or_slot) {
        load_vreg_wide(code, plan, pool, layout.cs_bytes, dst, entry.reg_or_slot);
    } else {
        load_vreg(code, plan, pool, layout.cs_bytes, dst, entry.reg_or_slot);
    }
}

pub(super) fn emit_load_arg_fp_into(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
    is_f64: bool,
    dst_xmm: u8,
    entry: CallArgEntry,
) {
    if entry.is_stack_slot() {
        if entry.is_deref() {
            emit_load_src_ptr(code, layout, R11D, entry);
            emit_sse_load_base(code, is_f64, dst_xmm, AddrBase::Reg(R11D), 0);
        } else {
            let disp = layout.agg_slot_disp(entry.reg_or_slot);
            emit_sse_load_base(code, is_f64, dst_xmm, AddrBase::Rbp, disp);
        }
    } else {
        load_fp_arg_into(
            code,
            plan,
            layout,
            call_save_xmms,
            is_f64,
            dst_xmm,
            entry.reg_or_slot,
        );
    }
}

pub(super) fn emit_target_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    layout: &FrameLayout,
    abi: AbiKind,
    target: CCallTarget<'_>,
    set_sysv_al: bool,
    xmm_count: u8,
) {
    match target {
        CCallTarget::Extern { ext_idx } => {
            if set_sysv_al {
                emit_mov_reg_imm32(code, EAX, xmm_count as i32);
            }
            let call_offset = code.len();
            match abi {
                AbiKind::Win64 => {
                    // 6-byte `call qword ptr [rip + disp32]` for Win64 IAT (rewritten to `call rel32; nop` if static).
                    code.extend_from_slice(&[0xFF, 0x15, 0x00, 0x00, 0x00, 0x00]);
                }
                _ => {
                    // 5-byte `call rel32` for SysV64 PLT or static symbol.
                    code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
                }
            }
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: ext_idx,
                },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        CCallTarget::Indirect { fn_ptr_slot } => {
            // Load target into `r11` so `al` (SysV variadic XMM count) is preserved intact.
            emit_load_rbp64(code, R11D, layout.agg_slot_disp(fn_ptr_slot));
            if set_sysv_al {
                emit_mov_reg_imm32(code, EAX, xmm_count as i32);
            }
            code.extend_from_slice(&[0x41, 0xFF, 0xD3]); // call r11
        }
        CCallTarget::Direct { callee_name } => {
            if set_sysv_al {
                emit_mov_reg_imm32(code, EAX, xmm_count as i32);
            }
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::UserFn(callee_name.to_string()),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_unpack_c_ret(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    ret_cls: CAbiArgClass,
    sret_entry: Option<CallArgEntry>,
    dst: u16,
    ret_flags: u8,
) {
    match ret_cls {
        CAbiArgClass::Ignore => {
            emit_mov_reg_imm32(code, EAX, 0);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        CAbiArgClass::IndirectSret { .. } => {
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        CAbiArgClass::DirectFp { is_f64 } => {
            if let Some(sret) = sret_entry {
                if sret.is_deref() {
                    emit_load_src_ptr(code, layout, R11D, sret);
                    emit_sse_store_base(code, is_f64, AddrBase::Reg(R11D), 0, XMM0);
                } else {
                    emit_sse_store_base(
                        code,
                        is_f64,
                        AddrBase::Rbp,
                        layout.agg_slot_disp(sret.reg_or_slot),
                        XMM0,
                    );
                }
            }
            if plan.vreg_float_kind(dst).is_some() || (ret_flags & CallArgEntry::IS_FP) != 0 {
                store_fp_vreg(code, plan, layout, is_f64, dst, XMM0);
            } else {
                emit_mov_gp_xmm(code, EAX, XMM0, is_f64);
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        CAbiArgClass::DirectGp { bytes } => {
            if let Some(sret) = sret_entry {
                if sret.is_deref() {
                    emit_load_src_ptr(code, layout, R11D, sret);
                    emit_store_mem_bytes(code, AddrBase::Reg(R11D), 0, EAX, bytes);
                } else {
                    emit_store_mem_bytes(
                        code,
                        AddrBase::Rbp,
                        layout.agg_slot_disp(sret.reg_or_slot),
                        EAX,
                        bytes,
                    );
                }
            }
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
            if let Some(sret) = sret_entry {
                emit_load_src_ptr(code, layout, R11D, sret);
                emit_store_mem_bytes(code, AddrBase::Reg(R11D), 0, EAX, lo_bytes);
                emit_store_mem_bytes(code, AddrBase::Reg(R11D), 8, EDX, hi_bytes);
            }
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        CAbiArgClass::MixedGpFp {
            first_is_fp,
            second_is_fp,
        } => {
            if let Some(sret) = sret_entry {
                let (eb0, eb1) = sysv64::sysv64_ret_eightbytes(first_is_fp, second_is_fp);
                emit_load_src_ptr(code, layout, R11D, sret);
                match eb0 {
                    sysv64::EightbyteReg::Gp(r) => {
                        emit_store_mem_bytes(code, AddrBase::Reg(R11D), 0, r, 8)
                    }
                    sysv64::EightbyteReg::Fp(x) => {
                        emit_sse_store_base(code, true, AddrBase::Reg(R11D), 0, x)
                    }
                }
                match eb1 {
                    sysv64::EightbyteReg::Gp(r) => {
                        emit_store_mem_bytes(code, AddrBase::Reg(R11D), 8, r, 8)
                    }
                    sysv64::EightbyteReg::Fp(x) => {
                        emit_sse_store_base(code, true, AddrBase::Reg(R11D), 8, x)
                    }
                }
            }
            if first_is_fp {
                emit_mov_gp_xmm(code, EAX, XMM0, true);
            }
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        CAbiArgClass::Hfa { .. } | CAbiArgClass::IndirectByVal { .. } => {
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
    }
}

/// Splits any trailing `KIND_C_ABI_SIG` metadata entry from `call_args`.
#[inline]
pub(super) fn split_c_abi_call_args(call_args: &[CallArgEntry]) -> (&[CallArgEntry], Option<u32>) {
    if let Some(&last) = call_args.last() {
        if last.kind == CallArgEntry::KIND_C_ABI_SIG {
            let sig_idx = (last.reg_or_slot as u32) | ((last.flags as u32) << 16);
            return (&call_args[..call_args.len() - 1], Some(sig_idx));
        }
    }
    (call_args, None)
}

pub(super) fn strip_sret_arg(args: &[CallArgEntry]) -> (Option<CallArgEntry>, Vec<CallArgEntry>) {
    let mut sret = None;
    let mut user = Vec::with_capacity(args.len());
    for &e in args {
        if e.kind == CallArgEntry::KIND_C_SRET && sret.is_none() {
            sret = Some(e);
        } else {
            user.push(e);
        }
    }
    (sret, user)
}

pub(super) fn infer_variadic_arg_class(entry: CallArgEntry) -> CAbiArgClass {
    if entry.kind == CallArgEntry::KIND_F32 || (entry.is_fp() && !entry.is_wide64()) {
        CAbiArgClass::DirectFp { is_f64: false }
    } else if entry.kind == CallArgEntry::KIND_F64 || (entry.is_fp() && entry.is_wide64()) {
        CAbiArgClass::DirectFp { is_f64: true }
    } else if entry.kind == CallArgEntry::KIND_GP32 && !entry.is_wide64() && !entry.is_ptr() {
        CAbiArgClass::DirectGp { bytes: 4 }
    } else {
        CAbiArgClass::DirectGp { bytes: 8 }
    }
}

fn synthesize_fallback_sig(
    abi: AbiKind,
    user_args: &[CallArgEntry],
    ret_flags: u8,
    has_sret: bool,
    is_variadic: bool,
) -> CAbiSignature {
    let ext_abi = match abi {
        AbiKind::Win64 => ExternAbi::System,
        _ => ExternAbi::C,
    };
    let ret = if has_sret {
        CAbiArgClass::IndirectSret { size: 16, align: 8 }
    } else if (ret_flags & CallArgEntry::IS_FP) != 0 {
        CAbiArgClass::DirectFp {
            is_f64: (ret_flags & CallArgEntry::IS_WIDE64) != 0,
        }
    } else {
        CAbiArgClass::DirectGp {
            bytes: if (ret_flags & (CallArgEntry::IS_WIDE64 | CallArgEntry::IS_PTR)) != 0 {
                8
            } else {
                4
            },
        }
    };
    let params = user_args.iter().copied().map(infer_variadic_arg_class).collect();
    CAbiSignature {
        abi: ext_abi,
        ret,
        params,
        is_variadic,
        fixed_param_count: user_args.len() as u16,
    }
}

fn resolve_extern_sig(
    ctx: CAbiEmitContext<'_>,
    abi: AbiKind,
    ext_idx: u16,
    user_args: &[CallArgEntry],
    ret_flags: u8,
    has_sret: bool,
) -> CAbiSignature {
    if let Some(imp) = ctx.extern_imports.get(ext_idx as usize) {
        if let Some(sig) = ctx.c_abi_sigs.get(imp.c_abi_sig_idx as usize) {
            let mut s = sig.clone();
            if imp.is_variadic {
                s.is_variadic = true;
            }
            return s;
        }
        return synthesize_fallback_sig(abi, user_args, ret_flags, has_sret, imp.is_variadic);
    }
    synthesize_fallback_sig(abi, user_args, ret_flags, has_sret, false)
}

pub(super) fn max_c_abi_out_slots(
    mf: &MirFunction,
    abi: AbiKind,
    ctx: CAbiEmitContext<'_>,
) -> usize {
    let mut max_slots = 0usize;
    for &inst in &mf.insts {
        let slots = match inst {
            MirInst::CallExtern {
                ext_idx,
                arg_start,
                arg_count,
                ret_flags,
                ..
            } => {
                let raw_args = call_args_slice(&mf.call_args_pool, arg_start, arg_count);
                let (stripped, _) = split_c_abi_call_args(raw_args);
                let (sret, user) = strip_sret_arg(stripped);
                let sig = resolve_extern_sig(ctx, abi, ext_idx, &user, ret_flags, sret.is_some());
                match abi {
                    AbiKind::Win64 => win64::max_win64_out_slots(&sig, sret.is_some(), &user),
                    _ => sysv64::max_sysv64_out_slots(&sig, sret.is_some(), &user),
                }
            }
            MirInst::CallIndirect {
                arg_start,
                arg_count,
                ..
            } => {
                let raw_args = call_args_slice(&mf.call_args_pool, arg_start, arg_count);
                let (stripped, sig_idx_opt) = split_c_abi_call_args(raw_args);
                if let Some(sig_idx) = sig_idx_opt {
                    if let Some(sig) = ctx.c_abi_sigs.get(sig_idx as usize) {
                        let (sret, user) = strip_sret_arg(stripped);
                        match abi {
                            AbiKind::Win64 => win64::max_win64_out_slots(sig, sret.is_some(), &user),
                            _ => sysv64::max_sysv64_out_slots(sig, sret.is_some(), &user),
                        }
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
            _ => 0,
        };
        max_slots = max_slots.max(slots);
    }
    max_slots
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_call_extern(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
    ctx: CAbiEmitContext<'_>,
    ext_idx: u16,
    dst: u16,
    ret_flags: u8,
    raw_call_args: &[CallArgEntry],
) {
    let (stripped, _) = split_c_abi_call_args(raw_call_args);
    let (sret_entry, user_args) = strip_sret_arg(stripped);
    let sig = resolve_extern_sig(ctx, abi, ext_idx, &user_args, ret_flags, sret_entry.is_some());
    let target = CCallTarget::Extern { ext_idx };
    match abi {
        AbiKind::Win64 => win64::emit_win64_call(
            code,
            relocs,
            plan,
            pool,
            layout,
            &sig,
            sret_entry,
            &user_args,
            dst,
            ret_flags,
            target,
        ),
        _ => sysv64::emit_sysv64_call(
            code,
            relocs,
            plan,
            pool,
            layout,
            call_save_xmms,
            &sig,
            sret_entry,
            &user_args,
            dst,
            ret_flags,
            target,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_c_abi_indirect_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    call_save_xmms: &[(u8, u8)],
    ctx: CAbiEmitContext<'_>,
    fn_ptr_slot: u16,
    dst: u16,
    ret_flags: u8,
    raw_call_args: &[CallArgEntry],
) -> bool {
    let (stripped, sig_idx_opt) = split_c_abi_call_args(raw_call_args);
    let Some(sig_idx) = sig_idx_opt else {
        return false;
    };
    let (sret_entry, user_args) = strip_sret_arg(stripped);
    let sig = ctx
        .c_abi_sigs
        .get(sig_idx as usize)
        .cloned()
        .unwrap_or_else(|| synthesize_fallback_sig(abi, &user_args, ret_flags, sret_entry.is_some(), false));
    let target = CCallTarget::Indirect { fn_ptr_slot };
    match abi {
        AbiKind::Win64 => win64::emit_win64_call(
            code,
            relocs,
            plan,
            pool,
            layout,
            &sig,
            sret_entry,
            &user_args,
            dst,
            ret_flags,
            target,
        ),
        _ => sysv64::emit_sysv64_call(
            code,
            relocs,
            plan,
            pool,
            layout,
            call_save_xmms,
            &sig,
            sret_entry,
            &user_args,
            dst,
            ret_flags,
            target,
        ),
    }
    true
}

const _: fn(&mut Vec<u8>, &RegAllocPlan, &[PhysReg], i32, u16, PhysReg) = store_vreg_wide;
const _: u8 = XMM1;

#[cfg(test)]
mod tests;
