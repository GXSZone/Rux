//! Byte-accurate raw pointer and aggregate stack-slot lowering for `isa::x86_64`.

use super::enc::{emit_rbp_disp, load_vreg, load_vreg_wide, store_vreg_wide, PhysReg, EAX, EDX};
use super::fp::{self, FrameLayout};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirPtrOffsetSpec, MirPtrOp};

#[derive(Clone, Copy)]
enum MemBase {
    Rbp,
    Rdx,
}

#[inline]
fn emit_rdx_disp(code: &mut Vec<u8>, reg_field: u8, disp: i32) {
    if disp == 0 {
        code.push((reg_field << 3) | 0x02);
    } else if (-128..=127).contains(&disp) {
        code.push(0x42 | (reg_field << 3));
        code.push(disp as i8 as u8);
    } else {
        code.push(0x82 | (reg_field << 3));
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_mem_modrm(code: &mut Vec<u8>, base: MemBase, reg_field: u8, disp: i32) {
    match base {
        MemBase::Rbp => emit_rbp_disp(code, reg_field, disp),
        MemBase::Rdx => emit_rdx_disp(code, reg_field, disp),
    }
}

/// Loads `[rbp + ptr_disp]` into `rdx`, adding `byte_offset` directly if `> i32::MAX`.
#[inline]
fn emit_load_ptr_plus_uoff(code: &mut Vec<u8>, ptr_disp: i32, byte_offset: u32) -> i32 {
    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + ptr_disp]
    emit_rbp_disp(code, EDX.hw, ptr_disp);
    if byte_offset <= i32::MAX as u32 {
        byte_offset as i32
    } else {
        code.push(0xB8); // mov eax, imm32 (zero-extends into rax)
        code.extend_from_slice(&byte_offset.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x01, 0xC2]); // add rdx, rax
        0
    }
}

/// Resolves `[rbp + base_disp + byte_offset]` without 32-bit signed displacement overflow.
#[inline]
fn resolve_stack_byte_base(code: &mut Vec<u8>, base_disp: i32, byte_offset: u32) -> (MemBase, i32) {
    let sum = (base_disp as i64) + (byte_offset as i64);
    if let Ok(disp32) = i32::try_from(sum) {
        (MemBase::Rbp, disp32)
    } else {
        code.extend_from_slice(&[0x48, 0x8D]); // lea rdx, [rbp + base_disp]
        emit_rbp_disp(code, EDX.hw, base_disp);
        code.push(0xB8); // mov eax, byte_offset
        code.extend_from_slice(&byte_offset.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x01, 0xC2]); // add rdx, rax
        (MemBase::Rdx, 0)
    }
}

fn emit_mem_load_sized(
    code: &mut Vec<u8>,
    base: MemBase,
    disp: i32,
    width_bytes: u8,
    signed: bool,
) {
    match width_bytes {
        0 => code.extend_from_slice(&[0x31, 0xC0]), // xor eax, eax
        1 => {
            code.extend_from_slice(&[0x0F, if signed { 0xBE } else { 0xB6 }]);
            emit_mem_modrm(code, base, 0, disp);
        }
        2 => {
            code.extend_from_slice(&[0x0F, if signed { 0xBF } else { 0xB7 }]);
            emit_mem_modrm(code, base, 0, disp);
        }
        4 => {
            code.push(0x8B);
            emit_mem_modrm(code, base, 0, disp);
        }
        8 => {
            code.extend_from_slice(&[0x48, 0x8B]);
            emit_mem_modrm(code, base, 0, disp);
        }
        _ => unreachable!("unsupported byte load width: {}", width_bytes),
    }
}

fn emit_mem_store_sized(code: &mut Vec<u8>, base: MemBase, disp: i32, width_bytes: u8) {
    match width_bytes {
        0 => {}
        1 => {
            // Always stores from `al` (`reg=0`) to avoid `ah`/`ch`/`dh`/`bh` encoding pitfalls.
            code.push(0x88);
            emit_mem_modrm(code, base, 0, disp);
        }
        2 => {
            code.extend_from_slice(&[0x66, 0x89]);
            emit_mem_modrm(code, base, 0, disp);
        }
        4 => {
            code.push(0x89);
            emit_mem_modrm(code, base, 0, disp);
        }
        8 => {
            code.extend_from_slice(&[0x48, 0x89]);
            emit_mem_modrm(code, base, 0, disp);
        }
        _ => unreachable!("unsupported byte store width: {}", width_bytes),
    }
}

#[inline]
fn emit_sse_rdx(code: &mut Vec<u8>, is_f64: bool, is_store: bool, xmm: u8, disp: i32) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    if xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, if is_store { 0x11 } else { 0x10 }]);
    emit_rdx_disp(code, xmm & 7, disp);
}

fn emit_offset_bytes(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    dst_ptr_slot: u16,
    src_ptr_slot: u16,
    static_bytes: i32,
    index_reg: u16,
    elem_bytes: u32,
    has_index: bool,
) {
    let src_disp = layout.agg_slot_disp(src_ptr_slot);
    let dst_disp = layout.agg_slot_disp(dst_ptr_slot);
    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + src_disp]
    emit_rbp_disp(code, EDX.hw, src_disp);

    if static_bytes != 0 {
        if (-128..=127).contains(&static_bytes) {
            code.extend_from_slice(&[0x48, 0x83, 0xC2, static_bytes as i8 as u8]);
        } else {
            code.extend_from_slice(&[0x48, 0x81, 0xC2]);
            code.extend_from_slice(&static_bytes.to_le_bytes());
        }
    }

    if has_index && elem_bytes != 0 {
        load_vreg(code, plan, pool, layout.cs_bytes, EAX, index_reg);
        code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
        match elem_bytes {
            1 => code.extend_from_slice(&[0x48, 0x01, 0xCA]), // add rdx, rcx
            2 => code.extend_from_slice(&[0x48, 0x8D, 0x14, 0x4A]), // lea rdx, [rdx + rcx*2]
            4 => code.extend_from_slice(&[0x48, 0x8D, 0x14, 0x8A]), // lea rdx, [rdx + rcx*4]
            8 => code.extend_from_slice(&[0x48, 0x8D, 0x14, 0xCA]), // lea rdx, [rdx + rcx*8]
            _ => {
                if let Ok(imm8) = i8::try_from(elem_bytes) {
                    code.extend_from_slice(&[0x48, 0x6B, 0xC9, imm8 as u8]); // imul rcx, rcx, imm8
                } else if let Ok(imm32) = i32::try_from(elem_bytes) {
                    code.extend_from_slice(&[0x48, 0x69, 0xC9]); // imul rcx, rcx, imm32
                    code.extend_from_slice(&imm32.to_le_bytes());
                } else {
                    code.push(0xB8); // mov eax, elem_bytes
                    code.extend_from_slice(&elem_bytes.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC8]); // imul rcx, rax
                }
                code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
            }
        }
    }

    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + dst_disp], rdx
    emit_rbp_disp(code, EDX.hw, dst_disp);
}

/// Emits x86-64 machine code for the 10 byte-accurate `MirPtrOp` variants.
pub(super) fn emit_byte_ptr_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    ptr_offsets: &[MirPtrOffsetSpec],
    pop: MirPtrOp,
) {
    match pop {
        MirPtrOp::OffsetBytes {
            spec_idx,
            index_reg,
            has_index,
        } => {
            if let Some(&MirPtrOffsetSpec {
                dst_ptr_slot,
                src_ptr_slot,
                static_bytes,
                elem_bytes,
            }) = ptr_offsets.get(spec_idx as usize)
            {
                emit_offset_bytes(
                    code,
                    plan,
                    pool,
                    layout,
                    dst_ptr_slot,
                    src_ptr_slot,
                    static_bytes,
                    index_reg,
                    elem_bytes,
                    has_index,
                );
            }
        }
        MirPtrOp::LoadFromPtrBytes {
            dst,
            ptr_slot,
            byte_offset,
            width_bytes,
            signed,
        } => {
            let off = emit_load_ptr_plus_uoff(code, layout.agg_slot_disp(ptr_slot), byte_offset);
            emit_mem_load_sized(code, MemBase::Rdx, off, width_bytes, signed);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        MirPtrOp::StoreToPtrBytes {
            ptr_slot,
            byte_offset,
            src,
            width_bytes,
        } => {
            let off = emit_load_ptr_plus_uoff(code, layout.agg_slot_disp(ptr_slot), byte_offset);
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
            emit_mem_store_sized(code, MemBase::Rdx, off, width_bytes);
        }
        MirPtrOp::LoadFloatFromPtr {
            dst,
            ptr_slot,
            byte_offset,
            is_f64,
        } => {
            let off = emit_load_ptr_plus_uoff(code, layout.agg_slot_disp(ptr_slot), byte_offset);
            let dst_xmm = match plan.fp_loc_of(dst) {
                RegLocation::Phys(idx) => fp::fp_phys_reg(plan.has_calls, idx),
                RegLocation::Spill(_) => fp::XMM0,
            };
            emit_sse_rdx(code, is_f64, false, dst_xmm, off);
            if let RegLocation::Spill(slot) = plan.fp_loc_of(dst) {
                fp::emit_sse_store_rbp(code, is_f64, layout.fp_spill_disp(slot), fp::XMM0);
            }
        }
        MirPtrOp::StoreFloatToPtr {
            ptr_slot,
            byte_offset,
            src,
            is_f64,
        } => {
            let off = emit_load_ptr_plus_uoff(code, layout.agg_slot_disp(ptr_slot), byte_offset);
            let src_xmm = match plan.fp_loc_of(src) {
                RegLocation::Phys(idx) => fp::fp_phys_reg(plan.has_calls, idx),
                RegLocation::Spill(slot) => {
                    fp::emit_sse_load_rbp(code, is_f64, fp::XMM0, layout.fp_spill_disp(slot));
                    fp::XMM0
                }
            };
            emit_sse_rdx(code, is_f64, true, src_xmm, off);
        }
        MirPtrOp::StackLoadBytes {
            dst,
            base_slot,
            byte_offset,
            width_bytes,
            signed,
        } => {
            let (base, disp) =
                resolve_stack_byte_base(code, layout.agg_slot_disp(base_slot), byte_offset);
            emit_mem_load_sized(code, base, disp, width_bytes, signed);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        MirPtrOp::StackStoreBytes {
            base_slot,
            byte_offset,
            src,
            width_bytes,
        } => {
            let (base, disp) =
                resolve_stack_byte_base(code, layout.agg_slot_disp(base_slot), byte_offset);
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
            emit_mem_store_sized(code, base, disp, width_bytes);
        }
        MirPtrOp::PtrFromInt {
            dst_ptr_slot,
            addr_reg,
        } => {
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, addr_reg);
            code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + dst_disp], rax
            emit_rbp_disp(code, EAX.hw, layout.agg_slot_disp(dst_ptr_slot));
        }
        MirPtrOp::PtrToInt { dst, ptr_slot } => {
            code.extend_from_slice(&[0x48, 0x8B]); // mov rax, [rbp + ptr_disp]
            emit_rbp_disp(code, EAX.hw, layout.agg_slot_disp(ptr_slot));
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }
        MirPtrOp::CopyPtrSlot {
            dst_ptr_slot,
            src_ptr_slot,
        } => {
            if dst_ptr_slot != src_ptr_slot {
                code.extend_from_slice(&[0x48, 0x8B]); // mov rax, [rbp + src_disp]
                emit_rbp_disp(code, EAX.hw, layout.agg_slot_disp(src_ptr_slot));
                code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + dst_disp], rax
                emit_rbp_disp(code, EAX.hw, layout.agg_slot_disp(dst_ptr_slot));
            }
        }
        _ => unreachable!("legacy MirPtrOp dispatched in mod.rs"),
    }
}
