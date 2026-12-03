//! Stack-descriptor `MirVecOp` lowering and cold-path shrink-wrapping for `isa::x86_64`.

use super::enc::{
    agg_slot_disp, emit_add_rsp, emit_load_rbp, emit_mov_reg_imm32, emit_pop64, emit_push64,
    emit_rbp_disp, emit_store_rbp, emit_store_rbp_imm32, emit_sub_rsp, emit_vec_rt_call,
    load_vreg, store_vreg, PhysReg, EAX, ECX,
};
use crate::core::AbiKind;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::MirVecOp;

#[inline]
fn emit_movsd_rsp(code: &mut Vec<u8>, is_store: bool, xmm: u8, off: usize) {
    code.push(0xF2);
    if xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, if is_store { 0x11 } else { 0x10 }]);
    let rf = (xmm & 7) << 3;
    if off == 0 {
        code.extend_from_slice(&[0x04 | rf, 0x24]);
    } else if off <= 127 {
        code.extend_from_slice(&[0x44 | rf, 0x24, off as u8]);
    } else {
        code.extend_from_slice(&[0x84 | rf, 0x24]);
        code.extend_from_slice(&(off as i32).to_le_bytes());
    }
}

fn collect_cold_caller_saves(
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
) -> (Vec<PhysReg>, Vec<u8>) {
    if plan.has_calls {
        return (Vec::new(), Vec::new());
    }
    let mut gp = Vec::new();
    for &idx in &plan.used_pool_indices {
        if let Some(&r) = pool.get(idx as usize) {
            if !r.callee_saved && !gp.iter().any(|&g: &PhysReg| g.hw == r.hw && g.ext == r.ext) {
                gp.push(r);
            }
        }
    }
    let mut xmms = Vec::new();
    for &idx in &plan.used_fp_pool_indices {
        let hw = (4 + idx).min(15);
        if (abi != AbiKind::Win64 || hw < 6) && !xmms.contains(&hw) {
            xmms.push(hw);
        }
    }
    (gp, xmms)
}

/// Emits capacity check (`len < cap`) and grows the vector via `RuntimeVecGrow` in a shrink-wrapped cold path.
fn emit_vec_ensure_cap(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    disp: i32,
    elem_bytes: i32,
) {
    code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
    emit_rbp_disp(code, 1, disp + 8);
    code.push(0x3B); // cmp ecx, [rbp + disp + 12] (cap)
    emit_rbp_disp(code, 1, disp + 12);

    let (gp_saves, xmm_saves) = collect_cold_caller_saves(abi, plan, pool);
    let shadow = if !plan.has_calls && abi == AbiKind::Win64 {
        32usize
    } else {
        0usize
    };
    let gp_bytes = gp_saves.len() * 8;
    let min_extra = shadow + xmm_saves.len() * 8;
    let extra_rsp = if gp_bytes == 0 && min_extra == 0 {
        0usize
    } else {
        ((gp_bytes + min_extra + 15) & !15) - gp_bytes
    };

    let mut cold = Vec::with_capacity(64);
    let mut cold_relocs = Vec::new();
    for &r in &gp_saves {
        emit_push64(&mut cold, r);
    }
    emit_sub_rsp(&mut cold, extra_rsp);
    for (i, &xmm) in xmm_saves.iter().enumerate() {
        emit_movsd_rsp(&mut cold, true, xmm, shadow + i * 8);
    }
    emit_vec_rt_call(
        &mut cold,
        &mut cold_relocs,
        abi,
        disp,
        elem_bytes,
        RelocTarget::RuntimeVecGrow,
    );
    for (i, &xmm) in xmm_saves.iter().enumerate() {
        emit_movsd_rsp(&mut cold, false, xmm, shadow + i * 8);
    }
    emit_add_rsp(&mut cold, extra_rsp);
    for &r in gp_saves.iter().rev() {
        emit_pop64(&mut cold, r);
    }

    if cold.len() <= 127 {
        code.extend_from_slice(&[0x72, cold.len() as u8]); // jb .has_cap (rel8)
    } else {
        code.extend_from_slice(&[0x0F, 0x82]); // jb .has_cap (rel32)
        code.extend_from_slice(&(cold.len() as i32).to_le_bytes());
    }
    let cold_base = code.len();
    code.extend_from_slice(&cold);
    for mut reloc in cold_relocs {
        reloc.call_offset += cold_base;
        relocs.push(reloc);
    }
}

/// Emits `mov eax, [rdx + off]` or `mov [rdx + off], eax` using shortest displacement encoding.
#[inline]
fn emit_rdx_off_u32(code: &mut Vec<u8>, is_store: bool, off: i32) {
    let opcode = if is_store { 0x89 } else { 0x8B };
    if off == 0 {
        code.extend_from_slice(&[opcode, 0x02]);
    } else if off <= 127 {
        code.extend_from_slice(&[opcode, 0x42, off as u8]);
    } else {
        code.extend_from_slice(&[opcode, 0x82]);
        code.extend_from_slice(&off.to_le_bytes());
    }
}

/// Emits `mov r32, [rdx + rcx*scale + disp]` or `mov [rdx + rcx*scale + disp], r32`.
#[inline]
fn emit_rdx_rcx_sib32(
    code: &mut Vec<u8>,
    is_store: bool,
    reg: PhysReg,
    scale_bits: u8,
    disp: i32,
) {
    if reg.ext {
        code.push(0x44);
    }
    code.push(if is_store { 0x89 } else { 0x8B });
    let sib = (scale_bits << 6) | 0x0A;
    if disp == 0 {
        code.extend_from_slice(&[(reg.hw << 3) | 0x04, sib]);
    } else if (-128..=127).contains(&disp) {
        code.extend_from_slice(&[0x44 | (reg.hw << 3), sib, disp as i8 as u8]);
    } else {
        code.extend_from_slice(&[0x84 | (reg.hw << 3), sib]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Scales `rcx` by `stride * 4` when `stride > 2` and returns the SIB `scale_bits` (`0..=3`).
#[inline]
fn emit_scale_rcx_for_stride(code: &mut Vec<u8>, stride: usize) -> u8 {
    if stride == 1 {
        2 // *4
    } else if stride == 2 {
        3 // *8
    } else if stride.is_power_of_two() {
        let shift = (stride * 4).trailing_zeros() as u8;
        code.extend_from_slice(&[0x48, 0xC1, 0xE1, shift]); // shl rcx, shift
        0 // *1
    } else {
        let elem_bytes = (stride * 4) as i32;
        if elem_bytes <= 127 {
            code.extend_from_slice(&[0x48, 0x6B, 0xC9, elem_bytes as u8]); // imul rcx, rcx, imm8
        } else {
            code.extend_from_slice(&[0x48, 0x69, 0xC9]); // imul rcx, rcx, imm32
            code.extend_from_slice(&elem_bytes.to_le_bytes());
        }
        0 // *1
    }
}

/// Emits `MirVecOp` lowering sequences against stack-allocated `{ ptr, len, cap }` descriptors.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vec_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    spill_slots: usize,
    agg_slots: usize,
    strings: &[String],
    vop: MirVecOp,
) {
    match vop {
        MirVecOp::Init { base_slot } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + disp], rax
            emit_rbp_disp(code, 0, disp);
            code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + disp + 8], rax
            emit_rbp_disp(code, 0, disp + 8);
        }
        MirVecOp::InitStaticStr { base_slot, str_idx } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            let str_len = strings.get(str_idx as usize).map(|s| s.len()).unwrap_or(0) as i32;
            let lea_off = code.len();
            code.extend_from_slice(&[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]); // lea rax, [rip + 0]
            relocs.push(CodeReloc {
                call_offset: lea_off,
                target: RelocTarget::RodataAddr { str_idx },
                addr_load_offset: Some(lea_off),
                aux_addr_load_offset: None,
            });
            code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + disp], rax
            emit_rbp_disp(code, EAX.hw, disp);
            emit_store_rbp_imm32(code, disp + 8, str_len);
            emit_store_rbp_imm32(code, disp + 12, 0);
        }
        MirVecOp::Get {
            dst,
            base_slot,
            index_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            code.push(0x8B); // mov edx, [rbp + disp + 8] (len)
            emit_rbp_disp(code, 2, disp + 8);
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            code.extend_from_slice(&[0x39, 0xD1]); // cmp ecx, edx
            code.push(0x73); // jae .oob
            let jae_rel = code.len();
            code.push(0);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x8B, 0x04, 0x8A]); // mov eax, [rdx + rcx*4]
            code[jae_rel] = (code.len() - (jae_rel + 1)) as u8;
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
        MirVecOp::GetUnchecked {
            dst,
            base_slot,
            index_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
            emit_rbp_disp(code, 2, disp);
            match plan.loc_of(dst) {
                RegLocation::Phys(idx) => {
                    emit_rdx_rcx_sib32(code, false, pool[idx as usize], 2, 0);
                }
                RegLocation::Spill(_) => {
                    code.extend_from_slice(&[0x8B, 0x04, 0x8A]); // mov eax, [rdx + rcx*4]
                    store_vreg(code, plan, pool, cs_bytes, dst, EAX);
                }
            }
        }
        MirVecOp::Set {
            base_slot,
            index_reg,
            val_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            load_vreg(code, plan, pool, cs_bytes, EAX, val_reg);
            code.push(0x8B); // mov edx, [rbp + disp + 8] (len)
            emit_rbp_disp(code, 2, disp + 8);
            code.extend_from_slice(&[0x39, 0xD1]); // cmp ecx, edx
            code.push(0x73); // jae .oob
            let jae_rel = code.len();
            code.push(0);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x89, 0x04, 0x8A]); // mov [rdx + rcx*4], eax
            code[jae_rel] = (code.len() - (jae_rel + 1)) as u8;
        }
        MirVecOp::SetUnchecked {
            base_slot,
            index_reg,
            val_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            let src_phys = match plan.loc_of(val_reg) {
                RegLocation::Phys(idx) => pool[idx as usize],
                RegLocation::Spill(_) => {
                    load_vreg(code, plan, pool, cs_bytes, EAX, val_reg);
                    EAX
                }
            };
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
            emit_rbp_disp(code, 2, disp);
            emit_rdx_rcx_sib32(code, true, src_phys, 2, 0);
        }
        MirVecOp::PopOption {
            base_slot,
            dst_opt_slot,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            let opt_disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_opt_slot);
            code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
            emit_rbp_disp(code, 1, disp + 8);
            code.extend_from_slice(&[0x85, 0xC9]); // test ecx, ecx
            code.push(0x75); // jnz .non_empty
            let jnz_rel = code.len();
            code.push(0);

            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + opt_disp], rax
            emit_rbp_disp(code, 0, opt_disp);
            code.push(0xEB); // jmp .done
            let jmp_done_rel = code.len();
            code.push(0);

            code[jnz_rel] = (code.len() - (jnz_rel + 1)) as u8;
            code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
            code.push(0x89); // mov [rbp + disp + 8], ecx
            emit_rbp_disp(code, 1, disp + 8);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x8B, 0x04, 0x8A]); // mov eax, [rdx + rcx*4]
            emit_store_rbp_imm32(code, opt_disp, 1);
            code.push(0x89); // mov [rbp + opt_disp + 4], eax
            emit_rbp_disp(code, 0, opt_disp + 4);
            code[jmp_done_rel] = (code.len() - (jmp_done_rel + 1)) as u8;
        }
        MirVecOp::Push { base_slot, val_reg } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            emit_vec_ensure_cap(code, relocs, abi, plan, pool, disp, 4);
            load_vreg(code, plan, pool, cs_bytes, EAX, val_reg);
            code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
            emit_rbp_disp(code, 1, disp + 8);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x89, 0x04, 0x8A]); // mov [rdx + rcx*4], eax
            code.extend_from_slice(&[0xFF, 0xC1]); // inc ecx
            code.push(0x89); // mov [rbp + disp + 8], ecx
            emit_rbp_disp(code, 1, disp + 8);
        }
        MirVecOp::PushSlots {
            base_slot,
            src_slot,
            stride_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            let elem_bytes = (stride * 4) as i32;
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            emit_vec_ensure_cap(code, relocs, abi, plan, pool, disp, elem_bytes);
            code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
            emit_rbp_disp(code, 1, disp + 8);
            code.extend_from_slice(&[0x69, 0xC9]); // imul ecx, ecx, elem_bytes
            code.extend_from_slice(&elem_bytes.to_le_bytes());
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
            for k in 0..stride {
                let sdisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, src_slot + k as u16);
                emit_load_rbp(code, EAX, sdisp);
                emit_rdx_off_u32(code, true, (k * 4) as i32);
            }
            code.push(0x8B); // mov ecx, [rbp + disp + 8]
            emit_rbp_disp(code, 1, disp + 8);
            code.extend_from_slice(&[0xFF, 0xC1, 0x89]); // inc ecx; mov [rbp + disp + 8], ecx
            emit_rbp_disp(code, 1, disp + 8);
        }
        MirVecOp::GetSlots {
            dst_slot,
            base_slot,
            index_reg,
            stride_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            let elem_bytes = (stride * 4) as i32;
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            code.push(0x8B); // mov edx, [rbp + disp + 8]
            emit_rbp_disp(code, 2, disp + 8);
            code.extend_from_slice(&[0x39, 0xD1, 0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // cmp ecx, edx; jb .in_bounds
            let jb_next = code.len();
            for k in 0..stride {
                let ddisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_slot + k as u16);
                emit_store_rbp_imm32(code, ddisp, 0);
            }
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp .done
            let jmp_next = code.len();
            let in_bounds_rel = (jmp_next - jb_next) as i32;
            code[jb_next - 4..jb_next].copy_from_slice(&in_bounds_rel.to_le_bytes());

            code.extend_from_slice(&[0x69, 0xC9]); // imul ecx, ecx, elem_bytes
            code.extend_from_slice(&elem_bytes.to_le_bytes());
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
            for k in 0..stride {
                emit_rdx_off_u32(code, false, (k * 4) as i32);
                let ddisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_slot + k as u16);
                emit_store_rbp(code, ddisp, EAX);
            }
            let done_rel = (code.len() - jmp_next) as i32;
            code[jmp_next - 4..jmp_next].copy_from_slice(&done_rel.to_le_bytes());
        }
        MirVecOp::SetSlots {
            base_slot,
            index_reg,
            src_slot,
            stride_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            let elem_bytes = (stride * 4) as i32;
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            code.push(0x8B); // mov edx, [rbp + disp + 8]
            emit_rbp_disp(code, 2, disp + 8);
            code.extend_from_slice(&[0x39, 0xD1, 0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // cmp ecx, edx; jae .done
            let jae_next = code.len();
            code.extend_from_slice(&[0x69, 0xC9]); // imul ecx, ecx, elem_bytes
            code.extend_from_slice(&elem_bytes.to_le_bytes());
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
            for k in 0..stride {
                let sdisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, src_slot + k as u16);
                emit_load_rbp(code, EAX, sdisp);
                emit_rdx_off_u32(code, true, (k * 4) as i32);
            }
            let done_rel = (code.len() - jae_next) as i32;
            code[jae_next - 4..jae_next].copy_from_slice(&done_rel.to_le_bytes());
        }
        MirVecOp::GetSlotField {
            dst,
            base_slot,
            index_reg,
            stride_slots,
            field_offset_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            if (field_offset_slots as usize) >= stride {
                match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => emit_mov_reg_imm32(code, pool[idx as usize], 0),
                    RegLocation::Spill(_) => {
                        emit_mov_reg_imm32(code, EAX, 0);
                        store_vreg(code, plan, pool, cs_bytes, dst, EAX);
                    }
                }
            } else {
                let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                let field_bytes = (field_offset_slots as i32) * 4;
                load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
                let dst_phys_opt = match plan.loc_of(dst) {
                    RegLocation::Phys(idx) => Some(pool[idx as usize]),
                    RegLocation::Spill(_) => None,
                };
                let res_reg = dst_phys_opt.unwrap_or(EAX);
                emit_mov_reg_imm32(code, res_reg, 0);
                code.push(0x8B); // mov edx, [rbp + disp + 8] (len)
                emit_rbp_disp(code, 2, disp + 8);
                code.extend_from_slice(&[0x39, 0xD1, 0x73]); // cmp ecx, edx; jae .oob
                let jae_rel = code.len();
                code.push(0);
                code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
                emit_rbp_disp(code, 2, disp);
                let scale_bits = emit_scale_rcx_for_stride(code, stride);
                emit_rdx_rcx_sib32(code, false, res_reg, scale_bits, field_bytes);
                code[jae_rel] = (code.len() - (jae_rel + 1)) as u8;
                if dst_phys_opt.is_none() {
                    store_vreg(code, plan, pool, cs_bytes, dst, EAX);
                }
            }
        }
        MirVecOp::SetSlotField {
            base_slot,
            index_reg,
            src,
            stride_slots,
            field_offset_slots,
        } => {
            let stride = stride_slots.max(1) as usize;
            if (field_offset_slots as usize) < stride {
                let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                let field_bytes = (field_offset_slots as i32) * 4;
                load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
                code.push(0x8B); // mov edx, [rbp + disp + 8] (len)
                emit_rbp_disp(code, 2, disp + 8);
                code.extend_from_slice(&[0x39, 0xD1, 0x73]); // cmp ecx, edx; jae .oob
                let jae_rel = code.len();
                code.push(0);
                let val_reg = match plan.loc_of(src) {
                    RegLocation::Phys(idx) => pool[idx as usize],
                    RegLocation::Spill(_) => {
                        load_vreg(code, plan, pool, cs_bytes, EAX, src);
                        EAX
                    }
                };
                code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
                emit_rbp_disp(code, 2, disp);
                let scale_bits = emit_scale_rcx_for_stride(code, stride);
                emit_rdx_rcx_sib32(code, true, val_reg, scale_bits, field_bytes);
                code[jae_rel] = (code.len() - (jae_rel + 1)) as u8;
            }
        }
        MirVecOp::PushByte {
            base_slot,
            byte_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            emit_vec_ensure_cap(code, relocs, abi, plan, pool, disp, 1);
            load_vreg(code, plan, pool, cs_bytes, EAX, byte_reg);
            code.push(0x8B); // mov ecx, [rbp + disp + 8]
            emit_rbp_disp(code, 1, disp + 8);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x88, 0x04, 0x0A]); // mov [rdx + rcx], al
            code.extend_from_slice(&[0xFF, 0xC1, 0x89]); // inc ecx; mov [rbp + disp + 8], ecx
            emit_rbp_disp(code, 1, disp + 8);
        }
        MirVecOp::GetByte {
            dst,
            base_slot,
            index_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            load_vreg(code, plan, pool, cs_bytes, ECX, index_reg);
            code.push(0x8B); // mov edx, [rbp + disp + 8]
            emit_rbp_disp(code, 2, disp + 8);
            code.extend_from_slice(&[0x31, 0xC0, 0x39, 0xD1, 0x73]); // xor eax,eax; cmp ecx,edx; jae .oob
            let jae_rel = code.len();
            code.push(0);
            code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
            emit_rbp_disp(code, 2, disp);
            code.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0A]); // movzx eax, byte ptr [rdx + rcx]
            code[jae_rel] = (code.len() - (jae_rel + 1)) as u8;
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
        MirVecOp::PrintDynStr { base_slot } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            match abi {
                AbiKind::Win64 => {
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rcx, [rbp + disp]
                    emit_rbp_disp(code, 1, disp);
                    code.push(0x8B); // mov edx, [rbp + disp + 8]
                    emit_rbp_disp(code, 2, disp + 8);
                    code.extend_from_slice(&[0x85, 0xD2, 0x74, 0x05]); // test edx, edx; jz +5
                }
                _ => {
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rdi, [rbp + disp]
                    emit_rbp_disp(code, 7, disp);
                    code.push(0x8B); // mov esi, [rbp + disp + 8]
                    emit_rbp_disp(code, 6, disp + 8);
                    code.extend_from_slice(&[0x85, 0xF6, 0x74, 0x05]); // test esi, esi; jz +5
                }
            }
            let call_offset = super::enc::emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimePrintDynStr,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        MirVecOp::AllocZero {
            base_slot,
            stride_slots,
        } => {
            let elem_bytes = (stride_slots.max(1) as i32) * 4;
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            emit_store_rbp_imm32(code, disp, 0);
            emit_store_rbp_imm32(code, disp + 4, 0);
            emit_store_rbp_imm32(code, disp + 8, 0);
            emit_vec_rt_call(code, relocs, abi, disp, elem_bytes, RelocTarget::RuntimeVecGrow);
            emit_load_rbp(code, EAX, disp + 12);
            emit_store_rbp(code, disp + 8, EAX);
        }
        MirVecOp::Free {
            base_slot,
            elem_bytes,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            emit_vec_rt_call(
                code,
                relocs,
                abi,
                disp,
                elem_bytes.max(1) as i32,
                RelocTarget::RuntimeVecFree,
            );
        }
    }
}
