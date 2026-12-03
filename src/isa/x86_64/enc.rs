//! Low-level x86-64 machine-code encoding primitives (Win64 & SysV64 dual ABI).

use crate::core::{AbiKind, BinaryOp};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::MirVecOp;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PhysReg {
    pub(super) hw: u8,
    pub(super) ext: bool,
    pub(super) callee_saved: bool,
}

impl PhysReg {
    const fn new(hw: u8, ext: bool, callee_saved: bool) -> Self {
        Self {
            hw,
            ext,
            callee_saved,
        }
    }
}

pub(super) const EAX: PhysReg = PhysReg::new(0, false, false);
pub(super) const ECX: PhysReg = PhysReg::new(1, false, false);
pub(super) const EDX: PhysReg = PhysReg::new(2, false, false);
pub(super) const EBX: PhysReg = PhysReg::new(3, false, true);
pub(super) const ESI: PhysReg = PhysReg::new(6, false, false);
pub(super) const EDI: PhysReg = PhysReg::new(7, false, false);
pub(super) const R8D: PhysReg = PhysReg::new(0, true, false);
pub(super) const R9D: PhysReg = PhysReg::new(1, true, false);
pub(super) const R10D: PhysReg = PhysReg::new(2, true, false);
pub(super) const R11D: PhysReg = PhysReg::new(3, true, false);
pub(super) const R12D: PhysReg = PhysReg::new(4, true, true);
pub(super) const R13D: PhysReg = PhysReg::new(5, true, true);
pub(super) const R14D: PhysReg = PhysReg::new(6, true, true);
pub(super) const R15D: PhysReg = PhysReg::new(7, true, true);

/// Leaf-function register pool (7 registers; disjoint from `rax`, `rcx`, `rdx`, `rsi`, `rdi`, `r8`, `r9`).
pub(super) const LEAF_POOL: [PhysReg; 7] = [R10D, R11D, EBX, R12D, R13D, R14D, R15D];

/// Non-leaf register pool (5 ABI-universal callee-saved registers preserved across Win64 & SysV64 calls).
pub(super) const CALL_POOL: [PhysReg; 5] = [EBX, R12D, R13D, R14D, R15D];

const WIN64_ARG_REGS: [PhysReg; 4] = [ECX, EDX, R8D, R9D];
const SYSV64_ARG_REGS: [PhysReg; 6] = [EDI, ESI, EDX, ECX, R8D, R9D];

#[derive(Debug, Clone, Copy)]
pub(super) struct BranchFixup {
    pub(super) pc: usize,
    pub(super) disp_offset: usize,
    pub(super) next_ip: usize,
    pub(super) target_label: u16,
    pub(super) is_short: bool,
}

/// Emits a conditional or unconditional branch with optional short-jump relaxation.
pub(super) fn emit_branch(
    code: &mut Vec<u8>,
    label_offsets: &HashMap<u16, usize>,
    fixups: &mut Vec<BranchFixup>,
    short_pcs: &HashSet<usize>,
    pc: usize,
    target_label: u16,
    jcc_opcode: Option<u8>,
) {
    if let Some(&target_off) = label_offsets.get(&target_label) {
        let rel = target_off as isize - (code.len() as isize + 2);
        if (-128..=127).contains(&rel) {
            let short_op = jcc_opcode.map_or(0xEB, |op| op - 0x10);
            code.extend_from_slice(&[short_op, rel as i8 as u8]);
            return;
        }
    }
    if short_pcs.contains(&pc) {
        let short_op = jcc_opcode.map_or(0xEB, |op| op - 0x10);
        code.extend_from_slice(&[short_op, 0x00]);
        let next_ip = code.len();
        fixups.push(BranchFixup {
            pc,
            disp_offset: next_ip - 1,
            next_ip,
            target_label,
            is_short: true,
        });
    } else {
        if let Some(op) = jcc_opcode {
            code.extend_from_slice(&[0x0F, op, 0x00, 0x00, 0x00, 0x00]);
        } else {
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        }
        let next_ip = code.len();
        fixups.push(BranchFixup {
            pc,
            disp_offset: next_ip - 4,
            next_ip,
            target_label,
            is_short: false,
        });
    }
}

#[inline]
pub(super) fn arg_regs(abi: AbiKind) -> &'static [PhysReg] {
    match abi {
        AbiKind::Win64 => &WIN64_ARG_REGS,
        AbiKind::SysV64 | AbiKind::Aapcs64 => &SYSV64_ARG_REGS,
    }
}

#[inline]
pub(super) fn spill_disp(cs_bytes: i32, slot: u16, wide_frame: bool) -> i32 {
    let stride = if wide_frame { 8 } else { 4 };
    -(cs_bytes + (slot as i32 + 1) * stride)
}

#[inline]
pub(super) fn agg_slot_disp(
    cs_bytes: i32,
    spill_slots: usize,
    agg_slots: usize,
    slot: u16,
) -> i32 {
    let spill_bytes = (spill_slots * 4) as i32;
    let agg_bytes = (agg_slots * 4) as i32;
    -(cs_bytes + spill_bytes + agg_bytes) + (slot as i32) * 4
}

#[inline]
pub(super) fn emit_push64(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x41);
    }
    code.push(0x50 + reg.hw);
}

#[inline]
pub(super) fn emit_pop64(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x41);
    }
    code.push(0x58 + reg.hw);
}

#[inline]
pub(super) fn emit_sub_rsp(code: &mut Vec<u8>, bytes: usize) {
    if bytes == 0 {
        return;
    }
    if bytes <= 127 {
        code.extend_from_slice(&[0x48, 0x83, 0xEC, bytes as u8]);
    } else {
        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
        code.extend_from_slice(&(bytes as i32).to_le_bytes());
    }
}

#[inline]
pub(super) fn emit_add_rsp(code: &mut Vec<u8>, bytes: usize) {
    if bytes == 0 {
        return;
    }
    if bytes <= 127 {
        code.extend_from_slice(&[0x48, 0x83, 0xC4, bytes as u8]);
    } else {
        code.extend_from_slice(&[0x48, 0x81, 0xC4]);
        code.extend_from_slice(&(bytes as i32).to_le_bytes());
    }
}

#[inline]
pub(super) fn emit_epilogue(
    code: &mut Vec<u8>,
    omit_frame: bool,
    saved_regs: &[PhysReg],
    sub_rsp: usize,
) {
    if omit_frame {
        code.push(0xC3);
    } else if saved_regs.is_empty() {
        code.extend_from_slice(&[0xC9, 0xC3]);
    } else {
        emit_add_rsp(code, sub_rsp);
        for &reg in saved_regs.iter().rev() {
            emit_pop64(code, reg);
        }
        code.extend_from_slice(&[0x5D, 0xC3]);
    }
}

#[inline]
pub(super) fn emit_mov_reg_imm32(code: &mut Vec<u8>, dst: PhysReg, imm: i32) {
    if imm == 0 {
        if dst.ext {
            code.push(0x45);
        }
        code.push(0x31);
        code.push(0xC0 | (dst.hw << 3) | dst.hw);
    } else if (-128..=127).contains(&imm) {
        code.push(0x6A);
        code.push(imm as i8 as u8);
        emit_pop64(code, dst);
    } else {
        if dst.ext {
            code.push(0x41);
        }
        code.push(0xB8 + dst.hw);
        code.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
pub(super) fn emit_mov_rr32(code: &mut Vec<u8>, dst: PhysReg, src: PhysReg) {
    if dst.hw == src.hw && dst.ext == src.ext {
        return;
    }
    let rex = (if src.ext { 0x04 } else { 0 }) | (if dst.ext { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.push(0x89);
    code.push(0xC0 | (src.hw << 3) | dst.hw);
}

#[inline]
pub(super) fn emit_mov_rr64(code: &mut Vec<u8>, dst: PhysReg, src: PhysReg) {
    if dst.hw == src.hw && dst.ext == src.ext {
        return;
    }
    let rex = 0x48 | (if src.ext { 0x04 } else { 0 }) | (if dst.ext { 0x01 } else { 0 });
    code.push(rex);
    code.push(0x89);
    code.push(0xC0 | (src.hw << 3) | dst.hw);
}

pub(super) fn emit_mov_reg_imm64(code: &mut Vec<u8>, dst: PhysReg, imm: u64) {
    if imm == 0 {
        if dst.ext {
            code.push(0x45);
        }
        code.push(0x31);
        code.push(0xC0 | (dst.hw << 3) | dst.hw);
    } else if imm <= u32::MAX as u64 {
        if dst.ext {
            code.push(0x41);
        }
        code.push(0xB8 + dst.hw);
        code.extend_from_slice(&(imm as u32).to_le_bytes());
    } else if let Ok(s32) = i32::try_from(imm as i64) {
        let rex = 0x48 | if dst.ext { 0x01 } else { 0 };
        code.extend_from_slice(&[rex, 0xC7, 0xC0 | dst.hw]);
        code.extend_from_slice(&s32.to_le_bytes());
    } else {
        let rex = 0x48 | if dst.ext { 0x01 } else { 0 };
        code.push(rex);
        code.push(0xB8 + dst.hw);
        code.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
pub(super) fn emit_rbp_disp(code: &mut Vec<u8>, reg_field: u8, disp: i32) {
    if (-128..=127).contains(&disp) {
        code.push(0x45 | (reg_field << 3));
        code.push(disp as i8 as u8);
    } else {
        code.push(0x85 | (reg_field << 3));
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Emits `(desc_ptr, elem_bytes)` ABI setup and calls a vector runtime helper (`RuntimeVecGrow`/`RuntimeVecFree`).
pub(super) fn emit_vec_rt_call(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    disp: i32,
    elem_bytes: i32,
    target: RelocTarget,
) {
    match abi {
        AbiKind::Win64 => {
            code.extend_from_slice(&[0x48, 0x8D]); // lea rcx, [rbp + disp]
            emit_rbp_disp(code, 1, disp);
            // `VirtualFree` ignores element stride; skip `rdx` setup for Win64 `Free`.
            if !matches!(target, RelocTarget::RuntimeVecFree) {
                if (0..=127).contains(&elem_bytes) {
                    code.extend_from_slice(&[0x6A, elem_bytes as u8, 0x5A]); // push imm8; pop rdx
                } else {
                    code.push(0xBA); // mov edx, elem_bytes
                    code.extend_from_slice(&elem_bytes.to_le_bytes());
                }
            }
        }
        _ => {
            code.extend_from_slice(&[0x48, 0x8D]); // lea rdi, [rbp + disp]
            emit_rbp_disp(code, 7, disp);
            if (0..=127).contains(&elem_bytes) {
                code.extend_from_slice(&[0x6A, elem_bytes as u8, 0x5E]); // push imm8; pop rsi
            } else {
                code.push(0xBE); // mov esi, elem_bytes
                code.extend_from_slice(&elem_bytes.to_le_bytes());
            }
        }
    }
    let call_offset = emit_call_rel32(code);
    relocs.push(CodeReloc {
        call_offset,
        target,
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });
}

#[inline]
pub(super) fn emit_load_rbp(code: &mut Vec<u8>, dst: PhysReg, disp: i32) {
    if dst.ext {
        code.push(0x44);
    }
    code.push(0x8B);
    emit_rbp_disp(code, dst.hw, disp);
}

#[inline]
pub(super) fn emit_store_rbp(code: &mut Vec<u8>, disp: i32, src: PhysReg) {
    if src.ext {
        code.push(0x44);
    }
    code.push(0x89);
    emit_rbp_disp(code, src.hw, disp);
}

#[inline]
pub(super) fn emit_load_rbp64(code: &mut Vec<u8>, dst: PhysReg, disp: i32) {
    let rex = 0x48 | if dst.ext { 0x04 } else { 0 };
    code.extend_from_slice(&[rex, 0x8B]);
    emit_rbp_disp(code, dst.hw, disp);
}

#[inline]
pub(super) fn emit_store_rbp64(code: &mut Vec<u8>, disp: i32, src: PhysReg) {
    let rex = 0x48 | if src.ext { 0x04 } else { 0 };
    code.extend_from_slice(&[rex, 0x89]);
    emit_rbp_disp(code, src.hw, disp);
}

#[inline]
pub(super) fn emit_store_rbp_imm32(code: &mut Vec<u8>, disp: i32, imm: i32) {
    code.push(0xC7);
    emit_rbp_disp(code, 0, disp);
    code.extend_from_slice(&imm.to_le_bytes());
}

#[inline]
pub(super) fn emit_store_rbp64_zero(code: &mut Vec<u8>, disp: i32) {
    code.extend_from_slice(&[0x48, 0xC7]);
    emit_rbp_disp(code, 0, disp);
    code.extend_from_slice(&0u32.to_le_bytes());
}

#[inline]
pub(super) fn emit_test_rr32(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x45);
    }
    code.push(0x85);
    code.push(0xC0 | (reg.hw << 3) | reg.hw);
}

#[inline]
pub(super) fn emit_cmp_rbp_zero(code: &mut Vec<u8>, disp: i32) {
    code.push(0x83);
    if (-128..=127).contains(&disp) {
        code.push(0x7D);
        code.push(disp as i8 as u8);
    } else {
        code.push(0xBD);
        code.extend_from_slice(&disp.to_le_bytes());
    }
    code.push(0x00);
}

/// Emits a 7-byte `lea arg0_reg64, [rip + 0]` (`rcx` on Win64, `rdi` on SysV64) and returns its start offset.
#[inline]
pub(super) fn emit_lea_arg0_rip(code: &mut Vec<u8>, abi: AbiKind) -> usize {
    let off = code.len();
    let modrm = if abi == AbiKind::Win64 { 0x0D } else { 0x3D };
    code.extend_from_slice(&[0x48, 0x8D, modrm, 0x00, 0x00, 0x00, 0x00]);
    off
}

/// Emits a 7-byte `lea arg1_reg64, [rip + 0]` (`rdx` on Win64, `rsi` on SysV64) and returns its start offset.
#[inline]
pub(super) fn emit_lea_arg1_rip(code: &mut Vec<u8>, abi: AbiKind) -> usize {
    let off = code.len();
    let modrm = if abi == AbiKind::Win64 { 0x15 } else { 0x35 };
    code.extend_from_slice(&[0x48, 0x8D, modrm, 0x00, 0x00, 0x00, 0x00]);
    off
}

#[inline]
pub(super) fn emit_call_rel32(code: &mut Vec<u8>) -> usize {
    let off = code.len();
    code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
    off
}

#[inline]
pub(super) fn load_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst_phys: PhysReg,
    vreg: u16,
) {
    match plan.loc_of(vreg) {
        RegLocation::Phys(idx) => emit_mov_rr32(code, dst_phys, pool[idx as usize]),
        RegLocation::Spill(slot) => {
            emit_load_rbp(code, dst_phys, spill_disp(cs_bytes, slot, plan.has_64bit_vreg));
        }
    }
}

#[inline]
fn emit_zero_ext32_to_64(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x45);
    }
    code.push(0x89);
    code.push(0xC0 | (reg.hw << 3) | reg.hw);
}

#[inline]
pub(super) fn store_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst_vreg: u16,
    src_phys: PhysReg,
) {
    match plan.loc_of(dst_vreg) {
        RegLocation::Phys(idx) => {
            let dst = pool[idx as usize];
            if dst.hw == src_phys.hw && dst.ext == src_phys.ext {
                if plan.is_wide_vreg(dst_vreg) {
                    emit_zero_ext32_to_64(code, dst);
                }
            } else {
                emit_mov_rr32(code, dst, src_phys);
            }
        }
        RegLocation::Spill(slot) => {
            let disp = spill_disp(cs_bytes, slot, plan.has_64bit_vreg);
            if plan.is_wide_vreg(dst_vreg) {
                emit_zero_ext32_to_64(code, src_phys);
                emit_store_rbp64(code, disp, src_phys);
            } else {
                emit_store_rbp(code, disp, src_phys);
            }
        }
    }
}

#[inline]
pub(super) fn load_vreg_wide(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst_phys: PhysReg,
    vreg: u16,
) {
    if plan.is_wide_vreg(vreg) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => emit_mov_rr64(code, dst_phys, pool[idx as usize]),
            RegLocation::Spill(slot) => {
                emit_load_rbp64(code, dst_phys, spill_disp(cs_bytes, slot, plan.has_64bit_vreg));
            }
        }
    } else {
        load_vreg(code, plan, pool, cs_bytes, dst_phys, vreg);
    }
}

#[inline]
pub(super) fn store_vreg_wide(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst_vreg: u16,
    src_phys: PhysReg,
) {
    if plan.is_wide_vreg(dst_vreg) {
        match plan.loc_of(dst_vreg) {
            RegLocation::Phys(idx) => emit_mov_rr64(code, pool[idx as usize], src_phys),
            RegLocation::Spill(slot) => {
                emit_store_rbp64(code, spill_disp(cs_bytes, slot, plan.has_64bit_vreg), src_phys);
            }
        }
    } else {
        store_vreg(code, plan, pool, cs_bytes, dst_vreg, src_phys);
    }
}

/// Emits `eax = eax <op> ecx` for signed arithmetic, bitwise, shift, and signed comparison ops.
pub(super) fn emit_binop_alu(code: &mut Vec<u8>, op: BinaryOp) {
    match op {
        BinaryOp::Add => code.extend_from_slice(&[0x01, 0xC8]),
        BinaryOp::Sub => code.extend_from_slice(&[0x29, 0xC8]),
        BinaryOp::Mul => code.extend_from_slice(&[0x0F, 0xAF, 0xC1]),
        BinaryOp::Div => {
            // Safe signed division matching `MirVm` and `sdiv` semantics:
            // - `ecx == 0` -> `eax = 0` without executing `idiv`
            // - `ecx == -1` -> `neg eax` (`i32::MIN` stays `i32::MIN`, avoiding `#DE`)
            code.extend_from_slice(&[
                0x85, 0xC9, // test ecx, ecx
                0x74, 0x0E, // jz .div_zero (+14)
                0x83, 0xF9, 0xFF, // cmp ecx, -1
                0x74, 0x05, // je .div_neg1 (+5)
                0x99, // cdq
                0xF7, 0xF9, // idiv ecx
                0xEB, 0x06, // jmp .done (+6)
                0xF7, 0xD8, // .div_neg1: neg eax
                0xEB, 0x02, // jmp .done (+2)
                0x31, 0xC0, // .div_zero: xor eax, eax
            ]);
        }
        BinaryOp::Rem => {
            code.extend_from_slice(&[
                0x85, 0xC9, // test ecx, ecx
                0x74, 0x0C, // jz .rem_zero (+12)
                0x83, 0xF9, 0xFF, // cmp ecx, -1
                0x74, 0x07, // je .rem_zero (+7)
                0x99, // cdq
                0xF7, 0xF9, // idiv ecx
                0x89, 0xD0, // mov eax, edx
                0xEB, 0x02, // jmp .done (+2)
                0x31, 0xC0, // .rem_zero: xor eax, eax
            ]);
        }
        BinaryOp::BitAnd => code.extend_from_slice(&[0x21, 0xC8]),
        BinaryOp::BitOr => code.extend_from_slice(&[0x09, 0xC8]),
        BinaryOp::BitXor => code.extend_from_slice(&[0x31, 0xC8]),
        BinaryOp::Shl => code.extend_from_slice(&[0xD3, 0xE0]),
        BinaryOp::Shr => code.extend_from_slice(&[0xD3, 0xF8]),
        BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge => {
            let setcc = match op {
                BinaryOp::Eq => 0x94,
                BinaryOp::Ne => 0x95,
                BinaryOp::Lt => 0x9C,
                BinaryOp::Le => 0x9E,
                BinaryOp::Gt => 0x9F,
                BinaryOp::Ge => 0x9D,
                _ => unreachable!(),
            };
            code.extend_from_slice(&[0x39, 0xC8, 0x0F, setcc, 0xC0, 0x0F, 0xB6, 0xC0]);
        }
        BinaryOp::UDiv
        | BinaryOp::URem
        | BinaryOp::ULt
        | BinaryOp::ULe
        | BinaryOp::UGt
        | BinaryOp::UGe
        | BinaryOp::UShr => {
            unreachable!("unsigned ops are dispatched to sys::emit_unsigned_binop")
        }
    }
}

/// Emits capacity check (`len < cap`) and grows the vector via `RuntimeVecGrow` when full.
fn emit_vec_ensure_cap(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    disp: i32,
    elem_bytes: i32,
) {
    code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
    emit_rbp_disp(code, 1, disp + 8);
    code.push(0x3B); // cmp ecx, [rbp + disp + 12] (cap)
    emit_rbp_disp(code, 1, disp + 12);
    code.push(0x72); // jb .has_cap
    let jb_rel = code.len();
    code.push(0);

    emit_vec_rt_call(code, relocs, abi, disp, elem_bytes, RelocTarget::RuntimeVecGrow);

    code[jb_rel] = (code.len() - (jb_rel + 1)) as u8;
}

/// Emits `mov eax, [rdx + off]` or `mov [rdx + off], eax` using shortest displacement encoding.
#[inline]
pub(super) fn emit_rdx_off_u32(code: &mut Vec<u8>, is_store: bool, off: i32) {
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

            // Empty branch: `[opt+0, opt+1] = [0, 0]`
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
            emit_vec_ensure_cap(code, relocs, abi, disp, 4);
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
            emit_vec_ensure_cap(code, relocs, abi, disp, elem_bytes);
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
        MirVecOp::PushByte {
            base_slot,
            byte_reg,
        } => {
            let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
            emit_vec_ensure_cap(code, relocs, abi, disp, 1);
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
            let call_offset = emit_call_rel32(code);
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
        MirVecOp::GetUnchecked { .. }
        | MirVecOp::SetUnchecked { .. }
        | MirVecOp::GetSlotField { .. }
        | MirVecOp::SetSlotField { .. } => {
            unimplemented!("Wave A6-Part2 MirVecOp variant not yet lowered in x86_64 backend")
        }
    }
}
