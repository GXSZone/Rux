//! Low-level x86-64 machine-code encoding primitives (Win64 & SysV64 dual ABI).

use crate::core::{AbiKind, BinaryOp};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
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

/// Leaf-function register pool (11 registers; 7..11 alias ABI arg regs handled safely at entry).
pub(super) const LEAF_POOL: [PhysReg; 11] = [
    R10D, R11D, EBX, R12D, R13D, R14D, R15D, ESI, EDI, R8D, R9D,
];

/// Non-leaf register pool (5 ABI-universal callee-saved registers preserved across Win64 & SysV64 calls).
pub(super) const CALL_POOL: [PhysReg; 5] = [EBX, R12D, R13D, R14D, R15D];

/// Extended non-leaf pool: `0..5` match `CALL_POOL` (callee-saved), `5..9` are universal caller-saved (`R10D, R11D, R8D, R9D`) usable by non-call-crossing intervals.
pub(super) const CALL_UNIFIED_POOL: [PhysReg; 9] =
    [EBX, R12D, R13D, R14D, R15D, R10D, R11D, R8D, R9D];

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
    // Probe each 4KB guard page sequentially so >4KB stack frames never fault on Windows.
    const PAGE_SIZE: usize = 4096;
    let mut rem = bytes;
    let pages = rem / PAGE_SIZE;
    if pages > 0 {
        if pages <= 8 {
            for _ in 0..pages {
                code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00]); // sub rsp, 4096
                code.extend_from_slice(&[0x85, 0x04, 0x24]); // test [rsp], eax
                rem -= PAGE_SIZE;
            }
        } else {
            code.push(0xB8); // mov eax, pages
            code.extend_from_slice(&(pages as u32).to_le_bytes());
            let loop_pos = code.len();
            code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00]); // sub rsp, 4096
            code.extend_from_slice(&[0x85, 0x04, 0x24]); // test [rsp], eax
            code.extend_from_slice(&[0xFF, 0xC8]); // dec eax
            let rel = (loop_pos as isize) - ((code.len() + 2) as isize);
            code.extend_from_slice(&[0x75, rel as i8 as u8]); // jnz loop_pos
            rem %= PAGE_SIZE;
        }
    }
    if rem == 0 {
        return;
    }
    if rem <= 127 {
        code.extend_from_slice(&[0x48, 0x83, 0xEC, rem as u8]);
    } else {
        code.extend_from_slice(&[0x48, 0x81, 0xEC]);
        code.extend_from_slice(&(rem as i32).to_le_bytes());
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

/// Emits `rex` prefix for 32-bit or 64-bit `reg` + `rm` operands.
#[inline]
pub(super) fn emit_rex_rr(code: &mut Vec<u8>, wide: bool, reg_field: PhysReg, rm_field: PhysReg) {
    let rex = (if wide { 0x08 } else { 0 })
        | (if reg_field.ext { 0x04 } else { 0 })
        | (if rm_field.ext { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
}

#[inline]
pub(super) fn emit_alu_rr(
    code: &mut Vec<u8>,
    wide: bool,
    opcode: u8,
    dst_rm: PhysReg,
    src_reg: PhysReg,
) {
    emit_rex_rr(code, wide, src_reg, dst_rm);
    code.push(opcode);
    code.push(0xC0 | (src_reg.hw << 3) | dst_rm.hw);
}

#[inline]
pub(super) fn emit_alu_rm(
    code: &mut Vec<u8>,
    wide: bool,
    opcode: u8,
    dst_reg: PhysReg,
    disp: i32,
) {
    let rex = (if wide { 0x08 } else { 0 }) | (if dst_reg.ext { 0x04 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.push(opcode);
    emit_rbp_disp(code, dst_reg.hw, disp);
}

#[inline]
pub(super) fn emit_cmp_mr(code: &mut Vec<u8>, wide: bool, disp: i32, src_reg: PhysReg) {
    let rex = (if wide { 0x08 } else { 0 }) | (if src_reg.ext { 0x04 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.push(0x39);
    emit_rbp_disp(code, src_reg.hw, disp);
}

#[inline]
fn emit_imul_rr32(code: &mut Vec<u8>, dst_reg: PhysReg, src_rm: PhysReg) {
    emit_rex_rr(code, false, dst_reg, src_rm);
    code.extend_from_slice(&[0x0F, 0xAF, 0xC0 | (dst_reg.hw << 3) | src_rm.hw]);
}

#[inline]
fn emit_imul_rm32(code: &mut Vec<u8>, dst_reg: PhysReg, disp: i32) {
    if dst_reg.ext {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0xAF]);
    emit_rbp_disp(code, dst_reg.hw, disp);
}

#[inline]
fn emit_shift_rcl32(code: &mut Vec<u8>, subop: u8, dst_rm: PhysReg) {
    if dst_rm.ext {
        code.push(0x41);
    }
    code.extend_from_slice(&[0xD3, 0xC0 | (subop << 3) | dst_rm.hw]);
}

#[inline]
pub(super) fn emit_shift_ri32(code: &mut Vec<u8>, subop: u8, dst_rm: PhysReg, shift: u8) {
    let s = shift & 31;
    if s == 0 {
        return;
    }
    if dst_rm.ext {
        code.push(0x41);
    }
    if s == 1 {
        code.extend_from_slice(&[0xD1, 0xC0 | (subop << 3) | dst_rm.hw]);
    } else {
        code.extend_from_slice(&[0xC1, 0xC0 | (subop << 3) | dst_rm.hw, s]);
    }
}

#[inline]
fn emit_cmovcc_rr(code: &mut Vec<u8>, cc_opcode: u8, wide: bool, dst_reg: PhysReg, src_rm: PhysReg) {
    emit_rex_rr(code, wide, dst_reg, src_rm);
    code.extend_from_slice(&[0x0F, cc_opcode, 0xC0 | (dst_reg.hw << 3) | src_rm.hw]);
}

#[inline]
fn emit_cmovcc_rm(code: &mut Vec<u8>, cc_opcode: u8, wide: bool, dst_reg: PhysReg, disp: i32) {
    let rex = (if wide { 0x08 } else { 0 }) | (if dst_reg.ext { 0x04 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.extend_from_slice(&[0x0F, cc_opcode]);
    emit_rbp_disp(code, dst_reg.hw, disp);
}

#[inline]
fn emit_setcc_into_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    setcc: u8,
    dst: u16,
) {
    code.extend_from_slice(&[0x0F, setcc, 0xC0]); // setcc al
    match plan.loc_of(dst) {
        RegLocation::Phys(idx) => {
            let rd = pool[idx as usize];
            if rd.ext {
                code.push(0x44);
            }
            code.extend_from_slice(&[0x0F, 0xB6, 0xC0 | (rd.hw << 3)]); // movzx rd, al
        }
        RegLocation::Spill(_) => {
            code.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
    }
}

/// Emits `cmp lhs, rhs` in-place using physical registers or `[rbp + disp]` directly when possible.
pub(super) fn emit_cmp_vregs(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    wide: bool,
    lhs: u16,
    rhs: u16,
) {
    let wf = plan.has_64bit_vreg;
    match (plan.loc_of(lhs), plan.loc_of(rhs)) {
        (RegLocation::Phys(l), RegLocation::Phys(r)) => {
            emit_alu_rr(code, wide, 0x39, pool[l as usize], pool[r as usize]);
        }
        (RegLocation::Phys(l), RegLocation::Spill(s)) => {
            emit_alu_rm(code, wide, 0x3B, pool[l as usize], spill_disp(cs_bytes, s, wf));
        }
        (RegLocation::Spill(s), RegLocation::Phys(r)) => {
            emit_cmp_mr(code, wide, spill_disp(cs_bytes, s, wf), pool[r as usize]);
        }
        (RegLocation::Spill(sl), RegLocation::Spill(sr)) => {
            let ldisp = spill_disp(cs_bytes, sl, wf);
            if wide {
                emit_load_rbp64(code, EAX, ldisp);
            } else {
                emit_load_rbp(code, EAX, ldisp);
            }
            emit_alu_rm(code, wide, 0x3B, EAX, spill_disp(cs_bytes, sr, wf));
        }
    }
}

/// Emits `BinOp` directly on physical registers without bouncing through `EAX`/`ECX` when possible.
pub(super) fn emit_binop_fast(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    op: BinaryOp,
    dst: u16,
    lhs: u16,
    rhs: u16,
) {
    let wf = plan.has_64bit_vreg;
    let phys_of = |v: u16| match plan.loc_of(v) {
        RegLocation::Phys(idx) => Some(pool[idx as usize]),
        RegLocation::Spill(_) => None,
    };
    let same_reg = |a: PhysReg, b: PhysReg| a.hw == b.hw && a.ext == b.ext;

    match op {
        BinaryOp::Add
        | BinaryOp::Sub
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::BitXor => {
            let (rr_op, rm_op, commutative) = match op {
                BinaryOp::Add => (0x01u8, 0x03u8, true),
                BinaryOp::Sub => (0x29u8, 0x2Bu8, false),
                BinaryOp::BitAnd => (0x21u8, 0x23u8, true),
                BinaryOp::BitOr => (0x09u8, 0x0Bu8, true),
                BinaryOp::BitXor => (0x31u8, 0x33u8, true),
                _ => unreachable!(),
            };
            let apply_rhs = |code: &mut Vec<u8>, target: PhysReg, v: u16| match plan.loc_of(v) {
                RegLocation::Phys(idx) => emit_alu_rr(code, false, rr_op, target, pool[idx as usize]),
                RegLocation::Spill(s) => emit_alu_rm(code, false, rm_op, target, spill_disp(cs_bytes, s, wf)),
            };
            if let Some(rd) = phys_of(dst) {
                let rl = phys_of(lhs);
                let rr = phys_of(rhs);
                if rl.is_some_and(|r| same_reg(r, rd)) {
                    apply_rhs(code, rd, rhs);
                } else if commutative && rr.is_some_and(|r| same_reg(r, rd)) {
                    apply_rhs(code, rd, lhs);
                } else if !commutative && rr.is_some_and(|r| same_reg(r, rd)) {
                    emit_mov_rr32(code, EAX, rd);
                    load_vreg(code, plan, pool, cs_bytes, rd, lhs);
                    emit_alu_rr(code, false, rr_op, rd, EAX);
                } else {
                    load_vreg(code, plan, pool, cs_bytes, rd, lhs);
                    apply_rhs(code, rd, rhs);
                }
            } else {
                load_vreg(code, plan, pool, cs_bytes, EAX, lhs);
                apply_rhs(code, EAX, rhs);
                store_vreg(code, plan, pool, cs_bytes, dst, EAX);
            }
        }
        BinaryOp::Mul => {
            let apply_mul = |code: &mut Vec<u8>, target: PhysReg, v: u16| match plan.loc_of(v) {
                RegLocation::Phys(idx) => emit_imul_rr32(code, target, pool[idx as usize]),
                RegLocation::Spill(s) => emit_imul_rm32(code, target, spill_disp(cs_bytes, s, wf)),
            };
            if let Some(rd) = phys_of(dst) {
                let rl = phys_of(lhs);
                let rr = phys_of(rhs);
                if rl.is_some_and(|r| same_reg(r, rd)) {
                    apply_mul(code, rd, rhs);
                } else if rr.is_some_and(|r| same_reg(r, rd)) {
                    apply_mul(code, rd, lhs);
                } else {
                    load_vreg(code, plan, pool, cs_bytes, rd, lhs);
                    apply_mul(code, rd, rhs);
                }
            } else {
                load_vreg(code, plan, pool, cs_bytes, EAX, lhs);
                apply_mul(code, EAX, rhs);
                store_vreg(code, plan, pool, cs_bytes, dst, EAX);
            }
        }
        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::UShr => {
            let subop = match op {
                BinaryOp::Shl => 4u8,
                BinaryOp::UShr => 5u8,
                BinaryOp::Shr => 7u8,
                _ => unreachable!(),
            };
            load_vreg(code, plan, pool, cs_bytes, ECX, rhs);
            if let Some(rd) = phys_of(dst) {
                load_vreg(code, plan, pool, cs_bytes, rd, lhs);
                emit_shift_rcl32(code, subop, rd);
            } else {
                load_vreg(code, plan, pool, cs_bytes, EAX, lhs);
                emit_shift_rcl32(code, subop, EAX);
                store_vreg(code, plan, pool, cs_bytes, dst, EAX);
            }
        }
        BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge
        | BinaryOp::ULt
        | BinaryOp::ULe
        | BinaryOp::UGt
        | BinaryOp::UGe => {
            let setcc = match op {
                BinaryOp::Eq => 0x94,
                BinaryOp::Ne => 0x95,
                BinaryOp::Lt => 0x9C,
                BinaryOp::Le => 0x9E,
                BinaryOp::Gt => 0x9F,
                BinaryOp::Ge => 0x9D,
                BinaryOp::ULt => 0x92,
                BinaryOp::ULe => 0x96,
                BinaryOp::UGt => 0x97,
                BinaryOp::UGe => 0x93,
                _ => unreachable!(),
            };
            emit_cmp_vregs(code, plan, pool, cs_bytes, false, lhs, rhs);
            emit_setcc_into_vreg(code, plan, pool, cs_bytes, setcc, dst);
        }
        BinaryOp::Div | BinaryOp::Rem => {
            load_vreg(code, plan, pool, cs_bytes, EAX, lhs);
            load_vreg(code, plan, pool, cs_bytes, ECX, rhs);
            emit_binop_alu(code, op);
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
        BinaryOp::UDiv | BinaryOp::URem => {
            unreachable!("unsigned div/rem dispatched in mod.rs")
        }
    }
}

/// Emits branchless `MirInst::Select { dst, cond_reg, true_val, false_val }` via `test + cmovcc`.
pub(super) fn emit_select(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst: u16,
    cond_reg: u16,
    true_val: u16,
    false_val: u16,
) {
    let wf = plan.has_64bit_vreg;
    let cond_wide = plan.is_wide_vreg(cond_reg);
    match plan.loc_of(cond_reg) {
        RegLocation::Phys(idx) => {
            let rc = pool[idx as usize];
            if cond_wide {
                emit_rex_rr(code, true, rc, rc);
                code.extend_from_slice(&[0x85, 0xC0 | (rc.hw << 3) | rc.hw]);
            } else {
                emit_test_rr32(code, rc);
            }
        }
        RegLocation::Spill(slot) => {
            let disp = spill_disp(cs_bytes, slot, wf);
            if cond_wide {
                code.push(0x48);
            }
            emit_cmp_rbp_zero(code, disp);
        }
    }

    let op_wide =
        plan.is_wide_vreg(dst) || plan.is_wide_vreg(true_val) || plan.is_wide_vreg(false_val);
    let cmov_src = |code: &mut Vec<u8>, cc_opcode: u8, target: PhysReg, v: u16| {
        match plan.loc_of(v) {
            RegLocation::Phys(idx) => {
                let rs = pool[idx as usize];
                if rs.hw != target.hw || rs.ext != target.ext {
                    emit_cmovcc_rr(code, cc_opcode, op_wide, target, rs);
                }
            }
            RegLocation::Spill(slot) => {
                let disp = spill_disp(cs_bytes, slot, wf);
                if !op_wide || plan.is_wide_vreg(v) {
                    emit_cmovcc_rm(code, cc_opcode, op_wide, target, disp);
                } else {
                    emit_load_rbp(code, ECX, disp);
                    emit_cmovcc_rr(code, cc_opcode, true, target, ECX);
                }
            }
        }
    };

    let same_reg = |a: PhysReg, b: PhysReg| a.hw == b.hw && a.ext == b.ext;
    let phys_of = |v: u16| match plan.loc_of(v) {
        RegLocation::Phys(idx) => Some(pool[idx as usize]),
        RegLocation::Spill(_) => None,
    };

    if let Some(rd) = phys_of(dst) {
        let rt = phys_of(true_val);
        let rf = phys_of(false_val);
        if rt.is_some_and(|r| same_reg(r, rd)) {
            cmov_src(code, 0x44, rd, false_val);
        } else if rf.is_some_and(|r| same_reg(r, rd)) {
            cmov_src(code, 0x45, rd, true_val);
        } else {
            load_vreg_wide(code, plan, pool, cs_bytes, rd, false_val);
            cmov_src(code, 0x45, rd, true_val);
        }
    } else {
        load_vreg_wide(code, plan, pool, cs_bytes, EAX, false_val);
        cmov_src(code, 0x45, EAX, true_val);
        store_vreg_wide(code, plan, pool, cs_bytes, dst, EAX);
    }
}

/// Emits `eax = eax <op> ecx` for signed arithmetic, bitwise, shift, and signed comparison ops.
pub(super) fn emit_binop_alu(code: &mut Vec<u8>, op: BinaryOp) {
    match op {
        BinaryOp::Add => code.extend_from_slice(&[0x01, 0xC8]),
        BinaryOp::Sub => code.extend_from_slice(&[0x29, 0xC8]),
        BinaryOp::Mul => code.extend_from_slice(&[0x0F, 0xAF, 0xC1]),
        BinaryOp::Div => {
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
