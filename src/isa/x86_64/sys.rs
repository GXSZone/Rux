//! x86-64 unsigned ALU/comparison encoding and M2-B `SysIntrinsic` lowering helpers.

use super::{
    agg_slot_disp, emit_call_rel32, emit_mov_reg_imm32, emit_rbp_disp, load_vreg, AbiKind,
    PhysReg, EAX, ECX,
};
use crate::core::BinaryOp;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::SysIntrinsic;

/// Returns the inverted `jcc` opcode (`0x0F <op>`) for O2 branch fusion on unsigned comparisons.
#[inline]
pub(super) fn unsigned_inv_jcc(op: BinaryOp) -> Option<u8> {
    match op {
        BinaryOp::ULt => Some(0x83), // jae
        BinaryOp::ULe => Some(0x87), // ja
        BinaryOp::UGt => Some(0x86), // jbe
        BinaryOp::UGe => Some(0x82), // jb
        _ => None,
    }
}

/// Emits x86-64 machine code for unsigned `BinaryOp::{UDiv..=UShr}` with `lhs` in `eax` and `rhs` in `ecx`.
pub(super) fn emit_unsigned_binop(code: &mut Vec<u8>, op: BinaryOp) {
    match op {
        BinaryOp::UDiv => {
            // Safe unsigned division: `ecx == 0` yields `eax = 0` without `#DE`.
            code.extend_from_slice(&[
                0x85, 0xC9, // test ecx, ecx
                0x74, 0x06, // jz .div_zero (+6)
                0x31, 0xD2, // xor edx, edx
                0xF7, 0xF1, // div ecx
                0xEB, 0x02, // jmp .done (+2)
                0x31, 0xC0, // .div_zero: xor eax, eax
            ]);
        }
        BinaryOp::URem => {
            code.extend_from_slice(&[
                0x85, 0xC9, // test ecx, ecx
                0x74, 0x08, // jz .rem_zero (+8)
                0x31, 0xD2, // xor edx, edx
                0xF7, 0xF1, // div ecx
                0x89, 0xD0, // mov eax, edx
                0xEB, 0x02, // jmp .done (+2)
                0x31, 0xC0, // .rem_zero: xor eax, eax
            ]);
        }
        BinaryOp::UShr => {
            code.extend_from_slice(&[0xD3, 0xE8]); // shr eax, cl
        }
        BinaryOp::ULt | BinaryOp::ULe | BinaryOp::UGt | BinaryOp::UGe => {
            let setcc = match op {
                BinaryOp::ULt => 0x92, // setb
                BinaryOp::ULe => 0x96, // setbe
                BinaryOp::UGt => 0x97, // seta
                BinaryOp::UGe => 0x93, // setae
                _ => unreachable!(),
            };
            code.extend_from_slice(&[0x39, 0xC8, 0x0F, setcc, 0xC0, 0x0F, 0xB6, 0xC0]);
        }
        _ => unreachable!(),
    }
}

/// Emits `lea <arg0|arg1>, [rbp + disp]` according to the active x86-64 ABI.
fn emit_lea_rbp_arg(code: &mut Vec<u8>, abi: AbiKind, arg_idx: usize, disp: i32) {
    let reg_field = match (abi, arg_idx) {
        (AbiKind::Win64, 0) => 1, // rcx
        (AbiKind::Win64, 1) => 2, // rdx
        (AbiKind::SysV64, 0) => 7, // rdi
        (AbiKind::SysV64, 1) => 6, // rsi
        _ => unreachable!(),
    };
    code.extend_from_slice(&[0x48, 0x8D]);
    emit_rbp_disp(code, reg_field, disp);
}

/// Emits M2-B `SysIntrinsic` calls (`FsReadAll`, `CliArgCount`, `CliArgAt`, `AssertFail`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_m2b_sys_intrinsic(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    spill_slots: usize,
    agg_slots: usize,
    param_regs: &[PhysReg],
    op: SysIntrinsic,
) {
    match op {
        SysIntrinsic::FsReadAll {
            path_slot,
            dst_vec_slot,
            is_string,
        } => {
            let path_disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, path_slot);
            let dst_disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_vec_slot);
            emit_lea_rbp_arg(code, abi, 0, path_disp);
            emit_lea_rbp_arg(code, abi, 1, dst_disp);
            emit_mov_reg_imm32(code, param_regs[2], i32::from(is_string));
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsReadAll,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::CliArgCount { dst: _ } => {
            emit_mov_reg_imm32(code, param_regs[0], -1);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeCliArgs,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::CliArgAt {
            idx_reg,
            dst_str_slot,
        } => {
            load_vreg(code, plan, pool, cs_bytes, param_regs[0], idx_reg);
            let dst_disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_str_slot);
            emit_lea_rbp_arg(code, abi, 1, dst_disp);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeCliArgs,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::AssertFail { line } => {
            emit_mov_reg_imm32(code, param_regs[0], line as i32);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeAssertFail,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        _ => unreachable!(),
    }
    let _ = (EAX, ECX);
}
