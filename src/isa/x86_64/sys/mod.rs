//! x86-64 unsigned ALU/comparison encoding and M2-B `SysIntrinsic` lowering helpers.

pub(super) mod asm;
pub(super) mod atomic;

use super::enc::{
    agg_slot_disp, emit_call_rel32, emit_lea_arg0_rip, emit_lea_arg1_rip, emit_load_rbp,
    emit_load_rbp64, emit_mov_reg_imm32, emit_mov_rr32, emit_mov_rr64, emit_rbp_disp, load_vreg,
    store_vreg, store_vreg_wide, PhysReg, EAX, ECX,
};
use super::fp::{self, FrameLayout};
use super::frame::{ParamAbiTable, ParamSlotLoc};
use crate::core::{AbiKind, BinaryOp};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirFloatOp, MirInst, MirPtrOp, SysIntrinsic};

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

/// Emits all `MirInst::SysCall` (`SysIntrinsic`) variants on x86-64.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_syscall(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    spill_slots: usize,
    agg_slots: usize,
    param_regs: &[PhysReg],
    strings: &[String],
    op: SysIntrinsic,
) {
    match op {
        SysIntrinsic::FsWrite {
            path_str,
            content_str,
        } => {
            let lea1 = emit_lea_arg0_rip(code, abi);
            let lea2 = emit_lea_arg1_rip(code, abi);
            let content_len = strings.get(content_str as usize).map(|s| s.len()).unwrap_or(0) as i32;
            emit_mov_reg_imm32(code, param_regs[2], content_len);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsWrite {
                    path_str,
                    content_str,
                },
                addr_load_offset: Some(lea1),
                aux_addr_load_offset: Some(lea2),
            });
        }
        SysIntrinsic::FsSize { path_str } => {
            let lea1 = emit_lea_arg0_rip(code, abi);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsSize { path_str },
                addr_load_offset: Some(lea1),
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::FsReadByte {
            path_str,
            index_reg,
        } => {
            load_vreg(code, plan, pool, cs_bytes, param_regs[1], index_reg);
            let lea1 = emit_lea_arg0_rip(code, abi);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsReadByte { path_str },
                addr_load_offset: Some(lea1),
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::OsAllocPage { size_reg } => {
            load_vreg(code, plan, pool, cs_bytes, param_regs[0], size_reg);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeOsAllocPage,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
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
    }
    let _ = (EAX, ECX);
}

#[derive(Clone, Copy)]
enum ParamKind {
    Gp32 { dst: u16 },
    Gp64 { dst: u16 },
    Ptr { ptr_slot: u16 },
}

#[derive(Clone, Copy)]
struct RegParamMove {
    dst_vreg: u16,
    dst_phys: PhysReg,
    src_phys: PhysReg,
    is_64: bool,
    zero_ext32: bool,
}

#[inline]
fn same_phys_reg(a: PhysReg, b: PhysReg) -> bool {
    a.hw == b.hw && a.ext == b.ext
}

/// Safely lowers a contiguous run of `LoadParam*` instructions without clobbering incoming ABI
/// parameter registers (`rsi`/`rdi`/`r8`/`r9`) when the leaf register pool overlaps ABI inputs.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_param_group(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    param_table: &ParamAbiTable,
    call_save_xmms: &[(u8, u8)],
    float_consts: &[u64],
    insts: &[MirInst],
) -> usize {
    let mut count = 0usize;
    let mut gp_items: Vec<(ParamKind, ParamSlotLoc)> = Vec::new();
    let mut fp_items: Vec<MirFloatOp> = Vec::new();

    for &inst in insts {
        match inst {
            MirInst::LoadParam { dst, param_idx } => {
                gp_items.push((
                    ParamKind::Gp32 { dst },
                    param_table.loc_of(abi, param_idx, param_regs),
                ));
                count += 1;
            }
            MirInst::LoadParam64 { dst, param_idx } => {
                gp_items.push((
                    ParamKind::Gp64 { dst },
                    param_table.loc_of(abi, param_idx, param_regs),
                ));
                count += 1;
            }
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot,
                param_idx,
            }) => {
                gp_items.push((
                    ParamKind::Ptr { ptr_slot },
                    param_table.loc_of(abi, param_idx, param_regs),
                ));
                count += 1;
            }
            MirInst::FloatOp(fop @ MirFloatOp::LoadParam { .. }) => {
                fp_items.push(fop);
                count += 1;
            }
            _ => break,
        }
    }

    if count == 0 {
        return 0;
    }

    // 1. Emit FP parameter loads first; they never touch GP parameter registers.
    for fop in fp_items {
        fp::emit_float_op(
            code,
            relocs,
            abi,
            plan,
            pool,
            layout,
            param_regs,
            param_table,
            call_save_xmms,
            float_consts,
            fop,
        );
    }

    // 2. Emit all GP-register-sourced writes that target stack/agg memory (reads before any phys overwrite).
    let mut reg_moves: Vec<RegParamMove> = Vec::new();
    let mut deferred_mem_or_fp: Vec<(ParamKind, ParamSlotLoc)> = Vec::new();

    for (kind, loc) in gp_items {
        match loc {
            ParamSlotLoc::GpReg(src_preg) => match kind {
                ParamKind::Ptr { ptr_slot } => {
                    let ptr_disp = layout.agg_slot_disp(ptr_slot);
                    let rex = 0x48 | if src_preg.ext { 0x04 } else { 0 };
                    code.extend_from_slice(&[rex, 0x89]);
                    emit_rbp_disp(code, src_preg.hw, ptr_disp);
                }
                ParamKind::Gp32 { dst } => match plan.loc_of(dst) {
                    RegLocation::Spill(_) => {
                        if plan.is_wide_vreg(dst) {
                            emit_mov_rr32(code, EAX, src_preg);
                            store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
                        } else {
                            store_vreg(code, plan, pool, layout.cs_bytes, dst, src_preg);
                        }
                    }
                    RegLocation::Phys(idx) => {
                        let dst_phys = pool[idx as usize];
                        let zero_ext32 = plan.is_wide_vreg(dst);
                        if !same_phys_reg(dst_phys, src_preg) || zero_ext32 {
                            reg_moves.push(RegParamMove {
                                dst_vreg: dst,
                                dst_phys,
                                src_phys: src_preg,
                                is_64: false,
                                zero_ext32,
                            });
                        }
                    }
                },
                ParamKind::Gp64 { dst } => match plan.loc_of(dst) {
                    RegLocation::Spill(_) => {
                        store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, src_preg);
                    }
                    RegLocation::Phys(idx) => {
                        let dst_phys = pool[idx as usize];
                        if !same_phys_reg(dst_phys, src_preg) {
                            reg_moves.push(RegParamMove {
                                dst_vreg: dst,
                                dst_phys,
                                src_phys: src_preg,
                                is_64: true,
                                zero_ext32: false,
                            });
                        }
                    }
                },
            },
            other => deferred_mem_or_fp.push((kind, other)),
        }
    }

    // 3. Execute parallel register-to-register parameter moves using EAX only to break cycles.
    while !reg_moves.is_empty() {
        let ready = reg_moves.iter().enumerate().position(|(i, m)| {
            !reg_moves
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && same_phys_reg(other.src_phys, m.dst_phys))
        });
        if let Some(idx) = ready {
            let m = reg_moves.swap_remove(idx);
            if m.is_64 {
                emit_mov_rr64(code, m.dst_phys, m.src_phys);
            } else if same_phys_reg(m.dst_phys, m.src_phys) && m.zero_ext32 {
                store_vreg(code, plan, pool, layout.cs_bytes, m.dst_vreg, m.src_phys);
            } else {
                emit_mov_rr32(code, m.dst_phys, m.src_phys);
            }
        } else {
            let pivot_src = reg_moves[0].src_phys;
            let any_64 = reg_moves
                .iter()
                .any(|m| same_phys_reg(m.src_phys, pivot_src) && m.is_64);
            if any_64 {
                emit_mov_rr64(code, EAX, pivot_src);
            } else {
                emit_mov_rr32(code, EAX, pivot_src);
            }
            for m in &mut reg_moves {
                if same_phys_reg(m.src_phys, pivot_src) {
                    m.src_phys = EAX;
                }
            }
        }
    }

    // 4. Emit stack/FP-fallback parameter loads after all incoming ABI registers have been read.
    let in_shadow = if abi == AbiKind::Win64 { 32i32 } else { 0i32 };
    for (kind, loc) in deferred_mem_or_fp {
        match (kind, loc) {
            (ParamKind::Gp32 { dst }, ParamSlotLoc::FpReg(_)) => {
                emit_mov_reg_imm32(code, EAX, 0);
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
            (ParamKind::Gp32 { dst }, ParamSlotLoc::Stack(stack_slot)) => {
                let disp = 16 + in_shadow + (stack_slot as i32) * 8;
                emit_load_rbp(code, EAX, disp);
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
            (ParamKind::Gp64 { dst }, ParamSlotLoc::FpReg(_)) => {
                emit_mov_reg_imm32(code, EAX, 0);
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
            (ParamKind::Gp64 { dst }, ParamSlotLoc::Stack(stack_slot)) => {
                let disp = 16 + in_shadow + (stack_slot as i32) * 8;
                emit_load_rbp64(code, EAX, disp);
                store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
            (ParamKind::Ptr { ptr_slot }, ParamSlotLoc::FpReg(_)) => {
                let ptr_disp = layout.agg_slot_disp(ptr_slot);
                code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x89]);
                emit_rbp_disp(code, EAX.hw, ptr_disp);
            }
            (ParamKind::Ptr { ptr_slot }, ParamSlotLoc::Stack(stack_slot)) => {
                let ptr_disp = layout.agg_slot_disp(ptr_slot);
                let param_disp = 16 + in_shadow + (stack_slot as i32) * 8;
                emit_load_rbp64(code, EAX, param_disp);
                code.extend_from_slice(&[0x48, 0x89]);
                emit_rbp_disp(code, EAX.hw, ptr_disp);
            }
            (_, ParamSlotLoc::GpReg(_)) => unreachable!(),
        }
    }

    count
}
