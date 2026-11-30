//! # DP5a `isa::x86_64` -- Native x86-64 Machine-Code Encoder (Win64 & SysV64 Dual ABI)
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, and top-level `crate::isa`
//! contracts. Isolated from `syntax`, `sema`, `aarch64`, `link`, `emit`, and `service`.

use crate::core::{AbiKind, BinaryOp, IsaKind};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::mir::regalloc::{LinearScanRegAlloc, RegAllocPlan, RegLocation};
use crate::mir::{MirFunction, MirInst, MirVecOp, SysIntrinsic};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PhysReg {
    hw: u8,
    ext: bool,
    callee_saved: bool,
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

const EAX: PhysReg = PhysReg::new(0, false, false);
const ECX: PhysReg = PhysReg::new(1, false, false);
const EDX: PhysReg = PhysReg::new(2, false, false);
const EBX: PhysReg = PhysReg::new(3, false, true);
const ESI: PhysReg = PhysReg::new(6, false, false);
const EDI: PhysReg = PhysReg::new(7, false, false);
const R8D: PhysReg = PhysReg::new(0, true, false);
const R9D: PhysReg = PhysReg::new(1, true, false);
const R10D: PhysReg = PhysReg::new(2, true, false);
const R11D: PhysReg = PhysReg::new(3, true, false);
const R12D: PhysReg = PhysReg::new(4, true, true);
const R13D: PhysReg = PhysReg::new(5, true, true);
const R14D: PhysReg = PhysReg::new(6, true, true);
const R15D: PhysReg = PhysReg::new(7, true, true);

/// Leaf-function register pool (7 registers; disjoint from `rax`, `rcx`, `rdx`, `rsi`, `rdi`, `r8`, `r9`).
const LEAF_POOL: [PhysReg; 7] = [R10D, R11D, EBX, R12D, R13D, R14D, R15D];

/// Non-leaf register pool (5 ABI-universal callee-saved registers preserved across Win64 & SysV64 calls).
const CALL_POOL: [PhysReg; 5] = [EBX, R12D, R13D, R14D, R15D];

const WIN64_ARG_REGS: [PhysReg; 4] = [ECX, EDX, R8D, R9D];
const SYSV64_ARG_REGS: [PhysReg; 6] = [EDI, ESI, EDX, ECX, R8D, R9D];

#[derive(Debug, Clone, Copy)]
struct BranchFixup {
    disp_offset: usize,
    next_ip: usize,
    target_label: u16,
}

#[inline]
fn arg_regs(abi: AbiKind) -> &'static [PhysReg] {
    match abi {
        AbiKind::Win64 => &WIN64_ARG_REGS,
        AbiKind::SysV64 | AbiKind::Aapcs64 => &SYSV64_ARG_REGS,
    }
}

/// Visits all virtual register reads and definitions of a single MIR instruction.
fn visit_inst_vregs(inst: MirInst, mut on_read: impl FnMut(u16), mut on_def: impl FnMut(u16)) {
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. } => on_def(dst),
        MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
            on_read(src);
            on_def(dst);
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            on_read(slice);
            on_read(index);
            on_def(dst);
        }
        MirInst::BinOp { dst, lhs, rhs, .. } => {
            on_read(lhs);
            on_read(rhs);
            on_def(dst);
        }
        MirInst::StackLoad {
            dst,
            index_reg,
            has_index,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_def(dst);
        }
        MirInst::StackStore {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_read(src);
        }
        MirInst::Call {
            dst,
            args,
            arg_count,
            ..
        } => {
            for &a in args.iter().take(arg_count.min(8) as usize) {
                on_read(a);
            }
            on_def(dst);
        }
        MirInst::SysCall { dst, op } => {
            match op {
                SysIntrinsic::FsReadByte { index_reg, .. } => on_read(index_reg),
                SysIntrinsic::OsAllocPage { size_reg } => on_read(size_reg),
                SysIntrinsic::FsWrite { .. } | SysIntrinsic::FsSize { .. } => {}
            }
            on_def(dst);
        }
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Init { .. }
            | MirVecOp::PopOption { .. }
            | MirVecOp::PushSlots { .. }
            | MirVecOp::PrintDynStr { .. } => {}
            MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                on_read(val_reg)
            }
            MirVecOp::Get { dst, index_reg, .. } | MirVecOp::GetByte { dst, index_reg, .. } => {
                on_read(index_reg);
                on_def(dst);
            }
            MirVecOp::Set {
                index_reg, val_reg, ..
            } => {
                on_read(index_reg);
                on_read(val_reg);
            }
            MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                on_read(index_reg);
            }
        },
        MirInst::PrintInt { src, .. } | MirInst::Ret { src } => on_read(src),
        MirInst::JumpIfZero { cond_reg, .. } => on_read(cond_reg),
        MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::Jump(_) => {}
    }
}

fn max_vreg_in(mir: &[MirInst]) -> usize {
    let mut max_r = 0usize;
    let mut max_w = 0usize;
    for &inst in mir {
        visit_inst_vregs(
            inst,
            |r| max_r = max_r.max(r as usize),
            |d| max_w = max_w.max(d as usize),
        );
    }
    max_r.max(max_w)
}

/// Builds a direct stack-spill allocation plan for `-O0` compilation.
fn build_spill_only_plan(mir: &[MirInst]) -> RegAllocPlan {
    let has_calls = mir.iter().any(|inst| {
        matches!(
            inst,
            MirInst::Call { .. }
                | MirInst::SysCall { .. }
                | MirInst::VecOp(
                    MirVecOp::Push { .. }
                        | MirVecOp::PushSlots { .. }
                        | MirVecOp::PushByte { .. }
                        | MirVecOp::PrintDynStr { .. }
                )
                | MirInst::PrintInt { .. }
                | MirInst::PrintStr { .. }
        )
    });

    let max_vreg = max_vreg_in(mir);
    let mut seen_use = vec![false; max_vreg + 1];
    let mut seen_def = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            |r| seen_use[r as usize] = true,
            |d| seen_def[d as usize] = true,
        );
    }

    let mut locations = HashMap::new();
    let mut spill_slots = 0usize;
    for vreg in 0..=max_vreg {
        if seen_use[vreg] || seen_def[vreg] {
            locations.insert(vreg as u16, RegLocation::Spill(spill_slots as u16));
            spill_slots += 1;
        }
    }

    RegAllocPlan {
        has_calls,
        locations,
        used_pool_indices: Vec::new(),
        spill_slots,
        phys_assigned_count: 0,
        spilled_count: spill_slots,
    }
}

/// Collects virtual registers read without any defining instruction (e.g. implicit unit `Ret { src: 0 }`).
fn collect_undef_read_vregs(mir: &[MirInst]) -> Vec<u16> {
    let max_vreg = max_vreg_in(mir);
    let mut defined = vec![false; max_vreg + 1];
    let mut read = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            |r| read[r as usize] = true,
            |d| defined[d as usize] = true,
        );
    }
    (0..=max_vreg)
        .filter(|&r| read[r] && !defined[r])
        .map(|r| r as u16)
        .collect()
}

#[inline]
fn spill_disp(cs_bytes: i32, slot: u16) -> i32 {
    -(cs_bytes + (slot as i32 + 1) * 4)
}

#[inline]
fn agg_slot_disp(cs_bytes: i32, spill_slots: usize, agg_slots: usize, slot: u16) -> i32 {
    let spill_bytes = (spill_slots * 4) as i32;
    let agg_bytes = (agg_slots * 4) as i32;
    -(cs_bytes + spill_bytes + agg_bytes) + (slot as i32) * 4
}

#[inline]
fn emit_push64(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x41);
    }
    code.push(0x50 + reg.hw);
}

#[inline]
fn emit_pop64(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x41);
    }
    code.push(0x58 + reg.hw);
}

#[inline]
fn emit_sub_rsp(code: &mut Vec<u8>, bytes: usize) {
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
fn emit_add_rsp(code: &mut Vec<u8>, bytes: usize) {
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
fn emit_epilogue(code: &mut Vec<u8>, omit_frame: bool, saved_regs: &[PhysReg], sub_rsp: usize) {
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
fn emit_mov_reg_imm32(code: &mut Vec<u8>, dst: PhysReg, imm: i32) {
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
fn emit_mov_rr32(code: &mut Vec<u8>, dst: PhysReg, src: PhysReg) {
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
fn emit_rbp_disp(code: &mut Vec<u8>, reg_field: u8, disp: i32) {
    if (-128..=127).contains(&disp) {
        code.push(0x45 | (reg_field << 3));
        code.push(disp as i8 as u8);
    } else {
        code.push(0x85 | (reg_field << 3));
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_load_rbp(code: &mut Vec<u8>, dst: PhysReg, disp: i32) {
    if dst.ext {
        code.push(0x44);
    }
    code.push(0x8B);
    emit_rbp_disp(code, dst.hw, disp);
}

#[inline]
fn emit_store_rbp(code: &mut Vec<u8>, disp: i32, src: PhysReg) {
    if src.ext {
        code.push(0x44);
    }
    code.push(0x89);
    emit_rbp_disp(code, src.hw, disp);
}

#[inline]
fn emit_store_rbp_imm32(code: &mut Vec<u8>, disp: i32, imm: i32) {
    code.push(0xC7);
    emit_rbp_disp(code, 0, disp);
    code.extend_from_slice(&imm.to_le_bytes());
}

#[inline]
fn emit_test_rr32(code: &mut Vec<u8>, reg: PhysReg) {
    if reg.ext {
        code.push(0x45);
    }
    code.push(0x85);
    code.push(0xC0 | (reg.hw << 3) | reg.hw);
}

#[inline]
fn emit_cmp_rbp_zero(code: &mut Vec<u8>, disp: i32) {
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
fn emit_lea_arg0_rip(code: &mut Vec<u8>, abi: AbiKind) -> usize {
    let off = code.len();
    let modrm = if abi == AbiKind::Win64 { 0x0D } else { 0x3D };
    code.extend_from_slice(&[0x48, 0x8D, modrm, 0x00, 0x00, 0x00, 0x00]);
    off
}

/// Emits a 7-byte `lea arg1_reg64, [rip + 0]` (`rdx` on Win64, `rsi` on SysV64) and returns its start offset.
#[inline]
fn emit_lea_arg1_rip(code: &mut Vec<u8>, abi: AbiKind) -> usize {
    let off = code.len();
    let modrm = if abi == AbiKind::Win64 { 0x15 } else { 0x35 };
    code.extend_from_slice(&[0x48, 0x8D, modrm, 0x00, 0x00, 0x00, 0x00]);
    off
}

#[inline]
fn emit_call_rel32(code: &mut Vec<u8>) -> usize {
    let off = code.len();
    code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
    off
}

#[inline]
fn load_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst_phys: PhysReg,
    vreg: u16,
) {
    match plan.loc_of(vreg) {
        RegLocation::Phys(idx) => emit_mov_rr32(code, dst_phys, pool[idx as usize]),
        RegLocation::Spill(slot) => emit_load_rbp(code, dst_phys, spill_disp(cs_bytes, slot)),
    }
}

#[inline]
fn store_vreg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst_vreg: u16,
    src_phys: PhysReg,
) {
    match plan.loc_of(dst_vreg) {
        RegLocation::Phys(idx) => emit_mov_rr32(code, pool[idx as usize], src_phys),
        RegLocation::Spill(slot) => emit_store_rbp(code, spill_disp(cs_bytes, slot), src_phys),
    }
}

/// Encodes a single `MirFunction` into self-contained x86-64 `ObjectCode`.
pub fn emit_object(mf: &MirFunction, abi: AbiKind, regalloc_o2: bool) -> ObjectCode {
    let plan = if regalloc_o2 {
        LinearScanRegAlloc::allocate(&mf.insts, IsaKind::X86_64)
    } else {
        build_spill_only_plan(&mf.insts)
    };

    let has_calls = plan.has_calls;
    let pool: &[PhysReg] = if has_calls { &CALL_POOL } else { &LEAF_POOL };

    let saved_regs: Vec<PhysReg> = plan
        .used_pool_indices
        .iter()
        .filter_map(|&idx| pool.get(idx as usize).copied())
        .filter(|r| r.callee_saved)
        .collect();

    let min_agg_slots = mf
        .insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::StackLoad { base_slot, .. } | MirInst::StackStore { base_slot, .. } => {
                Some(base_slot as usize + 1)
            }
            MirInst::VecOp(MirVecOp::PopOption {
                base_slot,
                dst_opt_slot,
            }) => Some((base_slot as usize + 4).max(dst_opt_slot as usize + 2)),
            MirInst::VecOp(
                MirVecOp::PushSlots {
                    base_slot,
                    src_slot: other,
                    stride_slots,
                }
                | MirVecOp::GetSlots {
                    dst_slot: other,
                    base_slot,
                    stride_slots,
                    ..
                }
                | MirVecOp::SetSlots {
                    base_slot,
                    src_slot: other,
                    stride_slots,
                    ..
                },
            ) => Some((base_slot as usize + 4).max(other as usize + stride_slots.max(1) as usize)),
            MirInst::VecOp(
                MirVecOp::Init { base_slot }
                | MirVecOp::Push { base_slot, .. }
                | MirVecOp::Get { base_slot, .. }
                | MirVecOp::Set { base_slot, .. }
                | MirVecOp::PushByte { base_slot, .. }
                | MirVecOp::GetByte { base_slot, .. }
                | MirVecOp::PrintDynStr { base_slot },
            ) => Some(base_slot as usize + 4),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let agg_slots = mf.agg_slots.max(min_agg_slots);

    let param_regs = arg_regs(abi);
    let has_stack_params = mf.insts.iter().any(|inst| match *inst {
        MirInst::LoadParam { param_idx, .. } => (param_idx as usize) >= param_regs.len(),
        _ => false,
    });
    let max_call_args = mf
        .insts
        .iter()
        .filter_map(|inst| match *inst {
            MirInst::Call { arg_count, .. } => Some(arg_count.min(8) as usize),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let extra_out_slots = max_call_args.saturating_sub(param_regs.len());

    let pushed_cs = saved_regs.len();
    let spill_slots = plan.spill_slots;
    let omit_frame =
        !has_calls && !has_stack_params && pushed_cs == 0 && spill_slots == 0 && agg_slots == 0;

    let shadow = if has_calls && abi == AbiKind::Win64 {
        32usize
    } else {
        0usize
    };
    let local_bytes = spill_slots * 4 + agg_slots * 4 + shadow + extra_out_slots * 8;
    let total_unaligned = pushed_cs * 8 + local_bytes;
    let aligned_total = (total_unaligned + 15) & !15;
    let sub_rsp = if omit_frame {
        0
    } else {
        aligned_total - pushed_cs * 8
    };
    let cs_bytes = (pushed_cs * 8) as i32;

    let mut code = Vec::with_capacity(mf.insts.len() * 8 + 32);
    let mut relocs = Vec::new();
    let mut label_offsets: HashMap<u16, usize> = HashMap::new();
    let mut fixups: Vec<BranchFixup> = Vec::new();

    // 1. Emit 16-byte-aligned stack frame prologue (with Win64 32B shadow space when non-leaf).
    if !omit_frame {
        code.push(0x55); // push rbp
        code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        for &reg in &saved_regs {
            emit_push64(&mut code, reg);
        }
        emit_sub_rsp(&mut code, sub_rsp);
    }

    // Zero-initialize any virtual registers read before an explicit definition.
    for vreg in collect_undef_read_vregs(&mf.insts) {
        match plan.loc_of(vreg) {
            RegLocation::Phys(idx) => emit_mov_reg_imm32(&mut code, pool[idx as usize], 0),
            RegLocation::Spill(slot) => {
                if !omit_frame {
                    emit_store_rbp_imm32(&mut code, spill_disp(cs_bytes, slot), 0);
                }
            }
        }
    }

    let mut use_counts = vec![0u16; max_vreg_in(&mf.insts) + 1];
    for &inst in &mf.insts {
        visit_inst_vregs(
            inst,
            |r| use_counts[r as usize] = use_counts[r as usize].saturating_add(1),
            |_| {},
        );
    }

    // 2. Encode each MIR instruction sequentially (with O2 condition-branch peephole fusion).
    let mut pc = 0usize;
    while pc < mf.insts.len() {
        let inst = mf.insts[pc];

        // Peephole Branch Fusion: fuse single-use `BinOp(cmp) + JumpIfZero` into direct `cmp + jcc`.
        if regalloc_o2 {
            if let MirInst::BinOp {
                op:
                    op @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge),
                dst,
                lhs,
                rhs,
            } = inst
            {
                if let Some(&MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                }) = mf.insts.get(pc + 1)
                {
                    if cond_reg == dst && use_counts[dst as usize] == 1 {
                        load_vreg(&mut code, &plan, pool, cs_bytes, EAX, lhs);
                        load_vreg(&mut code, &plan, pool, cs_bytes, ECX, rhs);
                        let inv_jcc = match op {
                            BinaryOp::Eq => 0x85, // jne
                            BinaryOp::Ne => 0x84, // je
                            BinaryOp::Lt => 0x8D, // jge
                            BinaryOp::Le => 0x8F, // jg
                            BinaryOp::Gt => 0x8E, // jle
                            BinaryOp::Ge => 0x8C, // jl
                            _ => unreachable!(),
                        };
                        code.extend_from_slice(&[0x39, 0xC8, 0x0F, inv_jcc, 0x00, 0x00, 0x00, 0x00]);
                        let next_ip = code.len();
                        fixups.push(BranchFixup {
                            disp_offset: next_ip - 4,
                            next_ip,
                            target_label,
                        });
                        pc += 2;
                        continue;
                    }
                }
            }
        }

        match inst {
            MirInst::LoadImm { dst, imm } => match plan.loc_of(dst) {
                RegLocation::Phys(idx) => emit_mov_reg_imm32(&mut code, pool[idx as usize], imm),
                RegLocation::Spill(slot) => {
                    emit_store_rbp_imm32(&mut code, spill_disp(cs_bytes, slot), imm);
                }
            },

            MirInst::LoadParam { dst, param_idx } => {
                if let Some(&preg) = param_regs.get(param_idx as usize) {
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, preg);
                } else if param_idx < 8 {
                    let stack_slot = (param_idx as usize) - param_regs.len();
                    let in_shadow = if abi == AbiKind::Win64 { 32i32 } else { 0i32 };
                    let disp = 16 + in_shadow + (stack_slot as i32) * 8;
                    emit_load_rbp(&mut code, EAX, disp);
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                } else {
                    emit_mov_reg_imm32(&mut code, EAX, 0);
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                }
            }

            MirInst::LoadByteSlice { dst, str_idx } => {
                code.push(0xB8); // mov eax, imm32
                let imm_off = code.len();
                code.extend_from_slice(&0u32.to_le_bytes());
                relocs.push(CodeReloc {
                    call_offset: imm_off,
                    target: RelocTarget::ByteSliceHandle { str_idx },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::SliceLen { dst, src } => {
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, src);
                code.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x00, 0x00]); // and eax, 0xFFFF
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::SliceLoadByte { dst, slice, index } => {
                // Scratch registers `rax`, `rcx`, `rdx` are disjoint from both `LEAF_POOL` and `CALL_POOL`.
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, slice);
                load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index);
                code.extend_from_slice(&[
                    0x0F, 0xB7, 0xD0, // movzx edx, ax        ; edx = len (slice & 0xFFFF)
                    0x39, 0xD1, // cmp ecx, edx         ; unsigned compare index vs len
                    0x73, 0x00, // jae .out_of_bounds   ; disp8 patched below
                ]);
                let jae_after = code.len();
                code.extend_from_slice(&[
                    0xC1, 0xE8, 0x10, // shr eax, 16          ; eax = rodata_off_u16
                    0x01, 0xC8, // add eax, ecx         ; rax = zero-extended (rodata_off + index)
                ]);
                let lea_start_off = code.len();
                code.extend_from_slice(&[0x48, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00]); // lea rcx, [rip + 0]
                relocs.push(CodeReloc {
                    call_offset: lea_start_off,
                    target: RelocTarget::ImageBaseAddr,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                code.extend_from_slice(&[
                    0x0F, 0xB6, 0x04, 0x01, // movzx eax, byte ptr [rcx + rax]
                    0xEB, 0x02, // jmp .done (+2)
                ]);
                let oob_pos = code.len();
                code[jae_after - 1] = (oob_pos - jae_after) as u8;
                code.extend_from_slice(&[0x31, 0xC0]); // .out_of_bounds: xor eax, eax
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::MoveReg { dst, src } => {
                if dst != src {
                    match (plan.loc_of(dst), plan.loc_of(src)) {
                        (RegLocation::Phys(d), RegLocation::Phys(s)) => {
                            emit_mov_rr32(&mut code, pool[d as usize], pool[s as usize]);
                        }
                        (RegLocation::Phys(d), RegLocation::Spill(s)) => {
                            emit_load_rbp(&mut code, pool[d as usize], spill_disp(cs_bytes, s));
                        }
                        (RegLocation::Spill(d), RegLocation::Phys(s)) => {
                            emit_store_rbp(&mut code, spill_disp(cs_bytes, d), pool[s as usize]);
                        }
                        (RegLocation::Spill(d), RegLocation::Spill(s)) => {
                            if d != s {
                                emit_load_rbp(&mut code, EAX, spill_disp(cs_bytes, s));
                                emit_store_rbp(&mut code, spill_disp(cs_bytes, d), EAX);
                            }
                        }
                    }
                }
            }

            MirInst::BinOp { op, dst, lhs, rhs } => {
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, lhs);
                load_vreg(&mut code, &plan, pool, cs_bytes, ECX, rhs);
                match op {
                    BinaryOp::Add => code.extend_from_slice(&[0x01, 0xC8]),
                    BinaryOp::Sub => code.extend_from_slice(&[0x29, 0xC8]),
                    BinaryOp::Mul => code.extend_from_slice(&[0x0F, 0xAF, 0xC1]),
                    BinaryOp::Div => {
                        // Safe signed division matching `MirVm` and ARM64 `SDIV` semantics:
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
                }
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                if has_index {
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, index_reg);
                    code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                    if (-128..=127).contains(&disp) {
                        code.extend_from_slice(&[0x8B, 0x44, 0x8D, disp as i8 as u8]);
                    } else {
                        code.extend_from_slice(&[0x8B, 0x84, 0x8D]); // mov eax, [rbp + rcx*4 + disp32]
                        code.extend_from_slice(&disp.to_le_bytes());
                    }
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                } else {
                    match plan.loc_of(dst) {
                        RegLocation::Phys(idx) => {
                            emit_load_rbp(&mut code, pool[idx as usize], disp);
                        }
                        RegLocation::Spill(slot) => {
                            emit_load_rbp(&mut code, EAX, disp);
                            emit_store_rbp(&mut code, spill_disp(cs_bytes, slot), EAX);
                        }
                    }
                }
            }

            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                if has_index {
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, index_reg);
                    code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, src);
                    if (-128..=127).contains(&disp) {
                        code.extend_from_slice(&[0x89, 0x44, 0x8D, disp as i8 as u8]);
                    } else {
                        code.extend_from_slice(&[0x89, 0x84, 0x8D]); // mov [rbp + rcx*4 + disp32], eax
                        code.extend_from_slice(&disp.to_le_bytes());
                    }
                } else {
                    match plan.loc_of(src) {
                        RegLocation::Phys(idx) => {
                            emit_store_rbp(&mut code, disp, pool[idx as usize]);
                        }
                        RegLocation::Spill(slot) => {
                            emit_load_rbp(&mut code, EAX, spill_disp(cs_bytes, slot));
                            emit_store_rbp(&mut code, disp, EAX);
                        }
                    }
                }
            }

            MirInst::Call {
                dst,
                callee_idx,
                args,
                arg_count,
            } => {
                let cnt = arg_count.min(8) as usize;
                let reg_cnt = param_regs.len();
                for i in reg_cnt..cnt {
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, args[i]);
                    let out_off = shadow + (i - reg_cnt) * 8;
                    code.extend_from_slice(&[0x89, 0x44, 0x24, out_off as u8]); // mov [rsp + disp8], eax
                }
                for i in 0..cnt.min(reg_cnt) {
                    load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[i], args[i]);
                }
                let call_offset = emit_call_rel32(&mut code);
                let callee_name = mf
                    .callees
                    .get(callee_idx as usize)
                    .cloned()
                    .unwrap_or_default();
                relocs.push(CodeReloc {
                    call_offset,
                    target: RelocTarget::UserFn(callee_name),
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::SysCall { dst, op } => {
                match op {
                    SysIntrinsic::FsWrite {
                        path_str,
                        content_str,
                    } => {
                        let lea1 = emit_lea_arg0_rip(&mut code, abi);
                        let lea2 = emit_lea_arg1_rip(&mut code, abi);
                        let content_len = mf
                            .strings
                            .get(content_str as usize)
                            .map(|s| s.len())
                            .unwrap_or(0) as i32;
                        emit_mov_reg_imm32(&mut code, param_regs[2], content_len);
                        let call_offset = emit_call_rel32(&mut code);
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
                        let lea1 = emit_lea_arg0_rip(&mut code, abi);
                        let call_offset = emit_call_rel32(&mut code);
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
                        load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[1], index_reg);
                        let lea1 = emit_lea_arg0_rip(&mut code, abi);
                        let call_offset = emit_call_rel32(&mut code);
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeFsReadByte { path_str },
                            addr_load_offset: Some(lea1),
                            aux_addr_load_offset: None,
                        });
                    }
                    SysIntrinsic::OsAllocPage { size_reg } => {
                        load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[0], size_reg);
                        let call_offset = emit_call_rel32(&mut code);
                        relocs.push(CodeReloc {
                            call_offset,
                            target: RelocTarget::RuntimeOsAllocPage,
                            addr_load_offset: None,
                            aux_addr_load_offset: None,
                        });
                    }
                }
                store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
            }

            MirInst::VecOp(vop) => match vop {
                MirVecOp::Init { base_slot } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + disp], rax
                    emit_rbp_disp(&mut code, 0, disp);
                    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + disp + 8], rax
                    emit_rbp_disp(&mut code, 0, disp + 8);
                }
                MirVecOp::Get {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index_reg);
                    code.push(0x8B); // mov edx, [rbp + disp + 8] (len)
                    emit_rbp_disp(&mut code, 2, disp + 8);
                    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                    code.extend_from_slice(&[0x39, 0xD1]); // cmp ecx, edx
                    code.push(0x73); // jae .oob
                    let jae_rel = code.len();
                    code.push(0);
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
                    emit_rbp_disp(&mut code, 2, disp);
                    code.extend_from_slice(&[0x8B, 0x04, 0x8A]); // mov eax, [rdx + rcx*4]
                    code[jae_rel] = (code.len() - (jae_rel + 1)) as u8;
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                }
                MirVecOp::Set {
                    base_slot,
                    index_reg,
                    val_reg,
                } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index_reg);
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, val_reg);
                    code.push(0x8B); // mov edx, [rbp + disp + 8] (len)
                    emit_rbp_disp(&mut code, 2, disp + 8);
                    code.extend_from_slice(&[0x39, 0xD1]); // cmp ecx, edx
                    code.push(0x73); // jae .oob
                    let jae_rel = code.len();
                    code.push(0);
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
                    emit_rbp_disp(&mut code, 2, disp);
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
                    emit_rbp_disp(&mut code, 1, disp + 8);
                    code.extend_from_slice(&[0x85, 0xC9]); // test ecx, ecx
                    code.push(0x75); // jnz .non_empty
                    let jnz_rel = code.len();
                    code.push(0);

                    // Empty branch: `[opt+0, opt+1] = [0, 0]`
                    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                    code.extend_from_slice(&[0x48, 0x89]); // mov [rbp + opt_disp], rax
                    emit_rbp_disp(&mut code, 0, opt_disp);
                    code.push(0xEB); // jmp .done
                    let jmp_done_rel = code.len();
                    code.push(0);

                    code[jnz_rel] = (code.len() - (jnz_rel + 1)) as u8;
                    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
                    code.push(0x89); // mov [rbp + disp + 8], ecx
                    emit_rbp_disp(&mut code, 1, disp + 8);
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp]
                    emit_rbp_disp(&mut code, 2, disp);
                    code.extend_from_slice(&[0x8B, 0x04, 0x8A]); // mov eax, [rdx + rcx*4]
                    emit_store_rbp_imm32(&mut code, opt_disp, 1);
                    code.push(0x89); // mov [rbp + opt_disp + 4], eax
                    emit_rbp_disp(&mut code, 0, opt_disp + 4);
                    code[jmp_done_rel] = (code.len() - (jmp_done_rel + 1)) as u8;
                }
                MirVecOp::Push { base_slot, val_reg } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
                    emit_rbp_disp(&mut code, 1, disp + 8);
                    code.push(0x3B); // cmp ecx, [rbp + disp + 12] (cap)
                    emit_rbp_disp(&mut code, 1, disp + 12);
                    code.push(0x72); // jb .has_cap
                    let jb_rel = code.len();
                    code.push(0);

                    match abi {
                        AbiKind::Win64 => {
                            code.extend_from_slice(&[0x48, 0x8D]); // lea rcx, [rbp + disp]
                            emit_rbp_disp(&mut code, 1, disp);
                            code.extend_from_slice(&[0x6A, 0x04, 0x5A]); // push 4; pop rdx
                        }
                        _ => {
                            code.extend_from_slice(&[0x48, 0x8D]); // lea rdi, [rbp + disp]
                            emit_rbp_disp(&mut code, 7, disp);
                            code.extend_from_slice(&[0x6A, 0x04, 0x5E]); // push 4; pop rsi
                        }
                    }
                    let call_offset = emit_call_rel32(&mut code);
                    relocs.push(CodeReloc {
                        call_offset,
                        target: RelocTarget::RuntimeVecGrow,
                        addr_load_offset: None,
                        aux_addr_load_offset: None,
                    });

                    code[jb_rel] = (code.len() - (jb_rel + 1)) as u8;
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, val_reg);
                    code.push(0x8B); // mov ecx, [rbp + disp + 8] (len)
                    emit_rbp_disp(&mut code, 1, disp + 8);
                    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + disp] (ptr)
                    emit_rbp_disp(&mut code, 2, disp);
                    code.extend_from_slice(&[0x89, 0x04, 0x8A]); // mov [rdx + rcx*4], eax
                    code.extend_from_slice(&[0xFF, 0xC1]); // inc ecx
                    code.push(0x89); // mov [rbp + disp + 8], ecx
                    emit_rbp_disp(&mut code, 1, disp + 8);
                }
                MirVecOp::PushSlots {
                    base_slot,
                    src_slot,
                    stride_slots,
                } => {
                    let stride = stride_slots.max(1) as usize;
                    let elem_bytes = (stride * 4) as i32;
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    code.extend_from_slice(&[0x8B, 0x8D]); // mov ecx, [rbp + disp + 8] (len)
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x3B, 0x8D]); // cmp ecx, [rbp + disp + 12] (cap)
                    code.extend_from_slice(&(disp + 12).to_le_bytes());
                    code.push(0x72); // jb .has_cap
                    let jb_rel = code.len();
                    code.push(0);

                    match abi {
                        AbiKind::Win64 => {
                            code.extend_from_slice(&[0x48, 0x8D, 0x8D]);
                            code.extend_from_slice(&disp.to_le_bytes());
                            code.push(0xBA); // mov edx, elem_bytes
                        }
                        _ => {
                            code.extend_from_slice(&[0x48, 0x8D, 0xBD]);
                            code.extend_from_slice(&disp.to_le_bytes());
                            code.push(0xBE); // mov esi, elem_bytes
                        }
                    }
                    code.extend_from_slice(&elem_bytes.to_le_bytes());
                    let call_offset = emit_call_rel32(&mut code);
                    relocs.push(CodeReloc {
                        call_offset,
                        target: RelocTarget::RuntimeVecGrow,
                        addr_load_offset: None,
                        aux_addr_load_offset: None,
                    });

                    code[jb_rel] = (code.len() - (jb_rel + 1)) as u8;
                    code.extend_from_slice(&[0x8B, 0x8D]); // mov ecx, [rbp + disp + 8] (len)
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x69, 0xC9]); // imul ecx, ecx, elem_bytes
                    code.extend_from_slice(&elem_bytes.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x8B, 0x95]); // mov rdx, [rbp + disp]
                    code.extend_from_slice(&disp.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
                    for k in 0..stride {
                        let sdisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, src_slot + k as u16);
                        emit_load_rbp(&mut code, EAX, sdisp);
                        let off = (k * 4) as i32;
                        if off == 0 {
                            code.extend_from_slice(&[0x89, 0x02]); // mov [rdx], eax
                        } else if off <= 127 {
                            code.extend_from_slice(&[0x89, 0x42, off as u8]);
                        } else {
                            code.extend_from_slice(&[0x89, 0x82]);
                            code.extend_from_slice(&off.to_le_bytes());
                        }
                    }
                    code.extend_from_slice(&[0x8B, 0x8D]); // mov ecx, [rbp + disp + 8]
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0xFF, 0xC1, 0x89, 0x8D]); // inc ecx; mov [rbp + disp + 8], ecx
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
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
                    load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index_reg);
                    code.extend_from_slice(&[0x8B, 0x95]); // mov edx, [rbp + disp + 8]
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x39, 0xD1, 0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // cmp ecx, edx; jb .in_bounds
                    let jb_next = code.len();
                    for k in 0..stride {
                        let ddisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_slot + k as u16);
                        emit_store_rbp_imm32(&mut code, ddisp, 0);
                    }
                    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp .done
                    let jmp_next = code.len();
                    let in_bounds_rel = (jmp_next - jb_next) as i32;
                    code[jb_next - 4..jb_next].copy_from_slice(&in_bounds_rel.to_le_bytes());

                    code.extend_from_slice(&[0x69, 0xC9]); // imul ecx, ecx, elem_bytes
                    code.extend_from_slice(&elem_bytes.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x8B, 0x95]); // mov rdx, [rbp + disp]
                    code.extend_from_slice(&disp.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
                    for k in 0..stride {
                        let off = (k * 4) as i32;
                        if off == 0 {
                            code.extend_from_slice(&[0x8B, 0x02]); // mov eax, [rdx]
                        } else if off <= 127 {
                            code.extend_from_slice(&[0x8B, 0x42, off as u8]);
                        } else {
                            code.extend_from_slice(&[0x8B, 0x82]);
                            code.extend_from_slice(&off.to_le_bytes());
                        }
                        let ddisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, dst_slot + k as u16);
                        emit_store_rbp(&mut code, ddisp, EAX);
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
                    load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index_reg);
                    code.extend_from_slice(&[0x8B, 0x95]); // mov edx, [rbp + disp + 8]
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x39, 0xD1, 0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // cmp ecx, edx; jae .done
                    let jae_next = code.len();
                    code.extend_from_slice(&[0x69, 0xC9]); // imul ecx, ecx, elem_bytes
                    code.extend_from_slice(&elem_bytes.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x8B, 0x95]); // mov rdx, [rbp + disp]
                    code.extend_from_slice(&disp.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
                    for k in 0..stride {
                        let sdisp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, src_slot + k as u16);
                        emit_load_rbp(&mut code, EAX, sdisp);
                        let off = (k * 4) as i32;
                        if off == 0 {
                            code.extend_from_slice(&[0x89, 0x02]);
                        } else if off <= 127 {
                            code.extend_from_slice(&[0x89, 0x42, off as u8]);
                        } else {
                            code.extend_from_slice(&[0x89, 0x82]);
                            code.extend_from_slice(&off.to_le_bytes());
                        }
                    }
                    let done_rel = (code.len() - jae_next) as i32;
                    code[jae_next - 4..jae_next].copy_from_slice(&done_rel.to_le_bytes());
                }
                MirVecOp::PushByte {
                    base_slot,
                    byte_reg,
                } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    code.extend_from_slice(&[0x8B, 0x8D]); // mov ecx, [rbp + disp + 8]
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x3B, 0x8D]); // cmp ecx, [rbp + disp + 12]
                    code.extend_from_slice(&(disp + 12).to_le_bytes());
                    code.push(0x72); // jb .has_cap
                    let jb_rel = code.len();
                    code.push(0);

                    match abi {
                        AbiKind::Win64 => {
                            code.extend_from_slice(&[0x48, 0x8D, 0x8D]);
                            code.extend_from_slice(&disp.to_le_bytes());
                            code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
                        }
                        _ => {
                            code.extend_from_slice(&[0x48, 0x8D, 0xBD]);
                            code.extend_from_slice(&disp.to_le_bytes());
                            code.extend_from_slice(&[0xBE, 0x01, 0x00, 0x00, 0x00]); // mov esi, 1
                        }
                    }
                    let call_offset = emit_call_rel32(&mut code);
                    relocs.push(CodeReloc {
                        call_offset,
                        target: RelocTarget::RuntimeVecGrow,
                        addr_load_offset: None,
                        aux_addr_load_offset: None,
                    });

                    code[jb_rel] = (code.len() - (jb_rel + 1)) as u8;
                    load_vreg(&mut code, &plan, pool, cs_bytes, EAX, byte_reg);
                    code.extend_from_slice(&[0x8B, 0x8D]); // mov ecx, [rbp + disp + 8]
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x8B, 0x95]); // mov rdx, [rbp + disp]
                    code.extend_from_slice(&disp.to_le_bytes());
                    code.extend_from_slice(&[0x88, 0x04, 0x0A]); // mov [rdx + rcx], al
                    code.extend_from_slice(&[0xFF, 0xC1, 0x89, 0x8D]); // inc ecx; mov [rbp + disp + 8], ecx
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                }
                MirVecOp::GetByte {
                    dst,
                    base_slot,
                    index_reg,
                } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    load_vreg(&mut code, &plan, pool, cs_bytes, ECX, index_reg);
                    code.extend_from_slice(&[0x8B, 0x95]); // mov edx, [rbp + disp + 8]
                    code.extend_from_slice(&(disp + 8).to_le_bytes());
                    code.extend_from_slice(&[0x31, 0xC0, 0x39, 0xD1, 0x73, 0x0B]); // xor eax,eax; cmp ecx,edx; jae .oob (+11)
                    code.extend_from_slice(&[0x48, 0x8B, 0x95]); // mov rdx, [rbp + disp] (7B)
                    code.extend_from_slice(&disp.to_le_bytes());
                    code.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0A]); // movzx eax, byte ptr [rdx + rcx] (4B)
                    store_vreg(&mut code, &plan, pool, cs_bytes, dst, EAX);
                }
                MirVecOp::PrintDynStr { base_slot } => {
                    let disp = agg_slot_disp(cs_bytes, spill_slots, agg_slots, base_slot);
                    match abi {
                        AbiKind::Win64 => {
                            code.extend_from_slice(&[0x48, 0x8B, 0x8D]); // mov rcx, [rbp + disp]
                            code.extend_from_slice(&disp.to_le_bytes());
                            code.extend_from_slice(&[0x8B, 0x95]); // mov edx, [rbp + disp + 8]
                            code.extend_from_slice(&(disp + 8).to_le_bytes());
                            code.extend_from_slice(&[0x85, 0xD2, 0x74, 0x05]); // test edx, edx; jz +5
                        }
                        _ => {
                            code.extend_from_slice(&[0x48, 0x8B, 0xBD]); // mov rdi, [rbp + disp]
                            code.extend_from_slice(&disp.to_le_bytes());
                            code.extend_from_slice(&[0x8B, 0xB5]); // mov esi, [rbp + disp + 8]
                            code.extend_from_slice(&(disp + 8).to_le_bytes());
                            code.extend_from_slice(&[0x85, 0xF6, 0x74, 0x05]); // test esi, esi; jz +5
                        }
                    }
                    let call_offset = emit_call_rel32(&mut code);
                    relocs.push(CodeReloc {
                        call_offset,
                        target: RelocTarget::RuntimePrintDynStr,
                        addr_load_offset: None,
                        aux_addr_load_offset: None,
                    });
                }
            },

            MirInst::PrintInt { src, newline } => {
                load_vreg(&mut code, &plan, pool, cs_bytes, param_regs[0], src);
                let call_offset = emit_call_rel32(&mut code);
                let target = if newline {
                    RelocTarget::RuntimePrintIntLn
                } else {
                    RelocTarget::RuntimePrintInt
                };
                relocs.push(CodeReloc {
                    call_offset,
                    target,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
            }

            MirInst::PrintStr { str_idx, newline } => {
                let base_len = mf
                    .strings
                    .get(str_idx as usize)
                    .map(|s| s.len())
                    .unwrap_or(0);
                let byte_len = (base_len + usize::from(newline)) as i32;
                let lea_off = emit_lea_arg0_rip(&mut code, abi);
                if (1..=127).contains(&byte_len) && !param_regs[1].ext {
                    code.push(0x6A);
                    code.push(byte_len as u8);
                    emit_pop64(&mut code, param_regs[1]);
                } else {
                    emit_mov_reg_imm32(&mut code, param_regs[1], byte_len);
                }
                let call_offset = emit_call_rel32(&mut code);
                relocs.push(CodeReloc {
                    call_offset,
                    target: RelocTarget::RuntimePrintStr { str_idx, newline },
                    addr_load_offset: Some(lea_off),
                    aux_addr_load_offset: None,
                });
            }

            MirInst::Label(lbl) => {
                label_offsets.insert(lbl, code.len());
            }

            MirInst::Jump(target_label) => {
                code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                let next_ip = code.len();
                fixups.push(BranchFixup {
                    disp_offset: next_ip - 4,
                    next_ip,
                    target_label,
                });
            }

            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                match plan.loc_of(cond_reg) {
                    RegLocation::Phys(idx) => emit_test_rr32(&mut code, pool[idx as usize]),
                    RegLocation::Spill(slot) => {
                        emit_cmp_rbp_zero(&mut code, spill_disp(cs_bytes, slot));
                    }
                }
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let next_ip = code.len();
                fixups.push(BranchFixup {
                    disp_offset: next_ip - 4,
                    next_ip,
                    target_label,
                });
            }

            MirInst::Ret { src } => {
                load_vreg(&mut code, &plan, pool, cs_bytes, EAX, src);
                emit_epilogue(&mut code, omit_frame, &saved_regs, sub_rsp);
            }
        }
        pc += 1;
    }

    if !matches!(mf.insts.last(), Some(MirInst::Ret { .. })) {
        emit_mov_reg_imm32(&mut code, EAX, 0);
        emit_epilogue(&mut code, omit_frame, &saved_regs, sub_rsp);
    }

    // 3. Patch local branch displacements (`rel32 = target_offset - next_ip`).
    for fixup in fixups {
        if let Some(&target_off) = label_offsets.get(&fixup.target_label) {
            let rel = (target_off as isize - fixup.next_ip as isize) as i32;
            code[fixup.disp_offset..fixup.disp_offset + 4].copy_from_slice(&rel.to_le_bytes());
        }
    }

    ObjectCode {
        symbol_name: mf.symbol_name.clone(),
        code,
        relocs,
        strings: mf.strings.clone(),
        regalloc: plan,
    }
}
