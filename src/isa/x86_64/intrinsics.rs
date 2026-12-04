//! Hardware lowering for `MirIntrinsicOp` (`core::intrinsics`) on x86-64.

use super::enc::{
    emit_call_rel32, emit_load_rbp, emit_load_rbp64, emit_mov_reg_imm32, emit_mov_rr32,
    emit_mov_rr64, emit_pop64, emit_push64, emit_rbp_disp, emit_store_rbp, emit_store_rbp64,
    load_vreg, load_vreg_wide, spill_disp, store_vreg, PhysReg, EAX, ECX, EDI, ESI,
};
use super::fp::FrameLayout;
use crate::core::AbiKind;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{BitIntrinsicKind, MirIntrinsicOp};

#[inline]
fn load_src64_to_rax(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    src: u16,
) {
    match plan.loc_of(src) {
        RegLocation::Phys(idx) => emit_mov_rr64(code, EAX, pool[idx as usize]),
        RegLocation::Spill(slot) => {
            let disp = spill_disp(cs_bytes, slot, plan.has_64bit_vreg);
            if plan.is_wide_vreg(src) {
                emit_load_rbp64(code, EAX, disp);
            } else {
                emit_load_rbp(code, EAX, disp);
            }
        }
    }
}

#[inline]
fn store_rax64_to_dst(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst: u16,
) {
    match plan.loc_of(dst) {
        RegLocation::Phys(idx) => emit_mov_rr64(code, pool[idx as usize], EAX),
        RegLocation::Spill(slot) => {
            let disp = spill_disp(cs_bytes, slot, plan.has_64bit_vreg);
            if plan.is_wide_vreg(dst) || plan.has_64bit_vreg {
                emit_store_rbp64(code, disp, EAX);
            } else {
                emit_store_rbp(code, disp, EAX);
            }
        }
    }
}

#[inline]
fn emit_mul_rcx_by_u32(code: &mut Vec<u8>, elem_bytes: u32) {
    if elem_bytes <= 1 {
        return;
    }
    if elem_bytes.is_power_of_two() {
        let shift = elem_bytes.trailing_zeros() as u8;
        if shift == 1 {
            code.extend_from_slice(&[0x48, 0xD1, 0xE1]); // shl rcx, 1
        } else {
            code.extend_from_slice(&[0x48, 0xC1, 0xE1, shift]); // shl rcx, imm8
        }
    } else if let Ok(imm8) = i8::try_from(elem_bytes) {
        code.extend_from_slice(&[0x48, 0x6B, 0xC9, imm8 as u8]); // imul rcx, rcx, imm8
    } else if let Ok(imm32) = i32::try_from(elem_bytes) {
        code.extend_from_slice(&[0x48, 0x69, 0xC9]); // imul rcx, rcx, imm32
        code.extend_from_slice(&imm32.to_le_bytes());
    } else {
        code.push(0xB8); // mov eax, imm32
        code.extend_from_slice(&elem_bytes.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC8]); // imul rcx, rax
    }
}

#[inline]
fn patch_rel8(code: &mut [u8], disp_pos: usize, next_ip: usize, target: usize) {
    let rel = target as isize - next_ip as isize;
    debug_assert!((-128..=127).contains(&rel));
    code[disp_pos] = rel as i8 as u8;
}

fn emit_mem_copy(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    dst_ptr_slot: u16,
    src_ptr_slot: u16,
    count_reg: u16,
    elem_bytes: u32,
    nonoverlapping: bool,
) {
    if elem_bytes == 0 {
        return;
    }
    // Load count before touching `rsi`/`rdi`, since the 11-reg leaf pool uses both.
    load_vreg_wide(code, plan, pool, layout.cs_bytes, ECX, count_reg);
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]); // test rcx, rcx; jz .done
    let jz_done_disp = code.len() - 1;
    let jz_done_next = code.len();

    emit_mul_rcx_by_u32(code, elem_bytes);

    emit_push64(code, ESI);
    emit_push64(code, EDI);

    let dst_disp = layout.agg_slot_disp(dst_ptr_slot);
    let src_disp = layout.agg_slot_disp(src_ptr_slot);
    code.extend_from_slice(&[0x48, 0x8B]); // mov rdi, [rbp + dst_disp]
    emit_rbp_disp(code, EDI.hw, dst_disp);
    code.extend_from_slice(&[0x48, 0x8B]); // mov rsi, [rbp + src_disp]
    emit_rbp_disp(code, ESI.hw, src_disp);

    if nonoverlapping {
        code.extend_from_slice(&[0xF3, 0xA4]); // rep movsb
    } else {
        code.extend_from_slice(&[0x48, 0x39, 0xF7]); // cmp rdi, rsi
        code.extend_from_slice(&[0x74, 0x00]); // je .pop_done
        let je_pop_disp = code.len() - 1;
        let je_pop_next = code.len();
        code.extend_from_slice(&[0x72, 0x00]); // jb .forward
        let jb_fwd_disp = code.len() - 1;
        let jb_fwd_next = code.len();

        // Backward copy (`dst > src`): point both cursors to last byte, set DF, copy, clear DF.
        code.extend_from_slice(&[0x48, 0x8D, 0x74, 0x0E, 0xFF]); // lea rsi, [rsi + rcx - 1]
        code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x0F, 0xFF]); // lea rdi, [rdi + rcx - 1]
        code.extend_from_slice(&[0xFD, 0xF3, 0xA4, 0xFC]); // std; rep movsb; cld
        code.extend_from_slice(&[0xEB, 0x00]); // jmp .pop_done
        let jmp_pop_disp = code.len() - 1;
        let jmp_pop_next = code.len();

        let fwd_pos = code.len();
        patch_rel8(code, jb_fwd_disp, jb_fwd_next, fwd_pos);
        code.extend_from_slice(&[0xF3, 0xA4]); // rep movsb

        let pop_pos = code.len();
        patch_rel8(code, je_pop_disp, je_pop_next, pop_pos);
        patch_rel8(code, jmp_pop_disp, jmp_pop_next, pop_pos);
    }

    emit_pop64(code, EDI);
    emit_pop64(code, ESI);

    let done_pos = code.len();
    patch_rel8(code, jz_done_disp, jz_done_next, done_pos);
}

fn emit_mem_write_bytes(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    dst_ptr_slot: u16,
    byte_reg: u16,
    count_reg: u16,
    elem_bytes: u32,
) {
    if elem_bytes == 0 {
        return;
    }
    load_vreg_wide(code, plan, pool, layout.cs_bytes, ECX, count_reg);
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]); // test rcx, rcx; jz .done
    let jz_done_disp = code.len() - 1;
    let jz_done_next = code.len();

    emit_mul_rcx_by_u32(code, elem_bytes);

    // Load fill byte before pushing/overwriting `rdi`, in case `byte_reg` lives in `edi`.
    load_vreg(code, plan, pool, layout.cs_bytes, EAX, byte_reg);
    emit_push64(code, EDI);
    let dst_disp = layout.agg_slot_disp(dst_ptr_slot);
    code.extend_from_slice(&[0x48, 0x8B]); // mov rdi, [rbp + dst_disp]
    emit_rbp_disp(code, EDI.hw, dst_disp);
    code.extend_from_slice(&[0xF3, 0xAA]); // rep stosb
    emit_pop64(code, EDI);

    let done_pos = code.len();
    patch_rel8(code, jz_done_disp, jz_done_next, done_pos);
}

fn emit_bit_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    op: BitIntrinsicKind,
    is_64: bool,
    dst: u16,
    src: u16,
    shift_reg: u16,
) {
    if is_64 {
        load_src64_to_rax(code, plan, pool, cs_bytes, src);
    } else {
        load_vreg(code, plan, pool, cs_bytes, EAX, src);
    }

    match op {
        BitIntrinsicKind::Ctlz => {
            if is_64 {
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x09]); // test rax, rax; jz +9
                code.extend_from_slice(&[0x48, 0x0F, 0xBD, 0xC0]); // bsr rax, rax
                code.extend_from_slice(&[0x83, 0xF0, 0x3F]); // xor eax, 63
                code.extend_from_slice(&[0xEB, 0x05]); // jmp +5
                code.extend_from_slice(&[0xB8, 64, 0, 0, 0]); // mov eax, 64
            } else {
                code.extend_from_slice(&[0x85, 0xC0, 0x74, 0x08]); // test eax, eax; jz +8
                code.extend_from_slice(&[0x0F, 0xBD, 0xC0]); // bsr eax, eax
                code.extend_from_slice(&[0x83, 0xF0, 0x1F]); // xor eax, 31
                code.extend_from_slice(&[0xEB, 0x05]); // jmp +5
                code.extend_from_slice(&[0xB8, 32, 0, 0, 0]); // mov eax, 32
            }
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
        BitIntrinsicKind::Cttz => {
            if is_64 {
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x06]); // test rax, rax; jz +6
                code.extend_from_slice(&[0x48, 0x0F, 0xBC, 0xC0]); // bsf rax, rax
                code.extend_from_slice(&[0xEB, 0x05]); // jmp +5
                code.extend_from_slice(&[0xB8, 64, 0, 0, 0]); // mov eax, 64
            } else {
                code.extend_from_slice(&[0x85, 0xC0, 0x74, 0x05]); // test eax, eax; jz +5
                code.extend_from_slice(&[0x0F, 0xBC, 0xC0]); // bsf eax, eax
                code.extend_from_slice(&[0xEB, 0x05]); // jmp +5
                code.extend_from_slice(&[0xB8, 32, 0, 0, 0]); // mov eax, 32
            }
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
        BitIntrinsicKind::Ctpop => {
            if is_64 {
                code.extend_from_slice(&[0xF3, 0x48, 0x0F, 0xB8, 0xC0]); // popcnt rax, rax
            } else {
                code.extend_from_slice(&[0xF3, 0x0F, 0xB8, 0xC0]); // popcnt eax, eax
            }
            store_vreg(code, plan, pool, cs_bytes, dst, EAX);
        }
        BitIntrinsicKind::Bswap => {
            if is_64 {
                code.extend_from_slice(&[0x48, 0x0F, 0xC8]); // bswap rax
                store_rax64_to_dst(code, plan, pool, cs_bytes, dst);
            } else {
                code.extend_from_slice(&[0x0F, 0xC8]); // bswap eax
                store_vreg(code, plan, pool, cs_bytes, dst, EAX);
            }
        }
        BitIntrinsicKind::Rol | BitIntrinsicKind::Ror => {
            load_vreg(code, plan, pool, cs_bytes, ECX, shift_reg);
            let modrm = if matches!(op, BitIntrinsicKind::Rol) {
                0xC0
            } else {
                0xC8
            };
            if is_64 {
                code.extend_from_slice(&[0x48, 0xD3, modrm]); // rol/ror rax, cl
                store_rax64_to_dst(code, plan, pool, cs_bytes, dst);
            } else {
                code.extend_from_slice(&[0xD3, modrm]); // rol/ror eax, cl
                store_vreg(code, plan, pool, cs_bytes, dst, EAX);
            }
        }
    }
}

/// Emits x86-64 machine code for `MirInst::Intrinsic(op)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_intrinsic_op(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    omit_frame: bool,
    has_calls: bool,
    op: MirIntrinsicOp,
) {
    match op {
        MirIntrinsicOp::MemCopy {
            dst_ptr_slot,
            src_ptr_slot,
            count_reg,
            elem_bytes,
            nonoverlapping,
        } => {
            emit_mem_copy(
                code,
                plan,
                pool,
                layout,
                dst_ptr_slot,
                src_ptr_slot,
                count_reg,
                elem_bytes,
                nonoverlapping,
            );
        }
        MirIntrinsicOp::MemWriteBytes {
            dst_ptr_slot,
            byte_reg,
            count_reg,
            elem_bytes,
        } => {
            emit_mem_write_bytes(
                code,
                plan,
                pool,
                layout,
                dst_ptr_slot,
                byte_reg,
                count_reg,
                elem_bytes,
            );
        }
        MirIntrinsicOp::BitOp {
            op,
            is_64,
            dst,
            src,
            shift_reg,
        } => {
            emit_bit_op(
                code,
                plan,
                pool,
                layout.cs_bytes,
                op,
                is_64,
                dst,
                src,
                shift_reg,
            );
        }
        MirIntrinsicOp::BlackBox { dst, src, is_64 } => {
            if dst == src {
                return;
            }
            if is_64 {
                if let (RegLocation::Phys(d), RegLocation::Phys(s)) =
                    (plan.loc_of(dst), plan.loc_of(src))
                {
                    emit_mov_rr64(code, pool[d as usize], pool[s as usize]);
                } else {
                    load_src64_to_rax(code, plan, pool, layout.cs_bytes, src);
                    store_rax64_to_dst(code, plan, pool, layout.cs_bytes, dst);
                }
            } else if let (RegLocation::Phys(d), RegLocation::Phys(s)) =
                (plan.loc_of(dst), plan.loc_of(src))
            {
                emit_mov_rr32(code, pool[d as usize], pool[s as usize]);
            } else {
                load_vreg(code, plan, pool, layout.cs_bytes, EAX, src);
                store_vreg(code, plan, pool, layout.cs_bytes, dst, EAX);
            }
        }
        MirIntrinsicOp::Abort => {
            let stack_adj: u8 = if abi == AbiKind::Win64 && !has_calls {
                if omit_frame { 40 } else { 32 }
            } else if omit_frame {
                8
            } else {
                0
            };
            if stack_adj > 0 {
                code.extend_from_slice(&[0x48, 0x83, 0xEC, stack_adj]);
            }
            emit_mov_reg_imm32(code, param_regs[0], 0);
            let call_offset = emit_call_rel32(code);
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeAssertFail,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
            if stack_adj > 0 {
                code.extend_from_slice(&[0x48, 0x83, 0xC4, stack_adj]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{build_spill_only_plan, emit_object};
    use crate::core::{AbiKind, SymbolId};
    use crate::isa::RelocTarget;
    use crate::mir::{
        BitIntrinsicKind, MirFunction, MirInst, MirIntrinsicOp, MirOptStats, MirPtrOp,
    };

    fn make_fn(agg_slots: usize, insts: Vec<MirInst>) -> MirFunction {
        MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "x64_intrinsics_test".to_string(),
            agg_slots,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        }
    }

    #[test]
    fn test_x64_intrinsics_encoding_mem_bits_blackbox_abort_and_zero_bloat() {
        let non_intrinsic = make_fn(
            0,
            vec![
                MirInst::LoadImm { dst: 0, imm: 42 },
                MirInst::Ret { src: 0 },
            ],
        );
        let baseline_o2 = emit_object(&non_intrinsic, AbiKind::Win64, true);
        assert!(baseline_o2.relocs.is_empty());
        assert_eq!(baseline_o2.code.len(), 10);

        let mem_fn = make_fn(
            8,
            vec![
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 0,
                    base_slot: 4,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 2,
                    base_slot: 6,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::LoadImm { dst: 1, imm: 4 },
                MirInst::LoadImm { dst: 2, imm: 0x5A },
                MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
                    dst_ptr_slot: 0,
                    byte_reg: 2,
                    count_reg: 1,
                    elem_bytes: 2,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                    dst_ptr_slot: 2,
                    src_ptr_slot: 0,
                    count_reg: 1,
                    elem_bytes: 3,
                    nonoverlapping: false,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                    dst_ptr_slot: 2,
                    src_ptr_slot: 0,
                    count_reg: 1,
                    elem_bytes: 4,
                    nonoverlapping: true,
                }),
                MirInst::Ret { src: 1 },
            ],
        );
        for abi in [AbiKind::Win64, AbiKind::SysV64] {
            for o2 in [false, true] {
                let mem_obj = emit_object(&mem_fn, abi, o2);
                assert!(mem_obj.code.windows(2).any(|w| w == [0xF3, 0xAA])); // rep stosb
                assert!(mem_obj.code.windows(4).any(|w| w == [0xFD, 0xF3, 0xA4, 0xFC])); // std; rep movsb; cld
            }
        }

        let bits_fn = make_fn(
            0,
            vec![
                MirInst::LoadImm { dst: 0, imm: 0x1234_5678 },
                MirInst::LoadImm { dst: 1, imm: 7 },
                MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op: BitIntrinsicKind::Ctlz,
                    is_64: false,
                    dst: 2,
                    src: 0,
                    shift_reg: 0,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op: BitIntrinsicKind::Cttz,
                    is_64: true,
                    dst: 3,
                    src: 0,
                    shift_reg: 0,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op: BitIntrinsicKind::Ctpop,
                    is_64: true,
                    dst: 4,
                    src: 0,
                    shift_reg: 0,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op: BitIntrinsicKind::Bswap,
                    is_64: true,
                    dst: 5,
                    src: 0,
                    shift_reg: 0,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op: BitIntrinsicKind::Rol,
                    is_64: false,
                    dst: 6,
                    src: 0,
                    shift_reg: 1,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                    op: BitIntrinsicKind::Ror,
                    is_64: true,
                    dst: 7,
                    src: 5,
                    shift_reg: 1,
                }),
                MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                    dst: 8,
                    src: 7,
                    is_64: true,
                }),
                MirInst::Ret { src: 8 },
            ],
        );
        let plan_o0 = build_spill_only_plan(&bits_fn.insts);
        assert!(plan_o0.has_64bit_vreg);
        let bits_obj = emit_object(&bits_fn, AbiKind::Win64, true);
        assert!(bits_obj.code.windows(5).any(|w| w == [0xF3, 0x48, 0x0F, 0xB8, 0xC0])); // popcnt rax, rax
        assert!(bits_obj.code.windows(3).any(|w| w == [0x48, 0x0F, 0xC8])); // bswap rax

        let abort_fn = make_fn(
            0,
            vec![
                MirInst::Intrinsic(MirIntrinsicOp::Abort),
                MirInst::LoadImm { dst: 0, imm: 0 },
                MirInst::Ret { src: 0 },
            ],
        );
        let abort_obj = emit_object(&abort_fn, AbiKind::Win64, true);
        assert_eq!(abort_obj.relocs.len(), 1);
        assert_eq!(abort_obj.relocs[0].target, RelocTarget::RuntimeAssertFail);
    }
}
