//! AArch64 unsigned ALU/comparison encoding and M2-B `SysIntrinsic` lowering helpers.

pub(super) mod asm;
pub(super) mod atomic;
pub(super) mod intrinsics;
pub(super) mod vec;

use super::enc::{
    emit_agg_addr_x, emit_load_imm_w, enc_add_x_lsl, enc_adr_x, enc_b, enc_b_cond, enc_bl,
    enc_cmp_w_imm12, enc_cmp_w_reg, enc_csel_w, enc_cset_w, enc_ldr_w_uoff, enc_movz_w,
    enc_msub_w, enc_orr_x_lsl32, enc_str_w_uoff, enc_umaddl, phys_of, push_inst, read_vreg,
    read_vreg_into, write_vreg_from, SCRATCH0, SCRATCH1, SCRATCH2,
};
use crate::core::BinaryOp;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirVecOp, SysIntrinsic};

/// Encodes `UDIV Wd, Wn, Wm`.
#[inline(always)]
pub const fn enc_udiv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_0800 | (((rm as u32) & 0x1F) << 16) | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

/// Encodes `LSRV Wd, Wn, Wm`.
#[inline(always)]
pub const fn enc_lsrv_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_2400 | (((rm as u32) & 0x1F) << 16) | (((rn as u32) & 0x1F) << 5) | ((rd as u32) & 0x1F)
}

/// Returns the inverted A64 condition code for O2 branch fusion on unsigned comparisons.
#[inline]
pub(super) fn unsigned_inv_cond(op: BinaryOp) -> Option<u8> {
    match op {
        BinaryOp::ULt => Some(0x2), // HS/CS (>=)
        BinaryOp::ULe => Some(0x8), // HI (>)
        BinaryOp::UGt => Some(0x9), // LS (<=)
        BinaryOp::UGe => Some(0x3), // LO/CC (<)
        _ => None,
    }
}

/// Emits AArch64 machine code for unsigned `BinaryOp::{UDiv..=UShr}`.
pub(super) fn emit_unsigned_binop(code: &mut Vec<u8>, op: BinaryOp, rd: u8, rl: u8, rr: u8) {
    match op {
        BinaryOp::UDiv => push_inst(code, enc_udiv_w(rd, rl, rr)),
        BinaryOp::URem => {
            push_inst(code, enc_udiv_w(SCRATCH2, rl, rr));
            push_inst(code, enc_msub_w(SCRATCH2, SCRATCH2, rr, rl));
            push_inst(code, enc_cmp_w_imm12(rr, 0));
            push_inst(code, enc_csel_w(rd, 31, SCRATCH2, 0x0));
        }
        BinaryOp::UShr => push_inst(code, enc_lsrv_w(rd, rl, rr)),
        BinaryOp::ULt | BinaryOp::ULe | BinaryOp::UGt | BinaryOp::UGe => {
            let cond = match op {
                BinaryOp::ULt => 0x3, // LO/CC
                BinaryOp::ULe => 0x9, // LS
                BinaryOp::UGt => 0x8, // HI
                BinaryOp::UGe => 0x2, // HS/CS
                _ => unreachable!(),
            };
            push_inst(code, enc_cmp_w_reg(rl, rr));
            push_inst(code, enc_cset_w(rd, cond));
        }
        _ => unreachable!(),
    }
}

/// Emits fast-path AArch64 `MirVecOp` variants (`GetUnchecked`, `SetUnchecked`, `GetSlotField`, `SetSlotField`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_fast_vec_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    vop: MirVecOp,
) {
    match vop {
        MirVecOp::GetUnchecked {
            dst,
            base_slot,
            index_reg,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            match plan.loc_of(dst) {
                RegLocation::Phys(idx) => {
                    push_inst(code, enc_ldr_w_uoff(phys_of(pool, idx), SCRATCH0, 0));
                }
                RegLocation::Spill(_) => {
                    push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
                    write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
                }
            }
        }
        MirVecOp::SetUnchecked {
            base_slot,
            index_reg,
            val_reg,
        } => {
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            let rs = read_vreg(code, plan, pool, spill_word_base, val_reg, SCRATCH1);
            push_inst(code, enc_str_w_uoff(rs, SCRATCH0, 0));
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
                push_inst(code, enc_movz_w(SCRATCH0, 0, 0));
                write_vreg_from(code, plan, pool, spill_word_base, dst, SCRATCH0);
                return;
            }
            let (rd, spill_slot) = match plan.loc_of(dst) {
                RegLocation::Phys(idx) => (phys_of(pool, idx), None),
                RegLocation::Spill(s) => (SCRATCH0, Some(s)),
            };
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2)); // len
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            let b_hs_off = code.len();
            push_inst(code, enc_b_cond(0x2, 0)); // b.hs .oob

            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            if stride == 1 {
                push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            } else {
                emit_load_imm_w(code, SCRATCH2, (stride * 4) as i32);
                push_inst(code, enc_umaddl(SCRATCH0, SCRATCH1, SCRATCH2, SCRATCH0));
            }
            if field_offset_slots < 4096 {
                push_inst(code, enc_ldr_w_uoff(rd, SCRATCH0, field_offset_slots));
            } else {
                emit_load_imm_w(code, SCRATCH1, (field_offset_slots as i32) * 4);
                push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 0));
                push_inst(code, enc_ldr_w_uoff(rd, SCRATCH0, 0));
            }
            let b_done_off = code.len();
            push_inst(code, enc_b(0));

            let oob_rel = (code.len() - b_hs_off) as i32;
            code[b_hs_off..b_hs_off + 4].copy_from_slice(&enc_b_cond(0x2, oob_rel).to_le_bytes());
            push_inst(code, enc_movz_w(rd, 0, 0));

            let done_rel = (code.len() - b_done_off) as i32;
            code[b_done_off..b_done_off + 4].copy_from_slice(&enc_b(done_rel).to_le_bytes());
            if let Some(s) = spill_slot {
                super::enc::write_vreg_from_spill_only(code, plan, spill_word_base, dst, s, rd);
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
            if (field_offset_slots as usize) >= stride {
                return;
            }
            emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 2)); // len
            push_inst(code, enc_cmp_w_reg(SCRATCH1, SCRATCH2));
            let b_hs_off = code.len();
            push_inst(code, enc_b_cond(0x2, 0)); // b.hs .done

            push_inst(code, enc_ldr_w_uoff(SCRATCH2, SCRATCH0, 1));
            push_inst(code, enc_ldr_w_uoff(SCRATCH0, SCRATCH0, 0));
            push_inst(code, enc_orr_x_lsl32(SCRATCH0, SCRATCH0, SCRATCH2));
            if stride == 1 {
                push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
            } else {
                emit_load_imm_w(code, SCRATCH2, (stride * 4) as i32);
                push_inst(code, enc_umaddl(SCRATCH0, SCRATCH1, SCRATCH2, SCRATCH0));
            }
            let rs = read_vreg(code, plan, pool, spill_word_base, src, SCRATCH1);
            if field_offset_slots < 4096 {
                push_inst(code, enc_str_w_uoff(rs, SCRATCH0, field_offset_slots));
            } else {
                emit_load_imm_w(code, SCRATCH2, (field_offset_slots as i32) * 4);
                push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH2, 0));
                push_inst(code, enc_str_w_uoff(rs, SCRATCH0, 0));
            }
            let done_rel = (code.len() - b_hs_off) as i32;
            code[b_hs_off..b_hs_off + 4].copy_from_slice(&enc_b_cond(0x2, done_rel).to_le_bytes());
        }
        _ => unreachable!("non-fast MirVecOp handled in enc::emit_vec_op"),
    }
}

/// Emits all `MirInst::SysCall` (`SysIntrinsic`) variants on AArch64.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_syscall(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    strings: &[String],
    op: SysIntrinsic,
) {
    match op {
        SysIntrinsic::FsWrite {
            path_str,
            content_str,
        } => {
            let addr_load_offset = code.len();
            push_inst(code, enc_adr_x(0, 0));
            let aux_addr_load_offset = code.len();
            push_inst(code, enc_adr_x(1, 0));
            let content_len = strings.get(content_str as usize).map(|s| s.len()).unwrap_or(0) as i32;
            emit_load_imm_w(code, 2, content_len);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsWrite {
                    path_str,
                    content_str,
                },
                addr_load_offset: Some(addr_load_offset),
                aux_addr_load_offset: Some(aux_addr_load_offset),
            });
        }
        SysIntrinsic::FsSize { path_str } => {
            let addr_load_offset = code.len();
            push_inst(code, enc_adr_x(0, 0));
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsSize { path_str },
                addr_load_offset: Some(addr_load_offset),
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::FsReadByte {
            path_str,
            index_reg,
        } => {
            read_vreg_into(code, plan, pool, spill_word_base, index_reg, 1);
            let addr_load_offset = code.len();
            push_inst(code, enc_adr_x(0, 0));
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsReadByte { path_str },
                addr_load_offset: Some(addr_load_offset),
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::OsAllocPage { size_reg } => {
            read_vreg_into(code, plan, pool, spill_word_base, size_reg, 0);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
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
            emit_agg_addr_x(code, 0, agg_word_base, path_slot);
            emit_agg_addr_x(code, 1, agg_word_base, dst_vec_slot);
            emit_load_imm_w(code, 2, i32::from(is_string));
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeFsReadAll,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::CliArgCount { dst: _ } => {
            emit_load_imm_w(code, 0, -1);
            emit_load_imm_w(code, 1, 0);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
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
            read_vreg_into(code, plan, pool, spill_word_base, idx_reg, 0);
            emit_agg_addr_x(code, 1, agg_word_base, dst_str_slot);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeCliArgs,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
        SysIntrinsic::AssertFail { line } => {
            emit_load_imm_w(code, 0, line as i32);
            let call_offset = code.len();
            push_inst(code, enc_bl(0));
            relocs.push(CodeReloc {
                call_offset,
                target: RelocTarget::RuntimeAssertFail,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            });
        }
    }
}

#[cfg(test)]
mod a6_p2_tests {
    use super::super::{
        build_o0_plan, emit_object, emit_object_with_plan, Arm64VerifierVm,
    };
    use super::super::enc::{
        enc_bl, enc_ldr_w_uoff, enc_movk_w, enc_movz_w, enc_ret, enc_str_w_uoff, push_inst,
    };
    use crate::core::{BinaryOp, SymbolId};
    use crate::isa::RelocTarget;
    use crate::mir::regalloc::RegLocation;
    use crate::mir::{MirFunction, MirInst, MirOptStats, MirVecOp};

    #[test]
    fn test_a64_wave_a6_p2_14reg_pool_select_bce_slotfield_and_shrink_wrap_in_vm() {
        // Test 1: Select (32/64-bit), GetUnchecked/SetUnchecked, GetSlotField/SetSlotField,
        // BinOp64 cmp+jcc fusion, and Push shrink-wrapping under `!has_calls` with 14-reg pool.
        let mf = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "a64_fast_ops".to_string(),
            agg_slots: 12,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            insts: vec![
                // v0..v4 sit in caller-saved leaf pool regs (w12..w15, w9..w11) & w25 across Push!
                MirInst::LoadImm { dst: 0, imm: 100 },
                MirInst::LoadImm { dst: 1, imm: 200 },
                MirInst::LoadImm { dst: 2, imm: 1 },
                MirInst::LoadImm { dst: 3, imm: 0 },
                // Select true -> 100, Select false -> 200
                MirInst::Select {
                    dst: 4,
                    cond_reg: 2,
                    true_val: 0,
                    false_val: 1,
                }, // 100
                MirInst::Select {
                    dst: 5,
                    cond_reg: 3,
                    true_val: 0,
                    false_val: 1,
                }, // 200
                // Vec<i32> at slot 0: Push triggers RuntimeVecGrow (which clobbers w9..w15!)
                MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
                MirInst::VecOp(MirVecOp::Push {
                    base_slot: 0,
                    val_reg: 4,
                }),
                MirInst::VecOp(MirVecOp::Push {
                    base_slot: 0,
                    val_reg: 5,
                }),
                MirInst::LoadImm { dst: 6, imm: 1 },
                MirInst::VecOp(MirVecOp::SetUnchecked {
                    base_slot: 0,
                    index_reg: 6,
                    val_reg: 0,
                }),
                MirInst::VecOp(MirVecOp::GetUnchecked {
                    dst: 7,
                    base_slot: 0,
                    index_reg: 6,
                }), // 100
                // Multi-slot Vec (stride = 4) at slot 4 for SlotField
                MirInst::VecOp(MirVecOp::Init { base_slot: 4 }),
                MirInst::StackStore {
                    base_slot: 8,
                    index_reg: 0,
                    has_index: false,
                    src: 0,
                },
                MirInst::VecOp(MirVecOp::PushSlots {
                    base_slot: 4,
                    src_slot: 8,
                    stride_slots: 4,
                }),
                MirInst::VecOp(MirVecOp::SetSlotField {
                    base_slot: 4,
                    index_reg: 3,
                    src: 1,
                    stride_slots: 4,
                    field_offset_slots: 2,
                }),
                MirInst::VecOp(MirVecOp::GetSlotField {
                    dst: 8,
                    base_slot: 4,
                    index_reg: 3,
                    stride_slots: 4,
                    field_offset_slots: 2,
                }), // 200
                // OOB field_offset_slots >= stride -> 0
                MirInst::VecOp(MirVecOp::GetSlotField {
                    dst: 9,
                    base_slot: 4,
                    index_reg: 3,
                    stride_slots: 4,
                    field_offset_slots: 5,
                }), // 0
                // OOB index -> 0
                MirInst::LoadImm { dst: 10, imm: 99 },
                MirInst::VecOp(MirVecOp::GetSlotField {
                    dst: 11,
                    base_slot: 4,
                    index_reg: 10,
                    stride_slots: 4,
                    field_offset_slots: 2,
                }), // 0
                // BinOp64 cmp+jcc fusion
                MirInst::LoadImm64 {
                    dst: 12,
                    lo: 7,
                    hi: 0,
                },
                MirInst::LoadImm64 {
                    dst: 13,
                    lo: 7,
                    hi: 0,
                },
                MirInst::BinOp64 {
                    op: BinaryOp::Eq,
                    dst: 14,
                    lhs: 12,
                    rhs: 13,
                },
                MirInst::JumpIfZero {
                    cond_reg: 14,
                    target_label: 0,
                },
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 7,
                }, // 100 + 100 = 200
                MirInst::Label(0),
                // Sum v4(200) + v5(200) + v8(200) + v9(0) + v11(0) + v0(100) + v1(200) = 900
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 5,
                },
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 8,
                },
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 9,
                },
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 11,
                },
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 0,
                },
                MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: 4,
                    lhs: 4,
                    rhs: 1,
                },
                MirInst::Ret { src: 4 },
            ],
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(), is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        };

        for use_14reg in [false, true] {
            let obj = if !use_14reg {
                emit_object(&mf, false)
            } else {
                let mut plan = build_o0_plan(&mf.insts);
                plan.has_calls = false;
                // Assign expanded 14-reg pool indices including 10..13 (w9, w10, w11, w25) & 0..3 (w12..w15).
                plan.locations.insert(0, RegLocation::Phys(10)); // w9
                plan.locations.insert(1, RegLocation::Phys(11)); // w10
                plan.locations.insert(2, RegLocation::Phys(12)); // w11
                plan.locations.insert(3, RegLocation::Phys(13)); // w25
                plan.locations.insert(4, RegLocation::Phys(0)); // w12
                plan.locations.insert(5, RegLocation::Phys(1)); // w13
                plan.locations.insert(6, RegLocation::Phys(2)); // w14
                plan.locations.insert(7, RegLocation::Phys(3)); // w15
                plan.locations.insert(8, RegLocation::Phys(4)); // w19
                plan.locations.insert(12, RegLocation::Phys(5)); // w20
                plan.locations.insert(13, RegLocation::Phys(6)); // w21
                plan.used_pool_indices = vec![0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13];
                emit_object_with_plan(&mf, true, plan)
            };

            let mut image = obj.code.clone();
            let grow_off = image.len();
            // Hostile RuntimeVecGrow stub: mmap(0, 4096, PROT_RW, MAP_ANON, -1, 0),
            // write ptr/cap, AND clobber caller-saved w9..w15 with 0xDEAD!
            push_inst(&mut image, 0xD100_43FF); // sub sp, sp, #16
            push_inst(&mut image, 0xF900_03E0); // str x0, [sp, #0]
            push_inst(&mut image, 0xD280_0000); // movz x0, #0
            push_inst(&mut image, 0xD282_0001); // movz x1, #4096
            push_inst(&mut image, 0xD280_0062); // movz x2, #3
            push_inst(&mut image, 0xD280_0443); // movz x3, #0x22
            push_inst(&mut image, 0x9280_0004); // movn x4, #0 (-1)
            push_inst(&mut image, 0xD280_0005); // movz x5, #0
            push_inst(&mut image, 0xD280_1BC8); // movz x8, #222 (SYS_mmap)
            push_inst(&mut image, 0xD400_0001); // svc #0
            push_inst(&mut image, 0xF940_03E1); // ldr x1, [sp, #0]
            push_inst(&mut image, enc_str_w_uoff(0, 1, 0)); // ptr_lo
            push_inst(&mut image, 0xD360_FC02); // lsr x2, x0, #32
            push_inst(&mut image, enc_str_w_uoff(2, 1, 1)); // ptr_hi
            push_inst(&mut image, enc_ldr_w_uoff(3, 1, 3)); // cap
            push_inst(&mut image, enc_movz_w(3, 256, 0));
            push_inst(&mut image, enc_str_w_uoff(3, 1, 3));
            push_inst(&mut image, 0x9100_43FF); // add sp, sp, #16
            // Deliberately clobber all leaf caller-saved regs (w9..w15) to verify shrink-wrapping!
            for r in [9u8, 10, 11, 12, 13, 14, 15] {
                push_inst(&mut image, enc_movz_w(r, 0xDEAD, 0));
                push_inst(&mut image, enc_movk_w(r, 0xBEEF, 16));
            }
            push_inst(&mut image, enc_ret());

            for reloc in &obj.relocs {
                assert_eq!(reloc.target, RelocTarget::RuntimeVecGrow);
                let pos = reloc.call_offset;
                let delta = (grow_off as isize - pos as isize) as i32;
                image[pos..pos + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
            }

            let ret = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("Arm64VerifierVm failed");
            assert_eq!(ret, 900, "use_14reg={}", use_14reg);
        }
    }

    #[test]
    fn test_a64_wave_a6_p2_select64_and_leaf_atomic_with_14reg_pool_in_vm() {
        use crate::mir::{AtomicOrdering, AtomicRmwOp, MirAtomicOp, MirPtrOp};

        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "a64_sel64_atomic".to_string(),
            agg_slots: 6,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            insts: vec![
                MirInst::LoadImm64 { dst: 0, lo: 1000, hi: 2 },
                MirInst::LoadImm64 { dst: 1, lo: 300, hi: 0 },
                MirInst::LoadImm { dst: 2, imm: 1 },
                MirInst::Select {
                    dst: 3,
                    cond_reg: 2,
                    true_val: 0,
                    false_val: 1,
                },
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 0,
                    base_slot: 2,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::AtomicOp(MirAtomicOp::Store {
                    ptr_slot: 0,
                    val_reg: 1,
                    width_bytes: 8,
                    ordering: AtomicOrdering::Release,
                }),
                MirInst::AtomicOp(MirAtomicOp::Rmw {
                    op: AtomicRmwOp::Add,
                    dst_old: 4,
                    ptr_slot: 0,
                    val_reg: 0,
                    width_bytes: 8,
                    ordering: AtomicOrdering::AcqRel,
                }),
                MirInst::AtomicOp(MirAtomicOp::Load {
                    dst: 5,
                    ptr_slot: 0,
                    width_bytes: 8,
                    ordering: AtomicOrdering::Acquire,
                }),
                MirInst::BinOp64 {
                    op: BinaryOp::Add,
                    dst: 6,
                    lhs: 3,
                    rhs: 5,
                },
                MirInst::BinOp64 {
                    op: BinaryOp::Add,
                    dst: 6,
                    lhs: 6,
                    rhs: 4,
                },
                MirInst::Ret { src: 6 },
            ],
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(), is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        };

        let mut plan = build_o0_plan(&mf.insts);
        plan.has_calls = false;
        plan.locations.insert(0, RegLocation::Phys(10)); // x9
        plan.locations.insert(1, RegLocation::Phys(11)); // x10
        plan.locations.insert(2, RegLocation::Phys(12)); // w11
        plan.locations.insert(3, RegLocation::Phys(13)); // x25
        plan.locations.insert(4, RegLocation::Phys(0)); // x12
        plan.locations.insert(5, RegLocation::Phys(1)); // x13
        plan.locations.insert(6, RegLocation::Phys(2)); // x14
        plan.used_pool_indices = vec![0, 1, 2, 10, 11, 12, 13];
        let obj = emit_object_with_plan(&mf, true, plan);
        let ret = Arm64VerifierVm::execute_at(&obj.code, 0, 0, 0).expect("Arm64VerifierVm failed");
        // v3 = 1000, v4(old) = 300, v5(new) = 1300 -> 1000 + 1300 + 300 = 2600.
        assert_eq!(ret, 2600);
    }
}
