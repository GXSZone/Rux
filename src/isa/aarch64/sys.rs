//! AArch64 unsigned ALU/comparison encoding and M2-B `SysIntrinsic` lowering helpers.

use super::enc::{
    emit_agg_addr_x, emit_load_imm_w, enc_bl, enc_cmp_w_imm12, enc_cmp_w_reg, enc_csel_w,
    enc_cset_w, enc_msub_w, push_inst, SCRATCH2,
};
use crate::core::BinaryOp;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::SysIntrinsic;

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

/// Emits M2-B `SysIntrinsic` calls (`FsReadAll`, `CliArgCount`, `CliArgAt`, `AssertFail`).
/// Note: For `CliArgAt`, the caller must have loaded `idx_reg` into `w0` before calling this helper.
pub(super) fn emit_m2b_sys_intrinsic(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    agg_word_base: usize,
    op: SysIntrinsic,
) {
    match op {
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
        SysIntrinsic::CliArgAt { dst_str_slot, .. } => {
            // `w0` already holds `idx_reg`.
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
        _ => unreachable!(),
    }
}
