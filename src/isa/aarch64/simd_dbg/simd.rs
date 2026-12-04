//! NEON (`v0.4s`) codegen and peepholes for `MirSimdOp` on `AArch64`.

use crate::isa::aarch64::enc::{
    emit_agg_addr_x, emit_load_imm_w, enc_add_x_lsl, enc_ldr_x_uoff, enc_madd_x, enc_sxtw_x,
    push_inst, read_vreg_into, read_vreg_into_64, write_vreg_from, SCRATCH0, SCRATCH1, SCRATCH2,
};
use crate::isa::aarch64::fp::{
    read_fp_vreg, write_fp_vreg_from, D_SCRATCH0, D_SCRATCH1, D_SCRATCH2,
};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{MirSimdKind, MirSimdOp};

const V_SCRATCH0: u8 = D_SCRATCH0;
const V_SCRATCH1: u8 = D_SCRATCH1;
const V_SCRATCH2: u8 = D_SCRATCH2;

#[inline(always)]
pub(super) const fn enc_ldr_q_uoff(qt: u8, rn_sp: u8, slot16: u16) -> u32 {
    0x3DC0_0000
        | (((slot16 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((qt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_str_q_uoff(qt: u8, rn_sp: u8, slot16: u16) -> u32 {
    0x3D80_0000
        | (((slot16 as u32) & 0x0FFF) << 10)
        | (((rn_sp as u32) & 0x1F) << 5)
        | ((qt as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_add_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x4EA0_8400
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_sub_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x6EA0_8400
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_mul_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x4EA0_9C00
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_mla_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x4EA0_9400
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_addv_4s(sd: u8, vn: u8) -> u32 {
    0x4EB1_B800 | (((vn as u32) & 0x1F) << 5) | ((sd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_fadd_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x4E20_D400
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_fmul_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x6E20_DC00
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_faddp_4s(vd: u8, vn: u8, vm: u8) -> u32 {
    0x6E20_D400
        | (((vm as u32) & 0x1F) << 16)
        | (((vn as u32) & 0x1F) << 5)
        | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_dup_4s_gp(vd: u8, wn: u8) -> u32 {
    0x4E04_0C00 | (((wn as u32) & 0x1F) << 5) | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_dup_4s_elem0(vd: u8, vn: u8) -> u32 {
    0x4E04_0400 | (((vn as u32) & 0x1F) << 5) | ((vd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_fmov_w_s(wd: u8, sn: u8) -> u32 {
    0x1E26_0000 | (((sn as u32) & 0x1F) << 5) | ((wd as u32) & 0x1F)
}

#[inline(always)]
pub(super) const fn enc_fmov_s_reg(sd: u8, sn: u8) -> u32 {
    0x1E20_4000 | (((sn as u32) & 0x1F) << 5) | ((sd as u32) & 0x1F)
}

fn emit_load_q_agg(code: &mut Vec<u8>, qt: u8, agg_word_base: usize, slot: u16) {
    let byte_off = (agg_word_base + slot as usize) * 4;
    if byte_off.is_multiple_of(16) && (byte_off / 16) < 4096 {
        push_inst(code, enc_ldr_q_uoff(qt, 31, (byte_off / 16) as u16));
    } else {
        emit_agg_addr_x(code, SCRATCH0, agg_word_base, slot);
        push_inst(code, enc_ldr_q_uoff(qt, SCRATCH0, 0));
    }
}

fn emit_store_q_agg(code: &mut Vec<u8>, qt: u8, agg_word_base: usize, slot: u16) {
    let byte_off = (agg_word_base + slot as usize) * 4;
    if byte_off.is_multiple_of(16) && (byte_off / 16) < 4096 {
        push_inst(code, enc_str_q_uoff(qt, 31, (byte_off / 16) as u16));
    } else {
        emit_agg_addr_x(code, SCRATCH0, agg_word_base, slot);
        push_inst(code, enc_str_q_uoff(qt, SCRATCH0, 0));
    }
}

/// Computes `SCRATCH1 = *(agg_slots[ptr_slot]) + idx_reg * scale_bytes` (`SCRATCH2` used for offset).
fn emit_indexed_ptr_scratch1(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    ptr_slot: u16,
    idx_reg: u16,
    scale_bytes: u16,
) {
    if plan.is_wide_vreg(idx_reg) {
        read_vreg_into_64(code, plan, pool, spill_word_base, idx_reg, SCRATCH2);
    } else {
        read_vreg_into(code, plan, pool, spill_word_base, idx_reg, SCRATCH2);
        push_inst(code, enc_sxtw_x(SCRATCH2, SCRATCH2));
    }

    let scale = if scale_bytes == 0 { 4u32 } else { scale_bytes as u32 };
    let shift: u8 = match scale {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        _ => {
            emit_load_imm_w(code, SCRATCH0, scale as i32);
            push_inst(code, enc_madd_x(SCRATCH2, SCRATCH2, SCRATCH0, 31));
            0
        }
    };

    emit_agg_addr_x(code, SCRATCH0, agg_word_base, ptr_slot);
    push_inst(code, enc_ldr_x_uoff(SCRATCH1, SCRATCH0, 0));
    push_inst(code, enc_add_x_lsl(SCRATCH1, SCRATCH1, SCRATCH2, shift));
}

#[inline]
fn has_fp_loc(plan: &RegAllocPlan, vreg: u16) -> bool {
    plan.fp_locations.contains_key(&vreg) || plan.fp_vregs.contains_key(&vreg)
}

#[inline]
fn is_gp_fallback(plan: &RegAllocPlan, vreg: u16) -> bool {
    !has_fp_loc(plan, vreg) && matches!(plan.locations.get(&vreg), Some(RegLocation::Phys(_) | RegLocation::Spill(_)))
}

/// Emits AArch64 NEON machine code for `MirInst::SimdOp`.
pub(in crate::isa::aarch64) fn emit_simd_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    sop: MirSimdOp,
) {
    let fp_spill_slot8_base = (spill_word_base / 2).saturating_sub(plan.fp_spill_slots);
    match sop.kind {
        MirSimdKind::Load4I32 => {
            emit_indexed_ptr_scratch1(
                code,
                plan,
                pool,
                spill_word_base,
                agg_word_base,
                sop.a,
                sop.b,
                sop.c,
            );
            push_inst(code, enc_ldr_q_uoff(V_SCRATCH0, SCRATCH1, 0));
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Store4I32 => {
            emit_indexed_ptr_scratch1(
                code,
                plan,
                pool,
                spill_word_base,
                agg_word_base,
                sop.dst,
                sop.a,
                sop.c,
            );
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.b);
            push_inst(code, enc_str_q_uoff(V_SCRATCH0, SCRATCH1, 0));
        }
        MirSimdKind::Load4Local => {
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Splat4I32 => {
            read_vreg_into(code, plan, pool, spill_word_base, sop.a, SCRATCH0);
            push_inst(code, enc_dup_4s_gp(V_SCRATCH0, SCRATCH0));
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Splat4F32 => {
            if is_gp_fallback(plan, sop.a) {
                read_vreg_into(code, plan, pool, spill_word_base, sop.a, SCRATCH0);
                push_inst(code, enc_dup_4s_gp(V_SCRATCH0, SCRATCH0));
            } else {
                let src_v = read_fp_vreg(code, plan, fp_spill_slot8_base, sop.a, V_SCRATCH0);
                push_inst(code, enc_dup_4s_elem0(V_SCRATCH0, src_v));
            }
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Add4I32 | MirSimdKind::Sub4I32 | MirSimdKind::Mul4I32 => {
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
            emit_load_q_agg(code, V_SCRATCH1, agg_word_base, sop.b);
            let inst = match sop.kind {
                MirSimdKind::Add4I32 => enc_add_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1),
                MirSimdKind::Sub4I32 => enc_sub_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1),
                MirSimdKind::Mul4I32 => enc_mul_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1),
                _ => unreachable!(),
            };
            push_inst(code, inst);
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Dot4I32 => {
            if (sop.lane_mask & 1) != 0 {
                emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
                emit_load_q_agg(code, V_SCRATCH1, agg_word_base, sop.a);
                emit_load_q_agg(code, V_SCRATCH2, agg_word_base, sop.b);
                push_inst(code, enc_mla_4s(V_SCRATCH0, V_SCRATCH1, V_SCRATCH2));
            } else {
                emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
                emit_load_q_agg(code, V_SCRATCH1, agg_word_base, sop.b);
                push_inst(code, enc_mul_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1));
            }
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Sum4I32 => {
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
            push_inst(code, enc_addv_4s(V_SCRATCH0, V_SCRATCH0));
            push_inst(code, enc_fmov_w_s(SCRATCH0, V_SCRATCH0));
            write_vreg_from(code, plan, pool, spill_word_base, sop.dst, SCRATCH0);
        }
        MirSimdKind::Add4F32 | MirSimdKind::Mul4F32 => {
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
            emit_load_q_agg(code, V_SCRATCH1, agg_word_base, sop.b);
            let inst = if matches!(sop.kind, MirSimdKind::Add4F32) {
                enc_fadd_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)
            } else {
                enc_fmul_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)
            };
            push_inst(code, inst);
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Fma4F32 => {
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
            emit_load_q_agg(code, V_SCRATCH1, agg_word_base, sop.b);
            push_inst(code, enc_fmul_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1));
            emit_load_q_agg(code, V_SCRATCH1, agg_word_base, sop.c);
            push_inst(code, enc_fadd_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1));
            emit_store_q_agg(code, V_SCRATCH0, agg_word_base, sop.dst);
        }
        MirSimdKind::Sum4F32 => {
            emit_load_q_agg(code, V_SCRATCH0, agg_word_base, sop.a);
            push_inst(code, enc_faddp_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH0));
            push_inst(code, enc_faddp_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH0));
            push_inst(code, enc_fmov_s_reg(V_SCRATCH0, V_SCRATCH0));
            if is_gp_fallback(plan, sop.dst) {
                push_inst(code, enc_fmov_w_s(SCRATCH0, V_SCRATCH0));
                write_vreg_from(code, plan, pool, spill_word_base, sop.dst, SCRATCH0);
            } else {
                write_fp_vreg_from(code, plan, fp_spill_slot8_base, false, sop.dst, V_SCRATCH0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SymbolId;
    use crate::isa::aarch64::emit_object;
    use crate::isa::aarch64::simd_dbg::verifier_neon::try_step_neon;
    use crate::mir::{FloatCvtKind, MirFloatOp, MirFunction, MirInst, MirOptStats, MirPtrOp};

    fn sop(kind: MirSimdKind, lane_mask: u8, dst: u16, a: u16, b: u16, c: u16) -> MirSimdOp {
        MirSimdOp {
            kind,
            lane_mask,
            dst,
            a,
            b,
            c,
        }
    }

    fn decode_words(code: &[u8]) -> Vec<u32> {
        code.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn test_a64_neon_all_14_encodings_and_non_simd_isolation() {
        let plain = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "plain".to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            insts: vec![
                MirInst::LoadImm { dst: 0, imm: 42 },
                MirInst::Ret { src: 0 },
            ], debug_meta: None,
        };
        let plain_words = decode_words(&emit_object(&plain, true).code);
        assert!(!plain_words.contains(&enc_add_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)));

        let mf = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "simd".to_string(),
            agg_slots: 24,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: vec![2.5f32.to_bits() as u64],
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            insts: vec![
                MirInst::LoadImm { dst: 0, imm: 5 },
                MirInst::LoadImm { dst: 1, imm: 1 },
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 0,
                    base_slot: 4,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::SimdOp(sop(MirSimdKind::Splat4I32, 0xF, 4, 0, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Load4I32, 0xF, 8, 0, 1, 16)),
                MirInst::SimdOp(sop(MirSimdKind::Store4I32, 0xF, 0, 1, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Load4Local, 0xF, 12, 8, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Add4I32, 0xF, 12, 4, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sub4I32, 0xF, 12, 4, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Mul4I32, 0xF, 12, 4, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Dot4I32, 0, 16, 4, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Dot4I32, 1, 16, 4, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4I32, 0xF, 2, 16, 0, 0)),
                MirInst::FloatOp(MirFloatOp::LoadConst {
                    dst: 3,
                    pool_idx: 0,
                    is_f64: false,
                }),
                MirInst::SimdOp(sop(MirSimdKind::Splat4F32, 0xF, 4, 3, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Add4F32, 0xF, 8, 4, 4, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Mul4F32, 0xF, 12, 4, 8, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Fma4F32, 0xF, 16, 4, 8, 12)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4F32, 0xF, 4, 16, 0, 0)),
                MirInst::FloatOp(MirFloatOp::Cvt {
                    kind: FloatCvtKind::F32ToI32,
                    dst: 5,
                    src: 4,
                }),
                MirInst::BinOp {
                    op: crate::core::BinaryOp::Add,
                    dst: 0,
                    lhs: 2,
                    rhs: 5,
                },
                MirInst::Ret { src: 0 },
            ], debug_meta: None,
        };

        for o2 in [false, true] {
            let words = decode_words(&emit_object(&mf, o2).code);
            assert!(words.contains(&enc_ldr_q_uoff(V_SCRATCH0, SCRATCH1, 0)));
            assert!(words.contains(&enc_str_q_uoff(V_SCRATCH0, SCRATCH1, 0)));
            assert!(words.contains(&enc_dup_4s_gp(V_SCRATCH0, SCRATCH0)));
            assert!(words.contains(&enc_add_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)));
            assert!(words.contains(&enc_sub_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)));
            assert!(words.contains(&enc_mul_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)));
            assert!(words.contains(&enc_mla_4s(V_SCRATCH0, V_SCRATCH1, V_SCRATCH2)));
            assert!(words.contains(&enc_addv_4s(V_SCRATCH0, V_SCRATCH0)));
            assert!(words.contains(&enc_fadd_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)));
            assert!(words.contains(&enc_fmul_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH1)));
            assert!(words.contains(&enc_faddp_4s(V_SCRATCH0, V_SCRATCH0, V_SCRATCH0)));
            assert!(words.contains(&enc_fmov_w_s(SCRATCH0, V_SCRATCH0)));
        }
    }

    #[test]
    fn test_a64_neon_verifier_step_parity() {
        use crate::mir::vm::MirVm;
        use crate::mir::MirModule;

        // Run emitted NEON opcodes through `try_step_neon` and verify exact parity with `MirVm`.
        let mut xregs = [0u64; 32];
        let mut vregs = [[0u8; 16]; 32];
        let mut mem = vec![0u8; 256];
        xregs[31] = 0; // SP = 0 inside `mem`

        let write_i32_vec = |mem: &mut [u8], slot: usize, vals: [i32; 4]| {
            for (k, &v) in vals.iter().enumerate() {
                mem[slot * 4 + k * 4..slot * 4 + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        };
        write_i32_vec(&mut mem, 0, [10, -2, 3, 4]);
        write_i32_vec(&mut mem, 4, [5, 6, 7, 8]);
        write_i32_vec(&mut mem, 8, [1, 1, 1, 1]);

        let seq = [
            enc_ldr_q_uoff(V_SCRATCH0, 31, 0),
            enc_ldr_q_uoff(V_SCRATCH1, 31, 1),
            enc_ldr_q_uoff(V_SCRATCH2, 31, 2),
            enc_add_4s(V_SCRATCH2, V_SCRATCH0, V_SCRATCH1),
            enc_mla_4s(V_SCRATCH2, V_SCRATCH0, V_SCRATCH1),
            enc_addv_4s(V_SCRATCH2, V_SCRATCH2),
            enc_fmov_w_s(SCRATCH0, V_SCRATCH2),
            enc_str_q_uoff(V_SCRATCH2, 31, 3),
        ];
        for &w in &seq {
            assert!(try_step_neon(w, &mut xregs, &mut vregs, &mut mem).unwrap());
        }
        let neon_sum = xregs[SCRATCH0 as usize] as i32;
        // Per lane: (a+b) + a*b = [15+50, 4-12, 10+21, 12+32] = [65, -8, 31, 44], sum = 132.
        assert_eq!(neon_sum, 132);

        let mf = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "entry".to_string(),
            agg_slots: 16,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            insts: vec![
                MirInst::LoadImm { dst: 0, imm: 10 },
                MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: -2 },
                MirInst::StackStore { base_slot: 1, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: 3 },
                MirInst::StackStore { base_slot: 2, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: 4 },
                MirInst::StackStore { base_slot: 3, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: 5 },
                MirInst::StackStore { base_slot: 4, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: 6 },
                MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: 7 },
                MirInst::StackStore { base_slot: 6, index_reg: 0, has_index: false, src: 0 },
                MirInst::LoadImm { dst: 0, imm: 8 },
                MirInst::StackStore { base_slot: 7, index_reg: 0, has_index: false, src: 0 },
                MirInst::SimdOp(sop(MirSimdKind::Add4I32, 0xF, 8, 0, 4, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Dot4I32, 1, 8, 0, 4, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4I32, 0xF, 1, 8, 0, 0)),
                MirInst::Ret { src: 1 },
            ], debug_meta: None,
        };
        let module = MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: std::collections::HashMap::new(),
            name_to_fn: std::collections::HashMap::new(),
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(), source_files: None,
        };
        let (vm_sum, _, _) = MirVm::execute_audited(&module, &[]).unwrap();
        assert_eq!(vm_sum, neon_sum);

        // Also execute the compiled AArch64 machine code end-to-end inside `Arm64VerifierVm`.
        let unit = crate::isa::aarch64::emit_object(&module.functions[0], true);
        let vm_a64 = crate::isa::aarch64::Arm64VerifierVm::execute_at(&unit.code, 0, 0, 0)
            .expect("Arm64VerifierVm must execute emitted NEON code");
        assert_eq!(vm_a64, neon_sum);
    }
}
