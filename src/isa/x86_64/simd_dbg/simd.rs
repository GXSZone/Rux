//! SSE2/SSSE3/SSE4.1 codegen and peepholes for `MirSimdOp` on `x86_64`.

use crate::isa::x86_64::enc::{
    emit_rbp_disp, load_vreg, load_vreg_wide, store_vreg, PhysReg, EAX, ECX, EDX,
};
use crate::isa::x86_64::fp::{
    emit_movdqu_load_rbp, emit_movdqu_store_rbp, emit_sse_rr, load_fp_vreg, store_fp_vreg,
    XMM0, XMM1, XMM2, XMM3,
};
use crate::isa::x86_64::frame::FrameLayout;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{MirSimdKind, MirSimdOp};

#[inline]
fn emit_movdqu_rdx_load(code: &mut Vec<u8>, xmm: u8) {
    code.push(0xF3);
    if xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x6F, 0x02 | ((xmm & 7) << 3)]);
}

#[inline]
fn emit_movdqu_rdx_store(code: &mut Vec<u8>, xmm: u8) {
    code.push(0xF3);
    if xmm >= 8 {
        code.push(0x44);
    }
    code.extend_from_slice(&[0x0F, 0x7F, 0x02 | ((xmm & 7) << 3)]);
}

#[inline]
fn emit_pshufd(code: &mut Vec<u8>, dst: u8, src: u8, imm8: u8) {
    emit_sse_rr(code, Some(0x66), 0x70, dst, src, false);
    code.push(imm8);
}

fn emit_indexed_ptr_rdx(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    ptr_slot: u16,
    idx_reg: u16,
    scale_bytes: u16,
) {
    if plan.is_wide_vreg(idx_reg) {
        load_vreg_wide(code, plan, pool, layout.cs_bytes, ECX, idx_reg);
    } else {
        load_vreg(code, plan, pool, layout.cs_bytes, EAX, idx_reg);
        code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
    }

    let ptr_disp = layout.agg_slot_disp(ptr_slot);
    code.extend_from_slice(&[0x48, 0x8B]); // mov rdx, [rbp + ptr_disp]
    emit_rbp_disp(code, EDX.hw, ptr_disp);

    let scale = if scale_bytes == 0 {
        4u32
    } else {
        scale_bytes as u32
    };
    match scale {
        1 => code.extend_from_slice(&[0x48, 0x01, 0xCA]), // add rdx, rcx
        2 => code.extend_from_slice(&[0x48, 0x8D, 0x14, 0x4A]), // lea rdx, [rdx + rcx*2]
        4 => code.extend_from_slice(&[0x48, 0x8D, 0x14, 0x8A]), // lea rdx, [rdx + rcx*4]
        8 => code.extend_from_slice(&[0x48, 0x8D, 0x14, 0xCA]), // lea rdx, [rdx + rcx*8]
        _ => {
            if let Ok(imm8) = i8::try_from(scale) {
                code.extend_from_slice(&[0x48, 0x6B, 0xC9, imm8 as u8]); // imul rcx, rcx, imm8
            } else {
                code.extend_from_slice(&[0x48, 0x69, 0xC9]); // imul rcx, rcx, imm32
                code.extend_from_slice(&(scale as i32).to_le_bytes());
            }
            code.extend_from_slice(&[0x48, 0x01, 0xCA]); // add rdx, rcx
        }
    }
}

/// Computes `xmm0 = xmm0 * xmm1` (4x wrapping i32) using pure SSE2 instructions (`pmuludq + pshufd + punpckldq`).
fn emit_sse2_mul4_i32(code: &mut Vec<u8>) {
    emit_sse_rr(code, Some(0x66), 0x6F, XMM2, XMM0, false); // movdqa xmm2, xmm0
    emit_sse_rr(code, Some(0x66), 0xF4, XMM0, XMM1, false); // pmuludq xmm0, xmm1 (even lanes)
    emit_pshufd(code, XMM2, XMM2, 0xF5); // [a1, a1, a3, a3]
    emit_pshufd(code, XMM3, XMM1, 0xF5); // [b1, b1, b3, b3]
    emit_sse_rr(code, Some(0x66), 0xF4, XMM2, XMM3, false); // pmuludq xmm2, xmm3 (odd lanes)
    emit_pshufd(code, XMM0, XMM0, 0x08); // [p0, p2, p0, p0]
    emit_pshufd(code, XMM2, XMM2, 0x08); // [p1, p3, p1, p1]
    emit_sse_rr(code, Some(0x66), 0x62, XMM0, XMM2, false); // punpckldq xmm0, xmm2 -> [p0, p1, p2, p3]
}

fn emit_load_f32_into_xmm0(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    vreg: u16,
) {
    if plan.fp_locations.contains_key(&vreg) || plan.fp_vregs.contains_key(&vreg) {
        load_fp_vreg(code, plan, layout, false, XMM0, vreg);
    } else if plan.locations.contains_key(&vreg) {
        load_vreg(code, plan, pool, layout.cs_bytes, EAX, vreg);
        emit_sse_rr(code, Some(0x66), 0x6E, XMM0, EAX.hw, false); // movd xmm0, eax
    } else {
        load_fp_vreg(code, plan, layout, false, XMM0, vreg);
    }
}

fn emit_store_xmm0_f32(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    vreg: u16,
) {
    if plan.fp_locations.contains_key(&vreg) || plan.fp_vregs.contains_key(&vreg) {
        store_fp_vreg(code, plan, layout, false, vreg, XMM0);
    } else if plan.locations.contains_key(&vreg) {
        emit_sse_rr(code, Some(0x66), 0x7E, XMM0, EAX.hw, false); // movd eax, xmm0
        store_vreg(code, plan, pool, layout.cs_bytes, vreg, EAX);
    } else {
        store_fp_vreg(code, plan, layout, false, vreg, XMM0);
    }
}

/// Emits x86-64 SSE2/SSE4.1 machine code for `MirInst::SimdOp`.
pub(in crate::isa::x86_64) fn emit_simd_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    sop: MirSimdOp,
) {
    match sop.kind {
        MirSimdKind::Load4I32 => {
            emit_indexed_ptr_rdx(code, plan, pool, layout, sop.a, sop.b, sop.c);
            emit_movdqu_rdx_load(code, XMM0);
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Store4I32 => {
            emit_indexed_ptr_rdx(code, plan, pool, layout, sop.dst, sop.a, sop.c);
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.b));
            emit_movdqu_rdx_store(code, XMM0);
        }
        MirSimdKind::Load4Local => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Splat4I32 => {
            load_vreg(code, plan, pool, layout.cs_bytes, EAX, sop.a);
            emit_sse_rr(code, Some(0x66), 0x6E, XMM0, EAX.hw, false); // movd xmm0, eax
            emit_pshufd(code, XMM0, XMM0, 0x00);
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Splat4F32 => {
            emit_load_f32_into_xmm0(code, plan, pool, layout, sop.a);
            emit_pshufd(code, XMM0, XMM0, 0x00);
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Add4I32 | MirSimdKind::Sub4I32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.b));
            let opcode = if matches!(sop.kind, MirSimdKind::Add4I32) {
                0xFE // paddd
            } else {
                0xFA // psubd
            };
            emit_sse_rr(code, Some(0x66), opcode, XMM0, XMM1, false);
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Mul4I32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.b));
            emit_sse2_mul4_i32(code);
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Dot4I32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.b));
            emit_sse2_mul4_i32(code);
            if (sop.lane_mask & 1) != 0 {
                emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.dst));
                emit_sse_rr(code, Some(0x66), 0xFE, XMM0, XMM1, false); // paddd xmm0, xmm1
            }
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Sum4I32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_pshufd(code, XMM1, XMM0, 0x4E); // [a2, a3, a0, a1]
            emit_sse_rr(code, Some(0x66), 0xFE, XMM0, XMM1, false); // paddd
            emit_pshufd(code, XMM1, XMM0, 0xB1); // [a1+a3, a0+a2, ...]
            emit_sse_rr(code, Some(0x66), 0xFE, XMM0, XMM1, false); // paddd
            emit_sse_rr(code, Some(0x66), 0x7E, XMM0, EAX.hw, false); // movd eax, xmm0
            store_vreg(code, plan, pool, layout.cs_bytes, sop.dst, EAX);
        }
        MirSimdKind::Add4F32 | MirSimdKind::Mul4F32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.b));
            let opcode = if matches!(sop.kind, MirSimdKind::Add4F32) {
                0x58 // addps
            } else {
                0x59 // mulps
            };
            emit_sse_rr(code, None, opcode, XMM0, XMM1, false);
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Fma4F32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.b));
            emit_sse_rr(code, None, 0x59, XMM0, XMM1, false); // mulps xmm0, xmm1
            emit_movdqu_load_rbp(code, XMM1, layout.agg_slot_disp(sop.c));
            emit_sse_rr(code, None, 0x58, XMM0, XMM1, false); // addps xmm0, xmm1
            emit_movdqu_store_rbp(code, layout.agg_slot_disp(sop.dst), XMM0);
        }
        MirSimdKind::Sum4F32 => {
            emit_movdqu_load_rbp(code, XMM0, layout.agg_slot_disp(sop.a));
            emit_pshufd(code, XMM1, XMM0, 0xB1); // [f1, f0, f3, f2]
            emit_sse_rr(code, None, 0x58, XMM0, XMM1, false); // addps -> [f0+f1, _, f2+f3, _]
            emit_pshufd(code, XMM1, XMM0, 0x4E); // [f2+f3, _, f0+f1, _]
            emit_sse_rr(code, Some(0xF3), 0x58, XMM0, XMM1, false); // addss -> (f0+f1)+(f2+f3)
            emit_store_xmm0_f32(code, plan, pool, layout, sop.dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{AbiKind, SymbolId};
    use crate::isa::x86_64::emit_object;
    use crate::mir::vm::MirVm;
    use crate::mir::{FloatCvtKind, MirFloatOp, MirFunction, MirInst, MirModule, MirOptStats, MirPtrOp};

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

    fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    fn make_fn(agg_slots: usize, float_consts: Vec<u64>, insts: Vec<MirInst>) -> MirFunction {
        MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "entry".to_string(),
            agg_slots,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts,
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            insts, debug_meta: None,
        }
    }

    #[test]
    fn test_x64_simd_all_14_encodings_and_non_simd_isolation() {
        // Non-SIMD function emits zero SIMD opcodes (`paddd` / `psubd` / `pmuludq` / `addps` / `mulps`).
        let plain = make_fn(
            0,
            vec![],
            vec![
                MirInst::LoadImm { dst: 0, imm: 42 },
                MirInst::Ret { src: 0 },
            ],
        );
        let plain_obj = emit_object(&plain, AbiKind::Win64, true);
        assert!(!has_bytes(&plain_obj.code, &[0x66, 0x0F, 0xFE]));
        assert!(!has_bytes(&plain_obj.code, &[0x66, 0x0F, 0xF4]));

        let mf = make_fn(
            24,
            vec![1.5f32.to_bits() as u64],
            vec![
                MirInst::LoadImm { dst: 0, imm: 7 },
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
            ],
        );

        for abi in [AbiKind::Win64, AbiKind::SysV64] {
            for o2 in [false, true] {
                let obj = emit_object(&mf, abi, o2);
                // movdqu xmm0, [rdx] and movdqu [rdx], xmm0
                assert!(has_bytes(&obj.code, &[0xF3, 0x0F, 0x6F, 0x02]));
                assert!(has_bytes(&obj.code, &[0xF3, 0x0F, 0x7F, 0x02]));
                // movdqu xmm0, [rbp + disp] / [rbp + disp], xmm0
                assert!(has_bytes(&obj.code, &[0xF3, 0x0F, 0x6F]));
                assert!(has_bytes(&obj.code, &[0xF3, 0x0F, 0x7F]));
                // paddd, psubd, pmuludq, punpckldq, pshufd
                assert!(has_bytes(&obj.code, &[0x66, 0x0F, 0xFE, 0xC1]));
                assert!(has_bytes(&obj.code, &[0x66, 0x0F, 0xFA, 0xC1]));
                assert!(has_bytes(&obj.code, &[0x66, 0x0F, 0xF4, 0xC1]));
                assert!(has_bytes(&obj.code, &[0x66, 0x0F, 0x62, 0xC2]));
                assert!(has_bytes(&obj.code, &[0x66, 0x0F, 0x70, 0xC0, 0x00]));
                assert!(has_bytes(&obj.code, &[0x66, 0x0F, 0x70, 0xC8, 0x4E]));
                // addps, mulps, addss
                assert!(has_bytes(&obj.code, &[0x0F, 0x58, 0xC1]));
                assert!(has_bytes(&obj.code, &[0x0F, 0x59, 0xC1]));
                assert!(has_bytes(&obj.code, &[0xF3, 0x0F, 0x58, 0xC1]));
                // lea rdx, [rdx + rcx*4] (scale=0 -> 4) & imul rcx, rcx, 16
                assert!(has_bytes(&obj.code, &[0x48, 0x8D, 0x14, 0x8A]));
                assert!(has_bytes(&obj.code, &[0x48, 0x6B, 0xC9, 16]));
            }
        }
    }

    #[test]
    fn test_x64_simd_vm_parity_float_and_int() {
        let mf = make_fn(
            20,
            vec![2.0f32.to_bits() as u64, 3.0f32.to_bits() as u64],
            vec![
                MirInst::LoadImm { dst: 0, imm: 4 },
                MirInst::SimdOp(sop(MirSimdKind::Splat4I32, 0xF, 0, 0, 0, 0)),
                MirInst::LoadImm { dst: 1, imm: 6 },
                MirInst::SimdOp(sop(MirSimdKind::Splat4I32, 0xF, 4, 1, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Mul4I32, 0xF, 8, 0, 4, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sub4I32, 0xF, 8, 8, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4I32, 0xF, 2, 8, 0, 0)),
                MirInst::FloatOp(MirFloatOp::LoadConst {
                    dst: 3,
                    pool_idx: 0,
                    is_f64: false,
                }),
                MirInst::FloatOp(MirFloatOp::LoadConst {
                    dst: 4,
                    pool_idx: 1,
                    is_f64: false,
                }),
                MirInst::SimdOp(sop(MirSimdKind::Splat4F32, 0xF, 12, 3, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Splat4F32, 0xF, 16, 4, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Fma4F32, 0xF, 12, 12, 16, 16)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4F32, 0xF, 5, 12, 0, 0)),
                MirInst::FloatOp(MirFloatOp::Cvt {
                    kind: FloatCvtKind::F32ToI32,
                    dst: 6,
                    src: 5,
                }),
                MirInst::BinOp {
                    op: crate::core::BinaryOp::Add,
                    dst: 0,
                    lhs: 2,
                    rhs: 6,
                },
                MirInst::Ret { src: 0 },
            ],
        );
        let obj = emit_object(&mf, AbiKind::Win64, true);
        assert!(!obj.code.is_empty());
        let module = MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: std::collections::HashMap::new(),
            name_to_fn: std::collections::HashMap::new(),
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(), source_files: None,
        };
        let (ret, _, _) = MirVm::execute_audited(&module, &[]).unwrap();
        // (4*6 - 4)*4 = 80; (2*3 + 3)*4 = 36; total = 116.
        assert_eq!(ret, 116);
    }
}
