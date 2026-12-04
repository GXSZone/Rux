use super::super::{emit_object, Arm64VerifierVm};
use crate::core::{BinaryOp, SymbolId};
use crate::isa::RelocTarget;
use crate::mir::{
    BitIntrinsicKind, MirFunction, MirInst, MirIntrinsicOp, MirOptStats, MirPtrOp,
};

fn make_fn(agg_slots: usize, insts: Vec<MirInst>) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "a64_intrinsics_test".to_string(),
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
fn test_a64_intrinsics_all_bitops_32_and_64_in_verifier_vm() {
    // Test all 6 bit ops in both 32-bit and 64-bit modes, including 0 edge cases and BlackBox.
    let val64: u64 = 0x0123_4567_89AB_CDEF;
    let val32: u32 = 0x00F0_1200;
    let shift: u32 = 9;
    let insts = vec![
        MirInst::LoadImm64 {
            dst: 0,
            lo: val64 as u32,
            hi: (val64 >> 32) as u32,
        },
        MirInst::LoadImm64 { dst: 1, lo: 0, hi: 0 },
        MirInst::LoadImm {
            dst: 2,
            imm: val32 as i32,
        },
        MirInst::LoadImm { dst: 3, imm: 0 },
        MirInst::LoadImm {
            dst: 4,
            imm: shift as i32,
        },
        // 32-bit ops
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctlz,
            is_64: false,
            dst: 10,
            src: 2,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctlz,
            is_64: false,
            dst: 11,
            src: 3,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Cttz,
            is_64: false,
            dst: 12,
            src: 2,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Cttz,
            is_64: false,
            dst: 13,
            src: 3,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctpop,
            is_64: false,
            dst: 14,
            src: 2,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Bswap,
            is_64: false,
            dst: 15,
            src: 2,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Rol,
            is_64: false,
            dst: 16,
            src: 2,
            shift_reg: 4,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ror,
            is_64: false,
            dst: 17,
            src: 2,
            shift_reg: 4,
        }),
        // 64-bit ops
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctlz,
            is_64: true,
            dst: 20,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctlz,
            is_64: true,
            dst: 21,
            src: 1,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Cttz,
            is_64: true,
            dst: 22,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Cttz,
            is_64: true,
            dst: 23,
            src: 1,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctpop,
            is_64: true,
            dst: 24,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Bswap,
            is_64: true,
            dst: 25,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Rol,
            is_64: true,
            dst: 26,
            src: 0,
            shift_reg: 4,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ror,
            is_64: true,
            dst: 27,
            src: 0,
            shift_reg: 4,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
            dst: 28,
            src: 25,
            is_64: true,
        }),
        // Verify all expected values by accumulating a pass bitmask or checking equality.
        MirInst::LoadImm {
            dst: 30,
            imm: val32.leading_zeros() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 31,
            lhs: 10,
            rhs: 30,
        },
        MirInst::LoadImm { dst: 30, imm: 32 },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 11,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val32.trailing_zeros() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 12,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm { dst: 30, imm: 32 },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 13,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val32.count_ones() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 14,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val32.swap_bytes() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 15,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val32.rotate_left(shift) as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 16,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val32.rotate_right(shift) as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 17,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        // 64-bit checks
        MirInst::LoadImm {
            dst: 30,
            imm: val64.leading_zeros() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 20,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm { dst: 30, imm: 64 },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 21,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val64.trailing_zeros() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 22,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm { dst: 30, imm: 64 },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 23,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm {
            dst: 30,
            imm: val64.count_ones() as i32,
        },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 24,
            rhs: 30,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm64 {
            dst: 33,
            lo: val64.swap_bytes() as u32,
            hi: (val64.swap_bytes() >> 32) as u32,
        },
        MirInst::BinOp64 {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 28,
            rhs: 33,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm64 {
            dst: 33,
            lo: val64.rotate_left(shift) as u32,
            hi: (val64.rotate_left(shift) >> 32) as u32,
        },
        MirInst::BinOp64 {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 26,
            rhs: 33,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::LoadImm64 {
            dst: 33,
            lo: val64.rotate_right(shift) as u32,
            hi: (val64.rotate_right(shift) >> 32) as u32,
        },
        MirInst::BinOp64 {
            op: BinaryOp::Eq,
            dst: 32,
            lhs: 27,
            rhs: 33,
        },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 31,
            lhs: 31,
            rhs: 32,
        },
        MirInst::Ret { src: 31 },
    ];

    for o2 in [false, true] {
        let obj = emit_object(&make_fn(0, insts.clone()), o2);
        let res = Arm64VerifierVm::execute_at(&obj.code, 0, 0, 0).unwrap();
        assert_eq!(res, 1, "bitops mismatch on AArch64 (o2={})", o2);
    }
}

#[test]
fn test_a64_intrinsics_mem_write_and_overlapping_mem_copy_in_verifier_vm() {
    // Stack layout:
    // slot 0..2: ptr_buf (base_slot=8)
    // slot 2..4: ptr_dst_fwd (base_slot=12)
    // slot 4..6: ptr_overlap_dst (base_slot=8 + 2 bytes offset)
    // slot 8..16: 32-byte buffer
    let mut ptr_offsets = Vec::new();
    ptr_offsets.push(crate::mir::MirPtrOffsetSpec {
        dst_ptr_slot: 4,
        src_ptr_slot: 0,
        static_bytes: 2,
        elem_bytes: 1,
    });
    let mut mf = make_fn(
        16,
        vec![
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 0,
                base_slot: 8,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 2,
                base_slot: 12,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::OffsetBytes {
                spec_idx: 0,
                index_reg: 0,
                has_index: false,
            }),
            // Fill 8 bytes at buf[0..8] with 0xAA.
            MirInst::LoadImm { dst: 0, imm: 8 },
            MirInst::LoadImm { dst: 1, imm: 0xAA },
            MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
                dst_ptr_slot: 0,
                byte_reg: 1,
                count_reg: 0,
                elem_bytes: 1,
            }),
            // Write distinct header 0x11223344 at buf[0..4].
            MirInst::LoadImm {
                dst: 2,
                imm: 0x4433_2211,
            },
            MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: 0,
                byte_offset: 0,
                src: 2,
                width_bytes: 4,
            }),
            // Overlapping backward MemCopy: buf[2..6] <- buf[0..4] (dst > src!).
            MirInst::LoadImm { dst: 3, imm: 4 },
            MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                dst_ptr_slot: 4,
                src_ptr_slot: 0,
                count_reg: 3,
                elem_bytes: 1,
                nonoverlapping: false,
            }),
            // Non-overlapping forward MemCopy: dst_fwd[0..8] <- buf[0..8].
            MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                dst_ptr_slot: 2,
                src_ptr_slot: 0,
                count_reg: 0,
                elem_bytes: 1,
                nonoverlapping: true,
            }),
            // Read dst_fwd[2..6] (must equal 0x44332211, not corrupted by overlap)
            // and dst_fwd[6..8] (must equal 0xAAAA).
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 4,
                ptr_slot: 2,
                byte_offset: 2,
                width_bytes: 4,
                signed: false,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 5,
                ptr_slot: 2,
                byte_offset: 6,
                width_bytes: 2,
                signed: false,
            }),
            MirInst::LoadImm {
                dst: 6,
                imm: 0x4433_2211,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 7,
                lhs: 4,
                rhs: 6,
            },
            MirInst::LoadImm {
                dst: 6,
                imm: 0xAAAA,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 8,
                lhs: 5,
                rhs: 6,
            },
            MirInst::BinOp {
                op: BinaryOp::BitAnd,
                dst: 9,
                lhs: 7,
                rhs: 8,
            },
            MirInst::Ret { src: 9 },
        ],
    );
    mf.ptr_offsets = ptr_offsets;

    for o2 in [false, true] {
        let obj = emit_object(&mf, o2);
        let res = Arm64VerifierVm::execute_at(&obj.code, 0, 0, 0).unwrap();
        assert_eq!(res, 1, "mem ops mismatch on AArch64 (o2={})", o2);
    }

    let abort_obj = emit_object(&make_fn(0, vec![MirInst::Intrinsic(MirIntrinsicOp::Abort)]), true);
    assert_eq!(abort_obj.relocs.len(), 1);
    assert_eq!(abort_obj.relocs[0].target, RelocTarget::RuntimeAssertFail);
    assert!(abort_obj.code.chunks_exact(4).any(|c| c == 0xD420_0000u32.to_le_bytes()));
}
