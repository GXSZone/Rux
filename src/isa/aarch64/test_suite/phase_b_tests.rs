use super::super::*;
use super::link_objects_for_verifier;
use crate::core::SymbolId;
use crate::mir::MirOptStats;

#[test]
fn test_aarch64_recursive_ptr_op_execution_in_verifier_vm() {
    use crate::mir::CallArgEntry;
    let entry_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "entry".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: vec!["rec_bump".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::StackStore {
                base_slot: 1,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::LoadImm { dst: 2, imm: 30 },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 2,
            },
            MirInst::LoadImm { dst: 3, imm: 40 },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 3,
            },
            MirInst::LoadImm { dst: 4, imm: 10 },
            MirInst::Call {
                dst: 5,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::StackLoad {
                dst: 6,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackLoad {
                dst: 7,
                base_slot: 1,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackLoad {
                dst: 8,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackLoad {
                dst: 9,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 10,
                lhs: 6,
                rhs: 7,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 11,
                lhs: 10,
                rhs: 8,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 11,
                rhs: 9,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 13,
                lhs: 12,
                rhs: 5,
            },
            MirInst::Ret { src: 13 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(4, 0, CallArgEntry::KIND_GP32),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let rec_bump_fn = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "rec_bump".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: vec!["rec_bump".to_string()],
        insts: vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::LoadParam {
                dst: 0,
                param_idx: 1,
            },
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 4,
            }),
            MirInst::StackLoad {
                dst: 1,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 3,
                lhs: 1,
                rhs: 2,
            },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 3,
            },
            MirInst::JumpIfZero {
                cond_reg: 0,
                target_label: 1,
            },
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 4,
                lhs: 0,
                rhs: 2,
            },
            MirInst::Call {
                dst: 5,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 2,
                slot_count: 4,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 6,
                lhs: 5,
                rhs: 2,
            },
            MirInst::Ret { src: 6 },
            MirInst::Label(1),
            MirInst::StackLoad {
                dst: 7,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::LoadImm { dst: 8, imm: 200 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 9,
                lhs: 7,
                rhs: 8,
            },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 9,
            },
            MirInst::StackLoad {
                dst: 10,
                base_slot: 4,
                index_reg: 0,
                has_index: false,
            },
            MirInst::LoadImm { dst: 11, imm: 300 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 10,
                rhs: 11,
            },
            MirInst::StackStore {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 12,
            },
            MirInst::StackLoad {
                dst: 13,
                base_slot: 5,
                index_reg: 0,
                has_index: false,
            },
            MirInst::LoadImm { dst: 14, imm: 400 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 15,
                lhs: 13,
                rhs: 14,
            },
            MirInst::StackStore {
                base_slot: 5,
                index_reg: 0,
                has_index: false,
                src: 15,
            },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 2,
                slot_count: 4,
            }),
            MirInst::LoadImm { dst: 16, imm: 42 },
            MirInst::Ret { src: 16 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(4, 0, CallArgEntry::KIND_GP32),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    for regalloc_o2 in [false, true] {
        let objs = vec![
            emit_object(&entry_fn, regalloc_o2),
            emit_object(&rec_bump_fn, regalloc_o2),
        ];
        let image = link_objects_for_verifier(&objs);
        let res = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("Arm64VerifierVm failed");
        assert_eq!(res, 1063, "regalloc_o2={}", regalloc_o2);
    }
}

#[test]
fn test_aarch64_m2b_unsigned_ops_and_branch_fusion_in_verifier_vm() {
    // Compute:
    //   a = 0xFFFF_FFFFu32 (-1 as i32), b = 2
    //   d = a UDiv b (0x7FFF_FFFF)
    //   r = a URem 10 (5)
    //   s = a UShr 1 (0x7FFF_FFFF)
    //   c1 = (a UGt b) ? 10 : 0 (10, tests branch fusion!)
    //   c2 = (b ULt a) ? 20 : 0 (20)
    //   return (d == s) + r + c1 + c2 = 1 + 5 + 10 + 20 = 36
    let mf = MirFunction {
        name_sym: SymbolId(99),
        symbol_name: "u_ops".to_string(),
        agg_slots: 0,
        strings: vec![],
        callees: vec![],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: -1 },
            MirInst::LoadImm { dst: 1, imm: 2 },
            MirInst::LoadImm { dst: 2, imm: 10 },
            MirInst::BinOp { op: BinaryOp::UDiv, dst: 3, lhs: 0, rhs: 1 },
            MirInst::BinOp { op: BinaryOp::URem, dst: 4, lhs: 0, rhs: 2 },
            MirInst::LoadImm { dst: 14, imm: 1 },
            MirInst::BinOp { op: BinaryOp::UShr, dst: 5, lhs: 0, rhs: 14 },
            MirInst::BinOp { op: BinaryOp::Eq, dst: 6, lhs: 3, rhs: 5 },
            // Single-use UGt + JumpIfZero (triggers O2 branch fusion)
            MirInst::BinOp { op: BinaryOp::UGt, dst: 7, lhs: 0, rhs: 1 },
            MirInst::JumpIfZero { cond_reg: 7, target_label: 0 },
            MirInst::LoadImm { dst: 8, imm: 10 },
            MirInst::Jump(1),
            MirInst::Label(0),
            MirInst::LoadImm { dst: 8, imm: 0 },
            MirInst::Label(1),
            MirInst::BinOp { op: BinaryOp::ULt, dst: 9, lhs: 1, rhs: 0 },
            MirInst::JumpIfZero { cond_reg: 9, target_label: 2 },
            MirInst::LoadImm { dst: 10, imm: 20 },
            MirInst::Jump(3),
            MirInst::Label(2),
            MirInst::LoadImm { dst: 10, imm: 0 },
            MirInst::Label(3),
            MirInst::BinOp { op: BinaryOp::Add, dst: 11, lhs: 6, rhs: 4 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 12, lhs: 11, rhs: 8 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 13, lhs: 12, rhs: 10 },
            MirInst::Ret { src: 13 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    for o2 in [false, true] {
        let obj = emit_object(&mf, o2);
        let rep = Arm64VerifierVm::execute_with_report(&obj.code, 0, 0, 0, &[]).unwrap();
        assert_eq!(rep.exit_code, 36, "o2={}", o2);
    }
}

#[test]
fn test_aarch64_byte_ptr_ops_and_stack_direction_in_verifier_vm() {
    use crate::isa::aarch64::Arm64VerifierVm;

    // Layout at agg_slots[0..6] (24 bytes, increasing upward):
    //   +0: u8  (250)
    //   +1: i8  (-7)
    //   +2: u16 (50000)
    //   +4: i16 (-1234)
    //   +6: i32 (0x0102_0304, unaligned 4B!)
    //   +16..+24: 8B stored via StoreToPtrBytes(width=8)
    // Also exercises OffsetBytes negative index, elem_bytes=0 (ZST), CopyPtrSlot, PtrFromInt/PtrToInt.
    let mf = MirFunction {
        name_sym: SymbolId(120),
        symbol_name: "byte_ptr_exec".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 250 },
            MirInst::LoadImm { dst: 1, imm: -7 },
            MirInst::LoadImm { dst: 2, imm: 50_000 },
            MirInst::LoadImm { dst: 3, imm: -1234 },
            MirInst::LoadImm { dst: 4, imm: 0x0102_0304 },
            MirInst::LoadImm { dst: 5, imm: -2 },
            MirInst::LoadImm { dst: 6, imm: 0x0040_1234 },
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 0,
                src: 0,
                width_bytes: 1,
            }),
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 1,
                src: 1,
                width_bytes: 1,
            }),
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 2,
                src: 2,
                width_bytes: 2,
            }),
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 4,
                src: 3,
                width_bytes: 2,
            }),
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 6,
                src: 4,
                width_bytes: 4,
            }),
            // Read back via StackLoadBytes: signed vs unsigned.
            MirInst::PtrOp(MirPtrOp::StackLoadBytes {
                dst: 7,
                base_slot: 0,
                byte_offset: 0,
                width_bytes: 1,
                signed: false,
            }), // 250
            MirInst::PtrOp(MirPtrOp::StackLoadBytes {
                dst: 8,
                base_slot: 0,
                byte_offset: 1,
                width_bytes: 1,
                signed: true,
            }), // -7
            MirInst::PtrOp(MirPtrOp::StackLoadBytes {
                dst: 9,
                base_slot: 0,
                byte_offset: 2,
                width_bytes: 2,
                signed: false,
            }), // 50000
            MirInst::PtrOp(MirPtrOp::StackLoadBytes {
                dst: 10,
                base_slot: 0,
                byte_offset: 4,
                width_bytes: 2,
                signed: true,
            }), // -1234
            // Take address of agg_slots[0], copy, and offset with static_bytes + negative index.
            // addr + 8 + (-2) * 3 = addr + 2 (points to u16 = 50000).
            MirInst::PtrOp(MirPtrOp::AddrOfSlot { ptr_slot: 8, base_slot: 0, index_reg: 0, has_index: false }),
            MirInst::PtrOp(MirPtrOp::CopyPtrSlot { dst_ptr_slot: 10, src_ptr_slot: 8 }),
            MirInst::PtrOp(MirPtrOp::OffsetBytes { spec_idx: 0, index_reg: 5, has_index: true }),
            // ZST OffsetBytes (elem_bytes == 0) keeps pointer at addr + 2.
            MirInst::PtrOp(MirPtrOp::OffsetBytes { spec_idx: 1, index_reg: 2, has_index: true }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes { dst: 11, ptr_slot: 12, byte_offset: 0, width_bytes: 2, signed: false }), // 50000
            // Unaligned 4B read at ptr_slot 8 + byte_offset 6 => 0x0102_0304.
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes { dst: 12, ptr_slot: 8, byte_offset: 6, width_bytes: 4, signed: false }),
            // StoreToPtrBytes 1/2/8 at agg_slots[4..6] (ptr_slot 8 + 16).
            MirInst::PtrOp(MirPtrOp::StoreToPtrBytes { ptr_slot: 8, byte_offset: 16, src: 6, width_bytes: 8 }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes { dst: 13, ptr_slot: 8, byte_offset: 16, width_bytes: 8, signed: false }),
            // Verify high 32 bits of 8-byte store were zeroed.
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes { dst: 14, ptr_slot: 8, byte_offset: 20, width_bytes: 4, signed: false }), // 0
            // PtrFromInt -> PtrToInt round-trip.
            MirInst::PtrOp(MirPtrOp::PtrFromInt { dst_ptr_slot: 14, addr_reg: 6 }),
            MirInst::PtrOp(MirPtrOp::PtrToInt { dst: 15, ptr_slot: 14 }),
            // Sum: 250 + (-7) + 50000 + (-1234) + 50000 + 0x0102_0304 + 0x0040_1234 + 0 + 0x0040_1234
            //    = 99009 + 0x0182_276C = 99009 + 25306988 = 25405997.
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 7, rhs: 8 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 9 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 10 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 11 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 12 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 13 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 14 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 16, rhs: 15 },
            MirInst::Ret { src: 16 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: vec![
            crate::mir::MirPtrOffsetSpec { dst_ptr_slot: 12, src_ptr_slot: 10, static_bytes: 8, elem_bytes: 3 },
            crate::mir::MirPtrOffsetSpec { dst_ptr_slot: 12, src_ptr_slot: 12, static_bytes: 0, elem_bytes: 0 },
        ],
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let expected = 250 + (-7) + 50_000 + (-1234) + 50_000 + 0x0102_0304 + 0x0040_1234 + 0x0040_1234;
    let obj_o0 = emit_object(&mf, false);
    let rep_o0 = Arm64VerifierVm::execute_with_report(&obj_o0.code, 0, 0, 0, &[]).unwrap();
    assert_eq!(rep_o0.exit_code, expected, "o2=false");

    // Verify O2 physical register paths across all 10 byte-accurate MirPtrOp variants.
    let mut o2_plan = build_o0_plan(&mf.insts);
    for (idx, v) in [5u16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].iter().enumerate() {
        let p = (idx % 10) as u8;
        if idx < 10 {
            o2_plan.locations.insert(*v, RegLocation::Phys(p));
            if !o2_plan.used_pool_indices.contains(&p) {
                o2_plan.used_pool_indices.push(p);
            }
        }
    }
    o2_plan.locations.insert(16, RegLocation::Phys(0));
    let obj_o2 = emit_object_with_plan(&mf, true, o2_plan);
    let rep_o2 = Arm64VerifierVm::execute_with_report(&obj_o2.code, 0, 0, 0, &[]).unwrap();
    assert_eq!(rep_o2.exit_code, expected, "o2=true");
}

