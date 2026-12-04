use super::super::*;
use super::make_test_fn;
use crate::core::SymbolId;
use crate::mir::MirOptStats;

#[test]
fn test_o0_spill_only_plan_detects_alloc_zero_and_free_calls() {
    let alloc_fn = make_test_fn(vec![
        MirInst::VecOp(MirVecOp::AllocZero {
            base_slot: 0,
            stride_slots: 1,
        }),
        MirInst::LoadImm { dst: 0, imm: 0 },
        MirInst::Ret { src: 0 },
    ]);
    let free_fn = make_test_fn(vec![
        MirInst::VecOp(MirVecOp::Free {
            base_slot: 0,
            elem_bytes: 4,
        }),
        MirInst::LoadImm { dst: 0, imm: 0 },
        MirInst::Ret { src: 0 },
    ]);
    let leaf_fn = make_test_fn(vec![
        MirInst::LoadImm { dst: 0, imm: 7 },
        MirInst::Ret { src: 0 },
    ]);

    assert!(build_spill_only_plan(&alloc_fn.insts).has_calls);
    assert!(build_spill_only_plan(&free_fn.insts).has_calls);
    assert!(!build_spill_only_plan(&leaf_fn.insts).has_calls);
}

#[test]
fn test_x86_64_init_static_str_encoding_leaf_plan_and_rodata_reloc() {
    let leaf_static = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "leaf_static".to_string(),
        agg_slots: 4,
        strings: vec!["HelloStatic".to_string()],
        callees: Vec::new(),
        insts: vec![
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::LoadImm { dst: 0, imm: 5 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
            }),
            MirInst::Ret { src: 1 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    assert!(!build_spill_only_plan(&leaf_static.insts).has_calls);
    assert!(
        !LinearScanRegAlloc::allocate(&leaf_static.insts, IsaKind::X86_64).has_calls
    );

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&leaf_static, abi, o2);
            assert!(!obj.regalloc.has_calls);
            assert!(obj
                .code
                .windows(7)
                .any(|w| w == [0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]));
            assert_eq!(obj.relocs.len(), 1);
            assert_eq!(obj.relocs[0].target, RelocTarget::RodataAddr { str_idx: 0 });
            assert_eq!(obj.relocs[0].addr_load_offset, Some(obj.relocs[0].call_offset));
        }
    }

    let io_static = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "io_static".to_string(),
        agg_slots: 4,
        strings: vec!["StaticOut".to_string()],
        callees: Vec::new(),
        insts: vec![
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 0 }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 1,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Ret { src: 0 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let obj_io = emit_object(&io_static, AbiKind::Win64, true);
    assert!(obj_io.regalloc.has_calls);
    assert!(obj_io
        .relocs
        .iter()
        .any(|r| r.target == RelocTarget::RodataAddr { str_idx: 0 }));
    assert!(obj_io
        .relocs
        .iter()
        .any(|r| r.target == RelocTarget::RuntimePrintDynStr));
    assert!(obj_io
        .relocs
        .iter()
        .any(|r| r.target == RelocTarget::RuntimeVecFree));
}

#[test]
fn test_x86_64_r20_addr_of_slot_offset_ptr_vec_elem_and_deref_call_encoding() {
    let callee_fn = MirFunction {
        name_sym: SymbolId(10),
        symbol_name: "callee_deref".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: Vec::new(),
        insts: vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 1,
            }),
            MirInst::StackLoad {
                dst: 0,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::Ret { src: 0 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    use crate::mir::CallArgEntry;
    let caller_fn = MirFunction {
        name_sym: SymbolId(11),
        symbol_name: "caller_ptr_ops".to_string(),
        agg_slots: 16,
        strings: Vec::new(),
        callees: vec!["callee_deref".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::LoadImm { dst: 1, imm: 42 },
            MirInst::StackStore {
                base_slot: 1,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 4,
                base_slot: 0,
                index_reg: 0,
                has_index: true,
            }),
            MirInst::PtrOp(MirPtrOp::OffsetPtr {
                dst_ptr_slot: 6,
                src_ptr_slot: 4,
                word_offset: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 8,
                val_reg: 1,
            }),
            MirInst::PtrOp(MirPtrOp::AddrOfVecElem {
                ptr_slot: 12,
                vec_slot: 8,
                index_reg: 0,
                stride_slots: 1,
            }),
            MirInst::Call {
                dst: 2,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 8,
                elem_bytes: 4,
            }),
            MirInst::Ret { src: 2 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![CallArgEntry::new(
            6,
            CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
            CallArgEntry::KIND_PTR,
        )],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj_callee = emit_object(&callee_fn, abi, o2);
            let obj_caller = emit_object(&caller_fn, abi, o2);
            assert!(!obj_callee.code.is_empty());
            assert!(!obj_caller.code.is_empty());
            assert!(obj_caller.relocs.iter().any(|r| {
                matches!(&r.target, RelocTarget::UserFn(name) if name == "callee_deref")
            }));
        }
    }
}

#[test]
fn test_x86_64_byte_ptr_ops_o0_o2_and_stack_direction() {
    use crate::mir::FloatCvtKind;
    let mf = MirFunction {
        name_sym: SymbolId(42),
        symbol_name: "byte_ptr_ops".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: vec![2.5_f64.to_bits(), 1.25_f32.to_bits() as u64],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 0xFB },
            MirInst::LoadImm { dst: 1, imm: -2 },
            MirInst::LoadImm { dst: 2, imm: 0x1234 },
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 0,
                src: 0,
                width_bytes: 1,
            }),
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 1,
                src: 0,
                width_bytes: 1,
            }),
            MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                base_slot: 0,
                byte_offset: 2,
                src: 2,
                width_bytes: 2,
            }),
            MirInst::PtrOp(MirPtrOp::StackLoadBytes {
                dst: 3,
                base_slot: 0,
                byte_offset: 1,
                width_bytes: 1,
                signed: true,
            }),
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 4,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                dst_ptr_slot: 6,
                src_ptr_slot: 4,
            }),
            MirInst::PtrOp(MirPtrOp::OffsetBytes {
                spec_idx: 0,
                index_reg: 1,
                has_index: true,
            }),
            MirInst::PtrOp(MirPtrOp::OffsetBytes {
                spec_idx: 1,
                index_reg: 1,
                has_index: true,
            }),
            MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: 10,
                byte_offset: 0,
                src: 2,
                width_bytes: 2,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 4,
                ptr_slot: 10,
                byte_offset: 0,
                width_bytes: 2,
                signed: false,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 5,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot: 10,
                byte_offset: 4,
                src: 5,
                is_f64: true,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
                dst: 6,
                ptr_slot: 10,
                byte_offset: 4,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 7,
                src: 6,
            }),
            MirInst::PtrOp(MirPtrOp::PtrFromInt {
                dst_ptr_slot: 12,
                addr_reg: 2,
            }),
            MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst: 8,
                ptr_slot: 12,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 9,
                lhs: 3,
                rhs: 4,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 10,
                lhs: 9,
                rhs: 7,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 11,
                lhs: 10,
                rhs: 8,
            },
            MirInst::Ret { src: 11 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: vec![
            crate::mir::MirPtrOffsetSpec {
                dst_ptr_slot: 8,
                src_ptr_slot: 6,
                static_bytes: 6,
                elem_bytes: 3,
            },
            crate::mir::MirPtrOffsetSpec {
                dst_ptr_slot: 10,
                src_ptr_slot: 8,
                static_bytes: 0,
                elem_bytes: 0,
            },
        ],
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let o0_plan = build_spill_only_plan(&mf.insts);
    assert_eq!(o0_plan.vreg_float_kind(5), Some(true));
    assert_eq!(o0_plan.vreg_float_kind(6), Some(true));
    assert_eq!(o0_plan.vreg_float_kind(4), None);

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&mf, abi, o2);
            assert!(obj.regalloc.vreg_float_kind(6) == Some(true));
            assert!(obj.regalloc.locations.contains_key(&8));
            // `movsxd rcx, eax` (48 63 C8) from OffsetBytes with index.
            assert!(obj.code.windows(3).any(|w| w == [0x48, 0x63, 0xC8]));
            // `movsx eax, byte ptr [rbp + disp]` (0F BE 45 / 0F BE 85) from StackLoadBytes i8.
            assert!(obj
                .code
                .windows(3)
                .any(|w| w == [0x0F, 0xBE, 0x45] || w == [0x0F, 0xBE, 0x85]));
            // `movzx eax, word ptr [rdx]` (0F B7 02) from LoadFromPtrBytes u16.
            assert!(obj.code.windows(3).any(|w| w == [0x0F, 0xB7, 0x02]));
            // `mov byte ptr [rbp + disp], al` (88 45 / 88 85) avoids ah/ch/dh/bh encoding.
            assert!(obj
                .code
                .windows(2)
                .any(|w| w == [0x88, 0x45] || w == [0x88, 0x85]));
            // `movsd [rdx + 4], xmm*` (F2 ... 0F 11) from StoreFloatToPtr f64.
            assert!(obj.code.windows(3).any(|w| w == [0xF2, 0x0F, 0x11] || w == [0xF2, 0x44, 0x0F]));
        }
    }
}

#[test]
#[should_panic(expected = "unsupported x86_64 inline asm")]
fn test_x86_64_inline_asm_rejects_unknown_mnemonic() {
    use crate::core::pod_ast::AsmOptions;
    use crate::mir::MirAsmSpec;

    let mf = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "bad_asm".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::InlineAsm { spec_idx: 0 },
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: vec![MirAsmSpec {
            template: "bogus_insn eax, ebx".to_string(),
            operands: Vec::new(),
            options: AsmOptions::default(),
        }],
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let _ = emit_object(&mf, AbiKind::Win64, false);
}

