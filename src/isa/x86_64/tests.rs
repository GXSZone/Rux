use super::*;
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, MirOptStats};

fn make_test_fn(insts: Vec<MirInst>) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "test_fn".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: Vec::new(),
        insts,
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    }
}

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
fn test_win64_and_sysv_call_ptr_arg_mask_and_ptr_op_encoding() {
    use crate::mir::CallArgEntry;
    let caller = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "caller".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: vec!["callee".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 11 },
            MirInst::LoadImm { dst: 1, imm: 22 },
            MirInst::LoadImm { dst: 2, imm: 33 },
            MirInst::Call {
                dst: 3,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 7,
                ret_flags: 0,
            },
            MirInst::Ret { src: 3 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(4, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(8, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(2, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(40, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let obj_win = emit_object(&caller, AbiKind::Win64, true);
    // Slots 4/40 passed by pointer must not enter scalar vreg allocation.
    assert!(!obj_win.regalloc.locations.contains_key(&4));
    assert!(!obj_win.regalloc.locations.contains_key(&40));
    // Win64: i=1 -> lea rdx, [rbp+disp8] (48 8D 55), i=2 -> lea r8, [rbp+disp8] (4C 8D 45),
    // stack arg i=4 -> mov [rsp+32], rax (48 89 44 24 20), i=6 -> mov [rsp+48], rax (48 89 44 24 30).
    assert!(obj_win.code.windows(3).any(|w| w == [0x48, 0x8D, 0x55]));
    assert!(obj_win.code.windows(3).any(|w| w == [0x4C, 0x8D, 0x45]));
    assert!(obj_win
        .code
        .windows(5)
        .any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x20]));
    assert!(obj_win
        .code
        .windows(5)
        .any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x30]));

    let obj_sysv = emit_object(&caller, AbiKind::SysV64, true);
    // SysV64: i=1 -> lea rsi, [rbp+disp8] (48 8D 75), i=4 -> lea r8, [rbp+disp8] (4C 8D 45),
    // stack arg i=6 -> mov [rsp+0], rax (48 89 44 24 00).
    assert!(obj_sysv.code.windows(3).any(|w| w == [0x48, 0x8D, 0x75]));
    assert!(obj_sysv.code.windows(3).any(|w| w == [0x4C, 0x8D, 0x45]));
    assert!(obj_sysv
        .code
        .windows(5)
        .any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x00]));

    let callee = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "callee".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        insts: vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 2,
            }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 2,
                param_idx: 4,
            }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 4,
                param_idx: 6,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 6,
                ptr_slot: 0,
                slot_count: 4,
            }),
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 6,
                slot_count: 4,
            }),
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::Ret { src: 0 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let c_win = emit_object(&callee, AbiKind::Win64, false);
    // param_idx=2 -> mov [rbp+disp], r8 (4C 89 45); param_idx=4 -> mov rax, [rbp+48] (48 8B 45 30).
    assert!(c_win.code.windows(3).any(|w| w == [0x4C, 0x89, 0x45]));
    assert!(c_win.code.windows(4).any(|w| w == [0x48, 0x8B, 0x45, 0x30]));
    // CopyFromPtr/CopyToPtr 4 slots via r10: mov r10, [rbp+disp] (4C 8B 55),
    // mov eax, [r10] (41 8B 02), mov eax, [r10+12] (41 8B 42 0C),
    // mov [r10], eax (41 89 02), mov [r10+12], eax (41 89 42 0C).
    assert!(c_win.code.windows(3).any(|w| w == [0x4C, 0x8B, 0x55]));
    assert!(c_win.code.windows(3).any(|w| w == [0x41, 0x8B, 0x02]));
    assert!(c_win
        .code
        .windows(4)
        .any(|w| w == [0x41, 0x8B, 0x42, 0x0C]));
    assert!(c_win.code.windows(3).any(|w| w == [0x41, 0x89, 0x02]));
    assert!(c_win
        .code
        .windows(4)
        .any(|w| w == [0x41, 0x89, 0x42, 0x0C]));

    let c_sysv = emit_object(&callee, AbiKind::SysV64, false);
    // SysV64 param_idx=6 -> mov rax, [rbp+16] (48 8B 45 10).
    assert!(c_sysv.code.windows(4).any(|w| w == [0x48, 0x8B, 0x45, 0x10]));
}

#[test]
fn test_ptr_op_preserves_sysv_rcx_param3_and_leaf_r10() {
    use crate::mir::CallArgEntry;
    let multi_param_callee = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "callee_sysv_p3".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: vec!["helper".to_string()],
        insts: vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 2,
            }),
            MirInst::LoadParam {
                dst: 0,
                param_idx: 1,
            },
            MirInst::LoadParam {
                dst: 1,
                param_idx: 2,
            },
            MirInst::LoadParam {
                dst: 2,
                param_idx: 3,
            },
            MirInst::Call {
                dst: 3,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 4,
                ret_flags: 0,
            },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 2,
                slot_count: 2,
            }),
            MirInst::Ret { src: 3 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(2, 0, CallArgEntry::KIND_GP32),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&multi_param_callee, abi, o2);
            assert!(obj.code.windows(3).any(|w| w == [0x4C, 0x8B, 0x55]));
            assert!(obj.code.windows(3).any(|w| w == [0x41, 0x8B, 0x02]));
            assert!(obj
                .code
                .windows(4)
                .any(|w| w == [0x41, 0x8B, 0x42, 0x04]));
            assert!(obj.code.windows(3).any(|w| w == [0x41, 0x89, 0x02]));
            assert!(obj
                .code
                .windows(4)
                .any(|w| w == [0x41, 0x89, 0x42, 0x04]));
            // Never use `mov eax, [rcx]` (`8B 01`) or `mov [rcx], eax` (`89 01`) in PtrOp.
            assert!(!obj.code.windows(2).any(|w| w == [0x8B, 0x01]));
            assert!(!obj.code.windows(2).any(|w| w == [0x89, 0x01]));
        }
    }

    // Leaf O2 function: param 0 is loaded into LEAF_POOL[0] (`r10d`) before CopyFromPtr.
    // CopyFromPtr must wrap `r10` with `push r10` (41 52) / `pop r10` (41 5A).
    let leaf_callee = make_test_fn(vec![
        MirInst::LoadParam {
            dst: 0,
            param_idx: 0,
        },
        MirInst::PtrOp(MirPtrOp::LoadParamPtr {
            ptr_slot: 0,
            param_idx: 1,
        }),
        MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot: 2,
            ptr_slot: 0,
            slot_count: 1,
        }),
        MirInst::StackLoad {
            dst: 1,
            base_slot: 2,
            index_reg: 0,
            has_index: false,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 2,
            lhs: 0,
            rhs: 1,
        },
        MirInst::Ret { src: 2 },
    ]);
    let leaf_obj = emit_object(&leaf_callee, AbiKind::SysV64, true);
    assert!(leaf_obj.regalloc.used_pool_indices.contains(&0));
    assert!(leaf_obj.code.windows(2).any(|w| w == [0x41, 0x52]));
    assert!(leaf_obj.code.windows(2).any(|w| w == [0x41, 0x5A]));
}

#[test]
fn test_win64_and_sysv_10_to_16_args_mixed_scalar_and_ptr_encoding() {
    // Mix scalar vregs and stack-slot pointers up to param 15 (16 args total).
    // Ptr args at indices: 0, 8, 9, 14, 15 (slots 10, 11, 12, 13, 14).
    use crate::mir::CallArgEntry;
    let caller16 = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "caller16".to_string(),
        agg_slots: 16,
        strings: Vec::new(),
        callees: vec!["callee16".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::LoadImm { dst: 1, imm: 2 },
            MirInst::LoadImm { dst: 2, imm: 3 },
            MirInst::Call {
                dst: 3,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 16,
                ret_flags: 0,
            },
            MirInst::Ret { src: 3 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: [
            (10, true),
            (0, false),
            (1, false),
            (2, false),
            (0, false),
            (1, false),
            (2, false),
            (0, false),
            (11, true),
            (12, true),
            (1, false),
            (2, false),
            (0, false),
            (1, false),
            (13, true),
            (14, true),
        ]
        .into_iter()
        .map(|(v, p)| {
            if p {
                CallArgEntry::new(v, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR)
            } else {
                CallArgEntry::new(v, 0, CallArgEntry::KIND_GP32)
            }
        })
        .collect(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let obj_win = emit_object(&caller16, AbiKind::Win64, true);
    for slot in [10u16, 11, 12, 13, 14] {
        assert!(!obj_win.regalloc.locations.contains_key(&slot));
    }
    // Win64 stack arg i=8 -> out_off=32+(8-4)*8=64 (0x40), ptr: 48 89 44 24 40
    // Win64 stack arg i=13 -> out_off=32+(13-4)*8=104 (0x68), scalar: 89 44 24 68
    // Win64 stack arg i=15 -> out_off=32+(15-4)*8=120 (0x78), ptr: 48 89 44 24 78
    assert!(obj_win.code.windows(5).any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x40]));
    assert!(obj_win.code.windows(4).any(|w| w == [0x89, 0x44, 0x24, 0x68]));
    assert!(obj_win.code.windows(5).any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x78]));

    let obj_sysv = emit_object(&caller16, AbiKind::SysV64, true);
    // SysV64 stack arg i=8 -> out_off=(8-6)*8=16 (0x10), ptr: 48 89 44 24 10
    // SysV64 stack arg i=15 -> out_off=(15-6)*8=72 (0x48), ptr: 48 89 44 24 48
    assert!(obj_sysv.code.windows(5).any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x10]));
    assert!(obj_sysv.code.windows(5).any(|w| w == [0x48, 0x89, 0x44, 0x24, 0x48]));

    let callee16 = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "callee16".to_string(),
        agg_slots: 6,
        strings: Vec::new(),
        callees: Vec::new(),
        insts: vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 0, param_idx: 8 }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 2, param_idx: 14 }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 4, param_idx: 15 }),
            MirInst::LoadParam { dst: 0, param_idx: 9 },
            MirInst::LoadParam { dst: 1, param_idx: 13 },
            MirInst::LoadParam { dst: 2, param_idx: 15 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 3, lhs: 0, rhs: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 4, lhs: 3, rhs: 2 },
            MirInst::Ret { src: 4 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let c_win = emit_object(&callee16, AbiKind::Win64, false);
    // Win64 param_idx=14 -> disp = 16 + 32 + 10*8 = 128 (0x80_00_00_00 LE) -> disp32!
    // Win64 param_idx=15 -> disp = 16 + 32 + 11*8 = 136 (0x88_00_00_00 LE) -> disp32!
    // Win64 param_idx=13 -> disp = 16 + 32 + 9*8  = 120 (0x78) -> disp8: 8B 45 78
    assert!(c_win.code.windows(4).any(|w| w == [0x8B, 0x45, 0x78, 0x89] || w[..3] == [0x8B, 0x45, 0x78]));
    assert!(c_win.code.windows(7).any(|w| w == [0x48, 0x8B, 0x85, 0x80, 0x00, 0x00, 0x00]));
    assert!(c_win.code.windows(7).any(|w| w == [0x48, 0x8B, 0x85, 0x88, 0x00, 0x00, 0x00]));
    assert!(c_win.code.windows(6).any(|w| w == [0x8B, 0x85, 0x88, 0x00, 0x00, 0x00]));

    let c_sysv = emit_object(&callee16, AbiKind::SysV64, false);
    // SysV64 param_idx=14 -> disp = 16 + 8*8 = 80 (0x50): 48 8B 45 50
    // SysV64 param_idx=15 -> disp = 16 + 9*8 = 88 (0x58): 48 8B 45 58 & 8B 45 58
    assert!(c_sysv.code.windows(4).any(|w| w == [0x48, 0x8B, 0x45, 0x50]));
    assert!(c_sysv.code.windows(4).any(|w| w == [0x48, 0x8B, 0x45, 0x58]));
    assert!(c_sysv.code.windows(3).any(|w| w == [0x8B, 0x45, 0x58]));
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
fn test_x86_64_o0_fp_plan_sse2_encoding_win64_xmm_save_and_sysv_fp_rank() {
    use crate::mir::{FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp};

    let fp_fn = MirFunction {
        name_sym: SymbolId(2),
        symbol_name: "fp_worker".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: vec!["fp_callee".to_string()],
        float_consts: vec![
            0.0_f64.to_bits(),
            2.5_f64.to_bits(),
            3.25_f32.to_bits() as u64,
        ],
        insts: vec![
            MirInst::LoadParam {
                dst: 0,
                param_idx: 0,
            },
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 10,
                param_idx: 1,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 11,
                pool_idx: 0,
                is_f64: true,
            }), // +0.0 -> xorps
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 12,
                pool_idx: 1,
                is_f64: true,
            }), // 2.5 -> FloatConst reloc
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 13,
                pool_idx: 2,
                is_f64: false,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Rem,
                is_f64: true,
                dst: 14,
                lhs: 10,
                rhs: 12,
            }),
            MirInst::FloatOp(MirFloatOp::Neg {
                is_f64: true,
                dst: 15,
                src: 14,
            }),
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Lt,
                is_f64: true,
                dst: 1,
                lhs: 15,
                rhs: 12,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 2,
                src: 15,
            }),
            MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 15,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::StackLoad {
                dst: 16,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 16,
                is_f64: true,
                newline: true,
            }),
            MirInst::Call {
                dst: 17,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 3,
                ret_flags: 0,
            },
            MirInst::Ret { src: 17 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(16, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(13, CallArgEntry::IS_FP, CallArgEntry::KIND_F32),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let o0_plan = build_spill_only_plan(&fp_fn.insts);
    assert!(o0_plan.has_calls);
    assert_eq!(o0_plan.vreg_float_kind(10), Some(true));
    assert_eq!(o0_plan.vreg_float_kind(13), Some(false));
    assert_eq!(o0_plan.vreg_float_kind(17), None);
    assert_eq!(o0_plan.vreg_float_kind(1), None);
    assert_eq!(o0_plan.fp_spill_slots, 7);

    let obj_win_o0 = emit_object(&fp_fn, AbiKind::Win64, false);
    // +0.0 LoadConst skips FloatConst reloc; 2.5, 3.25, and Neg sign mask emit FloatConst relocs.
    assert!(obj_win_o0
        .relocs
        .iter()
        .any(|r| matches!(r.target, RelocTarget::FloatConst { bits, is_f64: true } if bits == 2.5_f64.to_bits())));
    assert!(obj_win_o0
        .relocs
        .iter()
        .any(|r| matches!(r.target, RelocTarget::FloatConst { bits, is_f64: true } if bits == 0x8000_0000_0000_0000)));
    assert!(obj_win_o0.relocs.iter().any(|r| matches!(
        r.target,
        RelocTarget::RuntimePrintFloat {
            is_f64: true,
            newline: true
        }
    )));
    // Win64 LoadParam idx=1 moves xmm1 (`F2 0F 11` store xmm1) whereas SysV64 fp_rank=0 uses xmm0.
    assert!(obj_win_o0.code.windows(3).any(|w| w == [0xF2, 0x0F, 0x11]));
    let obj_sysv_o0 = emit_object(&fp_fn, AbiKind::SysV64, false);
    assert!(!obj_sysv_o0.code.is_empty());

    // Verify Win64 prologue/epilogue emits full 128-bit `movdqu` save/restore (`F3 0F 7F` / `F3 0F 6F`)
    // for used `xmm6..xmm15` pool indices.
    let mut o2_plan = o0_plan.clone();
    o2_plan.fp_locations.insert(14, RegLocation::Phys(0)); // xmm6
    o2_plan.used_fp_pool_indices = vec![0];
    let obj_win_o2 = emit_object_with_plan(&fp_fn, AbiKind::Win64, true, o2_plan.clone());
    assert!(obj_win_o2.code.windows(3).any(|w| w == [0xF3, 0x0F, 0x7F]));
    assert!(obj_win_o2.code.windows(3).any(|w| w == [0xF3, 0x0F, 0x6F]));

    let obj_sysv_o2 = emit_object_with_plan(&fp_fn, AbiKind::SysV64, true, o2_plan);
    assert!(!obj_sysv_o2.code.windows(3).any(|w| w == [0xF3, 0x0F, 0x7F]));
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
                .windows(3)
                .any(|w| w == [0x88, 0x45] || w == [0x88, 0x85] || w[..2] == [0x88, 0x45]));
            // `movsd [rdx + 4], xmm*` (F2 ... 0F 11) from StoreFloatToPtr f64.
            assert!(obj.code.windows(3).any(|w| w == [0xF2, 0x0F, 0x11] || w == [0xF2, 0x44, 0x0F]));
        }
    }
}

fn imm64(dst: u16, val: i64) -> MirInst {
    let u = val as u64;
    MirInst::LoadImm64 {
        dst,
        lo: u as u32,
        hi: (u >> 32) as u32,
    }
}

#[test]
fn test_x86_64_wave_a3_64bit_plan_zero_bloat_div_cvt_atomic_and_asm() {
    use crate::core::pod_ast::{AsmDir, AsmOptions};
    use crate::mir::{
        AtomicOrdering, AtomicRmwOp, MirAsmOperand, MirAsmSpec, MirAtomicOp,
    };

    // Pure 32-bit function must never flip `has_64bit_vreg` (zero stack bloat).
    let fn32 = make_test_fn(vec![
        MirInst::LoadImm { dst: 0, imm: 10 },
        MirInst::LoadImm { dst: 1, imm: 20 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 2,
            lhs: 0,
            rhs: 1,
        },
        MirInst::Ret { src: 2 },
    ]);
    let plan32 = build_spill_only_plan(&fn32.insts);
    assert!(!plan32.has_64bit_vreg);
    let obj32 = emit_object(&fn32, AbiKind::Win64, true);
    assert!(!obj32.regalloc.has_64bit_vreg);

    let asm_spec = MirAsmSpec {
        template: "nop; pause\nrdtsc; mfence; mov {0}, 7".to_string(),
        operands: vec![MirAsmOperand {
            dir: AsmDir::Out,
            fixed_reg: Some("rax".to_string()),
            vreg: 9,
        }],
        options: AsmOptions::default(),
    };

    let mf = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "wave_a3_fn".to_string(),
        agg_slots: 6,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            imm64(0, i64::MIN),
            imm64(1, -1),
            MirInst::BinOp64 {
                op: BinaryOp::Div,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::StackStore64 {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 2,
            },
            MirInst::StackLoad64 {
                dst: 3,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::IntCvt {
                dst: 4,
                src: 1,
                src_bits: 64,
                dst_bits: 8,
                signed: false,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 2,
                base_slot: 4,
                index_reg: 0,
                has_index: false,
            }),
            imm64(6, 5),
            MirInst::AtomicOp(MirAtomicOp::Store {
                ptr_slot: 2,
                val_reg: 6,
                width_bytes: 8,
                ordering: AtomicOrdering::Release,
            }),
            MirInst::AtomicOp(MirAtomicOp::Rmw {
                op: AtomicRmwOp::Add,
                dst_old: 7,
                ptr_slot: 2,
                val_reg: 6,
                width_bytes: 8,
                ordering: AtomicOrdering::SeqCst,
            }),
            MirInst::AtomicOp(MirAtomicOp::Cas {
                dst_old: 8,
                dst_ok: 10,
                ptr_slot: 2,
                expected_reg: 6,
                new_reg: 7,
                width_bytes: 8,
                ord_pair: MirAtomicOp::pack_cas_ord(
                    AtomicOrdering::SeqCst,
                    AtomicOrdering::Acquire,
                ),
            }),
            MirInst::AtomicOp(MirAtomicOp::Fence {
                ordering: AtomicOrdering::SeqCst,
                compiler_only: false,
            }),
            MirInst::InlineAsm { spec_idx: 0 },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 11,
                lhs: 3,
                rhs: 9,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 11,
                rhs: 4,
            },
            MirInst::Ret { src: 12 },
        ],
        inline_asms: vec![asm_spec],
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let o0 = super::wide64::build_spill_only_plan(&mf.insts, &mf.inline_asms, &mf.call_args_pool);
    assert!(o0.has_64bit_vreg);
    assert!(o0.is_wide_vreg(0));
    assert!(o0.is_wide_vreg(9));
    assert!(o0.is_wide_vreg(12));

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&mf, abi, o2);
            assert!(obj.regalloc.has_64bit_vreg);
            // `cqo` (48 99) for 64-bit signed division.
            assert!(obj.code.windows(2).any(|w| w == [0x48, 0x99]));
            // `lock xadd` (F0 .. 0F C1) and `lock cmpxchg` (F0 .. 0F B1).
            assert!(obj.code.windows(2).any(|w| w == [0x0F, 0xC1]));
            assert!(obj.code.windows(2).any(|w| w == [0x0F, 0xB1]));
            // `mfence` (0F AE F0) and `rdtsc` (0F 31).
            assert!(obj.code.windows(3).any(|w| w == [0x0F, 0xAE, 0xF0]));
            assert!(obj.code.windows(2).any(|w| w == [0x0F, 0x31]));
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };
    let _ = emit_object(&mf, AbiKind::Win64, false);
}

#[test]
fn test_x86_64_wave_a6_p2_inplace_physreg_select_bce_slotfield_and_shrink_wrap() {
    use super::enc::{
        CALL_POOL, EAX, EBX, ECX, EDI, ESI, LEAF_POOL, R10D, R11D, R12D, R13D, R14D, R15D, R8D, R9D,
    };

    assert_eq!(LEAF_POOL.len(), 11);
    assert_eq!(
        LEAF_POOL,
        [R10D, R11D, EBX, R12D, R13D, R14D, R15D, ESI, EDI, R8D, R9D]
    );
    assert_eq!(CALL_POOL, [EBX, R12D, R13D, R14D, R15D]);
    let _ = (EAX, ECX);

    // 1. LoadImm uses mov r32, imm32 (no push imm8; pop), in-place BinOp, and const-shift fusion.
    let alu_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "alu_fast".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::LoadImm { dst: 1, imm: 5 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 0,
                lhs: 0,
                rhs: 1,
            },
            MirInst::LoadImm { dst: 2, imm: 3 },
            MirInst::BinOp {
                op: BinaryOp::Shl,
                dst: 0,
                lhs: 0,
                rhs: 2,
            },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };
    let mut alu_plan = build_spill_only_plan(&alu_fn.insts);
    alu_plan.locations.insert(0, RegLocation::Phys(0)); // r10d
    alu_plan.locations.insert(1, RegLocation::Phys(7)); // esi
    alu_plan.locations.insert(2, RegLocation::Phys(8)); // edi
    alu_plan.used_pool_indices = vec![0, 7, 8];
    let alu_obj = emit_object_with_plan(&alu_fn, AbiKind::Win64, true, alu_plan);
    // No `push imm8` (0x6A 0x2A) for LoadImm(42), uses `mov r10d, 42` (41 BA 2A 00 00 00).
    assert!(!alu_obj.code.windows(2).any(|w| w == [0x6A, 42]));
    assert!(alu_obj
        .code
        .windows(6)
        .any(|w| w == [0x41, 0xBA, 42, 0, 0, 0]));
    // In-place `add r10d, esi` (`41 01 F2`) and fused immediate shift `shl r10d, 3` (`41 C1 E2 03`).
    assert!(alu_obj.code.windows(3).any(|w| w == [0x41, 0x01, 0xF2]));
    assert!(alu_obj
        .code
        .windows(4)
        .any(|w| w == [0x41, 0xC1, 0xE2, 0x03]));

    // 2. Entry LoadParam parallel scheduling prevents clobbering `rsi`/`rdi`/`r8`/`r9`.
    let swap_params_fn = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "swap_params".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // SysV rdi -> phys esi
            MirInst::LoadParam { dst: 1, param_idx: 1 }, // SysV rsi -> phys edi
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 0,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };
    let mut swap_plan = build_spill_only_plan(&swap_params_fn.insts);
    swap_plan.locations.insert(0, RegLocation::Phys(7)); // esi
    swap_plan.locations.insert(1, RegLocation::Phys(8)); // edi
    swap_plan.used_pool_indices = vec![7, 8];
    let swap_obj = emit_object_with_plan(&swap_params_fn, AbiKind::SysV64, true, swap_plan);
    // Must save `edi` via `eax` (`89 F8`) before overwriting `edi` (`89 F7`).
    assert!(swap_obj.code.windows(2).any(|w| w == [0x89, 0xF8]));
    assert!(swap_obj.code.windows(2).any(|w| w == [0x89, 0xF7]));

    // 3. Select, GetUnchecked, SetUnchecked, GetSlotField, SetSlotField, BinOp64 cmp+jcc, Push shrink-wrap.
    let fast_fn = MirFunction {
        name_sym: SymbolId(2),
        symbol_name: "fast_ops".to_string(),
        agg_slots: 8,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::Select {
                dst: 3,
                cond_reg: 2,
                true_val: 0,
                false_val: 1,
            },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 3,
            }),
            MirInst::LoadImm { dst: 4, imm: 0 },
            MirInst::VecOp(MirVecOp::SetUnchecked {
                base_slot: 0,
                index_reg: 4,
                val_reg: 1,
            }),
            MirInst::VecOp(MirVecOp::GetUnchecked {
                dst: 5,
                base_slot: 0,
                index_reg: 4,
            }),
            MirInst::VecOp(MirVecOp::SetSlotField {
                base_slot: 0,
                index_reg: 4,
                src: 0,
                stride_slots: 4,
                field_offset_slots: 2,
            }),
            MirInst::VecOp(MirVecOp::GetSlotField {
                dst: 6,
                base_slot: 0,
                index_reg: 4,
                stride_slots: 4,
                field_offset_slots: 2,
            }),
            MirInst::LoadImm64 {
                dst: 7,
                lo: 5,
                hi: 0,
            },
            MirInst::LoadImm64 {
                dst: 8,
                lo: 5,
                hi: 0,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Eq,
                dst: 9,
                lhs: 7,
                rhs: 8,
            },
            MirInst::JumpIfZero {
                cond_reg: 9,
                target_label: 0,
            },
            MirInst::Label(0),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 10,
                lhs: 5,
                rhs: 6,
            },
            MirInst::Ret { src: 10 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    let mut fast_plan = build_spill_only_plan(&fast_fn.insts);
    // Simulate Middle releasing `has_calls = false` on `Push` and assigning expanded leaf pool.
    fast_plan.has_calls = false;
    fast_plan.locations.insert(0, RegLocation::Phys(0)); // r10d
    fast_plan.locations.insert(1, RegLocation::Phys(7)); // esi
    fast_plan.locations.insert(2, RegLocation::Phys(8)); // edi
    fast_plan.locations.insert(3, RegLocation::Phys(9)); // r8d
    fast_plan.locations.insert(4, RegLocation::Phys(10)); // r9d
    fast_plan.locations.insert(5, RegLocation::Phys(1)); // r11d
    fast_plan.locations.insert(6, RegLocation::Phys(2)); // ebx
    fast_plan.used_pool_indices = vec![0, 1, 2, 7, 8, 9, 10];
    let fast_obj = emit_object_with_plan(&fast_fn, AbiKind::Win64, true, fast_plan);
    // `cmovne` (`0F 45`) emitted for Select.
    assert!(fast_obj.code.windows(2).any(|w| w == [0x0F, 0x45]));
    // Cold-path shrink-wrapping pushes caller-saved `r10` (`41 52`) and allocates >= 32B Win64 shadow.
    assert!(fast_obj.code.windows(2).any(|w| w == [0x41, 0x52]));
    assert!(fast_obj.code.windows(2).any(|w| w == [0x41, 0x5A]));
    // `shl rcx, 4` (`48 C1 E1 04`) emitted for `stride_slots == 4` in Get/SetSlotField.
    assert!(fast_obj
        .code
        .windows(4)
        .any(|w| w == [0x48, 0xC1, 0xE1, 0x04]));
    // `BinOp64` cmp+jcc fusion emits 64-bit `cmp` (`48 39` or `48 3B`), no `setcc` (`0F 94`).
    assert!(!fast_obj.code.windows(2).any(|w| w == [0x0F, 0x94]));

    // 4. Non-commutative `Sub` where `dst == rhs != lhs`, Win64 4-param conflict (`r8d/r9d`),
    //    and leaf `AtomicOp` preserving `edi` (`Phys(8)`).
    use crate::mir::{AtomicOrdering, MirAtomicOp};
    let edge_fn = MirFunction {
        name_sym: SymbolId(3),
        symbol_name: "edge_phys".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // rcx -> r8d
            MirInst::LoadParam { dst: 1, param_idx: 1 }, // rdx -> r9d
            MirInst::LoadParam { dst: 2, param_idx: 2 }, // r8  -> r10d
            MirInst::LoadParam { dst: 3, param_idx: 3 }, // r9  -> edi
            // v3 = v2 - v3 (dst == rhs == edi != lhs == r10d)
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 3,
                lhs: 2,
                rhs: 3,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 0,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::AtomicOp(MirAtomicOp::Store {
                ptr_slot: 0,
                val_reg: 3,
                width_bytes: 4,
                ordering: AtomicOrdering::Release,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 0,
                lhs: 0,
                rhs: 3,
            },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };
    let mut edge_plan = build_spill_only_plan(&edge_fn.insts);
    edge_plan.has_calls = false;
    edge_plan.locations.insert(0, RegLocation::Phys(9)); // r8d
    edge_plan.locations.insert(1, RegLocation::Phys(10)); // r9d
    edge_plan.locations.insert(2, RegLocation::Phys(0)); // r10d
    edge_plan.locations.insert(3, RegLocation::Phys(8)); // edi
    edge_plan.used_pool_indices = vec![0, 8, 9, 10];
    let edge_obj = emit_object_with_plan(&edge_fn, AbiKind::Win64, true, edge_plan);
    // Win64 moves r8d->r10d (`45 89 C2`) and r9d->edi (`44 89 CF`) BEFORE overwriting r8d/r9d!
    let pos_r10 = edge_obj
        .code
        .windows(3)
        .position(|w| w == [0x45, 0x89, 0xC2])
        .expect("missing r8d->r10d move");
    let pos_r8 = edge_obj
        .code
        .windows(3)
        .position(|w| w == [0x41, 0x89, 0xC8])
        .expect("missing ecx->r8d move");
    assert!(pos_r10 < pos_r8);
    // Non-commutative `Sub` saves `edi` into `eax` (`89 F8`) before loading `r10d` into `edi`.
    assert!(edge_obj.code.windows(2).any(|w| w == [0x89, 0xF8]));
    // Leaf `AtomicOp::Store` preserves `edi` via `push rdi` (`57`) and `pop rdi` (`5F`).
    assert!(edge_obj.code.contains(&0x57));
    assert!(edge_obj.code.contains(&0x5F));
}
