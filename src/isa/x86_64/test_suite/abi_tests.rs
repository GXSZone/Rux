use super::super::*;
use super::make_test_fn;
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, MirOptStats};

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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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

