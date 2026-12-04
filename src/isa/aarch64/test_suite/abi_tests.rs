use super::super::*;
use super::{link_objects_for_verifier, make_test_fn};
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, MirOptStats};

#[test]
fn test_aarch64_ptr_arg_mask_high_param_slot_and_stack_param() {
    let caller = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "caller8".to_string(),
        agg_slots: 2,
        strings: Vec::new(),
        callees: vec!["callee8".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 5 },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::LoadImm { dst: 1, imm: 7 },
            MirInst::Call {
                dst: 2,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 8,
                ret_flags: 0,
            },
            MirInst::StackLoad {
                dst: 3,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let callee = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "callee8".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        insts: vec![
            MirInst::LoadParam {
                dst: 0,
                param_idx: 6,
            },
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 7,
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
                lhs: 1,
                rhs: 0,
            },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 2,
            },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 2,
                slot_count: 1,
            }),
            MirInst::Ret { src: 2 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let image = link_objects_for_verifier(&[
        emit_object(&caller, true),
        emit_object(&callee, true),
    ]);
    let res = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("Arm64VerifierVm failed");
    assert_eq!(res, 24);

    let stack_ptr_fn = make_test_fn(vec![
        MirInst::PtrOp(MirPtrOp::LoadParamPtr {
            ptr_slot: 0,
            param_idx: 8,
        }),
        MirInst::LoadImm { dst: 0, imm: 0 },
        MirInst::Ret { src: 0 },
    ]);
    let obj = emit_object(&stack_ptr_fn, false);
    assert!(!obj.code.is_empty());
}

#[test]
fn test_aarch64_ptr_op_before_scalar_params_preserves_w1_w2_w3() {
    use crate::mir::CallArgEntry;
    let caller = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "caller_multi".to_string(),
        agg_slots: 2,
        strings: Vec::new(),
        callees: vec!["callee_multi".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 100 },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::LoadImm { dst: 1, imm: 200 },
            MirInst::StackStore {
                base_slot: 1,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::LoadImm { dst: 2, imm: 2 },
            MirInst::LoadImm { dst: 3, imm: 3 },
            MirInst::LoadImm { dst: 4, imm: 5 },
            MirInst::Call {
                dst: 5,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 4,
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
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 8,
                lhs: 6,
                rhs: 7,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 9,
                lhs: 8,
                rhs: 5,
            },
            MirInst::Ret { src: 9 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(2, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(3, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(4, 0, CallArgEntry::KIND_GP32),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    // Parameter binding order mirrors `fn_ctx::bind_fn_params_on_entry`:
    // param 0 executes LoadParamPtr + CopyFromPtr BEFORE param 1..3 LoadParam.
    let callee = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "callee_multi".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: vec!["callee_multi".to_string()],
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
            MirInst::JumpIfZero {
                cond_reg: 0,
                target_label: 1,
            },
            MirInst::StackLoad {
                dst: 3,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::LoadImm { dst: 4, imm: 1 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 5,
                lhs: 3,
                rhs: 4,
            },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 5,
            },
            MirInst::StackLoad {
                dst: 6,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::LoadImm { dst: 7, imm: 2 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 8,
                lhs: 6,
                rhs: 7,
            },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 8,
            },
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 9,
                lhs: 0,
                rhs: 4,
            },
            MirInst::LoadImm { dst: 10, imm: 10 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 11,
                lhs: 1,
                rhs: 10,
            },
            MirInst::LoadImm { dst: 12, imm: 20 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 13,
                lhs: 2,
                rhs: 12,
            },
            MirInst::Call {
                dst: 14,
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
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 15,
                lhs: 14,
                rhs: 1,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 16,
                lhs: 15,
                rhs: 2,
            },
            MirInst::Ret { src: 16 },
            MirInst::Label(1),
            MirInst::StackLoad {
                dst: 17,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 18,
                lhs: 17,
                rhs: 1,
            },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 18,
            },
            MirInst::StackLoad {
                dst: 19,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 20,
                lhs: 19,
                rhs: 2,
            },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 20,
            },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 2,
                slot_count: 2,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 21,
                lhs: 18,
                rhs: 20,
            },
            MirInst::Ret { src: 21 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: vec![
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(9, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(11, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(13, 0, CallArgEntry::KIND_GP32),
        ],
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    for regalloc_o2 in [false, true] {
        let image = link_objects_for_verifier(&[
            emit_object(&caller, regalloc_o2),
            emit_object(&callee, regalloc_o2),
        ]);
        let res = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("Arm64VerifierVm failed");
        assert_eq!(res, 794, "regalloc_o2={}", regalloc_o2);
    }
}

#[test]
fn test_aarch64_10_and_16_args_mixed_scalar_and_ptr_in_verifier_vm() {
    // Entry calls `callee16` with 16 arguments:
    // - arg 0..7 in registers (idx 3 is ptr to slot 0 = 100)
    // - arg 8..15 on stack:
    //   idx 8: ptr to slot 1 (200)
    //   idx 9..13: scalars (10, 20, 30, 40, 50)
    //   idx 14: ptr to slot 2 (300)
    //   idx 15: scalar 60
    use crate::mir::CallArgEntry;
    let entry = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "entry16".to_string(),
        agg_slots: 3,
        strings: Vec::new(),
        callees: vec!["callee16".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 100 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
            MirInst::LoadImm { dst: 1, imm: 200 },
            MirInst::StackStore { base_slot: 1, index_reg: 0, has_index: false, src: 1 },
            MirInst::LoadImm { dst: 2, imm: 300 },
            MirInst::StackStore { base_slot: 2, index_reg: 0, has_index: false, src: 2 },
            MirInst::LoadImm { dst: 3, imm: 1 },
            MirInst::LoadImm { dst: 4, imm: 2 },
            MirInst::LoadImm { dst: 5, imm: 3 },
            MirInst::LoadImm { dst: 6, imm: 4 },
            MirInst::LoadImm { dst: 7, imm: 5 },
            MirInst::LoadImm { dst: 8, imm: 6 },
            MirInst::LoadImm { dst: 9, imm: 7 },
            MirInst::LoadImm { dst: 10, imm: 10 },
            MirInst::LoadImm { dst: 11, imm: 20 },
            MirInst::LoadImm { dst: 12, imm: 30 },
            MirInst::LoadImm { dst: 13, imm: 40 },
            MirInst::LoadImm { dst: 14, imm: 50 },
            MirInst::LoadImm { dst: 15, imm: 60 },
            MirInst::Call {
                dst: 16,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 16,
                ret_flags: 0,
            },
            MirInst::StackLoad { dst: 17, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 18, base_slot: 1, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 19, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::BinOp { op: BinaryOp::Add, dst: 20, lhs: 16, rhs: 17 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 21, lhs: 20, rhs: 18 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 22, lhs: 21, rhs: 19 },
            MirInst::Ret { src: 22 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: [
            (3, false), (4, false), (5, false), (0, true),
            (6, false), (7, false), (8, false), (9, false),
            (1, true), (10, false), (11, false), (12, false),
            (13, false), (14, false), (2, true), (15, false),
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

    let callee16 = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "callee16".to_string(),
        agg_slots: 10,
        strings: Vec::new(),
        callees: Vec::new(),
        insts: vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 0, param_idx: 3 }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 2, param_idx: 8 }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 4, param_idx: 14 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 6, ptr_slot: 0, slot_count: 1 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 7, ptr_slot: 2, slot_count: 1 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 8, ptr_slot: 4, slot_count: 1 }),
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadParam { dst: 1, param_idx: 7 },
            MirInst::LoadParam { dst: 2, param_idx: 9 },
            MirInst::LoadParam { dst: 3, param_idx: 10 },
            MirInst::LoadParam { dst: 4, param_idx: 13 },
            MirInst::LoadParam { dst: 5, param_idx: 15 },
            // Bump *p8 by 5 and *p14 by 9
            MirInst::StackLoad { dst: 6, base_slot: 7, index_reg: 0, has_index: false },
            MirInst::LoadImm { dst: 7, imm: 5 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 8, lhs: 6, rhs: 7 },
            MirInst::StackStore { base_slot: 7, index_reg: 0, has_index: false, src: 8 },
            MirInst::PtrOp(MirPtrOp::CopyToPtr { ptr_slot: 2, src_slot: 7, slot_count: 1 }),
            MirInst::StackLoad { dst: 9, base_slot: 8, index_reg: 0, has_index: false },
            MirInst::LoadImm { dst: 10, imm: 9 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 11, lhs: 9, rhs: 10 },
            MirInst::StackStore { base_slot: 8, index_reg: 0, has_index: false, src: 11 },
            MirInst::PtrOp(MirPtrOp::CopyToPtr { ptr_slot: 4, src_slot: 8, slot_count: 1 }),
            MirInst::StackLoad { dst: 12, base_slot: 6, index_reg: 0, has_index: false },
            // Return p0(1) + p7(7) + p9(10) + p10(20) + p13(50) + p15(60) + *p3(100) = 248
            MirInst::BinOp { op: BinaryOp::Add, dst: 13, lhs: 0, rhs: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 14, lhs: 13, rhs: 2 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 15, lhs: 14, rhs: 3 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 16, lhs: 15, rhs: 4 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 17, lhs: 16, rhs: 5 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 18, lhs: 17, rhs: 12 },
            MirInst::Ret { src: 18 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    // Expected total: 248 + 100 + 205 + 309 = 862
    for regalloc_o2 in [false, true] {
        let image = link_objects_for_verifier(&[
            emit_object(&entry, regalloc_o2),
            emit_object(&callee16, regalloc_o2),
        ]);
        let res = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("Arm64VerifierVm 16-arg failed");
        assert_eq!(res, 862, "regalloc_o2={}", regalloc_o2);
    }
}

