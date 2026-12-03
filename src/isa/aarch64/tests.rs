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
fn test_o0_plan_detects_alloc_zero_and_free_calls_and_saves_lr() {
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

    assert!(build_o0_plan(&alloc_fn.insts).has_calls);
    assert!(build_o0_plan(&free_fn.insts).has_calls);
    assert!(!build_o0_plan(&leaf_fn.insts).has_calls);

    let obj_alloc = emit_object(&alloc_fn, false);
    let obj_free = emit_object(&free_fn, false);
    assert!(obj_alloc.regalloc.has_calls);
    assert!(obj_free.regalloc.has_calls);
    // Instruction 0 is `SUB SP, SP, #frame`; instruction 1 must save LR (`STR X30, [SP]`).
    assert_eq!(&obj_alloc.code[4..8], &enc_str_x_sp(30, 0).to_le_bytes());
    assert_eq!(&obj_free.code[4..8], &enc_str_x_sp(30, 0).to_le_bytes());
}

fn link_objects_for_verifier(objs: &[ObjectCode]) -> Vec<u8> {
    let mut offsets = HashMap::new();
    let mut image = Vec::new();
    for obj in objs {
        offsets.insert(obj.symbol_name.clone(), image.len());
        image.extend_from_slice(&obj.code);
    }
    let mut base = 0usize;
    for obj in objs {
        for reloc in &obj.relocs {
            if let RelocTarget::UserFn(ref target_name) = reloc.target {
                let call_site = base + reloc.call_offset;
                let target_off = offsets[target_name];
                let delta = (target_off as isize - call_site as isize) as i32;
                image[call_site..call_site + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
            }
        }
        base += obj.code.len();
    }
    image
}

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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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

#[test]
fn test_aarch64_init_static_str_encoding_and_verifier_vm_over_64kb() {
    let leaf_static = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "leaf_static".to_string(),
        agg_slots: 4,
        strings: vec!["Arm64Static".to_string()],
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
    assert!(!build_o0_plan(&leaf_static.insts).has_calls);
    assert!(!LinearScanRegAlloc::allocate(&leaf_static.insts, IsaKind::AArch64).has_calls);

    for o2 in [false, true] {
        let obj = emit_object(&leaf_static, o2);
        assert!(!obj.regalloc.has_calls);
        assert!(obj
            .code
            .windows(4)
            .any(|w| w == enc_adr_x(SCRATCH0, 0).to_le_bytes()));
        assert_eq!(obj.relocs.len(), 1);
        assert_eq!(obj.relocs[0].target, RelocTarget::RodataAddr { str_idx: 0 });
        assert_eq!(obj.relocs[0].addr_load_offset, Some(obj.relocs[0].call_offset));
    }

    let big_prefix = "Z".repeat(70_000);
    let runner = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "runner".to_string(),
        agg_slots: 8,
        strings: vec![big_prefix, "Arm64Ok!".to_string()],
        callees: Vec::new(),
        insts: vec![
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 1,
            }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
            }),
            MirInst::LoadImm { dst: 2, imm: 7 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 3,
                base_slot: 0,
                index_reg: 2,
            }),
            MirInst::LoadImm { dst: 4, imm: 8 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 5,
                base_slot: 0,
                index_reg: 4,
            }),
            // Copy descriptor to slot 4..8 and free both (cap == 0 must skip munmap).
            MirInst::StackLoad { dst: 6, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 4, index_reg: 0, has_index: false, src: 6 },
            MirInst::StackLoad { dst: 7, base_slot: 1, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 7 },
            MirInst::StackLoad { dst: 8, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 6, index_reg: 0, has_index: false, src: 8 },
            MirInst::StackLoad { dst: 9, base_slot: 3, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 7, index_reg: 0, has_index: false, src: 9 },
            MirInst::VecOp(MirVecOp::Free { base_slot: 0, elem_bytes: 1 }),
            MirInst::VecOp(MirVecOp::Free { base_slot: 4, elem_bytes: 1 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 10, lhs: 1, rhs: 3 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 11, lhs: 10, rhs: 5 },
            MirInst::Ret { src: 11 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    for o2 in [false, true] {
        let obj = emit_object(&runner, o2);
        let mut image = obj.code.clone();
        let print_dyn_off = image.len();
        // write(fd=1, buf=x0, len=w1)
        push_inst(&mut image, enc_mov_w(2, 1));
        push_inst(&mut image, 0xAA00_03E1); // mov x1, x0
        push_inst(&mut image, 0xD280_0020); // movz x0, #1
        push_inst(&mut image, 0xD280_0808); // movz x8, #64 (SYS_write)
        push_inst(&mut image, 0xD400_0001); // svc #0
        push_inst(&mut image, enc_ret());

        let vec_free_off = image.len();
        // Zero 4 slots and skip munmap when cap == 0; if cap != 0, execute munmap(x9, len=x1*x11).
        push_inst(&mut image, enc_ldr_w_uoff(9, 0, 0));
        push_inst(&mut image, enc_ldr_w_uoff(10, 0, 1));
        push_inst(&mut image, 0xAA0A_8129); // orr x9, x9, x10, lsl #32
        push_inst(&mut image, enc_ldr_w_uoff(11, 0, 3));
        push_inst(&mut image, enc_str_w_uoff(31, 0, 0));
        push_inst(&mut image, enc_str_w_uoff(31, 0, 1));
        push_inst(&mut image, enc_str_w_uoff(31, 0, 2));
        push_inst(&mut image, enc_str_w_uoff(31, 0, 3));
        push_inst(&mut image, enc_cbz_w(11, 20));
        push_inst(&mut image, 0xAA09_03E0); // mov x0, x9
        push_inst(&mut image, 0x9B0B_7C21); // mul x1, x1, x11
        push_inst(&mut image, 0xD280_1AE8); // movz x8, #215 (SYS_munmap)
        push_inst(&mut image, 0xD400_0001); // svc #0
        push_inst(&mut image, enc_ret());

        let mut str_offs = Vec::with_capacity(obj.strings.len());
        for s in &obj.strings {
            str_offs.push(image.len());
            image.extend_from_slice(s.as_bytes());
            image.push(0);
        }
        assert!(str_offs[1] > 65_535);

        for reloc in &obj.relocs {
            match reloc.target {
                RelocTarget::RodataAddr { str_idx } => {
                    let pos = reloc.addr_load_offset.unwrap();
                    let delta = (str_offs[str_idx as usize] as isize - pos as isize) as i32;
                    image[pos..pos + 4].copy_from_slice(&enc_adr_x(SCRATCH0, delta).to_le_bytes());
                }
                RelocTarget::RuntimePrintDynStr => {
                    let pos = reloc.call_offset;
                    let delta = (print_dyn_off as isize - pos as isize) as i32;
                    image[pos..pos + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                RelocTarget::RuntimeVecFree => {
                    let pos = reloc.call_offset;
                    let delta = (vec_free_off as isize - pos as isize) as i32;
                    image[pos..pos + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                _ => panic!("unexpected reloc: {:?}", reloc.target),
            }
        }

        let (ret, stdout) =
            Arm64VerifierVm::execute_with_stdout(&image, 0, 0, 0).expect("Arm64VerifierVm failed");
        // 'A'(65) + '!'(33) + oob(0) = 98
        assert_eq!(ret, 98, "o2={}", o2);
        assert_eq!(stdout, "Arm64Ok!", "o2={}", o2);
    }
}

#[test]
fn test_arm64_r20_addr_of_slot_offset_ptr_and_deref_call_exec() {
    use crate::isa::aarch64::Arm64VerifierVm;

    let callee_fn = MirFunction {
        name_sym: SymbolId(20),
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
            MirInst::LoadImm { dst: 1, imm: 10 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 2,
                lhs: 0,
                rhs: 1,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
    };

    use crate::mir::CallArgEntry;
    let entry_fn = MirFunction {
        name_sym: SymbolId(21),
        symbol_name: "entry".to_string(),
        agg_slots: 12,
        strings: Vec::new(),
        callees: vec!["callee_deref".to_string()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 1 },
            MirInst::LoadImm { dst: 1, imm: 33 },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 4,
                base_slot: 1,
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
            MirInst::Call {
                dst: 2,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::StackLoad {
                dst: 3,
                base_slot: 2,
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

    for o2 in [false, true] {
        let obj_entry = emit_object(&entry_fn, o2);
        let obj_callee = emit_object(&callee_fn, o2);
        let mut image = obj_entry.code.clone();
        let callee_off = image.len();
        image.extend_from_slice(&obj_callee.code);
        for reloc in &obj_entry.relocs {
            if let RelocTarget::UserFn(ref name) = reloc.target {
                assert_eq!(name, "callee_deref");
                let pos = reloc.call_offset;
                let delta = (callee_off as isize - pos as isize) as i32;
                image[pos..pos + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
            } else {
                panic!("unexpected reloc: {:?}", reloc.target);
            }
        }
        let (ret, _) =
            Arm64VerifierVm::execute_with_stdout(&image, 0, 0, 0).expect("Arm64VerifierVm failed");
        // 43 + 43 = 86
        assert_eq!(ret, 86, "o2={}", o2);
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(),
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

#[test]
fn test_aarch64_verifier_vm_byte_halfword_sxtw_uxtw_instructions() {
    use crate::isa::aarch64::Arm64VerifierVm;

    // Directly execute ldrb/ldrsb/ldrh/ldrsh/strb/strh/sxtw/uxtw/ldr x/str x on stack memory.
    let mut code = Vec::new();
    push_inst(&mut code, enc_sub_sp_imm12(16));
    // Store 0xF9 (-7) via strb and 0xFF80 (-128) via strh at [sp, #0] and [sp, #2].
    emit_load_imm_w(&mut code, 9, 0xF9);
    push_inst(&mut code, enc_strb_w_uoff(9, 31, 0));
    emit_load_imm_w(&mut code, 9, 0xFF80);
    push_inst(&mut code, enc_strh_w_uoff(9, 31, 1)); // byte offset 2

    // Read back with ldrb, ldrsb, ldrh, ldrsh.
    push_inst(&mut code, enc_ldrb_w_uoff(1, 31, 0)); // w1 = 249
    push_inst(&mut code, enc_ldrsb_w_uoff(2, 31, 0)); // w2 = -7
    push_inst(&mut code, enc_ldrh_w_uoff(3, 31, 1)); // w3 = 65408
    push_inst(&mut code, enc_ldrsh_w_uoff(4, 31, 1)); // w4 = -128

    // Test sxtw & uxtw + str x / ldr x: w5 = -5, sxtw x5 -> -5_i64, uxtw x6 -> 0xFFFF_FFFB_u64.
    emit_load_imm_w(&mut code, 5, -5);
    push_inst(&mut code, enc_sxtw_x(6, 5));
    push_inst(&mut code, enc_uxtw_x(7, 5));
    push_inst(&mut code, enc_str_x_sp(6, 1)); // [sp + 8] = -5_i64
    push_inst(&mut code, enc_ldr_x_sp(8, 1)); // x8 = -5_i64
    // Sum high 32 bits of x6 (-1) and x7 (0): (x6 >> 32) + (x7 >> 32) = -1.
    push_inst(&mut code, enc_lsr_x_32(9, 6)); // w9 = 0xFFFF_FFFF (-1)
    push_inst(&mut code, enc_lsr_x_32(10, 7)); // w10 = 0
    push_inst(&mut code, enc_add_w_reg(0, 1, 2)); // 249 + (-7) = 242
    push_inst(&mut code, enc_add_w_reg(0, 0, 3)); // + 65408 = 65650
    push_inst(&mut code, enc_add_w_reg(0, 0, 4)); // + (-128) = 65522
    push_inst(&mut code, enc_add_w_reg(0, 0, 8)); // + (-5) = 65517
    push_inst(&mut code, enc_add_w_reg(0, 0, 9)); // + (-1) = 65516
    push_inst(&mut code, enc_add_w_reg(0, 0, 10)); // + 0 = 65516
    push_inst(&mut code, enc_add_sp_imm12(16));
    push_inst(&mut code, enc_ret());

    let ret = Arm64VerifierVm::execute_at(&code, 0, 0, 0).expect("VM failed");
    assert_eq!(ret, 65516);
}
