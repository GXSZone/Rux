use super::super::*;
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, FloatBinOp, FloatCvtKind, MirFloatOp, MirOptStats};

fn make_fn(
    name: &str,
    agg_slots: usize,
    callees: Vec<String>,
    call_args_pool: Vec<CallArgEntry>,
    float_consts: Vec<u64>,
    insts: Vec<MirInst>,
) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
        agg_slots,
        strings: Vec::new(),
        callees,
        float_consts,
        inline_asms: Vec::new(),
        call_args_pool,
        ptr_offsets: Vec::new(),
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    }
}

fn link_a64_objects_for_vm(objs: &[ObjectCode]) -> Vec<u8> {
    let mut offsets = HashMap::new();
    let mut image = Vec::new();
    for obj in objs {
        offsets.insert(obj.symbol_name.clone(), image.len());
        image.extend_from_slice(&obj.code);
    }
    let mut float_offs = HashMap::new();
    for obj in objs {
        for reloc in &obj.relocs {
            if let RelocTarget::FloatConst { bits, is_f64 } = reloc.target {
                float_offs.entry((bits, is_f64)).or_insert_with(|| {
                    while image.len() % 8 != 0 {
                        image.push(0);
                    }
                    let off = image.len();
                    if is_f64 {
                        image.extend_from_slice(&bits.to_le_bytes());
                    } else {
                        image.extend_from_slice(&(bits as u32).to_le_bytes());
                        image.extend_from_slice(&[0u8; 4]);
                    }
                    off
                });
            }
        }
    }
    let mut base = 0usize;
    for obj in objs {
        for reloc in &obj.relocs {
            match &reloc.target {
                RelocTarget::UserFn(target_name) => {
                    let call_site = base + reloc.call_offset;
                    let target_off = offsets[target_name];
                    let delta = (target_off as isize - call_site as isize) as i32;
                    image[call_site..call_site + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                RelocTarget::UserFnAddr { fn_name } => {
                    let load_pos = base + reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    let target_off = offsets[fn_name];
                    let orig = u32::from_le_bytes([
                        image[load_pos],
                        image[load_pos + 1],
                        image[load_pos + 2],
                        image[load_pos + 3],
                    ]);
                    let rd = (orig & 0x1F) as u8;
                    let delta = (target_off as isize - load_pos as isize) as i32;
                    image[load_pos..load_pos + 4]
                        .copy_from_slice(&enc_adr_x(rd, delta).to_le_bytes());
                }
                RelocTarget::FloatConst { bits, is_f64 } => {
                    let load_pos = base + reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    let target_off = float_offs[&(*bits, *is_f64)];
                    let orig = u32::from_le_bytes([
                        image[load_pos],
                        image[load_pos + 1],
                        image[load_pos + 2],
                        image[load_pos + 3],
                    ]);
                    let rd = (orig & 0x1F) as u8;
                    let delta = (target_off as isize - load_pos as isize) as i32;
                    image[load_pos..load_pos + 4]
                        .copy_from_slice(&enc_adr_x(rd, delta).to_le_bytes());
                }
                _ => {}
            }
        }
        base += obj.code.len();
    }
    image
}

#[test]
fn test_a64_fn_addr_and_call_indirect_encoding_and_vm_exec() {
    // Leaf target: fn add_pair(a: i32, b: i32) -> i32 { a * 10 + b }
    let target = make_fn(
        "add_pair",
        0,
        vec![],
        vec![],
        vec![],
        vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadParam { dst: 1, param_idx: 1 },
            MirInst::LoadImm { dst: 2, imm: 10 },
            MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: 3,
                lhs: 0,
                rhs: 2,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 3,
                rhs: 1,
            },
            MirInst::Ret { src: 4 },
        ],
    );

    let caller = make_fn(
        "main",
        2,
        vec!["add_pair".to_string()],
        vec![
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
        ],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 4 },
            MirInst::LoadImm { dst: 1, imm: 2 },
            MirInst::FnAddr {
                dst_slot: 1, // intentionally odd slot to verify unaligned 8-byte agg_slot handling
                fn_idx: 0,
            },
            MirInst::CallIndirect {
                dst: 2,
                fn_ptr_slot: 1,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::Ret { src: 2 },
        ],
    );

    for o2 in [false, true] {
        let caller_obj = emit_object(&caller, o2);
        assert!(caller_obj.regalloc.has_calls);
        // Verify `blr x9` (`0xD63F_0120`) is emitted.
        assert!(
            caller_obj
                .code
                .chunks_exact(4)
                .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xD63F_0120),
            "expected `blr x9` (0xD63F0120) in AArch64 object (o2={})",
            o2
        );

        let target_obj = emit_object(&target, o2);
        let code = link_a64_objects_for_vm(&[caller_obj, target_obj]);
        let res = Arm64VerifierVm::execute_at(&code, 0, 0, 0).expect("VM execution failed");
        assert_eq!(res, 42, "unexpected indirect call result for o2={}", o2);
    }
}

#[test]
fn test_a64_call_indirect_mixed_gp_fp_64_stack_and_sret_vm() {
    // Target takes 10 GP args (8 regs + 2 stack), 1 f64, 1 i64, and writes `sret_out[0..2]` via SRET ptr.
    // arg0..9: i32 (1..=10), arg10: f64 (3.5 -> trunc to 3), arg11: i64 (1000), arg12: sret ptr.
    let mut target_insts = Vec::new();
    for i in 0..10u8 {
        target_insts.push(MirInst::LoadParam {
            dst: i as u16,
            param_idx: i,
        });
    }
    target_insts.push(MirInst::FloatOp(MirFloatOp::LoadParam {
        dst: 10,
        param_idx: 10,
        is_f64: true,
    }));
    target_insts.push(MirInst::LoadParam64 {
        dst: 11,
        param_idx: 11,
    });
    target_insts.push(MirInst::PtrOp(MirPtrOp::LoadParamPtr {
        ptr_slot: 0,
        param_idx: 12,
    }));
    // Sum arg0..9 into vreg 20
    target_insts.push(MirInst::MoveReg { dst: 20, src: 0 });
    for i in 1..10u16 {
        target_insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 20,
            lhs: 20,
            rhs: i,
        });
    }
    // Convert f64 arg10 -> i32 into vreg 21
    target_insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
        kind: FloatCvtKind::F64ToI32,
        dst: 21,
        src: 10,
    }));
    target_insts.push(MirInst::BinOp {
        op: BinaryOp::Add,
        dst: 22,
        lhs: 20,
        rhs: 21,
    });
    // Store vreg 22 into sret_slot[0] and i64 arg11 (truncated to i32) into sret_slot[1]
    target_insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
        ptr_slot: 0,
        byte_offset: 0,
        src: 22,
        width_bytes: 4,
    }));
    target_insts.push(MirInst::IntCvt {
        dst: 23,
        src: 11,
        src_bits: 64,
        dst_bits: 32,
        signed: true,
    });
    target_insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
        ptr_slot: 0,
        byte_offset: 4,
        src: 23,
        width_bytes: 4,
    }));
    // Return i64: arg11 + 5
    target_insts.push(MirInst::LoadImm64 {
        dst: 24,
        lo: 5,
        hi: 0,
    });
    target_insts.push(MirInst::BinOp64 {
        op: BinaryOp::Add,
        dst: 25,
        lhs: 11,
        rhs: 24,
    });
    target_insts.push(MirInst::Ret { src: 25 });

    let target = make_fn("mixed_target", 2, vec![], vec![], vec![], target_insts);

    // Caller passes 1..=10, 3.5f64, 1000i64, &agg_slots[2..4] as SRET, then returns sret[0] + sret[1] + ret_i32.
    let mut pool = Vec::new();
    let mut caller_insts = Vec::new();
    for i in 0..10u16 {
        caller_insts.push(MirInst::LoadImm {
            dst: i,
            imm: (i as i32) + 1,
        });
        pool.push(CallArgEntry::new(i, 0, CallArgEntry::KIND_GP32));
    }
    caller_insts.push(MirInst::FloatOp(MirFloatOp::LoadConst {
        dst: 10,
        pool_idx: 0,
        is_f64: true,
    }));
    pool.push(CallArgEntry::new(
        10,
        CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
        CallArgEntry::KIND_F64,
    ));
    caller_insts.push(MirInst::LoadImm64 {
        dst: 11,
        lo: 1000,
        hi: 0,
    });
    pool.push(CallArgEntry::new(
        11,
        CallArgEntry::IS_WIDE64,
        CallArgEntry::KIND_GP64,
    ));
    pool.push(CallArgEntry::new(
        2,
        CallArgEntry::IS_PTR,
        CallArgEntry::KIND_PTR,
    ));

    caller_insts.push(MirInst::FnAddr {
        dst_slot: 0,
        fn_idx: 0,
    });
    caller_insts.push(MirInst::CallIndirect {
        dst: 12,
        fn_ptr_slot: 0,
        arg_start: 0,
        arg_count: 13,
        ret_flags: CallArgEntry::IS_WIDE64,
    });
    caller_insts.push(MirInst::StackLoad {
        dst: 13,
        base_slot: 2,
        index_reg: 0,
        has_index: false,
    });
    caller_insts.push(MirInst::StackLoad {
        dst: 14,
        base_slot: 3,
        index_reg: 0,
        has_index: false,
    });
    caller_insts.push(MirInst::IntCvt {
        dst: 15,
        src: 12,
        src_bits: 64,
        dst_bits: 32,
        signed: true,
    });
    caller_insts.push(MirInst::BinOp {
        op: BinaryOp::Add,
        dst: 16,
        lhs: 13,
        rhs: 14,
    });
    caller_insts.push(MirInst::BinOp {
        op: BinaryOp::Add,
        dst: 17,
        lhs: 16,
        rhs: 15,
    });
    caller_insts.push(MirInst::Ret { src: 17 });

    let caller = make_fn(
        "main",
        4,
        vec!["mixed_target".to_string()],
        pool,
        vec![3.5f64.to_bits()],
        caller_insts,
    );

    // Expected: sum(1..=10)=55 + trunc(3.5)=3 -> sret[0]=58; sret[1]=1000; ret=1005 -> total = 2063.
    for o2 in [false, true] {
        let caller_obj = emit_object(&caller, o2);
        let target_obj = emit_object(&target, o2);
        let code = link_a64_objects_for_vm(&[caller_obj, target_obj]);
        let res = Arm64VerifierVm::execute_at(&code, 0, 0, 0).expect("VM execution failed");
        assert_eq!(res, 2063, "unexpected mixed indirect call result for o2={}", o2);
    }
}

#[test]
fn test_a64_call_indirect_9_f64_args_and_f64_return_vm() {
    // Target takes 9 f64 args (`d0..d7` + stack slot 0) and returns `d0 + d8` (1.5 + 9.5 = 11.0).
    let mut target_insts = Vec::new();
    for i in 0..9u8 {
        target_insts.push(MirInst::FloatOp(MirFloatOp::LoadParam {
            dst: i as u16,
            param_idx: i,
            is_f64: true,
        }));
    }
    target_insts.push(MirInst::FloatOp(MirFloatOp::Bin {
        op: FloatBinOp::Add,
        is_f64: true,
        dst: 9,
        lhs: 0,
        rhs: 8,
    }));
    target_insts.push(MirInst::Ret { src: 9 });
    let target = make_fn("sum_f64", 0, vec![], vec![], vec![], target_insts);

    let mut consts = Vec::new();
    let mut pool = Vec::new();
    let mut caller_insts = Vec::new();
    for i in 0..9u16 {
        consts.push((1.5 + (i as f64)).to_bits());
        caller_insts.push(MirInst::FloatOp(MirFloatOp::LoadConst {
            dst: i,
            pool_idx: i as u32,
            is_f64: true,
        }));
        pool.push(CallArgEntry::new(
            i,
            CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
            CallArgEntry::KIND_F64,
        ));
    }
    caller_insts.push(MirInst::FnAddr {
        dst_slot: 0,
        fn_idx: 0,
    });
    caller_insts.push(MirInst::CallIndirect {
        dst: 9,
        fn_ptr_slot: 0,
        arg_start: 0,
        arg_count: 9,
        ret_flags: CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
    });
    caller_insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
        kind: FloatCvtKind::F64ToI32,
        dst: 10,
        src: 9,
    }));
    caller_insts.push(MirInst::Ret { src: 10 });
    let caller = make_fn(
        "main",
        2,
        vec!["sum_f64".to_string()],
        pool,
        consts,
        caller_insts,
    );

    for o2 in [false, true] {
        let caller_obj = emit_object(&caller, o2);
        let target_obj = emit_object(&target, o2);
        let code = link_a64_objects_for_vm(&[caller_obj, target_obj]);
        let res = Arm64VerifierVm::execute_at(&code, 0, 0, 0).expect("VM execution failed");
        assert_eq!(res, 11, "unexpected f64 indirect return for o2={}", o2);
    }
}
