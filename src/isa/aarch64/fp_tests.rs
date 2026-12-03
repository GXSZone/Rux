use super::*;
use crate::core::SymbolId;
use crate::mir::{FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp, MirOptStats};

fn make_fp_fn(name: &str, insts: Vec<MirInst>, float_consts: Vec<u64>) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
        agg_slots: 8,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts,
        insts,
        inline_asms: Vec::new(),
        opt_stats: MirOptStats::default(),
    }
}

fn link_a64_objects_with_rodata(objs: &[ObjectCode]) -> Vec<u8> {
    let mut offsets = HashMap::new();
    let mut image = Vec::new();
    for obj in objs {
        offsets.insert(obj.symbol_name.clone(), image.len());
        image.extend_from_slice(&obj.code);
    }
    while image.len() % 8 != 0 {
        image.push(0);
    }
    let mut float_pool: HashMap<(u64, bool), usize> = HashMap::new();
    for obj in objs {
        for r in &obj.relocs {
            if let RelocTarget::FloatConst { bits, is_f64 } = r.target {
                float_pool.entry((bits, is_f64)).or_insert_with(|| {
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
    for obj in objs {
        let base = offsets[&obj.symbol_name];
        for r in &obj.relocs {
            match &r.target {
                RelocTarget::UserFn(callee) => {
                    let call_pos = base + r.call_offset;
                    let delta = (offsets[callee] as isize - call_pos as isize) as i32;
                    image[call_pos..call_pos + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                RelocTarget::FloatConst { bits, is_f64 } => {
                    let adr_pos = base + r.addr_load_offset.unwrap_or(r.call_offset);
                    let target_off = float_pool[&(*bits, *is_f64)];
                    let orig = u32::from_le_bytes([
                        image[adr_pos],
                        image[adr_pos + 1],
                        image[adr_pos + 2],
                        image[adr_pos + 3],
                    ]);
                    let rd = orig & 0x1F;
                    let delta = (target_off as i64 - adr_pos as i64) as i32 as u32;
                    let patched =
                        0x1000_0000 | ((delta & 3) << 29) | (((delta >> 2) & 0x7FFFF) << 5) | rd;
                    image[adr_pos..adr_pos + 4].copy_from_slice(&patched.to_le_bytes());
                }
                _ => {}
            }
        }
    }
    image
}

#[test]
fn test_a64_o0_plan_fp_vregs_and_print_has_calls() {
    let f = make_fp_fn(
        "fp_o0",
        vec![
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 1,
                is_f64: true,
                newline: true,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Ret { src: 0 },
        ],
        vec![1.5_f64.to_bits()],
    );
    let plan = build_o0_plan(&f.insts);
    assert!(plan.has_calls);
    assert_eq!(plan.vreg_float_kind(1), Some(true));
    assert_eq!(plan.vreg_float_kind(0), None);
    assert_eq!(plan.fp_spill_slots, 1);
    assert_eq!(plan.fp_loc_of(1), RegLocation::Spill(0));
}

#[test]
fn test_a64_fp_arith_rem_neg_cmp_nan_safe_in_verifier_vm() {
    let f = make_fp_fn(
        "entry",
        vec![
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }), // 7.5
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 1,
                is_f64: true,
            }), // 2.0
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 3,
                pool_idx: 2,
                is_f64: true,
            }), // Inf
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 4,
                pool_idx: 3,
                is_f64: true,
            }), // NaN
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 5,
                pool_idx: 4,
                is_f64: true,
            }), // 0.0
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 6,
                pool_idx: 5,
                is_f64: true,
            }), // 3.5
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Rem,
                is_f64: true,
                dst: 7,
                lhs: 1,
                rhs: 2,
            }), // 1.5
            MirInst::FloatOp(MirFloatOp::Neg {
                is_f64: true,
                dst: 8,
                src: 1,
            }), // -7.5
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Rem,
                is_f64: true,
                dst: 9,
                lhs: 8,
                rhs: 2,
            }), // -1.5
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Rem,
                is_f64: true,
                dst: 10,
                lhs: 6,
                rhs: 3,
            }), // 3.5 % Inf = 3.5
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Rem,
                is_f64: true,
                dst: 11,
                lhs: 3,
                rhs: 2,
            }), // Inf % 2.0 = NaN
            MirInst::FloatOp(MirFloatOp::Neg {
                is_f64: true,
                dst: 12,
                src: 5,
            }), // -0.0
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 13,
                lhs: 7,
                rhs: 5,
            }),
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Eq,
                is_f64: true,
                dst: 20,
                lhs: 13,
                rhs: 7,
            }), // 1
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Eq,
                is_f64: true,
                dst: 21,
                lhs: 4,
                rhs: 4,
            }), // 0
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Lt,
                is_f64: true,
                dst: 22,
                lhs: 4,
                rhs: 2,
            }), // 0
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Le,
                is_f64: true,
                dst: 23,
                lhs: 4,
                rhs: 2,
            }), // 0
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Gt,
                is_f64: true,
                dst: 24,
                lhs: 4,
                rhs: 2,
            }), // 0
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Ge,
                is_f64: true,
                dst: 25,
                lhs: 4,
                rhs: 2,
            }), // 0
            MirInst::FloatOp(MirFloatOp::Cmp {
                op: FloatCmpOp::Ne,
                is_f64: true,
                dst: 26,
                lhs: 11,
                rhs: 2,
            }), // 1
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Mul,
                is_f64: true,
                dst: 14,
                lhs: 9,
                rhs: 2,
            }), // -3.0
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 15,
                lhs: 10,
                rhs: 14,
            }), // 0.5
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 16,
                lhs: 15,
                rhs: 7,
            }), // 2.0
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 27,
                src: 16,
            }), // 2
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToF32,
                dst: 17,
                src: 12,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToBits,
                dst: 28,
                src: 17,
            }), // 0x80000000
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 29,
                lhs: 20,
                rhs: 26,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 30,
                lhs: 29,
                rhs: 27,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 31,
                lhs: 21,
                rhs: 22,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 32,
                lhs: 23,
                rhs: 24,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 33,
                lhs: 31,
                rhs: 32,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 34,
                lhs: 33,
                rhs: 25,
            },
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 35,
                lhs: 30,
                rhs: 34,
            },
            MirInst::LoadImm {
                dst: 36,
                imm: i32::MIN,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 37,
                lhs: 28,
                rhs: 36,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 38,
                lhs: 35,
                rhs: 37,
            },
            MirInst::Ret { src: 38 },
        ],
        vec![
            7.5_f64.to_bits(),
            2.0_f64.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NAN.to_bits(),
            0.0_f64.to_bits(),
            3.5_f64.to_bits(),
        ],
    );

    let obj = emit_object(&f, false);
    let img = link_a64_objects_with_rodata(&[obj]);
    let res = Arm64VerifierVm::execute_at(&img, 0, 0, 0).unwrap();
    assert_eq!(res, 5);
}

#[test]
fn test_a64_saturating_cvt_and_stack_slots_in_verifier_vm() {
    let f = make_fp_fn(
        "entry",
        vec![
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }), // NaN
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 1,
                is_f64: true,
            }), // +Inf
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 3,
                pool_idx: 2,
                is_f64: true,
            }), // -Inf
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 10,
                src: 1,
            }), // 0
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 11,
                src: 2,
            }), // i32::MAX
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 12,
                src: 3,
            }), // i32::MIN
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToU32,
                dst: 13,
                src: 3,
            }), // 0
            MirInst::LoadImm { dst: 14, imm: 42 },
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::I32ToF32,
                dst: 4,
                src: 14,
            }),
            MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 4,
                is_f64: false,
            }),
            MirInst::LoadImm { dst: 15, imm: 1 },
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::I32ToF64,
                dst: 5,
                src: 14,
            }),
            MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot: 0,
                index_reg: 15,
                has_index: true,
                src: 5,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::StackLoad {
                dst: 6,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                is_f64: false,
            }),
            MirInst::FloatOp(MirFloatOp::StackLoad {
                dst: 7,
                base_slot: 0,
                index_reg: 15,
                has_index: true,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToF64,
                dst: 8,
                src: 6,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 9,
                lhs: 8,
                rhs: 7,
            }), // 84.0
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 16,
                src: 9,
            }), // 84
            // Check 10==0, 11==i32::MAX, 12==i32::MIN, 13==0
            MirInst::LoadImm {
                dst: 17,
                imm: i32::MAX,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 18,
                lhs: 11,
                rhs: 17,
            },
            MirInst::LoadImm {
                dst: 19,
                imm: i32::MIN,
            },
            MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: 20,
                lhs: 12,
                rhs: 19,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 21,
                lhs: 16,
                rhs: 18,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 22,
                lhs: 21,
                rhs: 20,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 23,
                lhs: 22,
                rhs: 10,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 24,
                lhs: 23,
                rhs: 13,
            },
            MirInst::Ret { src: 24 },
        ],
        vec![
            f64::NAN.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
        ],
    );

    let obj = emit_object(&f, false);
    let img = link_a64_objects_with_rodata(&[obj]);
    let res = Arm64VerifierVm::execute_at(&img, 0, 0, 0).unwrap();
    assert_eq!(res, 86);
}

#[test]
fn test_a64_mixed_gp_fp_11_args_and_d8_callee_save_in_verifier_vm() {
    // Caller calls `mixed_fn(i0, f0..f8, i1)` -> 2 GP args + 9 FP args (d0..d7 + 1 stack FP arg),
    // returning f64 in d0. Verifies independent fp_rank and stack FP parameter passing + d8..d15 save.
    let mut callee = make_fp_fn(
        "mixed_fn",
        vec![
            MirInst::LoadParam {
                dst: 0,
                param_idx: 0,
            }, // gp_rank 0 -> w0
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 10,
                param_idx: 1,
                is_f64: true,
            }), // fp_rank 0 -> d0
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 17,
                param_idx: 2,
                is_f64: true,
            }), // fp_rank 1 -> d1
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 17,
                param_idx: 3,
                is_f64: true,
            }), // fp_rank 2 -> d2
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 17,
                param_idx: 4,
                is_f64: true,
            }), // fp_rank 3 -> d3
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 17,
                param_idx: 5,
                is_f64: true,
            }), // fp_rank 4 -> d4
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 17,
                param_idx: 6,
                is_f64: true,
            }), // fp_rank 5 -> d5
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 17,
                param_idx: 7,
                is_f64: true,
            }), // fp_rank 6 -> d6
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 11,
                param_idx: 8,
                is_f64: true,
            }), // fp_rank 7 -> d7
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 12,
                param_idx: 9,
                is_f64: true,
            }), // fp_rank 8 -> stack_slot 0
            MirInst::LoadParam {
                dst: 1,
                param_idx: 10,
            }, // gp_rank 1 -> w1 (NOT stack!)
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::I32ToF64,
                dst: 13,
                src: 2,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 14,
                lhs: 10,
                rhs: 11,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 15,
                lhs: 14,
                rhs: 12,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 16,
                lhs: 15,
                rhs: 13,
            }),
            MirInst::Ret { src: 16 },
        ],
        vec![],
    );
    callee.agg_slots = 0;

    // Give callee an O2 plan using physical d8 (pool idx 0) to verify d8 save/restore in prologue/epilogue.
    let mut callee_plan = build_o0_plan(&callee.insts);
    callee_plan.fp_locations.insert(10, RegLocation::Phys(0)); // d8
    callee_plan.used_fp_pool_indices = vec![0];

    let caller = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "entry".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: vec!["mixed_fn".to_string()],
        float_consts: vec![1.5_f64.to_bits(), 2.5_f64.to_bits(), 3.0_f64.to_bits()],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 0,
                is_f64: true,
            }), // 1.5
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 3,
                pool_idx: 1,
                is_f64: true,
            }), // 2.5
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 4,
                pool_idx: 2,
                is_f64: true,
            }), // 3.0
            MirInst::Call {
                dst: 5,
                callee_idx: 0,
                args: [0, 2, 3, 3, 3, 3, 3, 3, 3, 4, 1, 0, 0, 0, 0, 0],
                arg_count: 11,
                ptr_arg_mask: 0,
                deref_arg_mask: 0,
            },
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 6,
                src: 5,
            }),
            MirInst::Ret { src: 6 },
        ],
        inline_asms: Vec::new(),
        opt_stats: MirOptStats::default(),
    };

    let mut caller_plan = build_o0_plan(&caller.insts);
    caller_plan.fp_locations.insert(2, RegLocation::Phys(0)); // d8
    caller_plan.used_fp_pool_indices = vec![0];

    let obj_caller = emit_object_with_plan(&caller, true, caller_plan);
    let obj_callee = emit_object_with_plan(&callee, true, callee_plan);
    // Verify callee prologue emits `STR D8, [SP, ...]` (`0xFD00_... | 8`).
    assert!(obj_callee
        .code
        .chunks_exact(4)
        .any(|w| (u32::from_le_bytes([w[0], w[1], w[2], w[3]]) & 0xFFC0_03FF) == 0xFD00_03E8));

    let img = link_a64_objects_with_rodata(&[obj_caller, obj_callee]);
    let res = Arm64VerifierVm::execute_at(&img, 0, 0, 0).unwrap();
    // 1.5 + 2.5 + 3.0 + (10 + 20) = 37
    assert_eq!(res, 37);
}

#[test]
fn test_a64_load_store_float_from_ptr_in_verifier_vm() {
    // Store f64(3.5) at ptr + 3 (unaligned packed!) and f32(2.5) at ptr + 11,
    // reload via LoadFloatFromPtr, convert f32 -> f64, add, and return integer sum * 10 = 60.
    let mf = MirFunction {
        name_sym: SymbolId(121),
        symbol_name: "float_ptr_exec".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: vec![
            3.5_f64.to_bits(),
            2.5_f32.to_bits() as u64,
            10.0_f64.to_bits(),
        ],
        insts: vec![
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 4,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 0,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 1,
                is_f64: false,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 2,
                is_f64: true,
            }),
            MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot: 4,
                byte_offset: 3,
                src: 0,
                is_f64: true,
            }),
            MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot: 4,
                byte_offset: 11,
                src: 1,
                is_f64: false,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
                dst: 3,
                ptr_slot: 4,
                byte_offset: 3,
                is_f64: true,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
                dst: 4,
                ptr_slot: 4,
                byte_offset: 11,
                is_f64: false,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToF64,
                dst: 5,
                src: 4,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst: 6,
                lhs: 3,
                rhs: 5,
            }),
            MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Mul,
                is_f64: true,
                dst: 7,
                lhs: 6,
                rhs: 2,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI32,
                dst: 8,
                src: 7,
            }),
            MirInst::Ret { src: 8 },
        ],
        inline_asms: Vec::new(),
        opt_stats: MirOptStats::default(),
    };

    let obj_o0 = emit_object(&mf, false);
    let img_o0 = link_a64_objects_with_rodata(&[obj_o0]);
    let ret_o0 = Arm64VerifierVm::execute_at(&img_o0, 0, 0, 0).expect("VM failed");
    assert_eq!(ret_o0, 60, "o2=false");

    let mut o2_plan = build_o0_plan(&mf.insts);
    for (idx, v) in [0u16, 1, 2, 3, 4, 5, 6, 7].iter().enumerate() {
        let p = idx as u8;
        o2_plan.fp_locations.insert(*v, RegLocation::Phys(p));
        o2_plan.used_fp_pool_indices.push(p);
    }
    o2_plan.locations.insert(8, RegLocation::Phys(0));
    o2_plan.used_pool_indices.push(0);
    let obj_o2 = emit_object_with_plan(&mf, true, o2_plan);
    let img_o2 = link_a64_objects_with_rodata(&[obj_o2]);
    let ret_o2 = Arm64VerifierVm::execute_at(&img_o2, 0, 0, 0).expect("VM failed");
    assert_eq!(ret_o2, 60, "o2=true");
}
