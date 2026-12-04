use super::super::*;
use super::make_test_fn;
use crate::core::SymbolId;
use crate::mir::MirOptStats;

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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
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
