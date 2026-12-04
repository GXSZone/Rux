use super::*;
use crate::core::c_abi::{classify_c_abi, CFieldDesc, CFieldKind, CTypeLayout};
use crate::core::ext_meta::ExternAbi;
use crate::core::SymbolId;
use crate::isa::aarch64::{emit_object_with_c_abi, Arm64VerifierVm};
use crate::isa::{CAbiEmitContext, ObjectCode};
use crate::mir::{FloatCvtKind, MirExternImport, MirFloatOp, MirOptStats};

fn make_c_fn(
    name: &str,
    agg_slots: usize,
    call_args_pool: Vec<CallArgEntry>,
    float_consts: Vec<u64>,
    c_abi_sig_idx: Option<u32>,
    insts: Vec<MirInst>,
) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
        agg_slots,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts,
        inline_asms: Vec::new(),
        call_args_pool,
        ptr_offsets: Vec::new(),
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx,
        export_symbol: None,
        c_call_metas: Vec::new(), debug_meta: None,
    }
}

fn c_sig_arg_entry(sig_idx: u32) -> CallArgEntry {
    CallArgEntry::new(
        (sig_idx & 0xFFFF) as u16,
        ((sig_idx >> 16) & 0xFF) as u8,
        CallArgEntry::KIND_C_ABI_SIG,
    )
}

fn link_c_abi_objects_for_vm(objs: &[ObjectCode], ext_targets: &[&str]) -> Vec<u8> {
    let mut offsets = std::collections::HashMap::new();
    let mut image = Vec::new();
    for obj in objs {
        while image.len() % 4 != 0 {
            image.push(0);
        }
        offsets.insert(obj.symbol_name.clone(), image.len());
        image.extend_from_slice(&obj.code);
    }

    let mut float_offs = std::collections::HashMap::new();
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
        while base % 4 != 0 {
            base += 1;
        }
        for reloc in &obj.relocs {
            match &reloc.target {
                RelocTarget::UserFn(name) => {
                    let site = base + reloc.call_offset;
                    let delta = (offsets[name] as isize - site as isize) as i32;
                    image[site..site + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                RelocTarget::UserFnAddr { fn_name } => {
                    let pos = base + reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    let orig = u32::from_le_bytes(image[pos..pos + 4].try_into().unwrap());
                    let rd = (orig & 0x1F) as u8;
                    let delta = (offsets[fn_name] as isize - pos as isize) as i32;
                    image[pos..pos + 4]
                        .copy_from_slice(&super::super::enc::enc_adr_x(rd, delta).to_le_bytes());
                }
                RelocTarget::DynImport { group_idx, sym_idx } => {
                    assert_eq!(*group_idx, u16::MAX);
                    let target_name = ext_targets[*sym_idx as usize];
                    let site = base + reloc.call_offset;
                    let delta = (offsets[target_name] as isize - site as isize) as i32;
                    image[site..site + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                RelocTarget::FloatConst { bits, is_f64 } => {
                    let pos = base + reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    let orig = u32::from_le_bytes(image[pos..pos + 4].try_into().unwrap());
                    let rd = (orig & 0x1F) as u8;
                    let delta = (float_offs[&(*bits, *is_f64)] as isize - pos as isize) as i32;
                    image[pos..pos + 4]
                        .copy_from_slice(&super::super::enc::enc_adr_x(rd, delta).to_le_bytes());
                }
                _ => {}
            }
        }
        base += obj.code.len();
    }
    image
}

#[test]
fn test_aapcs64_planner_hfa_pairgp_sret_and_darwin_vs_linux_stack() {
    let hfa3_f64 = CTypeLayout::aggregate(
        24,
        8,
        &[
            CFieldDesc {
                offset: 0,
                size: 8,
                kind: CFieldKind::F64,
            },
            CFieldDesc {
                offset: 8,
                size: 8,
                kind: CFieldKind::F64,
            },
            CFieldDesc {
                offset: 16,
                size: 8,
                kind: CFieldKind::F64,
            },
        ],
    );
    let hfa3_f32 = CTypeLayout::aggregate(
        12,
        4,
        &[
            CFieldDesc {
                offset: 0,
                size: 4,
                kind: CFieldKind::F32,
            },
            CFieldDesc {
                offset: 4,
                size: 4,
                kind: CFieldKind::F32,
            },
            CFieldDesc {
                offset: 8,
                size: 4,
                kind: CFieldKind::F32,
            },
        ],
    );
    let pair16 = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc {
                offset: 0,
                size: 8,
                kind: CFieldKind::Int,
            },
            CFieldDesc {
                offset: 8,
                size: 8,
                kind: CFieldKind::Int,
            },
        ],
    );
    let big24 = CTypeLayout::aggregate(
        24,
        8,
        &[
            CFieldDesc {
                offset: 0,
                size: 8,
                kind: CFieldKind::Int,
            },
            CFieldDesc {
                offset: 8,
                size: 8,
                kind: CFieldKind::Int,
            },
            CFieldDesc {
                offset: 16,
                size: 8,
                kind: CFieldKind::Int,
            },
        ],
    );

    // 7 GP ints (x0..x6), then 16B aggregate (only x7 left -> spills to stack, no backfill!),
    // then i32 (goes to stack, NOT x7), then 24B aggregate (ByValPtrStack because gp_idx == 8).
    // FP: 6 f64s (d0..d5), then HFA(3*f64) (insufficient v regs -> HfaStack, no backfill!),
    // then f32 (goes to stack, NOT d6). Return: 24B IndirectSret in x8 (consumes 0 GP regs).
    let mut params = vec![CTypeLayout::scalar_int(8, 8); 7];
    params.push(pair16);
    params.push(CTypeLayout::scalar_int(4, 4));
    params.push(big24);
    for _ in 0..6 {
        params.push(CTypeLayout::scalar_fp(true));
    }
    params.push(hfa3_f64);
    params.push(CTypeLayout::scalar_fp(false));
    params.push(hfa3_f32);

    let linux_sig = classify_c_abi(ExternAbi::C, TargetTriple::AArch64Linux, &params, big24, false);
    assert!(linux_sig.has_sret());
    let linux_locs = plan_aapcs64_params(&linux_sig, TargetTriple::AArch64Linux);
    assert_eq!(linux_locs[0], Aapcs64ArgLoc::DirectGp { reg: 0, bytes: 8 });
    assert_eq!(linux_locs[6], Aapcs64ArgLoc::DirectGp { reg: 6, bytes: 8 });
    // 16B struct spilled to stack at offset 0 (does NOT use x7).
    assert_eq!(
        linux_locs[7],
        Aapcs64ArgLoc::StackBytes {
            stack_off: 0,
            size: 16
        }
    );
    // Subsequent i32 must also go to stack at offset 16 (not x7).
    assert_eq!(
        linux_locs[8],
        Aapcs64ArgLoc::StackBytes {
            stack_off: 16,
            size: 4
        }
    );
    // >16B struct passes pointer on stack at offset 24.
    assert_eq!(
        linux_locs[9],
        Aapcs64ArgLoc::ByValPtrStack {
            stack_off: 24,
            size: 24,
            align: 8
        }
    );
    assert_eq!(
        linux_locs[15],
        Aapcs64ArgLoc::DirectFp {
            reg: 5,
            is_f64: true
        }
    );
    // HFA(3*f64) spills to stack at offset 32 (v6..v7 only 2 regs < 3).
    assert_eq!(
        linux_locs[16],
        Aapcs64ArgLoc::HfaStack {
            stack_off: 32,
            is_f64: true,
            count: 3
        }
    );
    // Subsequent f32 must go to stack at offset 56 (not d6!).
    assert_eq!(
        linux_locs[17],
        Aapcs64ArgLoc::StackBytes {
            stack_off: 56,
            size: 4
        }
    );
    assert_eq!(
        linux_locs[18],
        Aapcs64ArgLoc::HfaStack {
            stack_off: 64,
            is_f64: false,
            count: 3
        }
    );

    // Darwin tight stack packing for <8B args: 8 GP regs + (u8, u8, u16, u32, u8) + HFA(3*f32)
    let mut dparams = vec![CTypeLayout::scalar_int(8, 8); 8];
    dparams.push(CTypeLayout::scalar_int(1, 1));
    dparams.push(CTypeLayout::scalar_int(1, 1));
    dparams.push(CTypeLayout::scalar_int(2, 2));
    dparams.push(CTypeLayout::scalar_int(4, 4));
    dparams.push(CTypeLayout::scalar_int(1, 1));
    for _ in 0..6 {
        dparams.push(CTypeLayout::scalar_fp(true));
    }
    dparams.push(hfa3_f32);

    let darwin_sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::AArch64MacOS,
        &dparams,
        CTypeLayout::void(),
        false,
    );
    let dummy_args = vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32); dparams.len()];
    let empty_plan = RegAllocPlan::default();
    let darwin_call = plan_aapcs64_call(&darwin_sig, TargetTriple::AArch64MacOS, &dummy_args, &empty_plan);
    let linux_call = plan_aapcs64_call(&darwin_sig, TargetTriple::AArch64Linux, &dummy_args, &empty_plan);

    assert_eq!(
        darwin_call.arg_locs[8..13],
        [
            Aapcs64ArgLoc::StackBytes { stack_off: 0, size: 1 },
            Aapcs64ArgLoc::StackBytes { stack_off: 1, size: 1 },
            Aapcs64ArgLoc::StackBytes { stack_off: 2, size: 2 },
            Aapcs64ArgLoc::StackBytes { stack_off: 4, size: 4 },
            Aapcs64ArgLoc::StackBytes { stack_off: 8, size: 1 },
        ]
    );
    // HFA(3*f32) at index 19 aligns to 4 (offset 12) and uses 12 bytes -> total 24 bytes.
    assert_eq!(
        darwin_call.arg_locs[19],
        Aapcs64ArgLoc::HfaStack {
            stack_off: 12,
            is_f64: false,
            count: 3
        }
    );
    assert_eq!(darwin_call.total_stack_bytes, 24);
    assert_eq!(linux_call.total_stack_bytes, 56);
}

#[test]
fn test_aapcs64_variadic_darwin_stack_vs_linux_regs() {
    let sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::AArch64MacOS,
        &[CTypeLayout::scalar_int(8, 8)],
        CTypeLayout::scalar_int(4, 4),
        true,
    );
    let args = [
        CallArgEntry::new(0, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
        CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
        CallArgEntry::new(2, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
    ];
    let plan = RegAllocPlan::default();

    let darwin = plan_aapcs64_call(&sig, TargetTriple::AArch64MacOS, &args, &plan);
    assert_eq!(darwin.arg_locs[0], Aapcs64ArgLoc::DirectGp { reg: 0, bytes: 8 });
    assert_eq!(darwin.arg_locs[1], Aapcs64ArgLoc::StackBytes { stack_off: 0, size: 8 });
    assert_eq!(darwin.arg_locs[2], Aapcs64ArgLoc::StackBytes { stack_off: 8, size: 8 });
    assert_eq!(darwin.total_stack_bytes, 16);

    let linux = plan_aapcs64_call(&sig, TargetTriple::AArch64Linux, &args, &plan);
    assert_eq!(linux.arg_locs[0], Aapcs64ArgLoc::DirectGp { reg: 0, bytes: 8 });
    assert_eq!(linux.arg_locs[1], Aapcs64ArgLoc::DirectGp { reg: 1, bytes: 4 });
    assert_eq!(linux.arg_locs[2], Aapcs64ArgLoc::DirectFp { reg: 0, is_f64: true });
    assert_eq!(linux.total_stack_bytes, 0);
}

#[test]
fn test_a64_c_abi_hfa_reg_and_stack_spill_with_hfa_return_vm() {
    let hfa2_f64 = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::F64 },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::F64 },
        ],
    );
    let hfa3_f64 = CTypeLayout::aggregate(
        24,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::F64 },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::F64 },
            CFieldDesc { offset: 16, size: 8, kind: CFieldKind::F64 },
        ],
    );
    // Signature: (f64*6, HFA(3*f64) [spills to stack], f64 [also spills!], HFA(2*f64) [spills!]) -> HFA(2*f64)
    let mut params = vec![CTypeLayout::scalar_fp(true); 6];
    params.push(hfa3_f64);
    params.push(CTypeLayout::scalar_fp(true));
    params.push(hfa2_f64);
    let sig = classify_c_abi(ExternAbi::C, TargetTriple::AArch64Linux, &params, hfa2_f64, false);

    // Callee reads hfa3 (param 6, stack), f64 (param 7, stack), hfa2 (param 8, stack) and returns HFA(2*f64).
    let callee = make_c_fn(
        "hfa_callee",
        24,
        vec![],
        vec![],
        Some(0),
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 0, param_idx: 6 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 2, ptr_slot: 0, slot_count: 6 }),
            MirInst::FloatOp(MirFloatOp::LoadParam { dst: 0, param_idx: 7, is_f64: true }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 8, param_idx: 8 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 10, ptr_slot: 8, slot_count: 4 }),
            // Load hfa3[0] (slot 2) + hfa3[2] (slot 6) + param 7 + hfa2[1] (slot 12)
            MirInst::FloatOp(MirFloatOp::StackLoad { dst: 1, base_slot: 2, index_reg: 0, has_index: false, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackLoad { dst: 2, base_slot: 6, index_reg: 0, has_index: false, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackLoad { dst: 3, base_slot: 12, index_reg: 0, has_index: false, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::Bin { op: crate::mir::FloatBinOp::Add, is_f64: true, dst: 4, lhs: 1, rhs: 2 }),
            MirInst::FloatOp(MirFloatOp::Bin { op: crate::mir::FloatBinOp::Add, is_f64: true, dst: 5, lhs: 0, rhs: 3 }),
            // Write into ret_buf via LoadParamPtr(param_idx = 9)
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 14, index_reg: 0, has_index: false, src: 4, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 16, index_reg: 0, has_index: false, src: 5, is_f64: true }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 18, param_idx: 9 }),
            MirInst::PtrOp(MirPtrOp::CopyToPtr { ptr_slot: 18, src_slot: 14, slot_count: 4 }),
            MirInst::LoadImm { dst: 6, imm: 0 },
            MirInst::Ret { src: 6 },
        ],
    );

    let float_pool = vec![
        1.0f64.to_bits(),  // 0
        10.0f64.to_bits(), // 1
        20.0f64.to_bits(), // 2
        30.0f64.to_bits(), // 3
        40.0f64.to_bits(), // 4
        50.0f64.to_bits(), // 5
    ];
    let mut call_args = Vec::new();
    for v in 0..6u16 {
        call_args.push(CallArgEntry::new(v, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64));
    }
    call_args.push(CallArgEntry::new(2, 0, CallArgEntry::KIND_C_BYVAL_COPY)); // hfa3 at agg_slot 2
    call_args.push(CallArgEntry::new(6, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64));
    call_args.push(CallArgEntry::new(8, 0, CallArgEntry::KIND_C_BYVAL_COPY)); // hfa2 at agg_slot 8
    call_args.push(c_sig_arg_entry(0));

    let caller = make_c_fn(
        "main",
        20,
        call_args,
        float_pool,
        None,
        vec![
            MirInst::FnAddr { dst_slot: 0, fn_idx: 0 },
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 0, pool_idx: 0, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 1, pool_idx: 1, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 2, pool_idx: 2, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 3, pool_idx: 3, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 4, pool_idx: 4, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 5, pool_idx: 5, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::LoadConst { dst: 6, pool_idx: 4, is_f64: true }), // 40.0
            // hfa3 at slots 2..8 = (10.0, 20.0, 30.0)
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 2, index_reg: 0, has_index: false, src: 1, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 4, index_reg: 0, has_index: false, src: 2, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 6, index_reg: 0, has_index: false, src: 3, is_f64: true }),
            // hfa2 at slots 8..12 = (1.0, 50.0)
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 8, index_reg: 0, has_index: false, src: 0, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 10, index_reg: 0, has_index: false, src: 5, is_f64: true }),
            MirInst::CallIndirect {
                dst: 12,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 10,
                ret_flags: CallArgEntry::IS_PTR,
            },
            // Returned HFA(2*f64) in slots 12..16 = (10+30=40, 40+50=90) -> sum = 130
            MirInst::FloatOp(MirFloatOp::StackLoad { dst: 7, base_slot: 12, index_reg: 0, has_index: false, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::StackLoad { dst: 8, base_slot: 14, index_reg: 0, has_index: false, is_f64: true }),
            MirInst::FloatOp(MirFloatOp::Bin { op: crate::mir::FloatBinOp::Add, is_f64: true, dst: 9, lhs: 7, rhs: 8 }),
            MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI32, dst: 10, src: 9 }),
            MirInst::Ret { src: 10 },
        ],
    );
    let mut caller_with_callee = caller;
    caller_with_callee.callees = vec!["hfa_callee".to_string()];

    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[],
    };
    for o2 in [false, true] {
        let obj_caller = emit_object_with_c_abi(&caller_with_callee, TargetTriple::AArch64Linux, o2, ctx);
        let obj_callee = emit_object_with_c_abi(&callee, TargetTriple::AArch64Linux, o2, ctx);
        let image = link_c_abi_objects_for_vm(&[obj_caller, obj_callee], &[]);
        let exit = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("VM execution failed");
        assert_eq!(exit, 130, "HFA spill + return mismatch (o2={o2})");
    }
}

#[test]
fn test_a64_c_abi_call_extern_pairgp_byval_and_sret_x8_vm() {
    let pair12 = CTypeLayout::aggregate(
        12,
        4,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 4, kind: CFieldKind::Int },
        ],
    );
    let big24 = CTypeLayout::aggregate(
        24,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 16, size: 8, kind: CFieldKind::Int },
        ],
    );
    let sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::AArch64Linux,
        &[pair12, big24, CTypeLayout::scalar_int(4, 4)],
        big24,
        false,
    );
    assert!(sig.has_sret());

    // Callee (`c_abi_sig_idx = Some(0)`):
    //   param 0: PairGp in x0, x1
    //   param 1: ByValPtrGp in x2 (points to 24B copy)
    //   param 2: DirectGp in x3 (proving sret in x8 did NOT consume x0..x7!)
    //   return: IndirectSret in x8 (`LoadParamPtr(param_idx = 3)`).
    let callee = make_c_fn(
        "ext_pair_sret",
        24,
        vec![],
        vec![],
        Some(0),
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 0, param_idx: 0 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 2, ptr_slot: 0, slot_count: 3 }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 6, param_idx: 1 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 8, ptr_slot: 6, slot_count: 6 }),
            MirInst::LoadParam { dst: 0, param_idx: 2 },
            MirInst::StackLoad64 { dst: 1, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 2, base_slot: 4, index_reg: 0, has_index: false },
            MirInst::StackLoad64 { dst: 3, base_slot: 12, index_reg: 0, has_index: false },
            // out[0] = p0.a + p2, out[1] = p0.b, out[2] = p1.c
            MirInst::BinOp64 { op: crate::core::BinaryOp::Add, dst: 4, lhs: 1, rhs: 0 },
            MirInst::StackStore64 { base_slot: 14, index_reg: 0, has_index: false, src: 4 },
            MirInst::StackStore64 { base_slot: 16, index_reg: 0, has_index: false, src: 2 },
            MirInst::StackStore64 { base_slot: 18, index_reg: 0, has_index: false, src: 3 },
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 20, param_idx: 3 }),
            MirInst::PtrOp(MirPtrOp::CopyToPtr { ptr_slot: 20, src_slot: 14, slot_count: 6 }),
            MirInst::LoadImm { dst: 5, imm: 0 },
            MirInst::Ret { src: 5 },
        ],
    );

    let call_args = vec![
        CallArgEntry::new(0, 0, CallArgEntry::KIND_C_SRET),
        CallArgEntry::new(6, 0, CallArgEntry::KIND_C_BYVAL_COPY),
        CallArgEntry::new(10, 0, CallArgEntry::KIND_C_BYVAL_COPY),
        CallArgEntry::new(3, 0, CallArgEntry::KIND_GP32),
    ];
    let caller = make_c_fn(
        "main",
        20,
        call_args,
        vec![],
        None,
        vec![
            // pair12 at slots 6..9: (100_i64, 22_i32)
            MirInst::LoadImm64 { dst: 0, lo: 100, hi: 0 },
            MirInst::StackStore64 { base_slot: 6, index_reg: 0, has_index: false, src: 0 },
            MirInst::LoadImm { dst: 1, imm: 22 },
            MirInst::StackStore { base_slot: 8, index_reg: 0, has_index: false, src: 1 },
            // big24 at slots 10..16: (_, _, 33_i64)
            MirInst::LoadImm64 { dst: 2, lo: 33, hi: 0 },
            MirInst::StackStore64 { base_slot: 14, index_reg: 0, has_index: false, src: 2 },
            // scalar arg = 5
            MirInst::LoadImm { dst: 3, imm: 5 },
            MirInst::CallExtern {
                dst: 0,
                ext_idx: 0,
                arg_start: 0,
                arg_count: 4,
                ret_flags: CallArgEntry::IS_PTR,
            },
            // Read sret buffer at slots 0..6: 105 + 22 + 33 = 160
            MirInst::StackLoad { dst: 4, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 5, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 6, base_slot: 4, index_reg: 0, has_index: false },
            MirInst::BinOp { op: crate::core::BinaryOp::Add, dst: 7, lhs: 4, rhs: 5 },
            MirInst::BinOp { op: crate::core::BinaryOp::Add, dst: 8, lhs: 7, rhs: 6 },
            MirInst::Ret { src: 8 },
        ],
    );

    let ext = MirExternImport {
        link_name: "ext_pair_sret".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: false,
    };
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[ext],
    };

    for o2 in [false, true] {
        let obj_caller = emit_object_with_c_abi(&caller, TargetTriple::AArch64Linux, o2, ctx);
        assert!(obj_caller.relocs.iter().any(|r| {
            matches!(
                r.target,
                RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: 0
                }
            )
        }));
        let obj_callee = emit_object_with_c_abi(&callee, TargetTriple::AArch64Linux, o2, ctx);
        let image = link_c_abi_objects_for_vm(&[obj_caller, obj_callee], &["ext_pair_sret"]);
        let exit = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("VM execution failed");
        assert_eq!(exit, 160, "CallExtern PairGp + ByVal + sret x8 mismatch (o2={o2})");
    }
}

#[test]
fn test_a64_darwin_vs_linux_stack_packing_execution_vm() {
    // 8 GP args (x0..x7) + 4 stack args: (u8, u8, u16, u32)
    let mut params = vec![CTypeLayout::scalar_int(8, 8); 8];
    params.push(CTypeLayout::scalar_int(1, 1));
    params.push(CTypeLayout::scalar_int(1, 1));
    params.push(CTypeLayout::scalar_int(2, 2));
    params.push(CTypeLayout::scalar_int(4, 4));

    for target in [TargetTriple::AArch64MacOS, TargetTriple::AArch64Linux] {
        let sig = classify_c_abi(ExternAbi::C, target, &params, CTypeLayout::scalar_int(4, 4), false);

        let mut callee_insts = Vec::new();
        for p in 0..8u8 {
            callee_insts.push(MirInst::LoadParam { dst: p as u16, param_idx: p });
        }
        callee_insts.push(MirInst::LoadParam { dst: 8, param_idx: 8 });
        callee_insts.push(MirInst::LoadParam { dst: 9, param_idx: 9 });
        callee_insts.push(MirInst::LoadParam { dst: 10, param_idx: 10 });
        callee_insts.push(MirInst::LoadParam { dst: 11, param_idx: 11 });
        callee_insts.push(MirInst::BinOp { op: crate::core::BinaryOp::Add, dst: 12, lhs: 8, rhs: 9 });
        callee_insts.push(MirInst::BinOp { op: crate::core::BinaryOp::Add, dst: 13, lhs: 10, rhs: 11 });
        callee_insts.push(MirInst::BinOp { op: crate::core::BinaryOp::Add, dst: 14, lhs: 12, rhs: 13 });
        callee_insts.push(MirInst::BinOp { op: crate::core::BinaryOp::Add, dst: 15, lhs: 14, rhs: 7 });
        callee_insts.push(MirInst::Ret { src: 15 });

        let callee = make_c_fn("pack_callee", 0, vec![], vec![], Some(0), callee_insts);

        let mut call_args = Vec::new();
        for v in 0..12u16 {
            call_args.push(CallArgEntry::new(v, 0, CallArgEntry::KIND_GP32));
        }
        let caller = make_c_fn(
            "main",
            0,
            call_args,
            vec![],
            None,
            vec![
                MirInst::LoadImm { dst: 0, imm: 1 },
                MirInst::LoadImm { dst: 1, imm: 2 },
                MirInst::LoadImm { dst: 2, imm: 3 },
                MirInst::LoadImm { dst: 3, imm: 4 },
                MirInst::LoadImm { dst: 4, imm: 5 },
                MirInst::LoadImm { dst: 5, imm: 6 },
                MirInst::LoadImm { dst: 6, imm: 7 },
                MirInst::LoadImm { dst: 7, imm: 8 },
                MirInst::LoadImm { dst: 8, imm: 0xAA },
                MirInst::LoadImm { dst: 9, imm: 0x11 },
                MirInst::LoadImm { dst: 10, imm: 0x1234 },
                MirInst::LoadImm { dst: 11, imm: 1000 },
                MirInst::CallExtern {
                    dst: 12,
                    ext_idx: 0,
                    arg_start: 0,
                    arg_count: 12,
                    ret_flags: 0,
                },
                MirInst::Ret { src: 12 },
            ],
        );

        let ext = MirExternImport {
            link_name: "pack_callee".to_string(),
            lib_name: None,
            abi: ExternAbi::C,
            c_abi_sig_idx: 0,
            is_variadic: false,
        };
        let ctx = CAbiEmitContext {
            c_abi_sigs: &[sig],
            extern_imports: &[ext],
        };
        let obj_caller = emit_object_with_c_abi(&caller, target, true, ctx);
        let obj_callee = emit_object_with_c_abi(&callee, target, true, ctx);
        let image = link_c_abi_objects_for_vm(&[obj_caller, obj_callee], &["pack_callee"]);
        let exit = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("VM execution failed");
        // 0xAA (170) + 0x11 (17) + 0x1234 (4660) + 1000 + 8 = 5855
        assert_eq!(exit, 5855, "Stack packing mismatch for {:?}", target);
    }
}

#[test]
fn test_a64_c_abi_16b_spill_when_one_x_reg_remains_and_pairgp_return_vm() {
    let pair16 = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::Int },
        ],
    );
    // 7 GP args (x0..x6) + 16B struct (x7 only 1 reg left -> spills to stack!) + i32 (also stack!)
    // Returns 16B PairGp in (x0, x1).
    let mut params = vec![CTypeLayout::scalar_int(8, 8); 7];
    params.push(pair16);
    params.push(CTypeLayout::scalar_int(4, 4));
    let sig = classify_c_abi(ExternAbi::C, TargetTriple::AArch64Linux, &params, pair16, false);

    let callee = make_c_fn(
        "pair_ret_callee",
        16,
        vec![],
        vec![],
        Some(0),
        vec![
            MirInst::LoadParam { dst: 0, param_idx: 6 },
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 0, param_idx: 7 }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr { dst_slot: 2, ptr_slot: 0, slot_count: 4 }),
            MirInst::LoadParam { dst: 1, param_idx: 8 },
            MirInst::StackLoad64 { dst: 2, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::StackLoad64 { dst: 3, base_slot: 4, index_reg: 0, has_index: false },
            MirInst::BinOp64 { op: crate::core::BinaryOp::Add, dst: 4, lhs: 2, rhs: 0 },
            MirInst::BinOp64 { op: crate::core::BinaryOp::Add, dst: 5, lhs: 3, rhs: 1 },
            MirInst::StackStore64 { base_slot: 6, index_reg: 0, has_index: false, src: 4 },
            MirInst::StackStore64 { base_slot: 8, index_reg: 0, has_index: false, src: 5 },
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { ptr_slot: 10, param_idx: 9 }),
            MirInst::PtrOp(MirPtrOp::CopyToPtr { ptr_slot: 10, src_slot: 6, slot_count: 4 }),
            MirInst::LoadImm { dst: 6, imm: 0 },
            MirInst::Ret { src: 6 },
        ],
    );

    let mut call_args = Vec::new();
    for v in 0..7u16 {
        call_args.push(CallArgEntry::new(v, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64));
    }
    call_args.push(CallArgEntry::new(0, 0, CallArgEntry::KIND_C_BYVAL_COPY));
    call_args.push(CallArgEntry::new(7, 0, CallArgEntry::KIND_GP32));

    let caller = make_c_fn(
        "main",
        12,
        call_args,
        vec![],
        None,
        vec![
            MirInst::LoadImm64 { dst: 0, lo: 1, hi: 0 },
            MirInst::LoadImm64 { dst: 1, lo: 2, hi: 0 },
            MirInst::LoadImm64 { dst: 2, lo: 3, hi: 0 },
            MirInst::LoadImm64 { dst: 3, lo: 4, hi: 0 },
            MirInst::LoadImm64 { dst: 4, lo: 5, hi: 0 },
            MirInst::LoadImm64 { dst: 5, lo: 6, hi: 0 },
            MirInst::LoadImm64 { dst: 6, lo: 7, hi: 0 },
            // pair16 at slots 0..4: (100, 200)
            MirInst::LoadImm64 { dst: 8, lo: 100, hi: 0 },
            MirInst::StackStore64 { base_slot: 0, index_reg: 0, has_index: false, src: 8 },
            MirInst::LoadImm64 { dst: 9, lo: 200, hi: 0 },
            MirInst::StackStore64 { base_slot: 2, index_reg: 0, has_index: false, src: 9 },
            MirInst::LoadImm { dst: 7, imm: 50 },
            MirInst::CallExtern {
                dst: 4,
                ext_idx: 0,
                arg_start: 0,
                arg_count: 9,
                ret_flags: CallArgEntry::IS_PTR,
            },
            // Returned PairGp at slots 4..8: (100+7=107, 200+50=250) -> sum = 357
            MirInst::StackLoad64 { dst: 10, base_slot: 4, index_reg: 0, has_index: false },
            MirInst::StackLoad64 { dst: 11, base_slot: 6, index_reg: 0, has_index: false },
            MirInst::BinOp64 { op: crate::core::BinaryOp::Add, dst: 12, lhs: 10, rhs: 11 },
            MirInst::Ret { src: 12 },
        ],
    );

    let ext = MirExternImport {
        link_name: "pair_ret_callee".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: false,
    };
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[ext],
    };
    for o2 in [false, true] {
        let obj_caller = emit_object_with_c_abi(&caller, TargetTriple::AArch64Linux, o2, ctx);
        let obj_callee = emit_object_with_c_abi(&callee, TargetTriple::AArch64Linux, o2, ctx);
        let image = link_c_abi_objects_for_vm(&[obj_caller, obj_callee], &["pair_ret_callee"]);
        let exit = Arm64VerifierVm::execute_at(&image, 0, 0, 0).expect("VM execution failed");
        assert_eq!(exit, 357, "16B spill + PairGp return mismatch (o2={o2})");
    }
}
