use crate::core::{BinaryOp, OptLevel, SymbolId, TargetTriple};
use crate::isa::aarch64::Arm64VerifierVm;
use crate::isa::{emit_function_object, ObjectCode};
use crate::link::StaticLinker;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{
    CallArgEntry, MirFunction, MirInst, MirModule, MirOptStats, MirPtrOp, MirVTable,
};
use std::collections::HashMap;

fn make_mir_fn(
    name: &str,
    agg_slots: usize,
    callees: Vec<String>,
    call_args_pool: Vec<CallArgEntry>,
    insts: Vec<MirInst>,
) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
        agg_slots,
        strings: Vec::new(),
        callees,
        float_consts: Vec::new(),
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

fn make_const_method(name: &str, base_val: i32) -> MirFunction {
    make_mir_fn(
        name,
        2,
        vec![],
        vec![],
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::LoadParam { dst: 0, param_idx: 1 },
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 1,
                ptr_slot: 0,
                byte_offset: 0,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::LoadImm { dst: 2, imm: base_val },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 3,
                lhs: 1,
                rhs: 2,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 3,
                rhs: 0,
            },
            MirInst::Ret { src: 4 },
        ],
    )
}

#[test]
fn test_static_linker_vtable_gc_roots_polymorphic_dispatch_and_x64_a64_o0_o2() {
    // `main` creates two polymorphic dyn trait instances (vt0 and vt1) and dispatches
    // methods + drop_fn ONLY via `VTableAddr` + `VTableLoadMethod` + `CallIndirect`.
    // Dead functions and unreachable dead vtable[2] must be stripped under O2 GC,
    // while live vtable methods & drop_fn must survive O2 GC.
    let main_fn = make_mir_fn(
        "main",
        12,
        vec![],
        vec![
            CallArgEntry::new(0, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(4, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
        ],
        vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::StackStore {
                base_slot: 10,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            // Fat pointer 0 (slots 0..4): data = &slot[10], vtable = vt0
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 0,
                base_slot: 10,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VTableAddr {
                dst_slot: 2,
                vtable_idx: 0,
            },
            // Fat pointer 1 (slots 4..8): data = &slot[10], vtable = vt1
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 4,
                base_slot: 10,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VTableAddr {
                dst_slot: 6,
                vtable_idx: 1,
            },
            // Call vt0.m0(10) -> 10 + 100 + 10 = 120
            MirInst::VTableLoadMethod {
                dst_fn_slot: 8,
                vtable_ptr_slot: 2,
                method_slot: 0,
            },
            MirInst::CallIndirect {
                dst: 2,
                fn_ptr_slot: 8,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            // Call vt1.m1(20) -> 10 + 200 + 20 = 230
            MirInst::VTableLoadMethod {
                dst_fn_slot: 8,
                vtable_ptr_slot: 6,
                method_slot: 1,
            },
            MirInst::CallIndirect {
                dst: 3,
                fn_ptr_slot: 8,
                arg_start: 2,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ],
    );

    let vt0_drop = make_mir_fn(
        "ImplA::drop_in_place",
        0,
        vec![],
        vec![],
        vec![MirInst::LoadImm { dst: 0, imm: 0 }, MirInst::Ret { src: 0 }],
    );
    let dead_fn = make_mir_fn(
        "dead_unused_fn",
        0,
        vec![],
        vec![],
        vec![MirInst::LoadImm { dst: 0, imm: 999 }, MirInst::Ret { src: 0 }],
    );
    let dead_vt_method = make_mir_fn(
        "DeadImpl::unused",
        0,
        vec![],
        vec![],
        vec![MirInst::LoadImm { dst: 0, imm: 888 }, MirInst::Ret { src: 0 }],
    );

    let module = MirModule {
        functions: vec![
            main_fn,
            make_const_method("ImplA::m0", 100),
            make_const_method("ImplA::m1", 150),
            vt0_drop,
            make_const_method("ImplB::m0", 175),
            make_const_method("ImplB::m1", 200),
            dead_fn,
            dead_vt_method,
        ],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
        vtables: vec![
            MirVTable {
                symbol_name: "__vt_ImplA".to_string(),
                concrete_size: 4,
                concrete_align: 4,
                drop_fn: Some("ImplA::drop_in_place".to_string()),
                methods: vec!["ImplA::m0".to_string(), "ImplA::m1".to_string()],
            },
            MirVTable {
                symbol_name: "__vt_ImplB".to_string(),
                concrete_size: 8,
                concrete_align: 8,
                drop_fn: None,
                methods: vec!["ImplB::m0".to_string(), "ImplB::m1".to_string()],
            },
            MirVTable {
                symbol_name: "__vt_DeadImpl".to_string(),
                concrete_size: 4,
                concrete_align: 4,
                drop_fn: None,
                methods: vec!["DeadImpl::unused".to_string()],
            },
        ],
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
    ] {
        for opt in [OptLevel::O0, OptLevel::O2] {
            let img = StaticLinker::link_standalone(&module, target, opt)
                .expect("vtable link must succeed");

            // All methods and drop_fn of reachable vtables must survive GC.
            for live_sym in [
                "ImplA::m0",
                "ImplA::m1",
                "ImplA::drop_in_place",
                "ImplB::m0",
                "ImplB::m1",
                "__vt_ImplA",
                "__vt_ImplB",
            ] {
                assert!(
                    img.symbol_offsets.contains_key(live_sym),
                    "{} must survive GC ({:?}, {:?})",
                    live_sym,
                    target,
                    opt
                );
            }

            if opt == OptLevel::O2 {
                assert!(!img.symbol_offsets.contains_key("dead_unused_fn"));
                assert!(!img.symbol_offsets.contains_key("DeadImpl::unused"));
                assert!(!img.symbol_offsets.contains_key("__vt_DeadImpl"));
            }

            // Verify `.rodata` PIC vtable entries resolve back to exact method offsets.
            let vt0_off = img.symbol_offsets["__vt_ImplA"];
            let drop_rel = i64::from_le_bytes(img.code[vt0_off + 16..vt0_off + 24].try_into().unwrap());
            let m0_rel = i64::from_le_bytes(img.code[vt0_off + 24..vt0_off + 32].try_into().unwrap());
            assert_eq!(
                (vt0_off as i64) + drop_rel,
                img.symbol_offsets["ImplA::drop_in_place"] as i64
            );
            assert_eq!(
                (vt0_off as i64) + m0_rel,
                img.symbol_offsets["ImplA::m0"] as i64
            );

            if target == TargetTriple::AArch64Linux {
                let ret = Arm64VerifierVm::execute_at(&img.code, img.entry_offset, 0, 0)
                    .expect("Arm64VerifierVm failed on linked vtable dispatch");
                assert_eq!(ret, 350, "120 + 230 = 350 (opt={:?})", opt);
            }
        }
    }
}

#[test]
fn test_static_linker_icf_deduplicates_identical_vtables_and_folded_methods() {
    // `Impl1::m` and `Impl2::m` have identical MIR/machine code and get folded by ICF under O2,
    // making `__vt_1` and `__vt_2` resolve to identical `(size, align, drop_off, method_offs)`.
    // Under O2, `StaticLinker` must deduplicate them to the exact same `.rodata` vtable offset.
    let main_fn = make_mir_fn(
        "main",
        12,
        vec![],
        vec![
            CallArgEntry::new(0, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(4, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(1, 0, CallArgEntry::KIND_GP32),
        ],
        vec![
            MirInst::LoadImm { dst: 0, imm: 5 },
            MirInst::LoadImm { dst: 1, imm: 7 },
            MirInst::StackStore {
                base_slot: 10,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 0,
                base_slot: 10,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VTableAddr {
                dst_slot: 2,
                vtable_idx: 0,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 4,
                base_slot: 10,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VTableAddr {
                dst_slot: 6,
                vtable_idx: 1,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 8,
                vtable_ptr_slot: 2,
                method_slot: 0,
            },
            MirInst::CallIndirect {
                dst: 2,
                fn_ptr_slot: 8,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 8,
                vtable_ptr_slot: 6,
                method_slot: 0,
            },
            MirInst::CallIndirect {
                dst: 3,
                fn_ptr_slot: 8,
                arg_start: 2,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ],
    );

    let module = MirModule {
        functions: vec![
            main_fn,
            make_const_method("Impl1::m", 10),
            make_const_method("Impl2::m", 10),
        ],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
        vtables: vec![
            MirVTable {
                symbol_name: "__vt_1".to_string(),
                concrete_size: 4,
                concrete_align: 4,
                drop_fn: None,
                methods: vec!["Impl1::m".to_string()],
            },
            MirVTable {
                symbol_name: "__vt_2".to_string(),
                concrete_size: 4,
                concrete_align: 4,
                drop_fn: None,
                methods: vec!["Impl2::m".to_string()],
            },
        ],
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    for target in [TargetTriple::X86_64Windows, TargetTriple::AArch64Linux] {
        let img_o0 = StaticLinker::link_standalone(&module, target, OptLevel::O0).unwrap();
        let img_o2 = StaticLinker::link_standalone(&module, target, OptLevel::O2).unwrap();

        assert_ne!(img_o0.symbol_offsets["__vt_1"], img_o0.symbol_offsets["__vt_2"]);
        assert_eq!(img_o2.symbol_offsets["Impl1::m"], img_o2.symbol_offsets["Impl2::m"]);
        assert_eq!(img_o2.symbol_offsets["__vt_1"], img_o2.symbol_offsets["__vt_2"]);
        let vt_off = img_o2.symbol_offsets["__vt_1"];
        assert_eq!(vt_off % 8, 0);
        // Only one 32-byte vtable is emitted after optional 0..=7 bytes of 8B alignment padding.
        assert_eq!(img_o2.code.len() - vt_off, 32);
        assert!(img_o2.sections.rodata_bytes < 40);
        assert!(img_o0.sections.rodata_bytes >= 64);

        if target == TargetTriple::X86_64Windows {
            let objects = StaticLinker::compile_module_objects(&module, target, OptLevel::O2);
            let lea_off = objects[0]
                .relocs
                .iter()
                .find(|r| matches!(r.target, crate::isa::RelocTarget::VTableAddr { vtable_idx: 0 }))
                .and_then(|r| r.addr_load_offset)
                .expect("x64 VTableAddr lea offset present");
            let patch_pos = img_o2.symbol_offsets["main"] + lea_off;
            let disp = i32::from_le_bytes(
                img_o2.code[patch_pos + 3..patch_pos + 7]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!((patch_pos as i64) + 7 + (disp as i64), vt_off as i64);
        }

        if target == TargetTriple::AArch64Linux {
            let ret = Arm64VerifierVm::execute_at(&img_o2.code, img_o2.entry_offset, 0, 0).unwrap();
            assert_eq!(ret, 42); // (5 + 10 + 5) + (5 + 10 + 7) = 20 + 22 = 42
        }
    }
}

#[test]
fn test_static_linker_a64_vtable_over_1mb_adrp_add_fallback_and_zero_bloat() {
    let caller = make_mir_fn(
        "main",
        8,
        vec![],
        vec![CallArgEntry::new(
            0,
            CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
            CallArgEntry::KIND_PTR,
        )],
        vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::StackStore {
                base_slot: 6,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 0,
                base_slot: 6,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VTableAddr {
                dst_slot: 2,
                vtable_idx: 0,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 4,
                vtable_ptr_slot: 2,
                method_slot: 0,
            },
            MirInst::CallIndirect {
                dst: 1,
                fn_ptr_slot: 4,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::Ret { src: 1 },
        ],
    );

    let target_fn = make_mir_fn(
        "FarImpl::get",
        2,
        vec![],
        vec![],
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 0,
                ptr_slot: 0,
                byte_offset: 0,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::Ret { src: 0 },
        ],
    );

    let caller_obj = emit_function_object(&caller, TargetTriple::AArch64Linux, OptLevel::O2);
    let target_obj = emit_function_object(&target_fn, TargetTriple::AArch64Linux, OptLevel::O2);

    // Insert a >1.2 MiB reachable spacer object so `vtable[0]` in `.rodata` is >1 MiB from `main`.
    let nop_count = 320 * 1024;
    let mut spacer_code = Vec::with_capacity((nop_count + 1) * 4);
    for _ in 0..nop_count {
        spacer_code.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
    }
    spacer_code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
    let spacer_obj = ObjectCode {
        symbol_name: "spacer".to_string(),
        code: spacer_code,
        relocs: Vec::new(),
        strings: Vec::new(),
        regalloc: RegAllocPlan::default(),
        data_sections: Vec::new(), ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
    };

    let vtables = vec![crate::link::LinkVTable {
        symbol_name: "__vt_FarImpl".to_string(),
        concrete_size: 4,
        concrete_align: 4,
        drop_fn: None,
        methods: vec!["FarImpl::get".to_string()],
    }];

    let img = StaticLinker::link_standalone_objects_with_vtables(
        &[caller_obj, spacer_obj, target_obj],
        &vtables,
        0,
        TargetTriple::AArch64Linux,
        OptLevel::O0,
    )
    .expect(">1MB AArch64 vtable ADRP+ADD fallback link must succeed");

    // Verify `adr x8` was upgraded to `adrp x8` + `add x8, x8, #imm12`.
    let load_pos = img.symbol_offsets["main"]
        + emit_function_object(&caller, TargetTriple::AArch64Linux, OptLevel::O2).relocs[0]
            .addr_load_offset
            .unwrap();
    let inst1 = u32::from_le_bytes(img.code[load_pos..load_pos + 4].try_into().unwrap());
    let inst2 = u32::from_le_bytes(img.code[load_pos + 4..load_pos + 8].try_into().unwrap());
    assert_eq!(inst1 & 0x9F00_001F, 0x9000_0008, "expected ADRP x8");
    assert_eq!(inst2 & 0xFFC0_03FF, 0x9100_0108, "expected ADD x8, x8, #imm12");

    let ret = Arm64VerifierVm::execute_at(&img.code, img.entry_offset, 0, 0)
        .expect("Arm64VerifierVm failed on >1MB ADRP+ADD vtable dispatch");
    assert_eq!(ret, 42);

    // Zero-bloat verification: empty `MirModule::vtables` emits 0 extra bytes in `.rodata` and `.text`.
    let plain_main = make_mir_fn(
        "main",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::Ret { src: 0 },
        ],
    );
    let plain_mod = MirModule {
        functions: vec![plain_main],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
        vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };
    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
    ] {
        for opt in [OptLevel::O0, OptLevel::O2] {
            let plain_img = StaticLinker::link_standalone(&plain_mod, target, opt).unwrap();
            assert_eq!(plain_img.sections.rodata_bytes, 0);
            assert_eq!(plain_img.sections.runtime_stub_bytes, 0);
        }
    }
}
