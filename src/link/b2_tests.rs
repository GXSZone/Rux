use crate::core::{BinaryOp, OptLevel, SymbolId, TargetTriple};
use crate::isa::aarch64::Arm64VerifierVm;
use crate::isa::{emit_function_object, ObjectCode};
use crate::link::StaticLinker;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{CallArgEntry, MirFunction, MirInst, MirModule, MirOptStats};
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

fn build_indirect_gc_module(use_qualified_ref: bool) -> MirModule {
    let target_ref = if use_qualified_ref {
        "helpers::indirect_target"
    } else {
        "indirect_target"
    };
    let main_fn = make_mir_fn(
        "main",
        2,
        vec![target_ref.to_string()],
        vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)],
        vec![
            MirInst::LoadImm { dst: 0, imm: 21 },
            MirInst::FnAddr {
                dst_slot: 0,
                fn_idx: 0,
            },
            MirInst::CallIndirect {
                dst: 1,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::Ret { src: 1 },
        ],
    );
    let indirect_target = make_mir_fn(
        "indirect_target",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: 2 },
            MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 2 },
        ],
    );
    let dead_fn = make_mir_fn(
        "dead_unused_fn",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 999 },
            MirInst::Ret { src: 0 },
        ],
    );
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    name_to_fn.insert("indirect_target".to_string(), 1);
    name_to_fn.insert("dead_unused_fn".to_string(), 2);
    MirModule {
        functions: vec![main_fn, indirect_target, dead_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
        vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    }
}

#[test]
fn test_static_linker_keeps_user_fn_addr_roots_and_executes_a64() {
    for use_qualified in [false, true] {
        let module = build_indirect_gc_module(use_qualified);
        for target in [
            TargetTriple::X86_64Windows,
            TargetTriple::X86_64Linux,
            TargetTriple::AArch64Linux,
        ] {
            for opt in [OptLevel::O0, OptLevel::O2] {
                let image = StaticLinker::link_standalone(&module, target, opt)
                    .expect("link should succeed");
                assert!(
                    image.symbol_offsets.contains_key("indirect_target"),
                    "indirect_target must survive GC ({:?}, {:?}, qualified={})",
                    target,
                    opt,
                    use_qualified
                );
                if opt == OptLevel::O2 {
                    assert!(
                        !image.symbol_offsets.contains_key("dead_unused_fn"),
                        "dead_unused_fn must be stripped under O2 GC"
                    );
                }

                if target == TargetTriple::AArch64Linux {
                    let res = Arm64VerifierVm::execute_at(&image.code, image.entry_offset, 0, 0)
                        .expect("Arm64VerifierVm failed on linked UserFnAddr");
                    assert_eq!(res, 42);
                }
            }
        }
    }
}

#[test]
fn test_static_linker_user_fn_addr_x64_pc_rel_patch() {
    let caller = make_mir_fn(
        "main",
        2,
        vec!["callee".to_string()],
        vec![],
        vec![
            MirInst::FnAddr {
                dst_slot: 0,
                fn_idx: 0,
            },
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Ret { src: 0 },
        ],
    );
    let callee = make_mir_fn(
        "callee",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::Ret { src: 0 },
        ],
    );
    let module = MirModule {
        functions: vec![caller, callee],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
        vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };
    let objects = StaticLinker::compile_module_objects(
        &module,
        TargetTriple::X86_64Windows,
        OptLevel::O2,
    );
    let lea_off = objects[0].relocs[0]
        .addr_load_offset
        .expect("lea offset present");
    let image = StaticLinker::link_standalone(&module, TargetTriple::X86_64Windows, OptLevel::O2)
        .expect("x64 link failed");
    let caller_base = image.symbol_offsets["main"];
    let callee_base = image.symbol_offsets["callee"];
    let patch_pos = caller_base + lea_off;
    let disp = i32::from_le_bytes([
        image.code[patch_pos + 3],
        image.code[patch_pos + 4],
        image.code[patch_pos + 5],
        image.code[patch_pos + 6],
    ]);
    assert_eq!((patch_pos as i64) + 7 + (disp as i64), callee_base as i64);
}

#[test]
fn test_static_linker_a64_user_fn_addr_over_1mb_adrp_add_fallback() {
    let caller = make_mir_fn(
        "main",
        2,
        vec!["far_target".to_string()],
        vec![],
        vec![
            MirInst::FnAddr {
                dst_slot: 0,
                fn_idx: 0,
            },
            MirInst::CallIndirect {
                dst: 0,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 0,
                ret_flags: 0,
            },
            MirInst::Ret { src: 0 },
        ],
    );
    let far_target = make_mir_fn(
        "far_target",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 123 },
            MirInst::Ret { src: 0 },
        ],
    );

    let caller_obj = emit_function_object(&caller, TargetTriple::AArch64Linux, OptLevel::O2);
    let far_obj = emit_function_object(&far_target, TargetTriple::AArch64Linux, OptLevel::O2);

    // Insert a >1.2 MiB reachable spacer object (`NOP` sled + `RET`) between `main` and `far_target`.
    let nop_count = 320 * 1024;
    let mut spacer_code = Vec::with_capacity((nop_count + 1) * 4);
    for _ in 0..nop_count {
        spacer_code.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
    }
    spacer_code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
    let spacer_obj = ObjectCode {
        symbol_name: "spacer".to_string(),
        code: spacer_code,
        relocs: Vec::new(),
        strings: Vec::new(),
        regalloc: RegAllocPlan::default(),
        data_sections: Vec::new(), ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
    };
    let image = StaticLinker::link_standalone_objects(
        &[caller_obj, spacer_obj, far_obj],
        0,
        TargetTriple::AArch64Linux,
        OptLevel::O0,
    )
    .expect("AArch64 >1MB ADRP+ADD fallback link must succeed");

    // Verify `adr x8` was upgraded to `adrp x8` + `add x8, x8, #lo12`.
    let load_pos = image.symbol_offsets["main"]
        + emit_function_object(&caller, TargetTriple::AArch64Linux, OptLevel::O2)
            .relocs[0]
            .addr_load_offset
            .unwrap();
    let inst1 = u32::from_le_bytes(image.code[load_pos..load_pos + 4].try_into().unwrap());
    let inst2 = u32::from_le_bytes(image.code[load_pos + 4..load_pos + 8].try_into().unwrap());
    assert_eq!(inst1 & 0x9F00_001F, 0x9000_0008, "expected ADRP x8");
    assert_eq!(inst2 & 0xFFC0_03FF, 0x9100_0108, "expected ADD x8, x8, #imm12");

    let res = Arm64VerifierVm::execute_at(&image.code, image.entry_offset, 0, 0)
        .expect("Arm64VerifierVm failed on >1MB ADRP+ADD indirect call");
    assert_eq!(res, 123);
}

#[test]
fn test_static_linker_a64_negative_over_1mb_adrp_add_and_zero_overhead_when_unused() {
    // 1. Negative >1MB offset: `far_target` precedes `main` by >1.2 MiB.
    let far_target = make_mir_fn(
        "far_before",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 77 },
            MirInst::Ret { src: 0 },
        ],
    );
    let caller = make_mir_fn(
        "main",
        2,
        vec!["far_before".to_string()],
        vec![],
        vec![
            MirInst::FnAddr {
                dst_slot: 0,
                fn_idx: 0,
            },
            MirInst::CallIndirect {
                dst: 0,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 0,
                ret_flags: 0,
            },
            MirInst::Ret { src: 0 },
        ],
    );
    let far_obj = emit_function_object(&far_target, TargetTriple::AArch64Linux, OptLevel::O2);
    let caller_obj = emit_function_object(&caller, TargetTriple::AArch64Linux, OptLevel::O2);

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

    let image = StaticLinker::link_standalone_objects(
        &[far_obj, spacer_obj, caller_obj],
        2,
        TargetTriple::AArch64Linux,
        OptLevel::O0,
    )
    .expect("AArch64 negative >1MB ADRP+ADD link must succeed");
    let res = Arm64VerifierVm::execute_at(&image.code, image.entry_offset, 0, 0)
        .expect("Arm64VerifierVm failed on negative >1MB ADRP+ADD indirect call");
    assert_eq!(res, 77);

    // 2. Zero extra bytes emitted when `UserFnAddr` is unused.
    let plain_main = make_mir_fn(
        "main",
        0,
        vec!["helper".to_string()],
        vec![],
        vec![
            MirInst::Call {
                dst: 0,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 0,
                ret_flags: 0,
            },
            MirInst::Ret { src: 0 },
        ],
    );
    let helper = make_mir_fn(
        "helper",
        0,
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 5 },
            MirInst::Ret { src: 0 },
        ],
    );
    let plain_mod = MirModule {
        functions: vec![plain_main, helper],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
        vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };
    let img_x64 = StaticLinker::link_standalone(&plain_mod, TargetTriple::X86_64Windows, OptLevel::O2)
        .unwrap();
    let img_a64 = StaticLinker::link_standalone(&plain_mod, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap();
    assert_eq!(img_x64.sections.rodata_bytes, 0);
    assert_eq!(img_a64.sections.rodata_bytes, 0);
    assert_eq!(img_x64.sections.runtime_stub_bytes, 0);
    assert_eq!(img_a64.sections.runtime_stub_bytes, 0);
}
