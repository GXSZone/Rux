use super::*;
use crate::core::SymbolId;
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::link::Win64Import;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats};

fn make_dummy_obj(
    name: &str,
    code: Vec<u8>,
    strings: Vec<&str>,
    relocs: Vec<CodeReloc>,
) -> ObjectCode {
    ObjectCode {
        symbol_name: name.to_string(),
        code,
        relocs,
        strings: strings.into_iter().map(String::from).collect(),
        regalloc: RegAllocPlan::default(),
        data_sections: Vec::new(), ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
    }
}

fn read_cstr(buf: &[u8], off: usize) -> Vec<u8> {
    let end = buf[off..]
        .iter()
        .position(|&b| b == 0)
        .map(|p| off + p)
        .unwrap_or(buf.len());
    buf[off..end].to_vec()
}

#[test]
fn test_suffix_merging_shares_tail_and_nul_terminator() {
    // Long string `alpha_beta_gamma` contains suffixes `beta_gamma`, `gamma`, and `""`.
    // `gamma\n` differs in its trailing byte and must be placed separately.
    let mut code = vec![0x90; 16];
    let obj = make_dummy_obj(
        "main",
        vec![0xC3],
        vec!["gamma", "alpha_beta_gamma", "beta_gamma", "", "gamma"],
        vec![
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::ByteSliceHandle { str_idx: 0 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::ByteSliceHandle { str_idx: 1 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::ByteSliceHandle { str_idx: 2 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::ByteSliceHandle { str_idx: 3 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::RuntimePrintStr {
                    str_idx: 4,
                    newline: true,
                },
                addr_load_offset: Some(0),
                aux_addr_load_offset: None,
            },
        ],
    );

    let objects = [obj];
    let emitted = [Some(0)];
    let rodata_start = code.len();
    let entries = StaticLinker::append_string_pool(&mut code, &objects, &emitted).unwrap();
    let rodata_len = code.len() - rodata_start;

    // Only `"alpha_beta_gamma\0"` (17B) + `"gamma\n\0"` (7B) = 24B are emitted.
    assert_eq!(rodata_len, 24);
    assert_eq!(read_cstr(&code, entries[0][1].raw_off), b"alpha_beta_gamma");
    assert_eq!(
        entries[0][2].raw_off,
        entries[0][1].raw_off + ("alpha_beta_gamma".len() - "beta_gamma".len())
    );
    assert_eq!(read_cstr(&code, entries[0][2].raw_off), b"beta_gamma");
    assert_eq!(
        entries[0][0].raw_off,
        entries[0][1].raw_off + ("alpha_beta_gamma".len() - "gamma".len())
    );
    assert_eq!(read_cstr(&code, entries[0][0].raw_off), b"gamma");
    assert_eq!(
        entries[0][3].raw_off,
        entries[0][1].raw_off + "alpha_beta_gamma".len()
    );
    assert_eq!(read_cstr(&code, entries[0][3].raw_off), b"");
    let nl_off = entries[0][4].nl_off.expect("newline offset");
    assert_eq!(read_cstr(&code, nl_off), b"gamma\n");
}

#[test]
fn test_icf_folds_reloc_and_string_isomorphic_functions_safely() {
    // Two monomorphized functions with identical instructions, Vec relocs, and reordered string tables
    // resolving to the exact same string literal `"ok"`, plus self-recursion.
    let code_bytes = vec![0xB8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3];
    let o_a = make_dummy_obj(
        "vec_fn$mono_i32",
        code_bytes.clone(),
        vec!["unused", "ok"],
        vec![
            CodeReloc {
                call_offset: 1,
                target: RelocTarget::ByteSliceHandle { str_idx: 1 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 5,
                target: RelocTarget::RuntimeVecGrow,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 10,
                target: RelocTarget::UserFn("vec_fn$mono_i32".to_string()),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
        ],
    );
    let o_b = make_dummy_obj(
        "vec_fn$mono_u32",
        code_bytes.clone(),
        vec!["ok"],
        vec![
            CodeReloc {
                call_offset: 1,
                target: RelocTarget::ByteSliceHandle { str_idx: 0 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 5,
                target: RelocTarget::RuntimeVecGrow,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 10,
                target: RelocTarget::UserFn("vec_fn$mono_u32".to_string()),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
        ],
    );
    // Distinct string literal `"diff"` must NOT fold with `o_a`/`o_b`.
    let o_diff = make_dummy_obj(
        "vec_fn$mono_diff",
        code_bytes,
        vec!["diff"],
        vec![
            CodeReloc {
                call_offset: 1,
                target: RelocTarget::ByteSliceHandle { str_idx: 0 },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 5,
                target: RelocTarget::RuntimeVecGrow,
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 10,
                target: RelocTarget::UserFn("vec_fn$mono_diff".to_string()),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
        ],
    );

    let (_code, sym_offs, icf) = StaticLinker::fold_identical_objects(&[o_a, o_b, o_diff], 1);
    assert_eq!(icf.total_functions, 3);
    assert_eq!(icf.unique_functions, 2);
    assert_eq!(icf.folded_functions, 1);
    assert_eq!(sym_offs["vec_fn$mono_i32"], sym_offs["vec_fn$mono_u32"]);
    assert_ne!(sym_offs["vec_fn$mono_i32"], sym_offs["vec_fn$mono_diff"]);
}

#[test]
fn test_image_layout_stats_and_active_win64_imports() {
    let mut mod_no_cli = MirModule {
        functions: vec![MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".to_string(),
            agg_slots: 0,
            strings: vec!["hi".to_string()],
            callees: Vec::new(),
            insts: vec![
                MirInst::PrintStr {
                    str_idx: 0,
                    newline: true,
                },
                MirInst::LoadImm { dst: 0, imm: 0 },
                MirInst::Ret { src: 0 },
            ],
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(), is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        }],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(), vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    let img_no_cli =
        StaticLinker::link_standalone(&mod_no_cli, TargetTriple::X86_64Windows, OptLevel::O2)
            .unwrap();
    assert!(!img_no_cli.uses_cli_args);
    assert_eq!(
        img_no_cli.sections.user_code_bytes
            + img_no_cli.sections.runtime_stub_bytes
            + img_no_cli.sections.rodata_bytes,
        img_no_cli.code.len()
    );
    assert_eq!(img_no_cli.sections.function_spans.len(), 1);
    assert_eq!(
        img_no_cli.active_win64_imports(),
        vec![
            Win64Import::ExitProcess,
            Win64Import::GetStdHandle,
            Win64Import::WriteFile
        ]
    );

    mod_no_cli.functions[0].insts.insert(
        0,
        MirInst::LoadParam {
            dst: 1,
            param_idx: 0,
        },
    );
    let img_with_cli =
        StaticLinker::link_standalone(&mod_no_cli, TargetTriple::X86_64Windows, OptLevel::O2)
            .unwrap();
    assert!(img_with_cli.uses_cli_args);
    assert_eq!(
        img_with_cli.active_win64_imports(),
        vec![
            Win64Import::ExitProcess,
            Win64Import::GetCommandLineA,
            Win64Import::GetStdHandle,
            Win64Import::WriteFile
        ]
    );
}

#[test]
fn test_static_linker_init_static_str_four_targets_over_64kb_and_arm64_exec() {
    use crate::core::BinaryOp;
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::mir::MirVecOp;

    let big_prefix = "K".repeat(70_000);
    let helper = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "keep_big_prefix".to_string(),
        agg_slots: 4,
        strings: vec![big_prefix],
        callees: Vec::new(),
        insts: vec![
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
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
    let main_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 12,
        strings: vec!["StaticHello!".to_string()],
        callees: vec!["keep_big_prefix".to_string()],
        insts: vec![
            MirInst::Call {
                dst: 0,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 0,
                ret_flags: 0,
            },
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 0 }),
            MirInst::LoadImm { dst: 1, imm: 0 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 2,
                base_slot: 0,
                index_reg: 1,
            }),
            MirInst::LoadImm { dst: 3, imm: 11 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 4,
                base_slot: 0,
                index_reg: 3,
            }),
            MirInst::LoadImm { dst: 5, imm: 99 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 6,
                base_slot: 0,
                index_reg: 5,
            }),
            // Copy static descriptor to slot 4..8 and free both (cap == 0 must not free).
            MirInst::StackLoad {
                dst: 7,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 7,
            },
            MirInst::StackLoad {
                dst: 8,
                base_slot: 1,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 5,
                index_reg: 0,
                has_index: false,
                src: 8,
            },
            MirInst::StackLoad {
                dst: 9,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 6,
                index_reg: 0,
                has_index: false,
                src: 9,
            },
            MirInst::StackLoad {
                dst: 10,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 7,
                index_reg: 0,
                has_index: false,
                src: 10,
            },
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 1,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 4,
                elem_bytes: 1,
            }),
            // Heap-backed string push + print + free to verify real heap release alongside cap == 0.
            MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
            MirInst::LoadImm {
                dst: 11,
                imm: b'!' as i32,
            },
            MirInst::VecOp(MirVecOp::PushByte {
                base_slot: 8,
                byte_reg: 11,
            }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 8 }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 8,
                elem_bytes: 1,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 0,
                rhs: 2,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 13,
                lhs: 12,
                rhs: 4,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 14,
                lhs: 13,
                rhs: 6,
            },
            MirInst::Ret { src: 14 },
        ],
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    name_to_fn.insert("keep_big_prefix".to_string(), 1);
    let module = MirModule {
        functions: vec![main_fn, helper],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        let img = StaticLinker::link_standalone(&module, target, OptLevel::O2)
            .unwrap_or_else(|e| panic!("link_standalone failed for {:?}: {}", target, e));
        assert!(img.sections.rodata_bytes > 70_000);
        if target == TargetTriple::X86_64Windows {
            // Win64 `__rux_rt_vec_free` must inspect `cap = [rcx + 12]` and skip `VirtualFree` if zero.
            assert!(img.code.windows(4).any(|w| w == [0x44, 0x8B, 0x41, 0x0C]));
            assert!(img.code.windows(3).any(|w| w == [0x45, 0x85, 0xC0]));
        }
        if matches!(target, TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS) {
            let (ret, stdout) =
                Arm64VerifierVm::execute_with_stdout(&img.code, img.entry_offset, 0, 0)
                    .expect("Arm64VerifierVm failed on linked image");
            // 'K'(75) + 'S'(83) + '!'(33) + oob(0) = 191
            assert_eq!(ret, 191, "target={:?}", target);
            assert_eq!(stdout, "StaticHello!!", "target={:?}", target);
        }
    }
}

#[test]
fn test_icf_folds_rodata_addr_by_string_content() {
    let code_bytes = vec![0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
    let o_a = make_dummy_obj(
        "static_fn$mono_a",
        code_bytes.clone(),
        vec!["unused", "same_rodata"],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::RodataAddr { str_idx: 1 },
            addr_load_offset: Some(0),
            aux_addr_load_offset: None,
        }],
    );
    let o_b = make_dummy_obj(
        "static_fn$mono_b",
        code_bytes.clone(),
        vec!["same_rodata"],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::RodataAddr { str_idx: 0 },
            addr_load_offset: Some(0),
            aux_addr_load_offset: None,
        }],
    );
    let o_diff = make_dummy_obj(
        "static_fn$mono_c",
        code_bytes,
        vec!["diff_rodata"],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::RodataAddr { str_idx: 0 },
            addr_load_offset: Some(0),
            aux_addr_load_offset: None,
        }],
    );

    let (_code, sym_offs, icf) = StaticLinker::fold_identical_objects(&[o_a, o_b, o_diff], 1);
    assert_eq!(icf.unique_functions, 2);
    assert_eq!(icf.folded_functions, 1);
    assert_eq!(sym_offs["static_fn$mono_a"], sym_offs["static_fn$mono_b"]);
    assert_ne!(sym_offs["static_fn$mono_a"], sym_offs["static_fn$mono_c"]);
}

#[test]
fn test_m2b_arm64_linux_and_macos_fs_read_all_cli_args_assert_fail_zero_leak() {
    use crate::core::SymbolId;
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats, MirVecOp, SysIntrinsic};

    let tmp_path = std::env::temp_dir().join("rux_m2b_backend_test.txt");
    std::fs::write(&tmp_path, b"hello_m2b").unwrap();
    let tmp_str = tmp_path.to_string_lossy().into_owned();

    let main_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 12,
        strings: vec![tmp_str],
        callees: vec![],
        insts: vec![
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::VecOp(MirVecOp::Init { base_slot: 4 }),
            MirInst::SysCall {
                dst: 0,
                op: SysIntrinsic::FsReadAll {
                    path_slot: 0,
                    dst_vec_slot: 4,
                    is_string: true,
                },
            },
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 4 }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 4,
                elem_bytes: 1,
            }),
            MirInst::SysCall {
                dst: 1,
                op: SysIntrinsic::CliArgCount { dst: 1 },
            },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
            MirInst::SysCall {
                dst: 3,
                op: SysIntrinsic::CliArgAt {
                    idx_reg: 2,
                    dst_str_slot: 8,
                },
            },
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 8 }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 8,
                elem_bytes: 1,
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

    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let main_mod = MirModule {
        functions: vec![main_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: name_to_fn.clone(), vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    let assert_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: vec![],
        callees: vec![],
        insts: vec![
            MirInst::SysCall {
                dst: 0,
                op: SysIntrinsic::AssertFail { line: 99 },
            },
            MirInst::LoadImm { dst: 1, imm: 0 },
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
    let assert_mod = MirModule {
        functions: vec![assert_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    let cli_args = vec!["prog".to_string(), ":arg1".to_string()];
    for target in [TargetTriple::AArch64Linux, TargetTriple::AArch64MacOS] {
        let img = StaticLinker::link_standalone(&main_mod, target, OptLevel::O2).unwrap();
        let rep =
            Arm64VerifierVm::execute_with_report(&img.code, img.entry_offset, 0, 0, &cli_args)
                .unwrap();
        assert_eq!(rep.exit_code, 2, "target={:?}", target);
        assert_eq!(rep.stdout, "hello_m2b:arg1", "target={:?}", target);
        assert_eq!(rep.live_mmap_allocs, 0, "leak on target={:?}", target);

        let a_img = StaticLinker::link_standalone(&assert_mod, target, OptLevel::O2).unwrap();
        let a_rep =
            Arm64VerifierVm::execute_with_report(&a_img.code, a_img.entry_offset, 0, 0, &[])
                .unwrap();
        assert_eq!(a_rep.exit_code, 101, "assert target={:?}", target);
    }

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_m2b_unused_runtime_zero_bloat_on_four_targets() {
    use crate::core::SymbolId;
    use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats};

    let pure_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: vec![],
        callees: vec![],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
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
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let module = MirModule {
        functions: vec![pure_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        let img = StaticLinker::link_standalone(&module, target, OptLevel::O2).unwrap();
        assert_eq!(img.sections.runtime_stub_bytes, 0, "target={:?}", target);
        assert!(!img.has_sys_io, "target={:?}", target);
        assert!(img.win64_iat_patches.is_empty(), "target={:?}", target);
    }
}

#[test]
fn test_float_rodata_8b_aligned_dedup_icf_and_zero_bloat_for_int_only() {
    use crate::core::SymbolId;
    use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats};

    // 1. ICF must NOT merge functions with identical code bytes that reference different FloatConst values,
    //    and MUST merge functions that reference identical FloatConst bit patterns.
    let code_bytes = vec![0xF2, 0x0F, 0x10, 0x05, 0, 0, 0, 0, 0xC3];
    let f_a = make_dummy_obj(
        "fn_a",
        code_bytes.clone(),
        vec![],
        vec![CodeReloc {
            call_offset: 4,
            target: RelocTarget::FloatConst {
                bits: 1.5_f64.to_bits(),
                is_f64: true,
            },
            addr_load_offset: Some(4),
            aux_addr_load_offset: None,
        }],
    );
    let f_b = make_dummy_obj(
        "fn_b",
        code_bytes.clone(),
        vec![],
        vec![CodeReloc {
            call_offset: 4,
            target: RelocTarget::FloatConst {
                bits: 2.5_f64.to_bits(),
                is_f64: true,
            },
            addr_load_offset: Some(4),
            aux_addr_load_offset: None,
        }],
    );
    let f_c = make_dummy_obj(
        "fn_c",
        code_bytes,
        vec![],
        vec![CodeReloc {
            call_offset: 4,
            target: RelocTarget::FloatConst {
                bits: 1.5_f64.to_bits(),
                is_f64: true,
            },
            addr_load_offset: Some(4),
            aux_addr_load_offset: None,
        }],
    );

    let objs = [f_a, f_b, f_c];
    let (_code, syms, rep) = StaticLinker::fold_identical_objects(&objs, 1);
    assert_eq!(rep.unique_functions, 2);
    assert_eq!(rep.folded_functions, 1);
    assert_ne!(syms["fn_a"], syms["fn_b"]);
    assert_eq!(syms["fn_a"], syms["fn_c"]);

    // 2. FloatConst rodata pool must be 8-byte aligned and deduplicated bit-exactly,
    //    while PrintInt-only programs emit zero float runtime bytes.
    let int_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: vec!["hi".to_string()],
        callees: vec![],
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::PrintInt {
                src: 0,
                newline: true,
            },
            MirInst::Ret { src: 0 },
        ],
        float_consts: vec![],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let int_mod = MirModule {
        functions: vec![int_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };
    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        let img = StaticLinker::link_standalone(&int_mod, target, OptLevel::O2).unwrap();
        assert!(
            !img.symbol_offsets.contains_key("__rux_rt_print_f32")
                && !img.symbol_offsets.contains_key("__rux_rt_print_f64"),
            "zero-bloat violation on {:?}",
            target
        );
    }
}

#[test]
fn test_arm64_standalone_float_print_and_8b_rodata_in_verifier_vm() {
    use crate::core::SymbolId;
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::mir::{FloatCvtKind, MirFloatOp, MirFunction, MirInst, MirModule, MirOptStats};

    // Odd-length string forces string pool to unaligned offset so linker must 8B-align float rodata.
    let main_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: vec!["hdr:".to_string()],
        callees: vec![],
        float_consts: vec![
            2.0_f64.to_bits(),
            2.5_f64.to_bits(),
            (-0.0_f64).to_bits(),
            f64::NAN.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            (-3.14_f64).to_bits(),
            1e20_f64.to_bits(),
            0.0_f64.to_bits(),
            2.5_f32.to_bits() as u64,
        ],
        insts: vec![
            MirInst::PrintStr {
                str_idx: 0,
                newline: false,
            },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }), // 2.0
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 1,
                is_f64: true,
            }), // 2.5
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 3,
                pool_idx: 2,
                is_f64: true,
            }), // -0.0
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 4,
                pool_idx: 3,
                is_f64: true,
            }), // NaN
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 5,
                pool_idx: 4,
                is_f64: true,
            }), // inf
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 6,
                pool_idx: 5,
                is_f64: true,
            }), // -inf
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 7,
                pool_idx: 6,
                is_f64: true,
            }), // -3.14
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 8,
                pool_idx: 7,
                is_f64: true,
            }), // 1e20
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 9,
                pool_idx: 8,
                is_f64: true,
            }), // 0.0
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 10,
                pool_idx: 9,
                is_f64: false,
            }), // 2.5f32
            MirInst::FloatOp(MirFloatOp::Print {
                src: 1,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 2,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 3,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 4,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 5,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 6,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 7,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 8,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 9,
                is_f64: true,
                newline: true,
            }),
            MirInst::FloatOp(MirFloatOp::Print {
                src: 10,
                is_f64: false,
                newline: false,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToI32,
                dst: 0,
                src: 10,
            }),
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let module = MirModule {
        functions: vec![main_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    for target in [TargetTriple::AArch64Linux, TargetTriple::AArch64MacOS] {
        let img = StaticLinker::link_standalone(&module, target, OptLevel::O0).unwrap();
        let rep = Arm64VerifierVm::execute_with_report(&img.code, img.entry_offset, 0, 0, &[])
            .unwrap();
        assert_eq!(rep.exit_code, 2, "target={:?}", target);
        assert_eq!(
            rep.stdout,
            "hdr:2\n2.5\n-0\nNaN\ninf\n-inf\n-3.14\n1e20\n0\n2.5",
            "target={:?}",
            target
        );
    }

    // Also link x86_64 Standalone and HostJit images to verify relocation patching and float pool alignment.
    for target in [TargetTriple::X86_64Windows, TargetTriple::X86_64Linux] {
        let img = StaticLinker::link_standalone(&module, target, OptLevel::O0).unwrap();
        assert!(img.has_console_io);
        assert!(img.sections.rodata_bytes >= 9 * 8);
    }
    let jit_cb = HostRuntimeCallbacks {
        print_i32_fn: 0x1000,
        print_str_fn: 0x2000,
        print_f32_fn: 0x3000,
        print_f64_fn: 0x4000,
        ..HostRuntimeCallbacks::default()
    };
    let jit_img = StaticLinker::link_host_jit(&module, OptLevel::O0, jit_cb).unwrap();
    assert!(jit_img.symbol_offsets.contains_key("__rux_rt_print_f32"));
    assert!(jit_img.symbol_offsets.contains_key("__rux_rt_print_f64_ln"));
}

fn link_imm64(dst: u16, val: i64) -> MirInst {
    let u = val as u64;
    MirInst::LoadImm64 {
        dst,
        lo: u as u32,
        hi: (u >> 32) as u32,
    }
}

#[test]
fn test_wave_a3_int64_print_zero_bloat_and_on_demand_synthesis() {
    use crate::core::BinaryOp;
    use crate::isa::aarch64::Arm64VerifierVm;

    let base_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let no_print64_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            link_imm64(0, 5),
            link_imm64(1, 2),
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 2 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let make_mod = |f: MirFunction| {
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        MirModule {
            functions: vec![f],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn, vtables: Vec::new(),
            extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
        }
    };

    // Zero bloat: using 64-bit arithmetic without PrintInt64 adds 0 bytes of runtime stubs.
    let mod_base = make_mod(base_fn);
    let mod_no64_print = make_mod(no_print64_fn);
    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        let img_base = StaticLinker::link_standalone(&mod_base, target, OptLevel::O0).unwrap();
        let img_64 = StaticLinker::link_standalone(&mod_no64_print, target, OptLevel::O0).unwrap();
        assert_eq!(
            img_64.sections.runtime_stub_bytes, img_base.sections.runtime_stub_bytes,
            "zero bloat violated for {:?}",
            target
        );
        assert!(!img_64.symbol_offsets.contains_key("__rux_rt_print_i64"));
        assert!(!img_64.symbol_offsets.contains_key("__rux_rt_print_u64"));
    }

    // On-demand 64-bit decimal print verification.
    let print64_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "main".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            link_imm64(0, i64::MIN),
            link_imm64(1, -1), // u64::MAX
            link_imm64(2, -42),
            link_imm64(3, 0),
            MirInst::PrintInt64 { src: 0, signed: true, newline: true },
            MirInst::PrintInt64 { src: 1, signed: false, newline: false },
            MirInst::PrintInt64 { src: 2, signed: true, newline: false },
            MirInst::PrintInt64 { src: 3, signed: false, newline: true },
            MirInst::LoadImm { dst: 4, imm: 9 },
            MirInst::Ret { src: 4 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mod_print = make_mod(print64_fn);
    for target in [TargetTriple::AArch64Linux, TargetTriple::AArch64MacOS] {
        let img = StaticLinker::link_standalone(&mod_print, target, OptLevel::O0).unwrap();
        assert!(img.has_console_io);
        let rep = Arm64VerifierVm::execute_with_report(&img.code, img.entry_offset, 0, 0, &[])
            .unwrap();
        assert_eq!(rep.exit_code, 9, "target={:?}", target);
        assert_eq!(
            rep.stdout,
            "-9223372036854775808\n18446744073709551615-420\n",
            "target={:?}",
            target
        );
    }

    for target in [TargetTriple::X86_64Windows, TargetTriple::X86_64Linux] {
        let img = StaticLinker::link_standalone(&mod_print, target, OptLevel::O0).unwrap();
        assert!(img.has_console_io);
        assert!(img.symbol_offsets.contains_key("__rux_rt_print_i64_ln"));
        assert!(img.symbol_offsets.contains_key("__rux_rt_print_u64"));
        assert!(img.symbol_offsets.contains_key("__rux_rt_print_i64"));
        assert!(img.symbol_offsets.contains_key("__rux_rt_print_u64_ln"));
    }

    let jit_img = StaticLinker::link_host_jit(
        &mod_print,
        OptLevel::O0,
        HostRuntimeCallbacks {
            print_i64_fn: 0x5000,
            print_u64_fn: 0x6000,
            ..HostRuntimeCallbacks::default()
        },
    )
    .unwrap();
    assert!(jit_img.symbol_offsets.contains_key("__rux_rt_print_i64_ln"));
    assert!(jit_img.symbol_offsets.contains_key("__rux_rt_print_u64"));
}

#[test]
fn test_wave_a5_intrinsics_zero_bloat_and_abort_link() {
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::mir::{BitIntrinsicKind, MirFunction, MirInst, MirIntrinsicOp, MirModule, MirOptStats};

    let make_mod = |insts: Vec<MirInst>| {
        let mf = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn, vtables: Vec::new(),
            extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
        }
    };

    let base_mod = make_mod(vec![
        MirInst::LoadImm { dst: 0, imm: 42 },
        MirInst::Ret { src: 0 },
    ]);
    let bits_mod = make_mod(vec![
        MirInst::LoadImm { dst: 0, imm: 0x1234_5678 },
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctpop,
            is_64: false,
            dst: 1,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
            dst: 2,
            src: 1,
            is_64: false,
        }),
        MirInst::Ret { src: 2 },
    ]);
    let abort_mod = make_mod(vec![MirInst::Intrinsic(MirIntrinsicOp::Abort)]);

    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        let base_img = StaticLinker::link_standalone(&base_mod, target, OptLevel::O2).unwrap();
        let bits_img = StaticLinker::link_standalone(&bits_mod, target, OptLevel::O2).unwrap();
        assert_eq!(
            bits_img.sections.runtime_stub_bytes, base_img.sections.runtime_stub_bytes,
            "non-abort intrinsics must not emit runtime stubs for {:?}",
            target
        );
        assert!(!bits_img.symbol_offsets.contains_key("__rux_rt_assert_fail"));

        let abort_img = StaticLinker::link_standalone(&abort_mod, target, OptLevel::O2).unwrap();
        assert!(abort_img.symbol_offsets.contains_key("__rux_rt_assert_fail"));
        if matches!(target, TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS) {
            let rep = Arm64VerifierVm::execute_with_report(
                &abort_img.code,
                abort_img.entry_offset,
                0,
                0,
                &[],
            )
            .unwrap();
            assert_eq!(rep.exit_code, 101, "abort exit code mismatch for {:?}", target);
        }
    }
}
