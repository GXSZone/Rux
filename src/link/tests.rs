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
            opt_stats: MirOptStats::default(),
        }],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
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
        opt_stats: MirOptStats::default(),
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
                args: [0; crate::mir::MAX_CALL_ARGS],
                arg_count: 0,
                ptr_arg_mask: 0,
                deref_arg_mask: 0,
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
        opt_stats: MirOptStats::default(),
    };

    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    name_to_fn.insert("keep_big_prefix".to_string(), 1);
    let module = MirModule {
        functions: vec![main_fn, helper],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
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
        opt_stats: MirOptStats::default(),
    };

    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let main_mod = MirModule {
        functions: vec![main_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: name_to_fn.clone(),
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
        opt_stats: MirOptStats::default(),
    };
    let assert_mod = MirModule {
        functions: vec![assert_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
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
        opt_stats: MirOptStats::default(),
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let module = MirModule {
        functions: vec![pure_fn],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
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
