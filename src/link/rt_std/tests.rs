use super::*;
use crate::core::{OptLevel, SymbolId, TargetTriple};
use crate::link::{HostRuntimeCallbacks, StaticLinker};
use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats, StdRtOp};
use std::collections::HashMap;

fn load_imm64(dst: u16, val: u64) -> MirInst {
    MirInst::LoadImm64 {
        dst,
        lo: val as u32,
        hi: (val >> 32) as u32,
    }
}

fn make_fn(name: &str, insts: Vec<MirInst>) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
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
        c_abi_sig_idx: None,
        export_symbol: None,
        c_call_metas: Vec::new(), debug_meta: None,
    }
}

fn make_module(functions: Vec<MirFunction>) -> MirModule {
    MirModule {
        functions,
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: HashMap::new(),
        vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: Vec::new(), source_files: None,
    }
}

#[test]
fn test_nostd_module_emits_zero_std_rt_bytes_and_zero_mask() {
    let nostd = make_module(vec![make_fn(
        "main",
        vec![MirInst::LoadImm { dst: 0, imm: 42 }, MirInst::Ret { src: 0 }],
    )]);

    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        for opt in [OptLevel::O0, OptLevel::O2] {
            let img = StaticLinker::link_standalone(&nostd, target, opt).unwrap();
            assert_eq!(img.std_rt_mask, 0, "target={:?}, opt={:?}", target, opt);
            assert!(!img.has_std_rt());
            assert!(img.ext_dyn_imports.is_empty());
            assert_eq!(img.sections.runtime_stub_bytes, 0);
        }
    }
}

#[test]
fn test_std_rt_links_all_ten_ops_for_all_four_targets() {
    let entry = make_fn(
        "main",
        vec![
            load_imm64(0, 64),
            load_imm64(1, 32),
            load_imm64(2, 128),
            MirInst::StdRt { op: StdRtOp::Alloc, dst: 3, a: 0, b: 1, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::AllocZeroed, dst: 4, a: 0, b: 1, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::Realloc, dst: 5, a: 3, b: 2, c: 1 },
            MirInst::StdRt { op: StdRtOp::Dealloc, dst: u16::MAX, a: 5, b: 2, c: 1 },
            MirInst::StdRt { op: StdRtOp::Dealloc, dst: u16::MAX, a: 4, b: 0, c: 1 },
            MirInst::StdRt { op: StdRtOp::TlsGet, dst: 6, a: 0, b: 1, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::CatchUnwind, dst: 7, a: 0, b: 1, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::UnwindPush, dst: 8, a: 0, b: 1, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::UnwindPop, dst: u16::MAX, a: 8, b: u16::MAX, c: u16::MAX },
            load_imm64(9, 0),
            MirInst::JumpIfZero { cond_reg: 9, target_label: 1 },
            MirInst::StdRt { op: StdRtOp::UnwindRaise, dst: u16::MAX, a: 7, b: u16::MAX, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::PanicAbort, dst: u16::MAX, a: 0, b: 9, c: u16::MAX },
            MirInst::Label(1),
            MirInst::LoadImm { dst: 10, imm: 0 },
            MirInst::Ret { src: 10 },
        ],
    );
    let m = make_module(vec![entry]);

    let expected_syms = [
        SYM_ALLOC,
        SYM_ALLOC_ZEROED,
        SYM_REALLOC,
        SYM_DEALLOC,
        SYM_TLS_GET,
        SYM_PANIC_ABORT,
        SYM_CATCH_UNWIND,
        SYM_UNWIND_PUSH,
        SYM_UNWIND_POP,
        SYM_UNWIND_RAISE,
    ];

    for target in [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ] {
        for opt in [OptLevel::O0, OptLevel::O2] {
            let img = StaticLinker::link_standalone(&m, target, opt).unwrap();
            assert_eq!(
                img.std_rt_mask,
                STD_RT_ALLOC | STD_RT_TLS | STD_RT_PANIC | STD_RT_UNWIND
            );
            assert!(img.has_std_rt());
            assert_eq!(img.ext_dyn_imports.len(), 1);
            assert_eq!(img.ext_dyn_imports[0].lib_name, std_os_lib_name(target));
            for sym in expected_syms {
                assert!(
                    img.symbol_offsets.contains_key(sym),
                    "missing {} for {:?} {:?}",
                    sym,
                    target,
                    opt
                );
            }
        }
    }
}

#[test]
fn test_host_jit_links_std_rt_with_callbacks_and_no_ext_dyn_imports() {
    let entry = make_fn(
        "main",
        vec![
            load_imm64(0, 16),
            load_imm64(1, 8),
            MirInst::StdRt { op: StdRtOp::Alloc, dst: 2, a: 0, b: 1, c: u16::MAX },
            MirInst::StdRt { op: StdRtOp::Dealloc, dst: u16::MAX, a: 2, b: 0, c: 1 },
            MirInst::LoadImm { dst: 3, imm: 7 },
            MirInst::Ret { src: 3 },
        ],
    );
    let m = make_module(vec![entry]);

    let missing_cb = HostRuntimeCallbacks::default();
    assert!(StaticLinker::link_host_jit(&m, OptLevel::O0, missing_cb).is_err());

    let mut ok_cb = HostRuntimeCallbacks::default();
    ok_cb.std_cb = StdHostCallbacks {
        heap_alloc_fn: 0x1000,
        heap_dealloc_fn: 0x2000,
        ..Default::default()
    };
    let img = StaticLinker::link_host_jit(&m, OptLevel::O2, ok_cb).unwrap();
    assert_eq!(img.std_rt_mask, STD_RT_ALLOC);
    assert!(img.ext_dyn_imports.is_empty());
    assert!(img.symbol_offsets.contains_key(SYM_ALLOC));
    assert!(img.symbol_offsets.contains_key(SYM_DEALLOC));
}

#[test]
fn test_std_rt_mask_isolation_for_tls_panic_and_unwind_subsets() {
    let tls_mod = make_module(vec![make_fn(
        "main",
        vec![
            load_imm64(0, 0),
            load_imm64(1, 0),
            MirInst::StdRt { op: StdRtOp::TlsGet, dst: 2, a: 0, b: 1, c: u16::MAX },
            MirInst::Ret { src: 2 },
        ],
    )]);
    let tls_img =
        StaticLinker::link_standalone(&tls_mod, TargetTriple::X86_64Windows, OptLevel::O0).unwrap();
    assert_eq!(tls_img.std_rt_mask, STD_RT_TLS);
    assert!(tls_img.symbol_offsets.contains_key(SYM_TLS_GET));
    assert!(!tls_img.symbol_offsets.contains_key(SYM_ALLOC));

    let panic_mod = make_module(vec![make_fn(
        "main",
        vec![
            load_imm64(0, 0),
            load_imm64(1, 0),
            MirInst::StdRt { op: StdRtOp::PanicAbort, dst: u16::MAX, a: 0, b: 1, c: u16::MAX },
            MirInst::LoadImm { dst: 2, imm: 101 },
            MirInst::Ret { src: 2 },
        ],
    )]);
    let panic_img =
        StaticLinker::link_standalone(&panic_mod, TargetTriple::X86_64Linux, OptLevel::O2).unwrap();
    assert_eq!(panic_img.std_rt_mask, STD_RT_PANIC);
    assert!(panic_img.symbol_offsets.contains_key(SYM_PANIC_ABORT));
    assert!(!panic_img.symbol_offsets.contains_key(SYM_TLS_GET));

    let uw_mod = make_module(vec![make_fn(
        "main",
        vec![
            load_imm64(0, 0),
            load_imm64(1, 0),
            MirInst::StdRt { op: StdRtOp::CatchUnwind, dst: 2, a: 0, b: 1, c: u16::MAX },
            MirInst::Ret { src: 2 },
        ],
    )]);
    let uw_img =
        StaticLinker::link_standalone(&uw_mod, TargetTriple::AArch64MacOS, OptLevel::O0).unwrap();
    assert_eq!(uw_img.std_rt_mask, STD_RT_UNWIND);
    assert!(uw_img.symbol_offsets.contains_key(SYM_CATCH_UNWIND));
}
