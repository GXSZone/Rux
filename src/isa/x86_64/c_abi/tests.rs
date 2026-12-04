use super::*;
use crate::core::c_abi::{classify_c_abi, CFieldDesc, CFieldKind, CTypeLayout};
use crate::core::{SymbolId, TargetTriple};
use crate::isa::x86_64::emit_object_with_c_abi;
use crate::isa::CAbiEmitContext;
use crate::mir::{MirExternImport, MirFloatOp, MirOptStats, MirPtrOp};

fn make_c_fn(
    name: &str,
    agg_slots: usize,
    insts: Vec<MirInst>,
    call_args_pool: Vec<CallArgEntry>,
    float_consts: Vec<u64>,
    c_abi_sig_idx: Option<u32>,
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

fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn test_win64_call_extern_positional_and_variadic_mirroring() {
    let sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Windows,
        &[CTypeLayout::scalar_int(8, 8)],
        CTypeLayout::scalar_int(4, 4),
        true,
    );
    let imp = MirExternImport {
        link_name: "printf_like".to_string(),
        lib_name: Some("ucrtbase.dll".to_string()),
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: true,
    };
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[imp],
    };
    let mf = make_c_fn(
        "caller_win64_var",
        2,
        vec![
            MirInst::LoadImm64 { dst: 0, lo: 0x1000, hi: 0 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 1,
                is_f64: false,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 3,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::LoadImm { dst: 4, imm: 99 },
            MirInst::CallExtern {
                dst: 5,
                ext_idx: 0,
                arg_start: 0,
                arg_count: 5,
                ret_flags: 0,
            },
            MirInst::Ret { src: 5 },
        ],
        vec![
            CallArgEntry::new(0, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_FP, CallArgEntry::KIND_F32),
            CallArgEntry::new(3, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(4, 0, CallArgEntry::KIND_GP32),
        ],
        vec![0x4009_21FB_5444_2D18u64, 0x3FC0_0000u64],
        None,
    );

    let obj = emit_object_with_c_abi(&mf, AbiKind::Win64, true, ctx);
    // Win64 DynImport emits 6B `call qword ptr [rip + disp32]` (`FF 15 00 00 00 00`).
    assert_eq!(obj.relocs.len(), 4); // 3 float consts + 1 DynImport
    let dyn_reloc = obj
        .relocs
        .iter()
        .find(|r| matches!(r.target, RelocTarget::DynImport { group_idx: u16::MAX, sym_idx: 0 }))
        .expect("missing Win64 DynImport reloc");
    assert_eq!(
        &obj.code[dyn_reloc.call_offset..dyn_reloc.call_offset + 6],
        &[0xFF, 0x15, 0x00, 0x00, 0x00, 0x00]
    );
    // Variadic FP mirroring:
    // pos 1 f64: movq rdx, xmm1 -> 66 48 0F 7E CA
    assert!(has_bytes(&obj.code, &[0x66, 0x48, 0x0F, 0x7E, 0xCA]));
    // pos 2 f32: movd r8d, xmm2 -> 66 41 0F 7E D0
    assert!(has_bytes(&obj.code, &[0x66, 0x41, 0x0F, 0x7E, 0xD0]));
    // pos 3 f64: movq r9, xmm3 -> 66 49 0F 7E D9
    assert!(has_bytes(&obj.code, &[0x66, 0x49, 0x0F, 0x7E, 0xD9]));
    // pos 4 arg: mov [rsp + 32], eax -> 89 44 24 20
    assert!(has_bytes(&obj.code, &[0x89, 0x44, 0x24, 0x20]));
}

#[test]
fn test_win64_sret_and_byval_and_small_struct() {
    let s8 = CTypeLayout::aggregate(
        8,
        4,
        &[
            CFieldDesc { offset: 0, size: 4, kind: CFieldKind::Int },
            CFieldDesc { offset: 4, size: 4, kind: CFieldKind::Int },
        ],
    );
    let s24 = CTypeLayout::aggregate(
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
        TargetTriple::X86_64Windows,
        &[s8, s24],
        s24,
        false,
    );
    assert!(sig.has_sret());
    assert_eq!(sig.params[0], CAbiArgClass::DirectGp { bytes: 8 });
    assert_eq!(sig.params[1], CAbiArgClass::IndirectByVal { size: 24, align: 8 });

    let imp = MirExternImport {
        link_name: "take_and_ret".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: false,
    };
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[imp],
    };
    let mf = make_c_fn(
        "caller_win64_sret",
        16,
        vec![
            MirInst::CallExtern {
                dst: 0,
                ext_idx: 0,
                arg_start: 0,
                arg_count: 3,
                ret_flags: CallArgEntry::IS_WIDE64,
            },
            MirInst::Ret { src: 0 },
        ],
        vec![
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_BYVAL_COPY),
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_BYVAL_COPY),
            CallArgEntry::new(8, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_SRET),
        ],
        Vec::new(),
        None,
    );
    let obj = emit_object_with_c_abi(&mf, AbiKind::Win64, false, ctx);
    // sret in rcx (`48 8D 4D`), 8B struct loaded into rdx (`48 8B 55`), byval copy ptr in r8 (`4C 8D 44 24 20`).
    assert!(has_bytes(&obj.code, &[0x48, 0x8D, 0x4D]));
    assert!(has_bytes(&obj.code, &[0x48, 0x8B, 0x55]));
    assert!(has_bytes(&obj.code, &[0x4C, 0x8D, 0x44, 0x24, 0x20]));
}

#[test]
fn test_sysv64_call_extern_independent_counters_variadic_and_eightbytes() {
    let pair_gp = CTypeLayout::aggregate(
        12,
        4,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 4, kind: CFieldKind::Int },
        ],
    );
    let mixed = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::F64 },
        ],
    );
    let big = CTypeLayout::aggregate(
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
        TargetTriple::X86_64Linux,
        &[
            pair_gp,
            CTypeLayout::scalar_fp(true),
            mixed,
            big,
        ],
        mixed,
        true,
    );
    assert_eq!(sig.params[0], CAbiArgClass::PairGp { lo_bytes: 8, hi_bytes: 4 });
    assert_eq!(sig.params[1], CAbiArgClass::DirectFp { is_f64: true });
    assert_eq!(
        sig.params[2],
        CAbiArgClass::MixedGpFp {
            first_is_fp: false,
            second_is_fp: true
        }
    );
    assert_eq!(sig.params[3], CAbiArgClass::IndirectByVal { size: 24, align: 8 });
    assert_eq!(
        sig.ret,
        CAbiArgClass::MixedGpFp {
            first_is_fp: false,
            second_is_fp: true
        }
    );

    let imp = MirExternImport {
        link_name: "sysv_var".to_string(),
        lib_name: Some("libc.so.6".to_string()),
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: true,
    };
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[imp],
    };
    let mf = make_c_fn(
        "caller_sysv_var",
        16,
        vec![
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 0,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::CallExtern {
                dst: 2,
                ext_idx: 0,
                arg_start: 0,
                arg_count: 6,
                ret_flags: 0,
            },
            MirInst::Ret { src: 2 },
        ],
        vec![
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_BYVAL_COPY),
            CallArgEntry::new(0, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(4, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_BYVAL_COPY),
            CallArgEntry::new(8, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_BYVAL_COPY),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(12, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_SRET),
        ],
        vec![0x4009_21FB_5444_2D18u64],
        None,
    );

    let obj = emit_object_with_c_abi(&mf, AbiKind::SysV64, true, ctx);
    let dyn_reloc = obj
        .relocs
        .iter()
        .find(|r| matches!(r.target, RelocTarget::DynImport { group_idx: u16::MAX, sym_idx: 0 }))
        .expect("missing SysV64 DynImport reloc");
    // SysV64 emits 5B `call rel32` (`E8 00 00 00 00`).
    assert_eq!(obj.code[dyn_reloc.call_offset], 0xE8);
    // 3 XMM regs used (xmm0 for arg1, xmm1 for arg2 second eightbyte, xmm2 for trailing var f64) => `mov eax, 3` (`B8 03 00 00 00`) right before `call`.
    assert_eq!(
        &obj.code[dyn_reloc.call_offset - 5..dyn_reloc.call_offset],
        &[0xB8, 0x03, 0x00, 0x00, 0x00]
    );
    // MixedGpFp return stores RAX at +0 and XMM0 at +8 into sret buffer (`r11` base).
    assert!(has_bytes(&obj.code, &[0x49, 0x89, 0x03])); // mov [r11], rax
    assert!(has_bytes(&obj.code, &[0xF2, 0x41, 0x0F, 0x11, 0x43, 0x08])); // movsd [r11 + 8], xmm0
}

#[test]
fn test_c_abi_indirect_call_preserves_sysv_al_via_r11() {
    let sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Linux,
        &[CTypeLayout::scalar_int(4, 4)],
        CTypeLayout::scalar_int(4, 4),
        true,
    );
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[],
    };
    let mf = make_c_fn(
        "call_c_fn_ptr",
        2,
        vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::CallIndirect {
                dst: 2,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 3,
                ret_flags: 0,
            },
            MirInst::Ret { src: 2 },
        ],
        vec![
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_C_ABI_SIG),
        ],
        vec![0x4000_0000_0000_0000u64],
        None,
    );

    let obj = emit_object_with_c_abi(&mf, AbiKind::SysV64, true, ctx);
    // Indirect call loads fn ptr into r11 (`4C 8B 5D` / `4C 8B 9D`), sets `mov eax, 1` (`B8 01 00 00 00`), and executes `call r11` (`41 FF D3`).
    assert!(has_bytes(&obj.code, &[0x4C, 0x8B, 0x5D]) || has_bytes(&obj.code, &[0x4C, 0x8B, 0x9D]));
    assert!(has_bytes(&obj.code, &[0xB8, 0x01, 0x00, 0x00, 0x00, 0x41, 0xFF, 0xD3]));
}

#[test]
fn test_extern_c_callee_prologue_epilogue_win64_and_sysv64() {
    let s24 = CTypeLayout::aggregate(
        24,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 16, size: 8, kind: CFieldKind::Int },
        ],
    );
    let win_sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Windows,
        &[CTypeLayout::scalar_int(4, 4), CTypeLayout::scalar_fp(true)],
        s24,
        false,
    );
    let sysv_sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Linux,
        &[CTypeLayout::scalar_int(4, 4), CTypeLayout::scalar_fp(true)],
        s24,
        false,
    );

    let callee = make_c_fn(
        "c_callback_sret",
        2,
        vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 1,
                param_idx: 1,
                is_f64: true,
            }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 2,
            }),
            MirInst::Ret { src: 0 },
        ],
        Vec::new(),
        Vec::new(),
        Some(0),
    );

    let win_obj = emit_object_with_c_abi(
        &callee,
        AbiKind::Win64,
        true,
        CAbiEmitContext {
            c_abi_sigs: &[win_sig],
            extern_imports: &[],
        },
    );
    // Win64: sret in rcx (`48 89 4D`), param0 in rdx (`89 D2` or `41 89 D2` into LEAF_POOL), param1 in xmm2 (`F2 ... 10`).
    assert!(has_bytes(&win_obj.code, &[0x48, 0x89, 0x4D]));
    // Win64 Ret reloads sret_ptr_slot into rax (`48 8B 45`).
    assert!(has_bytes(&win_obj.code, &[0x48, 0x8B, 0x45]));

    let sysv_obj = emit_object_with_c_abi(
        &callee,
        AbiKind::SysV64,
        true,
        CAbiEmitContext {
            c_abi_sigs: &[sysv_sig],
            extern_imports: &[],
        },
    );
    // SysV64: sret in rdi (`48 89 7D`), param0 in rsi (`41 89 F2` -> r10d), param1 in xmm0, Ret reloads sret into rax (`48 8B 45`).
    assert!(has_bytes(&sysv_obj.code, &[0x48, 0x89, 0x7D]));
    assert!(has_bytes(&sysv_obj.code, &[0x48, 0x8B, 0x45]));
}

#[test]
fn test_sysv64_callee_pair_gp_and_mixed_gp_fp_return_unpacking() {
    let mixed = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::F64 },
        ],
    );
    let sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Linux,
        &[mixed],
        mixed,
        false,
    );
    let callee = make_c_fn(
        "sysv_mixed_cb",
        8,
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 2,
                param_idx: 1,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Ret { src: 0 },
        ],
        Vec::new(),
        Vec::new(),
        Some(0),
    );
    let obj = emit_object_with_c_abi(
        &callee,
        AbiKind::SysV64,
        true,
        CAbiEmitContext {
            c_abi_sigs: &[sig],
            extern_imports: &[],
        },
    );
    // Param 0 (MixedGpFp): moves rdi -> rax (`48 89 F8`), stores rax (`48 89 45`) and xmm0 (`F2 0F 11 45`) into staging buffer.
    assert!(has_bytes(&obj.code, &[0x48, 0x89, 0xF8]));
    assert!(has_bytes(&obj.code, &[0x48, 0x89, 0x45]));
    assert!(has_bytes(&obj.code, &[0xF2, 0x0F, 0x11, 0x45]));
    // Epilogue reloads ret_staging_slot into rax (`48 8B 45`) and xmm0 (`F2 0F 10 45`).
    assert!(has_bytes(&obj.code, &[0x48, 0x8B, 0x45]));
    assert!(has_bytes(&obj.code, &[0xF2, 0x0F, 0x10, 0x45]));
}

#[test]
fn test_sysv64_variadic_zero_xmm_sets_al_zero_and_sret_leaves_xmm0() {
    let s24 = CTypeLayout::aggregate(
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
        TargetTriple::X86_64Linux,
        &[CTypeLayout::scalar_int(4, 4)],
        s24,
        true,
    );
    let imp = MirExternImport {
        link_name: "var_zero_fp".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: true,
    };
    let ctx = CAbiEmitContext {
        c_abi_sigs: &[sig],
        extern_imports: &[imp],
    };
    let mf = make_c_fn(
        "caller_sysv_zero_xmm",
        8,
        vec![
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::CallExtern {
                dst: 1,
                ext_idx: 0,
                arg_start: 0,
                arg_count: 2,
                ret_flags: CallArgEntry::IS_WIDE64,
            },
            MirInst::Ret { src: 1 },
        ],
        vec![
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_SRET),
        ],
        Vec::new(),
        None,
    );
    let obj = emit_object_with_c_abi(&mf, AbiKind::SysV64, true, ctx);
    let dyn_reloc = obj
        .relocs
        .iter()
        .find(|r| matches!(r.target, RelocTarget::DynImport { group_idx: u16::MAX, sym_idx: 0 }))
        .unwrap();
    // 0 XMM regs used => `xor eax, eax` (`31 C0`) immediately before `call rel32` (`E8`).
    assert_eq!(&obj.code[dyn_reloc.call_offset - 2..dyn_reloc.call_offset], &[0x31, 0xC0]);
    // sret ptr in rdi (`48 8D 7D`), user GP arg 0 in rsi (`89 C6` / `89 CE` etc.).
    assert!(has_bytes(&obj.code, &[0x48, 0x8D, 0x7D]));
}
