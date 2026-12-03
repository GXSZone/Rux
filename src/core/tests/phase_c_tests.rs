use crate::core::c_abi::{classify_c_abi, CAbiArgClass, CFieldDesc, CFieldKind, CTypeLayout};
use crate::core::cold_meta::{AstColdMeta, ColdStreamKind, FnPtrSig};
use crate::core::ext_meta::{
    AstExtMeta, CfgEnv, CrateType, ExtConfigOp, ExternAbi, ExternFnDecl, ExternLinkLib,
    ExternStaticDecl, FnExportMeta, LinkLibKind, StdModuleMask, StdTierMode,
};
use crate::core::layout::primitive_size_align;
use crate::core::pod_ast::FunctionSignature;
use crate::core::{
    BorrowKind, Span, SymbolId, TargetTriple, TypeId, TypeKind, FN_FLAG_EXPORTED, FN_FLAG_EXTERN,
    FN_FLAG_NO_MANGLE, FN_FLAG_VARIADIC,
};

#[test]
fn test_target_triple_rustc_roundtrip_and_suffixes() {
    let cases = [
        ("x86_64-pc-windows-msvc", TargetTriple::X86_64Windows),
        ("x86_64-pc-windows-gnu", TargetTriple::X86_64Windows),
        ("x86_64-windows", TargetTriple::X86_64Windows),
        ("x86_64-unknown-linux-gnu", TargetTriple::X86_64Linux),
        ("x86_64-unknown-linux-musl", TargetTriple::X86_64Linux),
        ("x86_64-linux", TargetTriple::X86_64Linux),
        ("aarch64-unknown-linux-gnu", TargetTriple::AArch64Linux),
        ("aarch64-linux", TargetTriple::AArch64Linux),
        ("aarch64-apple-darwin", TargetTriple::AArch64MacOS),
        ("aarch64-macos", TargetTriple::AArch64MacOS),
    ];
    for (spec, expected) in cases {
        assert_eq!(TargetTriple::from_rustc_triple(spec), Ok(expected));
        assert_eq!(TargetTriple::parse(spec), Ok(expected));
    }
    assert!(TargetTriple::from_rustc_triple("riscv64gc-unknown-linux-gnu").is_err());

    assert_eq!(
        TargetTriple::X86_64Windows.rustc_triple(),
        "x86_64-pc-windows-msvc"
    );
    assert_eq!(
        TargetTriple::X86_64Linux.rustc_triple(),
        "x86_64-unknown-linux-gnu"
    );
    assert_eq!(
        TargetTriple::AArch64Linux.rustc_triple(),
        "aarch64-unknown-linux-gnu"
    );
    assert_eq!(
        TargetTriple::AArch64MacOS.rustc_triple(),
        "aarch64-apple-darwin"
    );

    assert_eq!(TargetTriple::X86_64Windows.exe_suffix(), ".exe");
    assert_eq!(TargetTriple::X86_64Linux.exe_suffix(), "");
    assert_eq!(TargetTriple::AArch64Linux.exe_suffix(), "");
    assert_eq!(TargetTriple::AArch64MacOS.exe_suffix(), "");

    assert_eq!(
        TargetTriple::X86_64Windows.dylib_prefix_suffix(),
        ("", ".dll")
    );
    assert_eq!(
        TargetTriple::X86_64Linux.dylib_prefix_suffix(),
        ("lib", ".so")
    );
    assert_eq!(
        TargetTriple::AArch64Linux.dylib_prefix_suffix(),
        ("lib", ".so")
    );
    assert_eq!(
        TargetTriple::AArch64MacOS.dylib_prefix_suffix(),
        ("lib", ".dylib")
    );
}

#[test]
fn test_phase_c_fn_signature_flags_and_type_id_kinds_16_to_18() {
    assert_eq!(std::mem::size_of::<FunctionSignature>(), 64);
    assert_eq!(std::mem::size_of::<TypeId>(), 4);
    assert_eq!(FunctionSignature::FN_FLAG_EXTERN, FN_FLAG_EXTERN);
    assert_eq!(FunctionSignature::FN_FLAG_VARIADIC, FN_FLAG_VARIADIC);
    assert_eq!(FunctionSignature::FN_FLAG_NO_MANGLE, FN_FLAG_NO_MANGLE);
    assert_eq!(FunctionSignature::FN_FLAG_EXPORTED, FN_FLAG_EXPORTED);

    let mut sig = FunctionSignature {
        name_hash: 1,
        semantic_hash: 2,
        return_ty: TypeId::I32.0,
        param_types: [0; 4],
        expr_count: 0,
        stmt_count: 0,
        span_start: 0,
        span_end: 0,
        extra_param_digest: 0,
        self_read_mask: 0,
        self_write_mask: 0,
        param_count: 1,
        is_generic: 0,
        _reserved: 0,
    }
    .with_fn_flag(FN_FLAG_EXTERN, true)
    .with_fn_flag(FN_FLAG_VARIADIC, true);
    assert!(sig.is_extern_fn());
    assert!(sig.is_variadic_fn());
    assert!(!sig.is_no_mangle_fn());
    assert!(!sig.is_exported_fn());
    sig.set_fn_flag(FN_FLAG_NO_MANGLE, true);
    sig.set_fn_flag(FN_FLAG_EXPORTED, true);
    assert!(sig.is_no_mangle_fn());
    assert!(sig.is_exported_fn());

    let var = TypeId::c_variadic();
    assert_eq!(var, TypeId::c_variadic());
    assert!(var.is_c_variadic());
    assert!(!var.is_slice());
    assert!(!var.is_extern_opaque());
    assert_eq!(var.classify(), TypeKind::Primitive("CVariadic"));
    assert!(!var.is_copy_default());
    assert!(!var.is_sized_default());
    assert_eq!(primitive_size_align(var), None);

    let slice_u8 = TypeId::slice_of(TypeId::U8);
    let slice_i64 = TypeId::slice_of(TypeId::I64);
    assert_eq!(slice_u8, TypeId::slice_of(TypeId::U8));
    assert_ne!(slice_u8, slice_i64);
    assert!(slice_u8.is_slice());
    assert_eq!(slice_u8.slice_elem_ty(), Some(TypeId::U8));
    assert_eq!(slice_u8.classify(), TypeKind::Primitive("Slice"));
    assert!(!slice_u8.is_copy_default());
    assert!(!slice_u8.is_sized_default());
    assert!(!slice_u8.is_slice_fat_ptr());
    assert_eq!(primitive_size_align(slice_u8), None);

    let ref_slice = TypeId::ref_of_elem(slice_u8, BorrowKind::Shared);
    let mut_ref_slice = TypeId::ref_of_elem(slice_u8, BorrowKind::Mutable);
    let ptr_slice = TypeId::raw_ptr_of(slice_u8, false);
    assert!(ref_slice.is_slice_fat_ptr());
    assert!(mut_ref_slice.is_slice_fat_ptr());
    assert!(ptr_slice.is_slice_fat_ptr());
    assert_eq!(primitive_size_align(ref_slice), Some((16, 8)));
    assert_eq!(primitive_size_align(mut_ref_slice), Some((16, 8)));
    assert_eq!(primitive_size_align(ptr_slice), Some((16, 8)));
    assert!(ref_slice.is_copy_default());
    assert!(!mut_ref_slice.is_copy_default());
    assert!(ptr_slice.is_copy_default());

    let opaque = TypeId::extern_opaque(SymbolId(42));
    assert_eq!(opaque, TypeId::extern_opaque(SymbolId(42)));
    assert_ne!(opaque, TypeId::extern_opaque(SymbolId(43)));
    assert!(opaque.is_extern_opaque());
    assert_eq!(opaque.extern_opaque_sym(), Some(SymbolId(42)));
    assert_eq!(opaque.classify(), TypeKind::Primitive("ExternOpaque"));
    assert!(!opaque.is_copy_default());
    assert!(!opaque.is_sized_default());
    assert_eq!(primitive_size_align(opaque), None);
}

#[test]
fn test_ast_cold_meta_zero_heap_cost_for_ext_meta_and_cfg_env() {
    let mut cold = AstColdMeta::default();
    assert_eq!(cold.heap_bytes(), 0);
    assert_eq!(cold.ext.heap_bytes(), 0);
    assert!(cold.ext.is_empty());

    let mut empty_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut empty_stream);
    assert!(empty_stream.is_empty());

    let mut env = CfgEnv::new(TargetTriple::AArch64MacOS);
    assert_eq!(env.features.capacity(), 0);
    assert_eq!(env.cfgs.capacity(), 0);
    env.features.push("simd".to_string());
    env.cfgs.push(("custom_flag".to_string(), Some("v1".to_string())));
    assert!(env.matches_atom("target_os", Some("macos")));
    assert!(env.matches_atom("target_arch", Some("aarch64")));
    assert!(env.matches_atom("unix", None));
    assert!(!env.matches_atom("windows", None));
    assert!(env.matches_atom("feature", Some("simd")));
    assert!(env.matches_atom("custom_flag", Some("v1")));

    cold.ext.cfg_env = Some(env);
    cold.ext.crate_type = Some(CrateType::parse("cdylib").unwrap());
    cold.ext.std_mode = Some(StdTierMode::NoStd);
    let idx = cold.ext.register_link_lib(ExternLinkLib {
        name: "z".to_string(),
        kind: LinkLibKind::Static,
        modifiers: Vec::new(),
    });
    assert_eq!(idx, 0);
    assert_eq!(
        cold.ext.register_link_lib(ExternLinkLib {
            name: "z".to_string(),
            kind: LinkLibKind::Static,
            modifiers: Vec::new(),
        }),
        0
    );
    cold.ext.register_extern_fn(ExternFnDecl {
        local_name: SymbolId(1),
        link_name: "printf".to_string(),
        lib_name: Some("c".to_string()),
        abi: ExternAbi::C,
        params: vec![TypeId::raw_ptr_of(TypeId::U8, false)],
        return_ty: TypeId::I32,
        is_variadic: true,
        is_unsafe: true,
        span: Span::new(0, 10),
    });
    cold.ext.register_extern_static(ExternStaticDecl {
        local_name: SymbolId(2),
        link_name: "environ".to_string(),
        ty: TypeId::raw_ptr_of(TypeId::U8, true),
        is_mut: false,
        span: Span::new(11, 20),
    });
    cold.ext.register_fn_export(FnExportMeta {
        fn_idx: 0,
        abi: ExternAbi::C,
        export_name: Some("rux_entry".to_string()),
        no_mangle: false,
        link_section: None,
    });
    assert!(cold.heap_bytes() > 0);
    assert!(cold.ext.heap_bytes() > 0);

    let view = cold.pools().ext.view();
    assert_eq!(view.link_libs.len(), 1);
    assert_eq!(view.extern_fns.len(), 1);
    assert_eq!(view.extern_statics.len(), 1);
    assert_eq!(view.fn_exports.len(), 1);
    assert!(view.cfg_env.is_some());
    assert_eq!(view.crate_type, Some(CrateType::Cdylib));
    assert_eq!(view.std_mode, Some(StdTierMode::NoStd));

    cold.pools_mut()
        .ext
        .apply_config(crate::core::ext_meta::ExtConfigOp::SetCrateType(Some(
            CrateType::Staticlib,
        )));
    assert_eq!(cold.pools().ext.view().crate_type, Some(CrateType::Staticlib));

    let mut populated_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut populated_stream);
    assert!(!populated_stream.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
    assert_eq!(AstExtMeta::default().heap_bytes(), 0);
}

#[test]
fn test_classify_c_abi_win64_sysv64_and_aapcs64() {
    let i32_t = CTypeLayout::scalar_int(4, 4);
    let i64_t = CTypeLayout::scalar_int(8, 8);
    let f32_t = CTypeLayout::scalar_fp(false);
    let f64_t = CTypeLayout::scalar_fp(true);

    let s8_int = CTypeLayout::aggregate(
        8,
        4,
        &[
            CFieldDesc { offset: 0, size: 4, kind: CFieldKind::Int },
            CFieldDesc { offset: 4, size: 4, kind: CFieldKind::Int },
        ],
    );
    let s3_odd = CTypeLayout::aggregate(
        3,
        1,
        &[
            CFieldDesc { offset: 0, size: 1, kind: CFieldKind::Int },
            CFieldDesc { offset: 1, size: 1, kind: CFieldKind::Int },
            CFieldDesc { offset: 2, size: 1, kind: CFieldKind::Int },
        ],
    );
    let s16_mixed = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::F64 },
        ],
    );
    let s16_pair_gp = CTypeLayout::aggregate(
        16,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::Int },
        ],
    );
    let s24_big = CTypeLayout::aggregate(
        24,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::Int },
            CFieldDesc { offset: 16, size: 8, kind: CFieldKind::Int },
        ],
    );
    let hfa_3f32 = CTypeLayout::aggregate(
        12,
        4,
        &[
            CFieldDesc { offset: 0, size: 4, kind: CFieldKind::F32 },
            CFieldDesc { offset: 4, size: 4, kind: CFieldKind::F32 },
            CFieldDesc { offset: 8, size: 4, kind: CFieldKind::F32 },
        ],
    );
    let hfa_4f64 = CTypeLayout::aggregate(
        32,
        8,
        &[
            CFieldDesc { offset: 0, size: 8, kind: CFieldKind::F64 },
            CFieldDesc { offset: 8, size: 8, kind: CFieldKind::F64 },
            CFieldDesc { offset: 16, size: 8, kind: CFieldKind::F64 },
            CFieldDesc { offset: 24, size: 8, kind: CFieldKind::F64 },
        ],
    );

    // Win64: 1/2/4/8B structs pass/return in GP; 3B and 16B pass IndirectByVal / return IndirectSret.
    let win_sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Windows,
        &[s8_int, s3_odd, s16_mixed, f64_t],
        s16_mixed,
        true,
    );
    assert!(win_sig.is_variadic);
    assert_eq!(win_sig.fixed_param_count, 4);
    assert_eq!(
        win_sig.ret,
        CAbiArgClass::IndirectSret { size: 16, align: 8 }
    );
    assert_eq!(
        win_sig.params,
        vec![
            CAbiArgClass::DirectGp { bytes: 8 },
            CAbiArgClass::IndirectByVal { size: 3, align: 1 },
            CAbiArgClass::IndirectByVal { size: 16, align: 8 },
            CAbiArgClass::DirectFp { is_f64: true },
        ]
    );
    let win_ret8 = classify_c_abi(
        ExternAbi::System,
        TargetTriple::X86_64Windows,
        &[i32_t],
        s8_int,
        false,
    );
    assert_eq!(win_ret8.ret, CAbiArgClass::DirectGp { bytes: 8 });
    assert!(ExternAbi::C.is_c_abi());
    assert!(!ExternAbi::Rust.is_c_abi());
    assert!(win_sig.has_sret());
    assert!(!win_ret8.has_sret());

    // Win64 5B/7B aggregates pass IndirectByVal / return IndirectSret; SysV64 { f32, f32 } -> DirectFp(f64).
    let s5_odd = CTypeLayout::aggregate(
        5,
        1,
        &[
            CFieldDesc { offset: 0, size: 4, kind: CFieldKind::Int },
            CFieldDesc { offset: 4, size: 1, kind: CFieldKind::Int },
        ],
    );
    let win_odd5 = classify_c_abi(ExternAbi::C, TargetTriple::X86_64Windows, &[s5_odd], s5_odd, false);
    assert_eq!(win_odd5.ret, CAbiArgClass::IndirectSret { size: 5, align: 1 });
    assert_eq!(win_odd5.params, vec![CAbiArgClass::IndirectByVal { size: 5, align: 1 }]);

    let s8_two_f32 = CTypeLayout::aggregate(
        8,
        4,
        &[
            CFieldDesc { offset: 0, size: 4, kind: CFieldKind::F32 },
            CFieldDesc { offset: 4, size: 4, kind: CFieldKind::F32 },
        ],
    );
    let s8_unaligned = CTypeLayout::aggregate(
        8,
        1,
        &[CFieldDesc { offset: 1, size: 4, kind: CFieldKind::Int }],
    );
    let sysv_edge = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Linux,
        &[s8_two_f32, s8_unaligned],
        s8_two_f32,
        false,
    );
    assert_eq!(sysv_edge.ret, CAbiArgClass::DirectFp { is_f64: true });
    assert_eq!(
        sysv_edge.params,
        vec![
            CAbiArgClass::DirectFp { is_f64: true },
            CAbiArgClass::IndirectByVal { size: 8, align: 1 },
        ]
    );

    // SysV64: 16B mixed -> MixedGpFp, >16B sret consumes rdi leaving 5 GP regs so 5th GP + 16B PairGp spills!
    let sysv_sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::X86_64Linux,
        &[s16_mixed, i64_t, i64_t, i64_t, i64_t, s16_pair_gp],
        s24_big,
        false,
    );
    assert_eq!(
        sysv_sig.ret,
        CAbiArgClass::IndirectSret { size: 24, align: 8 }
    );
    assert_eq!(
        sysv_sig.params,
        vec![
            CAbiArgClass::MixedGpFp {
                first_is_fp: false,
                second_is_fp: true,
            },
            CAbiArgClass::DirectGp { bytes: 8 },
            CAbiArgClass::DirectGp { bytes: 8 },
            CAbiArgClass::DirectGp { bytes: 8 },
            CAbiArgClass::DirectGp { bytes: 8 },
            CAbiArgClass::IndirectByVal { size: 16, align: 8 },
        ]
    );

    // AAPCS64 (Linux & macOS): HFA up to 4x f64 (32B), sret via x8 does NOT consume x0..x7!
    for target in [TargetTriple::AArch64Linux, TargetTriple::AArch64MacOS] {
        let arm_hfa = classify_c_abi(
            ExternAbi::C,
            target,
            &[hfa_3f32, f32_t, hfa_4f64],
            hfa_4f64,
            false,
        );
        assert_eq!(
            arm_hfa.ret,
            CAbiArgClass::Hfa {
                is_f64: true,
                count: 4,
            }
        );
        assert_eq!(
            arm_hfa.params,
            vec![
                CAbiArgClass::Hfa {
                    is_f64: false,
                    count: 3,
                },
                CAbiArgClass::DirectFp { is_f64: false },
                CAbiArgClass::Hfa {
                    is_f64: true,
                    count: 4,
                },
            ]
        );

        let arm_sret = classify_c_abi(
            ExternAbi::C,
            target,
            &[s16_pair_gp, s16_pair_gp, s16_pair_gp, s16_pair_gp, s24_big],
            s24_big,
            true,
        );
        assert!(arm_sret.is_variadic);
        assert_eq!(
            arm_sret.ret,
            CAbiArgClass::IndirectSret { size: 24, align: 8 }
        );
        assert_eq!(
            arm_sret.params,
            vec![
                CAbiArgClass::PairGp {
                    lo_bytes: 8,
                    hi_bytes: 8,
                },
                CAbiArgClass::PairGp {
                    lo_bytes: 8,
                    hi_bytes: 8,
                },
                CAbiArgClass::PairGp {
                    lo_bytes: 8,
                    hi_bytes: 8,
                },
                CAbiArgClass::PairGp {
                    lo_bytes: 8,
                    hi_bytes: 8,
                },
                CAbiArgClass::IndirectByVal { size: 24, align: 8 },
            ]
        );
    }
}

#[test]
fn test_fn_ptr_abi_interning_distinguishes_rust_c_and_variadic() {
    let mut cold = AstColdMeta::default();
    let base_sig = FnPtrSig {
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        is_unsafe: false,
        hrtb_lifetimes: Vec::new(),
        span: Span::new(0, 12),
    };

    let rust_ty = cold.intern_fn_ptr(base_sig.clone());
    let rust_ty_dup = cold.intern_fn_ptr_with_abi(base_sig.clone(), ExternAbi::Rust, false);
    let c_ty = cold.intern_fn_ptr_with_abi(base_sig.clone(), ExternAbi::C, false);
    let c_ty_dup = cold.intern_fn_ptr_with_abi(base_sig.clone(), ExternAbi::C, false);
    let c_var_ty = cold.intern_fn_ptr_with_abi(base_sig.clone(), ExternAbi::C, true);
    let sys_ty = cold.intern_fn_ptr_with_abi(base_sig, ExternAbi::System, false);

    assert_eq!(rust_ty, rust_ty_dup);
    assert_eq!(c_ty, c_ty_dup);
    assert_ne!(rust_ty, c_ty);
    assert_ne!(c_ty, c_var_ty);
    assert_ne!(c_ty, sys_ty);

    assert_eq!(
        cold.fn_ptr_abi(rust_ty.fn_ptr_idx().unwrap()),
        (ExternAbi::Rust, false)
    );
    assert_eq!(
        cold.fn_ptr_abi(c_ty.fn_ptr_idx().unwrap()),
        (ExternAbi::C, false)
    );
    assert_eq!(
        cold.fn_ptr_abi(c_var_ty.fn_ptr_idx().unwrap()),
        (ExternAbi::C, true)
    );
    assert_eq!(
        cold.fn_ptr_abi(sys_ty.fn_ptr_idx().unwrap()),
        (ExternAbi::System, false)
    );
    assert!(cold.ext.heap_bytes() > 0);
}

#[test]
fn test_std_module_mask_and_ext_config_semantic_hash_contract() {
    assert_eq!(StdModuleMask::default(), StdModuleMask::NONE);
    assert!(StdModuleMask::NONE.is_empty());
    assert_eq!(StdModuleMask::ALL.0, 0x3F);

    let mut mask = StdModuleMask::NONE;
    mask.insert(StdModuleMask::CORE_ALLOC);
    assert!(!mask.is_empty());
    assert!(mask.contains(StdModuleMask::CORE_ALLOC));
    assert!(!mask.contains(StdModuleMask::IO_FS));

    let combined = mask.union(StdModuleMask::PANIC_TLS).union(StdModuleMask::NET_TIME);
    assert!(combined.contains(StdModuleMask::CORE_ALLOC));
    assert!(combined.contains(StdModuleMask::PANIC_TLS));
    assert!(combined.contains(StdModuleMask::NET_TIME));
    assert!(!combined.contains(StdModuleMask::SYNC_THREAD));
    assert!(StdModuleMask::ALL.contains(combined));

    let mut cold = AstColdMeta::default();
    assert_eq!(cold.ext.view().std_mask, StdModuleMask::NONE);
    assert!(cold.ext.is_empty());
    let mut no_std_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut no_std_stream);
    assert!(no_std_stream.is_empty());
    assert_eq!(cold.heap_bytes(), 0);

    cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(
        StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS),
    ));
    assert!(!cold.ext.is_empty());
    assert_eq!(
        cold.ext.view().std_mask,
        StdModuleMask::CORE_ALLOC.union(StdModuleMask::IO_FS)
    );
    assert_eq!(cold.heap_bytes(), 0);

    let mut std_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut std_stream);
    assert!(!std_stream.is_empty());

    cold.pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));
    let mut all_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut all_stream);
    assert_ne!(std_stream, all_stream);

    cold.pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::NONE));
    assert!(cold.ext.is_empty());
    let mut reset_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut reset_stream);
    assert!(reset_stream.is_empty());
}
