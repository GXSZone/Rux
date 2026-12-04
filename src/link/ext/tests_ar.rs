use super::tests::{
    ar_push_member, build_coff_import_member, build_gnu_ar, make_rux_obj, CoffBuilder, CoffSecSpec,
    CoffSymSpec, Elf64Builder, ElfSecSpec, ElfSymSpec,
};
use super::ar::{parse_coff_import_header, ArArchive, ArVariant};
use super::coff::IMAGE_FILE_MACHINE_AMD64;
use super::{ExtInput, ExtLinkOptions};
use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::ext_meta::{ExternAbi, LinkLibKind};
use crate::core::{OptLevel, SymbolId, TargetTriple};
use crate::isa::{CodeReloc, ExtDataReloc, ExtObjData, ObjectCode, RelocTarget};
use crate::link::{DynImportPatchKind, StaticLinker};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{MirExternImport, MirFunction, MirInst, MirModule, MirOptStats};
use std::collections::HashMap;

#[test]
fn test_ar_lazy_extraction_gnu_bsd_and_coff_import_lib() {
    let mut e_used = Elf64Builder::new(62);
    let s1 = e_used.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6,
        data: vec![0xB8, 99, 0, 0, 0, 0xC3],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });
    e_used.add_symbol(ElfSymSpec {
        name: "needed_helper".into(),
        st_info: (1 << 4) | 2,
        st_shndx: s1 as u16,
        st_value: 0,
        st_size: 6,
    });
    let obj_used = e_used.build();

    let mut e_unused = Elf64Builder::new(62);
    let s2 = e_unused.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6,
        data: vec![0x90; 1024],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });
    e_unused.add_symbol(ElfSymSpec {
        name: "unused_bloated_fn".into(),
        st_info: (1 << 4) | 2,
        st_shndx: s2 as u16,
        st_value: 0,
        st_size: 1024,
    });
    let obj_unused = e_unused.build();

    let gnu_ar = build_gnu_ar(&[
        ("very_long_used_member_name.o", &obj_used, &["needed_helper"]),
        ("very_long_unused_member.o", &obj_unused, &["unused_bloated_fn"]),
    ]);
    let parsed_ar = ArArchive::parse("libgnu.a", &gnu_ar).unwrap();
    assert_eq!(parsed_ar.variant, ArVariant::GnuSvr4);
    assert_eq!(parsed_ar.member_count(), 2);

    let rux_main = make_rux_obj(
        "main",
        vec![0xE8, 0, 0, 0, 0, 0xC3],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::UserFn("needed_helper".into()),
            addr_load_offset: None,
            aux_addr_load_offset: None,
        }],
    );
    let img = StaticLinker::link_standalone_objects_with_ext(
        &[rux_main],
        &[],
        0,
        TargetTriple::X86_64Linux,
        OptLevel::O0,
        &ExtLinkOptions {
            inputs: vec![ExtInput::ArchiveBytes {
                name: "libgnu.a".into(),
                bytes: gnu_ar,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(img.symbol_offsets.contains_key("needed_helper"));
    assert!(!img.symbol_offsets.contains_key("unused_bloated_fn"));
    assert!(img.code.len() < 128);

    // BSD archive with __.SYMDEF and `#1/<len>` extended name
    let symdef_sym_name = b"needed_helper\0";
    let mut bsd_ar = b"!<arch>\n".to_vec();
    let mut symdef_payload = Vec::new();
    symdef_payload.extend_from_slice(&8u32.to_le_bytes());
    symdef_payload.extend_from_slice(&0u32.to_le_bytes());
    symdef_payload.extend_from_slice(&0u32.to_le_bytes());
    symdef_payload.extend_from_slice(&(symdef_sym_name.len() as u32).to_le_bytes());
    symdef_payload.extend_from_slice(symdef_sym_name);
    let exact_member_off = bsd_ar.len() + 60 + symdef_payload.len() + (symdef_payload.len() & 1);
    symdef_payload[8..12].copy_from_slice(&(exact_member_off as u32).to_le_bytes());
    ar_push_member(&mut bsd_ar, "__.SYMDEF", &symdef_payload);

    let bsd_name = b"bsd_long_member_name.o\0\0";
    let mut bsd_member_payload = Vec::with_capacity(bsd_name.len() + obj_used.len());
    bsd_member_payload.extend_from_slice(bsd_name);
    bsd_member_payload.extend_from_slice(&obj_used);
    ar_push_member(&mut bsd_ar, &format!("#1/{}", bsd_name.len()), &bsd_member_payload);

    let parsed_bsd = ArArchive::parse("libbsd.a", &bsd_ar).unwrap();
    assert_eq!(parsed_bsd.variant, ArVariant::Bsd);

    // Windows COFF import library (`Sig1=0x0000, Sig2=0xFFFF`) with UNDECORATE
    let imp_member = build_coff_import_member(0, 3, "_MessageBoxA@16", "USER32.dll");
    let parsed_imp = parse_coff_import_header(&imp_member).unwrap().unwrap();
    assert_eq!(parsed_imp.exposed_name, "MessageBoxA");
    assert_eq!(parsed_imp.dll_name, "USER32.dll");

    let mut lib_ar = b"!<arch>\n".to_vec();
    ar_push_member(&mut lib_ar, "USER32.dll", &imp_member);
    let rux_win_main = make_rux_obj(
        "main",
        vec![0xFF, 0x15, 0, 0, 0, 0, 0xC3],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::DynImport {
                group_idx: u16::MAX,
                sym_idx: 0,
            },
            addr_load_offset: None,
            aux_addr_load_offset: None,
        }],
    );
    let win_img = StaticLinker::link_standalone_objects_with_ext(
        &[rux_win_main],
        &[],
        0,
        TargetTriple::X86_64Windows,
        OptLevel::O0,
        &ExtLinkOptions {
            inputs: vec![ExtInput::ArchiveBytes {
                name: "user32.lib".into(),
                bytes: lib_ar,
            }],
            extern_imports: vec![MirExternImport {
                link_name: "MessageBoxA".into(),
                lib_name: None,
                abi: ExternAbi::System,
                c_abi_sig_idx: 0,
                is_variadic: false,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(win_img.ext_dyn_imports.len(), 1);
    assert_eq!(win_img.ext_dyn_imports[0].lib_name, "USER32.dll");
    assert_eq!(
        win_img.ext_dyn_imports[0].patches[0].kind,
        DynImportPatchKind::X64RipDisp32
    );
}

#[test]
fn test_win64_dyn_import_static_rewrite_and_zero_bloat_fast_path() {
    let mut cb = CoffBuilder::new(IMAGE_FILE_MACHINE_AMD64);
    cb.add_section(CoffSecSpec {
        name: ".text".into(),
        characteristics: 0x6050_0020,
        data: vec![0xB8, 123, 0, 0, 0, 0xC3],
        bss_size: 0,
        relocs: vec![],
    });
    cb.add_symbol(CoffSymSpec {
        name: "my_static_c_fn".into(),
        value: 0,
        sec_num: 1,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });
    let coff_bytes = cb.build();

    let rux_caller = make_rux_obj(
        "main",
        vec![0xFF, 0x15, 0, 0, 0, 0, 0xC3],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::DynImport {
                group_idx: u16::MAX,
                sym_idx: 0,
            },
            addr_load_offset: None,
            aux_addr_load_offset: None,
        }],
    );
    let img = StaticLinker::link_standalone_objects_with_ext(
        &[rux_caller],
        &[],
        0,
        TargetTriple::X86_64Windows,
        OptLevel::O0,
        &ExtLinkOptions {
            inputs: vec![ExtInput::ObjectBytes {
                name: "static_c.obj".into(),
                bytes: coff_bytes,
            }],
            extern_imports: vec![MirExternImport {
                link_name: "my_static_c_fn".into(),
                lib_name: Some("dummy".into()),
                abi: ExternAbi::C,
                c_abi_sig_idx: 0,
                is_variadic: false,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(img.ext_dyn_imports.is_empty());
    assert_eq!(img.code[0], 0xE8);
    assert_eq!(img.code[5], 0x90);
    let target_off = img.symbol_offsets["my_static_c_fn"];
    let rel32 = i32::from_le_bytes(img.code[1..5].try_into().unwrap());
    assert_eq!(rel32 as isize, (target_off as isize) - 5);

    // Zero-bloat fast path verification
    let mf = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "main".into(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        insts: vec![MirInst::LoadImm { dst: 0, imm: 7 }, MirInst::Ret { src: 0 }],
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None,
        export_symbol: None,
        c_call_metas: Vec::new(), debug_meta: None,
    };
    let mir_mod = MirModule {
        functions: vec![mf],
        entry_index: 0,
        sym_to_fn: HashMap::from([(SymbolId(1), 0)]),
        name_to_fn: HashMap::from([("main".into(), 0)]),
        vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: Vec::new(), source_files: None,
    };
    let fast_img = StaticLinker::link_standalone(&mir_mod, TargetTriple::X86_64Windows, OptLevel::O2)
        .unwrap();
    assert!(fast_img.ext_dyn_imports.is_empty());
    assert!(fast_img.rw_data.is_empty());
    assert_eq!(fast_img.bss_size, 0);
    assert!(fast_img.exports.is_empty());

    // ExportSymbol + ExtObjData + ExtDataReloc + `-L` / `-l` path search
    let tmp_dir = std::env::temp_dir().join(format!("rux_link_ext_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let mut eb = Elf64Builder::new(62);
    let sec_t = eb.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6,
        data: vec![0xB8, 55, 0, 0, 0, 0xC3],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });
    eb.add_symbol(ElfSymSpec {
        name: "search_lib_fn".into(),
        st_info: (1 << 4) | 2,
        st_shndx: sec_t as u16,
        st_value: 0,
        st_size: 6,
    });
    let lib_obj = eb.build();
    let lib_ar = build_gnu_ar(&[("slib.o", &lib_obj, &["search_lib_fn"])]);
    std::fs::write(tmp_dir.join("libmysearch.a"), &lib_ar).unwrap();

    let exported_fn = ObjectCode {
        symbol_name: "rux_mod::my_cb".into(),
        code: vec![0xE8, 0, 0, 0, 0, 0xC3],
        relocs: vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::UserFn("search_lib_fn".into()),
            addr_load_offset: None,
            aux_addr_load_offset: None,
        }],
        strings: Vec::new(),
        regalloc: RegAllocPlan::default(),
        data_sections: vec![ExtObjData {
            name: "my_rw_tbl".into(),
            data: vec![0u8; 8],
            align: 8,
            is_writable: true,
            is_bss: false,
            bss_size: 0,
        }],
        ext_relocs: vec![ExtDataReloc {
            section_idx: 0,
            offset: 0,
            kind: 0,
            addend: 0,
            target: RelocTarget::UserFn("search_lib_fn".into()),
        }], debug_lines: Vec::new(), frame_unwind: None,
    };
    let mir_with_export = MirModule {
        functions: vec![MirFunction {
            name_sym: SymbolId(2),
            symbol_name: "rux_mod::my_cb".into(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts: vec![MirInst::LoadImm { dst: 0, imm: 1 }, MirInst::Ret { src: 0 }],
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: Some(0),
            export_symbol: Some("exported_cb".into()),
            c_call_metas: vec![CAbiArgClass::Ignore], debug_meta: None,
        }],
        entry_index: 0,
        sym_to_fn: HashMap::from([(SymbolId(2), 0)]),
        name_to_fn: HashMap::from([("rux_mod::my_cb".into(), 0)]),
        vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: vec![CAbiSignature {
            abi: ExternAbi::C,
            ret: CAbiArgClass::DirectGp { bytes: 4 },
            params: Vec::new(),
            is_variadic: false,
            fixed_param_count: 0,
        }], source_files: None,
    };
    let exp_img = StaticLinker::link_standalone_with_ext(
        &mir_with_export,
        TargetTriple::X86_64Linux,
        OptLevel::O2,
        &ExtLinkOptions {
            search_paths: vec![tmp_dir.clone()],
            link_libs: vec![("mysearch".into(), LinkLibKind::Static)],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(exp_img.exports.len(), 1);
    assert_eq!(exp_img.exports[0].name, "exported_cb");

    let ext_data_img = StaticLinker::link_standalone_objects_with_ext(
        &[exported_fn],
        &[],
        0,
        TargetTriple::X86_64Linux,
        OptLevel::O0,
        &ExtLinkOptions {
            search_paths: vec![tmp_dir.clone()],
            link_libs: vec![("mysearch".into(), LinkLibKind::Static)],
            ..Default::default()
        },
    )
    .unwrap();
    let ptr_val = u64::from_le_bytes(ext_data_img.rw_data[0..8].try_into().unwrap());
    assert_eq!(ptr_val, ext_data_img.symbol_offsets["search_lib_fn"] as u64);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_sysv64_and_aarch64_dyn_import_static_and_dynamic_contract() {
    // SysV64: static `.o` patches E8 rel32; unresolved symbol records X64Rel32Plt at E8.
    let mut eb_x64 = Elf64Builder::new(62);
    let sx = eb_x64.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6,
        data: vec![0xB8, 11, 0, 0, 0, 0xC3],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });
    eb_x64.add_symbol(ElfSymSpec {
        name: "static_sysv_fn".into(),
        st_info: (1 << 4) | 2,
        st_shndx: sx as u16,
        st_value: 0,
        st_size: 6,
    });
    let x64_caller = make_rux_obj(
        "main",
        vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
        vec![
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: 0,
                },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 5,
                target: RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: 1,
                },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
        ],
    );
    let x64_img = StaticLinker::link_standalone_objects_with_ext(
        &[x64_caller],
        &[],
        0,
        TargetTriple::X86_64Linux,
        OptLevel::O0,
        &ExtLinkOptions {
            inputs: vec![ExtInput::ObjectBytes {
                name: "sysv.o".into(),
                bytes: eb_x64.build(),
            }],
            extern_imports: vec![
                MirExternImport {
                    link_name: "static_sysv_fn".into(),
                    lib_name: None,
                    abi: ExternAbi::C,
                    c_abi_sig_idx: 0,
                    is_variadic: false,
                },
                MirExternImport {
                    link_name: "puts".into(),
                    lib_name: Some("c".into()),
                    abi: ExternAbi::C,
                    c_abi_sig_idx: 1,
                    is_variadic: false,
                },
            ],
            ..Default::default()
        },
    )
    .unwrap();
    let static_x64_off = x64_img.symbol_offsets["static_sysv_fn"];
    let rel32 = i32::from_le_bytes(x64_img.code[1..5].try_into().unwrap());
    assert_eq!(rel32 as isize, (static_x64_off as isize) - 5);
    assert_eq!(x64_img.ext_dyn_imports.len(), 1);
    assert_eq!(x64_img.ext_dyn_imports[0].lib_name, "libc.so.6");
    assert_eq!(
        x64_img.ext_dyn_imports[0].patches[0].kind,
        DynImportPatchKind::X64Rel32Plt
    );
    assert_eq!(x64_img.ext_dyn_imports[0].patches[0].patch_offset_in_code, 5);

    // AArch64: static `.o` patches BL imm26; unresolved symbol records AArch64Bl26 at BL.
    let mut eb_a64 = Elf64Builder::new(183);
    let sa = eb_a64.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6,
        data: 0xD65F_03C0u32.to_le_bytes().to_vec(),
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
    });
    eb_a64.add_symbol(ElfSymSpec {
        name: "static_a64_fn".into(),
        st_info: (1 << 4) | 2,
        st_shndx: sa as u16,
        st_value: 0,
        st_size: 4,
    });
    let mut a64_code = Vec::new();
    a64_code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
    a64_code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
    a64_code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
    let a64_caller = make_rux_obj(
        "main",
        a64_code,
        vec![
            CodeReloc {
                call_offset: 0,
                target: RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: 0,
                },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
            CodeReloc {
                call_offset: 4,
                target: RelocTarget::DynImport {
                    group_idx: u16::MAX,
                    sym_idx: 1,
                },
                addr_load_offset: None,
                aux_addr_load_offset: None,
            },
        ],
    );
    let a64_img = StaticLinker::link_standalone_objects_with_ext(
        &[a64_caller],
        &[],
        0,
        TargetTriple::AArch64MacOS,
        OptLevel::O0,
        &ExtLinkOptions {
            inputs: vec![ExtInput::ObjectBytes {
                name: "a64_static.o".into(),
                bytes: eb_a64.build(),
            }],
            extern_imports: vec![
                MirExternImport {
                    link_name: "static_a64_fn".into(),
                    lib_name: None,
                    abi: ExternAbi::C,
                    c_abi_sig_idx: 0,
                    is_variadic: false,
                },
                MirExternImport {
                    link_name: "printf".into(),
                    lib_name: Some("System".into()),
                    abi: ExternAbi::C,
                    c_abi_sig_idx: 1,
                    is_variadic: true,
                },
            ],
            ..Default::default()
        },
    )
    .unwrap();
    let static_a64_off = a64_img.symbol_offsets["static_a64_fn"];
    let bl_inst = u32::from_le_bytes(a64_img.code[0..4].try_into().unwrap());
    let expected_imm26 = (((static_a64_off as i64) / 4) as u32) & 0x03FF_FFFF;
    assert_eq!(bl_inst, 0x9400_0000 | expected_imm26);
    assert_eq!(a64_img.ext_dyn_imports.len(), 1);
    assert_eq!(a64_img.ext_dyn_imports[0].lib_name, "libSystem.B.dylib");
    assert_eq!(
        a64_img.ext_dyn_imports[0].patches[0].kind,
        DynImportPatchKind::AArch64Bl26
    );
    assert_eq!(a64_img.ext_dyn_imports[0].patches[0].patch_offset_in_code, 4);
}
