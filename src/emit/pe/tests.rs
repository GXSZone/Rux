//! Unit tests for compact fast-path PE32+ emission and multi-DLL/.data/.bss/.edata containers.

use super::*;
use crate::core::OptLevel;
use crate::link::{
    DynImportGroup, DynImportPatch, DynImportPatchKind, ExportSymbol, IatPatch, IcfReport,
    ImageLayoutStats,
};
use std::collections::HashMap;

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn read_cstr(b: &[u8], off: usize) -> &str {
    let end = b[off..].iter().position(|&c| c == 0).unwrap();
    std::str::from_utf8(&b[off..off + end]).unwrap()
}

#[test]
fn test_pe_breakdown_matches_emitted_size_and_trims_idata() {
    let image = LinkedImage {
        target: TargetTriple::X86_64Windows,
        opt_level: OptLevel::O2,
        // mov eax, 42; ret
        code: vec![0xB8, 42, 0, 0, 0, 0xC3],
        entry_offset: 0,
        has_console_io: false,
        has_sys_io: false,
        uses_cli_args: false,
        win64_iat_patches: Vec::new(),
        symbol_offsets: HashMap::from([("main".to_string(), 0)]),
        icf: IcfReport::default(),
        sections: ImageLayoutStats {
            user_code_bytes: 6,
            runtime_stub_bytes: 0,
            rodata_bytes: 0,
            function_spans: vec![("main".to_string(), 0, 6)],
        },
        ext_dyn_imports: Vec::new(),
        rw_data: Vec::new(),
        bss_size: 0,
        exports: Vec::new(),
        std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
    };

    let bd = PeEmitter::breakdown(&image).unwrap();
    let bin = PeEmitter::emit(&image, 0, 0).unwrap();
    assert_eq!(bd.total_bytes, bin.bytes.len());
    assert_eq!(bd.startup_stub_bytes, 32);
    assert_eq!(bd.active_imports, vec![Win64Import::ExitProcess]);
    // 40B IDT + 16B ILT + 16B IAT + 14B KERNEL32.dll + 14B ExitProcess = 100B
    assert_eq!(bd.idata_payload_bytes, 100);
    assert_eq!(bd.total_bytes, 1536);

    #[cfg(windows)]
    {
        let exe = std::env::temp_dir().join("rux_pe_minimal_trim_test.exe");
        crate::emit::write_binary_to_file(&bin, &exe).unwrap();
        let out = std::process::Command::new(&exe).output().unwrap();
        assert_eq!(out.status.code(), Some(42));
        let _ = std::fs::remove_file(&exe);
    }
}

#[test]
fn test_pe_dynamic_iat_remapping_preserves_cli_args_and_patches() {
    let patched_img = LinkedImage {
        target: TargetTriple::X86_64Windows,
        opt_level: OptLevel::O2,
        // call qword ptr [rip + disp32]; ret
        code: vec![0xFF, 0x15, 0, 0, 0, 0, 0xC3],
        entry_offset: 0,
        has_console_io: false,
        has_sys_io: true,
        uses_cli_args: true,
        win64_iat_patches: vec![IatPatch {
            disp32_offset_in_code: 2,
            import: Win64Import::VirtualAlloc,
        }],
        symbol_offsets: HashMap::from([("main".to_string(), 0)]),
        icf: IcfReport::default(),
        sections: ImageLayoutStats::default(),
        ext_dyn_imports: Vec::new(),
        rw_data: Vec::new(),
        bss_size: 0,
        exports: Vec::new(),
        std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
    };
    let patched_bd = PeEmitter::breakdown(&patched_img).unwrap();
    let patched_bin = PeEmitter::emit(&patched_img, 0, 0).unwrap();
    assert_eq!(patched_bd.total_bytes, patched_bin.bytes.len());
    assert_eq!(
        patched_bd.active_imports,
        vec![
            Win64Import::ExitProcess,
            Win64Import::GetCommandLineA,
            Win64Import::VirtualAlloc,
        ]
    );
    let stub_len = patched_bd.startup_stub_bytes;
    let disp_file_off = HEADERS_RAW_SIZE + stub_len + 2;
    let actual_disp32 = i32::from_le_bytes(
        patched_bin.bytes[disp_file_off..disp_file_off + 4]
            .try_into()
            .unwrap(),
    );
    let expected_slot_rva = (0x2000 + 40 + 32 + 2 * 8) as i64;
    let expected_next_rip = (TEXT_RVA as usize + stub_len + 6) as i64;
    assert_eq!(actual_disp32 as i64, expected_slot_rva - expected_next_rip);

    let cli_image = LinkedImage {
        target: TargetTriple::X86_64Windows,
        opt_level: OptLevel::O2,
        // mov eax, ecx; add eax, edx; ret
        code: vec![0x89, 0xC8, 0x01, 0xD0, 0xC3],
        entry_offset: 0,
        has_console_io: false,
        has_sys_io: false,
        uses_cli_args: true,
        win64_iat_patches: Vec::new(),
        symbol_offsets: HashMap::from([("main".to_string(), 0)]),
        icf: IcfReport::default(),
        sections: ImageLayoutStats::default(),
        ext_dyn_imports: Vec::new(),
        rw_data: Vec::new(),
        bss_size: 0,
        exports: Vec::new(),
        std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
    };

    let bd = PeEmitter::breakdown(&cli_image).unwrap();
    let bin = PeEmitter::emit(&cli_image, 10, 4).unwrap();
    assert_eq!(bd.total_bytes, bin.bytes.len());
    assert_eq!(
        bd.active_imports,
        vec![Win64Import::ExitProcess, Win64Import::GetCommandLineA]
    );
    assert!(bd.startup_stub_bytes > 32);

    #[cfg(windows)]
    {
        let exe = std::env::temp_dir().join("rux_pe_cli_remap_test.exe");
        crate::emit::write_binary_to_file(&bin, &exe).unwrap();
        let out_def = std::process::Command::new(&exe).output().unwrap();
        assert_eq!(out_def.status.code(), Some(14));
        let out_cli = std::process::Command::new(&exe)
            .args(["25", "-8"])
            .output()
            .unwrap();
        assert_eq!(out_cli.status.code(), Some(17));
        let _ = std::fs::remove_file(&exe);
    }
}

#[test]
fn test_pe_multi_dll_idata_data_bss_and_dyn_patch() {
    // Code calls msvcrt.dll::abs(-42) via 6B `FF 15 <disp32>`, then returns eax.
    let mut code = vec![0x48, 0x83, 0xEC, 0x28, 0xB9];
    code.extend_from_slice(&(-42i32).to_le_bytes());
    let patch_off = code.len();
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

    let image = LinkedImage {
        target: TargetTriple::X86_64Windows,
        opt_level: OptLevel::O2,
        code,
        entry_offset: 0,
        has_console_io: false,
        has_sys_io: false,
        uses_cli_args: false,
        win64_iat_patches: Vec::new(),
        symbol_offsets: HashMap::from([("main".to_string(), 0)]),
        icf: IcfReport::default(),
        sections: ImageLayoutStats::default(),
        ext_dyn_imports: vec![DynImportGroup {
            lib_name: "msvcrt.dll".to_string(),
            symbols: vec!["abs".to_string()],
            patches: vec![DynImportPatch {
                patch_offset_in_code: patch_off,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::X64RipDisp32,
            }],
        }],
        rw_data: vec![0x11, 0x22, 0x33, 0x44],
        bss_size: 4096,
        exports: Vec::new(),
        std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
    };

    let bd = PeEmitter::breakdown(&image).unwrap();
    let bin = PeEmitter::emit(&image, 0, 0).unwrap();
    assert_eq!(bd.total_bytes, bin.bytes.len());

    // Verify 3 sections: .text, .idata, .data
    assert_eq!(read_u16(&bin.bytes, 0x46), 3);
    let idata_rva = read_u32(&bin.bytes, 0xD0);
    let idata_dd_size = read_u32(&bin.bytes, 0xD4);
    assert_eq!(idata_rva, 0x2000);
    // 2 DLLs (KERNEL32.dll, msvcrt.dll) + 1 null descriptor = 60 bytes
    assert_eq!(idata_dd_size, 60);

    let idata_raw_ptr = read_u32(&bin.bytes, 0x148 + 40 + 20) as usize;
    let dll0_name_rva = read_u32(&bin.bytes, idata_raw_ptr + 12);
    let dll1_name_rva = read_u32(&bin.bytes, idata_raw_ptr + 20 + 12);
    assert_eq!(
        read_cstr(&bin.bytes, idata_raw_ptr + (dll0_name_rva - idata_rva) as usize),
        "KERNEL32.dll"
    );
    assert_eq!(
        read_cstr(&bin.bytes, idata_raw_ptr + (dll1_name_rva - idata_rva) as usize),
        "msvcrt.dll"
    );

    // Verify .data VirtualSize (4 + 4096 = 4100) > SizeOfRawData (512) and rw_data bytes
    let data_hdr = 0x148 + 2 * 40;
    assert_eq!(&bin.bytes[data_hdr..data_hdr + 6], b".data\0");
    let data_vsize = read_u32(&bin.bytes, data_hdr + 8);
    let data_raw_size = read_u32(&bin.bytes, data_hdr + 16);
    let data_raw_ptr = read_u32(&bin.bytes, data_hdr + 20) as usize;
    assert_eq!(data_vsize, 4100);
    assert_eq!(data_raw_size, 512);
    assert!(data_vsize > data_raw_size);
    assert_eq!(
        &bin.bytes[data_raw_ptr..data_raw_ptr + 4],
        &[0x11, 0x22, 0x33, 0x44]
    );

    // Verify IAT slot disp32 points to msvcrt.dll's abs slot (index 0 of DLL 1)
    let dll1_iat_rva = read_u32(&bin.bytes, idata_raw_ptr + 20 + 16);
    let disp_file_off = HEADERS_RAW_SIZE + bd.startup_stub_bytes + patch_off + 2;
    let disp32 = i32::from_le_bytes(
        bin.bytes[disp_file_off..disp_file_off + 4]
            .try_into()
            .unwrap(),
    );
    let next_rip_rva = (TEXT_RVA as usize + bd.startup_stub_bytes + patch_off + 6) as i64;
    assert_eq!(disp32 as i64, dll1_iat_rva as i64 - next_rip_rva);

    #[cfg(windows)]
    {
        let exe = std::env::temp_dir().join("rux_pe_multi_dll_test.exe");
        crate::emit::write_binary_to_file(&bin, &exe).unwrap();
        let out = std::process::Command::new(&exe).output().unwrap();
        assert_eq!(out.status.code(), Some(42));
        let _ = std::fs::remove_file(&exe);
    }
}

#[test]
fn test_pe_plt_thunk_abs64_pure_bss_and_edata_exports() {
    // Code calls kernel32.dll::MulDiv(6, 7, 1) via 5B `E8 <rel32>` (X64Rel32Plt), plus an Abs64 slot.
    let mut code = vec![
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
        0xB9, 6, 0, 0, 0, // mov ecx, 6
        0xBA, 7, 0, 0, 0, // mov edx, 7
        0x41, 0xB8, 1, 0, 0, 0, // mov r8d, 1
    ];
    let plt_off = code.len();
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    let abs64_off = code.len();
    code.extend_from_slice(&[0u8; 8]);

    let image = LinkedImage {
        target: TargetTriple::X86_64Windows,
        opt_level: OptLevel::O2,
        code,
        entry_offset: 0,
        has_console_io: false,
        has_sys_io: false,
        uses_cli_args: false,
        win64_iat_patches: Vec::new(),
        symbol_offsets: HashMap::from([("main".to_string(), 0)]),
        icf: IcfReport::default(),
        sections: ImageLayoutStats::default(),
        ext_dyn_imports: vec![DynImportGroup {
            lib_name: "kernel32.dll".to_string(),
            symbols: vec!["ExitProcess".to_string(), "MulDiv".to_string()],
            patches: vec![
                DynImportPatch {
                    patch_offset_in_code: plt_off,
                    import_group_idx: 0,
                    sym_idx: 1,
                    kind: DynImportPatchKind::X64Rel32Plt,
                },
                DynImportPatch {
                    patch_offset_in_code: abs64_off,
                    import_group_idx: 0,
                    sym_idx: 1,
                    kind: DynImportPatchKind::Abs64,
                },
            ],
        }],
        rw_data: Vec::new(),
        bss_size: 2048,
        exports: vec![
            ExportSymbol {
                name: "zeta_fn".to_string(),
                offset_in_code: 0,
                is_data: false,
            },
            ExportSymbol {
                name: "alpha_var".to_string(),
                offset_in_code: 16,
                is_data: true,
            },
        ],
        std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
    };

    let bd = PeEmitter::breakdown(&image).unwrap();
    let bin = PeEmitter::emit(&image, 0, 0).unwrap();
    assert_eq!(bd.total_bytes, bin.bytes.len());

    // 4 sections: .text, .idata, .data (pure .bss), .edata
    assert_eq!(read_u16(&bin.bytes, 0x46), 4);
    // kernel32.dll merged into DLL 0 -> only 2 descriptors (KERNEL32.dll + null = 40B)
    assert_eq!(read_u32(&bin.bytes, 0xD4), 40);

    // Pure .bss: SizeOfRawData == 0, PointerToRawData == 0, VirtualSize == 2048
    let data_hdr = 0x148 + 2 * 40;
    assert_eq!(read_u32(&bin.bytes, data_hdr + 8), 2048);
    assert_eq!(read_u32(&bin.bytes, data_hdr + 16), 0);
    assert_eq!(read_u32(&bin.bytes, data_hdr + 20), 0);

    // .edata directory present and names sorted lexicographically (`alpha_var`, `zeta_fn`)
    let edata_rva = read_u32(&bin.bytes, 0xC8);
    assert_ne!(edata_rva, 0);
    let edata_hdr = 0x148 + 3 * 40;
    let edata_raw = read_u32(&bin.bytes, edata_hdr + 20) as usize;
    let npt_rva = read_u32(&bin.bytes, edata_raw + 32);
    let npt_off = edata_raw + (npt_rva - edata_rva) as usize;
    let name0_rva = read_u32(&bin.bytes, npt_off);
    let name1_rva = read_u32(&bin.bytes, npt_off + 4);
    assert_eq!(
        read_cstr(&bin.bytes, edata_raw + (name0_rva - edata_rva) as usize),
        "alpha_var"
    );
    assert_eq!(
        read_cstr(&bin.bytes, edata_raw + (name1_rva - edata_rva) as usize),
        "zeta_fn"
    );

    // Abs64 slot patched to IMAGE_BASE + MulDiv IAT slot RVA (slot 1 of DLL 0)
    let idata_raw_ptr = read_u32(&bin.bytes, 0x148 + 40 + 20) as usize;
    let dll0_iat_rva = read_u32(&bin.bytes, idata_raw_ptr + 16);
    let muldiv_iat_va = IMAGE_BASE + (dll0_iat_rva + 8) as u64;
    let abs64_file_off = HEADERS_RAW_SIZE + bd.startup_stub_bytes + abs64_off;
    assert_eq!(read_u64(&bin.bytes, abs64_file_off), muldiv_iat_va);

    #[cfg(windows)]
    {
        let exe = std::env::temp_dir().join("rux_pe_plt_bss_edata_test.exe");
        crate::emit::write_binary_to_file(&bin, &exe).unwrap();
        let out = std::process::Command::new(&exe).output().unwrap();
        assert_eq!(out.status.code(), Some(42));
        let _ = std::fs::remove_file(&exe);
    }
}
