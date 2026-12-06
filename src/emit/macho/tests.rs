use super::MachOEmitter;
use crate::core::hash::sha256;
use crate::core::{OptLevel, TargetTriple};
use crate::link::{
    DynImportGroup, DynImportPatch, DynImportPatchKind, ExportSymbol, IcfReport, ImageLayoutStats,
    LinkedImage,
};
use std::collections::HashMap;

fn base_macho_image(code: Vec<u8>) -> LinkedImage {
    LinkedImage {
        target: TargetTriple::AArch64MacOS,
        opt_level: OptLevel::O2,
        code,
        entry_offset: 0,
        has_console_io: false,
        has_sys_io: false,
        uses_cli_args: false,
        win64_iat_patches: Vec::new(),
        symbol_offsets: HashMap::new(),
        icf: IcfReport::default(),
        sections: ImageLayoutStats::default(),
        ext_dyn_imports: Vec::new(),
        rw_data: Vec::new(),
        bss_size: 0,
        exports: Vec::new(),
        std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
    }
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_be_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn parse_load_commands(bytes: &[u8]) -> Vec<(u32, usize)> {
    let ncmds = read_u32(bytes, 16) as usize;
    let mut off = 32usize;
    let mut cmds = Vec::with_capacity(ncmds);
    for _ in 0..ncmds {
        let cmd = read_u32(bytes, off);
        let cmdsize = read_u32(bytes, off + 4) as usize;
        cmds.push((cmd, off));
        off += cmdsize;
    }
    cmds
}

fn verify_codesig_sha256(bytes: &[u8], sig_off: usize, sig_size: usize) {
    assert_eq!(read_be_u32(bytes, sig_off), 0xFADE_0CC0);
    assert_eq!(read_be_u32(bytes, sig_off + 4) as usize, sig_size);
    let cd_off = sig_off + read_be_u32(bytes, sig_off + 16) as usize;
    assert_eq!(read_be_u32(bytes, cd_off), 0xFADE_0C02);
    let hash_off = cd_off + read_be_u32(bytes, cd_off + 16) as usize;
    let n_slots = read_be_u32(bytes, cd_off + 28) as usize;
    let code_limit = read_be_u32(bytes, cd_off + 32) as usize;
    assert_eq!(code_limit, sig_off);
    assert_eq!(n_slots, code_limit.div_ceil(4096));

    for (idx, page) in bytes[..code_limit].chunks(4096).enumerate() {
        let expected = sha256(page);
        let slot = &bytes[hash_off + idx * 32..hash_off + (idx + 1) * 32];
        assert_eq!(slot, &expected);
    }
}

#[test]
fn test_macho_zero_bloat_fast_path_preserved() {
    let img = base_macho_image(vec![0xC0, 0x03, 0x5F, 0xD6]); // ret
    let bd = MachOEmitter::breakdown(&img).unwrap();
    let bin = MachOEmitter::emit(&img, 3, 5).unwrap();

    assert_eq!(bd.total_bytes, bin.bytes.len());
    assert_eq!(read_u32(&bin.bytes, 0), 0xFEED_FACF);
    assert_eq!(read_u32(&bin.bytes, 16), 9); // ncmds = 9
    assert_eq!(read_u32(&bin.bytes, 20), 528); // sizeofcmds = 528

    let cmds = parse_load_commands(&bin.bytes);
    let dylib_count = cmds.iter().filter(|&&(c, _)| c == 0xC).count();
    assert_eq!(dylib_count, 1);

    let sig_cmd = cmds.iter().find(|&&(c, _)| c == 0x1D).unwrap().1;
    let sig_off = read_u32(&bin.bytes, sig_cmd + 8) as usize;
    let sig_sz = read_u32(&bin.bytes, sig_cmd + 12) as usize;
    verify_codesig_sha256(&bin.bytes, sig_off, sig_sz);
}

#[test]
fn test_macho_dynamic_dylibs_dyld_info_stubs_data_and_codesig() {
    // +0: bl #0 (AArch64Bl26 -> libSystem.B.dylib::puts)
    // +4: adrp x16, #0; ldr x16, [x16, #0] (AArch64AdrpLdr -> libcustom.dylib::custom_fn)
    // +12: ret
    // +16: 8 bytes Abs64 slot (-> libcustom.dylib::custom_fn)
    // +24: exported fn
    let mut code = Vec::new();
    code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
    code.extend_from_slice(&0x9000_0010u32.to_le_bytes());
    code.extend_from_slice(&0xF940_0210u32.to_le_bytes());
    code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
    code.extend_from_slice(&[0u8; 8]);
    code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());

    let mut img = base_macho_image(code);
    img.ext_dyn_imports = vec![
        DynImportGroup {
            lib_name: "libSystem.B.dylib".to_string(),
            symbols: vec!["puts".to_string()],
            patches: vec![DynImportPatch {
                patch_offset_in_code: 0,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::AArch64Bl26,
            }],
        },
        DynImportGroup {
            lib_name: "/usr/local/lib/libcustom.dylib".to_string(),
            symbols: vec!["custom_fn".to_string()],
            patches: vec![
                DynImportPatch {
                    patch_offset_in_code: 4,
                    import_group_idx: 1,
                    sym_idx: 0,
                    kind: DynImportPatchKind::AArch64AdrpLdr,
                },
                DynImportPatch {
                    patch_offset_in_code: 16,
                    import_group_idx: 1,
                    sym_idx: 0,
                    kind: DynImportPatchKind::Abs64,
                },
            ],
        },
    ];
    img.rw_data = b"MACHO_RW_DATA".to_vec();
    img.bss_size = 256;
    img.exports = vec![ExportSymbol {
        name: "rux_macho_export".to_string(),
        offset_in_code: 24,
        is_data: false,
    }];

    let bd = MachOEmitter::breakdown(&img).unwrap();
    let bin = MachOEmitter::emit(&img, 10, 20).unwrap();
    assert_eq!(bd.total_bytes, bin.bytes.len());

    let cmds = parse_load_commands(&bin.bytes);
    let dylib_offs: Vec<usize> = cmds
        .iter()
        .filter(|&&(c, _)| c == 0xC)
        .map(|&(_, off)| off)
        .collect();
    assert_eq!(dylib_offs.len(), 2);
    assert!(bin.bytes[dylib_offs[0] + 24..dylib_offs[0] + 56]
        .starts_with(b"/usr/lib/libSystem.B.dylib\0"));
    assert!(bin.bytes[dylib_offs[1] + 24..dylib_offs[1] + 64]
        .starts_with(b"/usr/local/lib/libcustom.dylib\0"));

    // Verify __TEXT (3 sections) and __DATA (4 sections).
    let seg_offs: Vec<usize> = cmds
        .iter()
        .filter(|&&(c, _)| c == 0x19)
        .map(|&(_, off)| off)
        .collect();
    assert_eq!(seg_offs.len(), 4); // __PAGEZERO, __TEXT, __DATA, __LINKEDIT
    assert_eq!(read_u32(&bin.bytes, seg_offs[1] + 64), 3); // __TEXT nsects
    assert_eq!(read_u32(&bin.bytes, seg_offs[2] + 64), 4); // __DATA nsects

    let text_sect_off = seg_offs[1] + 72;
    let stubs_sect_off = text_sect_off + 80;
    let stubs_vaddr = read_u64(&bin.bytes, stubs_sect_off + 32);
    assert_eq!(read_u32(&bin.bytes, stubs_sect_off + 72), 12); // stub stride

    let data_sect_off = seg_offs[2] + 72;
    let la_ptr_sect_off = data_sect_off + 80;
    let la_ptr_vaddr = read_u64(&bin.bytes, la_ptr_sect_off + 32);
    assert!(bin.bytes.windows(13).any(|w| w == b"MACHO_RW_DATA"));

    // Verify LC_DYLD_INFO_ONLY bind, lazy_bind, and export streams.
    let dyld_info_off = cmds.iter().find(|&&(c, _)| c == 0x8000_0022).unwrap().1;
    let bind_off = read_u32(&bin.bytes, dyld_info_off + 16) as usize;
    let bind_sz = read_u32(&bin.bytes, dyld_info_off + 20) as usize;
    let lazy_off = read_u32(&bin.bytes, dyld_info_off + 32) as usize;
    let lazy_sz = read_u32(&bin.bytes, dyld_info_off + 36) as usize;
    let exp_off = read_u32(&bin.bytes, dyld_info_off + 40) as usize;
    let exp_sz = read_u32(&bin.bytes, dyld_info_off + 44) as usize;

    assert!(bin.bytes[bind_off..bind_off + bind_sz]
        .windows(16)
        .any(|w| w == b"dyld_stub_binder"));
    let lazy_slice = &bin.bytes[lazy_off..lazy_off + lazy_sz];
    assert!(lazy_slice.windows(6).any(|w| w == b"_puts\0"));
    assert!(lazy_slice.windows(11).any(|w| w == b"_custom_fn\0"));
    assert!(bin.bytes[exp_off..exp_off + exp_sz]
        .windows(18)
        .any(|w| w == b"_rux_macho_export\0"));

    // Verify code patch sites: bl -> stubs[0], adrp+ldr -> la_ptr[1], Abs64 -> stubs[1].
    let code_off = (bin.entry_vaddr - 0x0000_0001_0000_0000) as usize + bd.startup_stub_bytes;
    let code_vaddr = 0x0000_0001_0000_0000 + code_off as u64;
    let bl = read_u32(&bin.bytes, code_off);
    assert_eq!(bl & 0xFC00_0000, 0x9400_0000);
    let raw26 = ((bl & 0x03FF_FFFF) as i32) << 6 >> 6;
    assert_eq!(code_vaddr as i64 + (raw26 as i64) * 4, stubs_vaddr as i64);

    let adrp = read_u32(&bin.bytes, code_off + 4);
    let ldr = read_u32(&bin.bytes, code_off + 8);
    let pc_page = ((code_vaddr + 4) >> 12) as i64;
    let raw_imm21 = (((adrp >> 5) & 0x7FFFF) << 2) | ((adrp >> 29) & 0x3);
    let simm21 = ((raw_imm21 as i32) << 11) >> 11;
    let page_vaddr = ((pc_page + simm21 as i64) << 12) as u64;
    let uimm12 = ((ldr >> 10) & 0xFFF) as u64;
    assert_eq!(page_vaddr + uimm12 * 8, la_ptr_vaddr + 8);

    assert_eq!(read_u64(&bin.bytes, code_off + 16), stubs_vaddr + 12);

    // Verify ad-hoc SHA-256 code signature covers every 4KB page up to sig_off.
    let sig_cmd = cmds.iter().find(|&&(c, _)| c == 0x1D).unwrap().1;
    let sig_off = read_u32(&bin.bytes, sig_cmd + 8) as usize;
    let sig_sz = read_u32(&bin.bytes, sig_cmd + 12) as usize;
    verify_codesig_sha256(&bin.bytes, sig_off, sig_sz);
}
