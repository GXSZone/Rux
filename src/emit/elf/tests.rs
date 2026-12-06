use super::ElfEmitter;
use crate::core::{OptLevel, TargetTriple};
use crate::link::{
    DynImportGroup, DynImportPatch, DynImportPatchKind, ExportSymbol, IcfReport, ImageLayoutStats,
    LinkedImage,
};
use std::collections::HashMap;

fn base_image(target: TargetTriple, code: Vec<u8>) -> LinkedImage {
    LinkedImage {
        target,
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

fn read_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_i32(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_i64(bytes: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

#[derive(Debug)]
struct Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

fn parse_phdrs(bytes: &[u8]) -> Vec<Phdr> {
    let phoff = read_u64(bytes, 32) as usize;
    let phentsize = read_u16(bytes, 54) as usize;
    let phnum = read_u16(bytes, 56) as usize;
    assert_eq!(phentsize, 56);
    (0..phnum)
        .map(|i| {
            let p = phoff + i * phentsize;
            Phdr {
                p_type: read_u32(bytes, p),
                p_flags: read_u32(bytes, p + 4),
                p_offset: read_u64(bytes, p + 8),
                p_vaddr: read_u64(bytes, p + 16),
                p_filesz: read_u64(bytes, p + 32),
                p_memsz: read_u64(bytes, p + 40),
                p_align: read_u64(bytes, p + 48),
            }
        })
        .collect()
}

#[test]
fn test_elf_zero_bloat_fast_path_preserved() {
    for target in [TargetTriple::X86_64Linux, TargetTriple::AArch64Linux] {
        let img = base_image(target, vec![0xC3, 0x00, 0x00, 0x00]);
        let bd = ElfEmitter::breakdown(&img).unwrap();
        let bin = ElfEmitter::emit(&img, 7, 9).unwrap();

        assert_eq!(bd.header_bytes, 120);
        assert_eq!(bd.total_bytes, bin.bytes.len());
        assert_eq!(&bin.bytes[0..4], b"\x7FELF");
        assert_eq!(read_u16(&bin.bytes, 16), 2); // ET_EXEC
        assert_eq!(read_u16(&bin.bytes, 56), 1); // single PT_LOAD
        assert_eq!(bin.entry_vaddr, 0x0040_0078);

        let phdrs = parse_phdrs(&bin.bytes);
        assert_eq!(phdrs.len(), 1);
        assert_eq!(phdrs[0].p_type, 1); // PT_LOAD
        assert_eq!(phdrs[0].p_flags, 5); // PF_R | PF_X
    }
}

#[test]
fn test_elf_x64_dynamic_interp_dynamic_rela_plt_and_patches() {
    // Code layout:
    //  +0: E8 00 00 00 00       (call rel32 -> libc.so.6::puts, slot 0)
    //  +5: FF 15 00 00 00 00    (call [rip+disp32] -> libm.so.6::cos, slot 1)
    // +11: C3                   (ret)
    // +12: 8 bytes Abs64 slot   (-> libc.so.6::puts, slot 0)
    // +20: exported fn body
    let mut code = vec![0xE8, 0, 0, 0, 0, 0xFF, 0x15, 0, 0, 0, 0, 0xC3];
    code.extend_from_slice(&[0u8; 8]);
    code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0xC3]);

    let mut img = base_image(TargetTriple::X86_64Linux, code);
    img.ext_dyn_imports = vec![
        DynImportGroup {
            lib_name: "libc.so.6".to_string(),
            symbols: vec!["puts".to_string()],
            patches: vec![
                DynImportPatch {
                    patch_offset_in_code: 0,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::X64Rel32Plt,
                },
                DynImportPatch {
                    patch_offset_in_code: 12,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::Abs64,
                },
            ],
        },
        DynImportGroup {
            lib_name: "libm.so.6".to_string(),
            symbols: vec!["cos".to_string()],
            patches: vec![DynImportPatch {
                patch_offset_in_code: 5,
                import_group_idx: 1,
                sym_idx: 0,
                kind: DynImportPatchKind::X64RipDisp32,
            }],
        },
    ];
    img.rw_data = b"RW_DATA_MARKER".to_vec();
    img.bss_size = 128;
    img.exports = vec![ExportSymbol {
        name: "rux_exported_fn".to_string(),
        offset_in_code: 20,
        is_data: false,
    }];

    let bd = ElfEmitter::breakdown(&img).unwrap();
    let bin = ElfEmitter::emit(&img, 1, 2).unwrap();
    assert_eq!(bd.total_bytes, bin.bytes.len());
    assert_eq!(read_u16(&bin.bytes, 18), 62); // EM_X86_64

    let phdrs = parse_phdrs(&bin.bytes);
    assert_eq!(phdrs.len(), 5);
    assert_eq!(phdrs[0].p_type, 6); // PT_PHDR
    assert_eq!(phdrs[1].p_type, 3); // PT_INTERP
    assert_eq!(phdrs[2].p_type, 1); // PT_LOAD RX
    assert_eq!(phdrs[3].p_type, 1); // PT_LOAD RW
    assert_eq!(phdrs[4].p_type, 2); // PT_DYNAMIC

    let interp_slice = &bin.bytes[phdrs[1].p_offset as usize..(phdrs[1].p_offset + phdrs[1].p_filesz) as usize];
    assert_eq!(interp_slice, b"/lib64/ld-linux-x86-64.so.2\0");
    assert!(phdrs[3].p_memsz >= phdrs[3].p_filesz + 128);
    assert!(bin.bytes[phdrs[3].p_offset as usize..].windows(14).any(|w| w == b"RW_DATA_MARKER"));

    // Parse `.dynamic` entries.
    let dyn_off = phdrs[4].p_offset as usize;
    let dyn_sz = phdrs[4].p_filesz as usize;
    let mut tags = HashMap::new();
    let mut needed = Vec::new();
    for off in (dyn_off..dyn_off + dyn_sz).step_by(16) {
        let tag = read_i64(&bin.bytes, off);
        let val = read_u64(&bin.bytes, off + 8);
        if tag == 0 {
            break;
        }
        if tag == 1 {
            needed.push(val);
        } else {
            tags.insert(tag, val);
        }
    }
    assert_eq!(needed.len(), 2);
    assert_eq!(tags[&20], 7); // DT_PLTREL = DT_RELA
    assert_eq!(tags[&2], 48); // DT_PLTRELSZ = 2 * 24

    let base = 0x0040_0000u64;
    let strtab_off = (tags[&5] - base) as usize;
    let strtab_sz = tags[&10] as usize;
    let dynstr = &bin.bytes[strtab_off..strtab_off + strtab_sz];
    for &n_off in &needed {
        assert!(dynstr[n_off as usize..].starts_with(b"libc.so.6\0") || dynstr[n_off as usize..].starts_with(b"libm.so.6\0"));
    }
    assert!(dynstr.windows(16).any(|w| w == b"rux_exported_fn\0"));

    // Verify `.rela.plt` entries (`R_X86_64_JUMP_SLOT = 7`) and `.got.plt[0] == PT_DYNAMIC.p_vaddr`.
    let got_vaddr = tags[&3];
    let got_off = (got_vaddr - base) as usize;
    assert_eq!(read_u64(&bin.bytes, got_off), phdrs[4].p_vaddr);

    let jmprel_off = (tags[&23] - base) as usize;
    for i in 0..2 {
        let r_offset = read_u64(&bin.bytes, jmprel_off + i * 24);
        let r_info = read_u64(&bin.bytes, jmprel_off + i * 24 + 8);
        assert_eq!(r_offset, got_vaddr + ((3 + i) * 8) as u64);
        assert_eq!(r_info & 0xFFFF_FFFF, 7); // R_X86_64_JUMP_SLOT
        assert_eq!(r_info >> 32, (1 + i) as u64);
    }

    // Verify code patch sites resolve to PLT[0] and GOT[3+1].
    let code_off = (bin.entry_vaddr - base) as usize + bd.startup_stub_bytes;
    let code_vaddr = base + code_off as u64;
    let rel0 = read_i32(&bin.bytes, code_off + 1);
    let abs0 = read_u64(&bin.bytes, code_off + 12);
    let plt0_target = (code_vaddr as i64 + 5 + rel0 as i64) as u64;
    assert_eq!(abs0, plt0_target);

    let got_disp1 = read_i32(&bin.bytes, code_off + 7);
    let got_target1 = (code_vaddr as i64 + 11 + got_disp1 as i64) as u64;
    assert_eq!(got_target1, got_vaddr + 4 * 8);
}

#[test]
fn test_elf_aarch64_dynamic_interp_and_jump_slot() {
    // +0: bl #0 (AArch64Bl26)
    // +4: adrp x16, #0; ldr x16, [x16, #0] (AArch64AdrpLdr)
    // +12: ret
    let mut code = Vec::new();
    code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
    code.extend_from_slice(&0x9000_0010u32.to_le_bytes());
    code.extend_from_slice(&0xF940_0210u32.to_le_bytes());
    code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());

    let mut img = base_image(TargetTriple::AArch64Linux, code);
    img.ext_dyn_imports = vec![DynImportGroup {
        lib_name: "libc.so.6".to_string(),
        symbols: vec!["puts".to_string()],
        patches: vec![
            DynImportPatch {
                patch_offset_in_code: 0,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::AArch64Bl26,
            },
            DynImportPatch {
                patch_offset_in_code: 4,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::AArch64AdrpLdr,
            },
        ],
    }];

    let bd = ElfEmitter::breakdown(&img).unwrap();
    let bin = ElfEmitter::emit(&img, 0, 0).unwrap();
    assert_eq!(read_u16(&bin.bytes, 18), 183); // EM_AARCH64

    let phdrs = parse_phdrs(&bin.bytes);
    assert_eq!(phdrs.len(), 5);
    assert_eq!(phdrs[2].p_align, 0x1_0000);
    assert_eq!(phdrs[3].p_align, 0x1_0000);
    let interp = &bin.bytes[phdrs[1].p_offset as usize..(phdrs[1].p_offset + phdrs[1].p_filesz) as usize];
    assert_eq!(interp, b"/lib/ld-linux-aarch64.so.1\0");

    // Verify DT_FLAGS has DF_BIND_NOW (0x8) and R_AARCH64_JUMP_SLOT (1026).
    let base = 0x0040_0000u64;
    let dyn_off = phdrs[4].p_offset as usize;
    let dyn_sz = phdrs[4].p_filesz as usize;
    let mut jmprel = 0u64;
    let mut dt_flags = 0u64;
    let mut got_vaddr = 0u64;
    for off in (dyn_off..dyn_off + dyn_sz).step_by(16) {
        let tag = read_i64(&bin.bytes, off);
        let val = read_u64(&bin.bytes, off + 8);
        match tag {
            0 => break,
            3 => got_vaddr = val,
            23 => jmprel = val,
            30 => dt_flags = val,
            _ => {}
        }
    }
    assert_eq!(dt_flags & 0x8, 0x8);
    let r_info = read_u64(&bin.bytes, (jmprel - base) as usize + 8);
    assert_eq!(r_info & 0xFFFF_FFFF, 1026); // R_AARCH64_JUMP_SLOT

    // Verify ADRP + LDR at code_off + 4 decodes directly to `got_vaddr + 24`.
    let code_off = (bin.entry_vaddr - base) as usize + bd.startup_stub_bytes;
    let bl_inst = read_u32(&bin.bytes, code_off);
    assert_eq!(bl_inst & 0xFC00_0000, 0x9400_0000);
    assert_ne!(bl_inst & 0x03FF_FFFF, 0);

    let adrp = read_u32(&bin.bytes, code_off + 4);
    let ldr = read_u32(&bin.bytes, code_off + 8);
    let pc_page = ((base + code_off as u64 + 4) >> 12) as i64;
    let raw_imm21 = (((adrp >> 5) & 0x7FFFF) << 2) | ((adrp >> 29) & 0x3);
    let simm21 = ((raw_imm21 as i32) << 11) >> 11;
    let page_vaddr = ((pc_page + simm21 as i64) << 12) as u64;
    let uimm12 = ((ldr >> 10) & 0xFFF) as u64;
    assert_eq!(page_vaddr + uimm12 * 8, got_vaddr + 3 * 8);
}

#[test]
fn test_elf_static_rw_data_and_bss_without_interp() {
    let mut img = base_image(TargetTriple::X86_64Linux, vec![0xC3]);
    img.rw_data = vec![1, 2, 3, 4];
    img.bss_size = 64;
    let bin = ElfEmitter::emit(&img, 0, 0).unwrap();
    let phdrs = parse_phdrs(&bin.bytes);
    assert_eq!(phdrs.len(), 2);
    assert_eq!(phdrs[0].p_type, 1);
    assert_eq!(phdrs[1].p_type, 1);
    assert_eq!(phdrs[1].p_filesz, 4);
    assert!(phdrs[1].p_memsz >= 4 + 64);
}
