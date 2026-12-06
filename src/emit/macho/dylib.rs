//! Apple Silicon (Darwin ARM64) Mach-O 64 dynamic library (`MH_DYLIB`, `.dylib`) emitter.
//!
//! Emits `MH_DYLIB` (`filetype = 6`), `LC_ID_DYLIB`, `LC_LOAD_DYLIB`, `__TEXT` / `__DATA` /
//! `__LINKEDIT`, `LC_DYLD_INFO_ONLY` (bind, lazy-bind, radix export trie), `LC_SYMTAB`,
//! `LC_DYSYMTAB`, and ad-hoc SHA-256 `LC_CODE_SIGNATURE` via SSOT `crate::core::hash::sha256`.

use crate::core::hash::sha256;
use crate::core::TargetTriple;
use crate::emit::EmittedBinary;
use crate::link::{DynImportPatchKind, LinkedImage};

use super::stubs::{
    align_up, apply_macho_patch, build_arm64_stubs, codesig_dimensions, is_libsystem, push_le_u32,
    push_load_dylib, push_section_64, push_segment_64, resolve_patch_slot,
    to_macho_symbol, DynSymEntry, CODESIG_PAGE_SIZE, CPU_SUBTYPE_ARM64_ALL, CPU_TYPE_ARM64,
    IDENT_PADDED, LC_CODE_SIGNATURE, LC_DYLD_INFO_ONLY, LC_DYSYMTAB, LC_LOAD_DYLIB, LC_SYMTAB,
    MACHO_SEG_ALIGN, MH_DYLDLINK, MH_MAGIC_64, MH_NOUNDEFS, MH_TWOLEVEL, SHA256_HASH_SIZE,
    STUB_HELPER_COMMON_SIZE, STUB_HELPER_ENTRY_SIZE, STUB_STRIDE, S_ATTR_PURE_INSTRUCTIONS,
    S_ATTR_SOME_INSTRUCTIONS, TEXT_SECT_OFFSET, VM_PROT_EXECUTE, VM_PROT_READ, VM_PROT_WRITE,
};

const MH_DYLIB: u32 = 6;
const MH_NO_REEXPORTED_DYLIBS: u32 = 0x0010_0000;
const LC_ID_DYLIB: u32 = 0x0000_000D;

const S_REGULAR: u32 = 0x00;
const S_ZEROFILL: u32 = 0x01;
const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x06;
const S_LAZY_SYMBOL_POINTERS: u32 = 0x07;
const S_SYMBOL_STUBS: u32 = 0x08;

const BIND_OPCODE_DONE: u8 = 0x00;
const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
const BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB: u8 = 0x20;
const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
const BIND_OPCODE_DO_BIND: u8 = 0x90;
const BIND_TYPE_POINTER: u8 = 1;

const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CD_VERSION_EXECSEG: u32 = 0x0002_0400;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_HASHTYPE_SHA256: u8 = 2;
const CS_PAGE_SIZE_LOG2: u8 = 12;

/// Packages a relocated `LinkedImage` into an ad-hoc signed ARM64 Mach-O dynamic library (`.dylib`).
pub(super) fn emit_dylib(
    image: &LinkedImage,
    install_name: Option<&str>,
) -> Result<EmittedBinary, String> {
    if image.target != TargetTriple::AArch64MacOS {
        return Err(format!(
            "MachOEmitter::emit_dylib requires target `aarch64-macos`, got `{}`",
            image.target.as_str()
        ));
    }

    let id_name = install_name
        .filter(|s| !s.is_empty())
        .unwrap_or("@rpath/librux.dylib");

    // 1. Collect `LC_LOAD_DYLIB` entries (`libSystem.B.dylib` is ordinal 1).
    let mut dylibs: Vec<(String, u32)> =
        vec![("/usr/lib/libSystem.B.dylib".to_string(), 0x0548_0000)];
    let mut import_map: Vec<Vec<usize>> = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut imports: Vec<DynSymEntry> = Vec::new();
    let mut has_adrp_ldr = false;

    for group in &image.ext_dyn_imports {
        let ordinal = if is_libsystem(&group.lib_name) {
            1u32
        } else if let Some(pos) = dylibs.iter().position(|(p, _)| p == &group.lib_name) {
            (pos + 1) as u32
        } else {
            dylibs.push((group.lib_name.clone(), 0x0001_0000));
            dylibs.len() as u32
        };

        let mut group_slots = Vec::with_capacity(group.symbols.len());
        for sym in &group.symbols {
            let slot_idx = imports.len();
            imports.push(DynSymEntry {
                ordinal,
                mach_name: to_macho_symbol(sym),
            });
            group_slots.push(slot_idx);
        }
        if group
            .patches
            .iter()
            .any(|p| matches!(p.kind, DynImportPatchKind::AArch64AdrpLdr))
        {
            has_adrp_ldr = true;
        }
        import_map.push(group_slots);
    }

    let num_imports = imports.len();
    let has_imports = num_imports > 0;
    let has_data_seg = has_imports || !image.rw_data.is_empty() || image.bss_size > 0;

    // 2. Plan Load Commands and `__TEXT` layout (`vmaddr = 0`, no `__PAGEZERO`, no `LC_MAIN`).
    let text_sects: u32 = if has_imports { 3 } else { 1 };
    let data_sects: u32 = if has_data_seg {
        (if has_imports { 2 } else { 0 })
            + (if !image.rw_data.is_empty() { 1 } else { 0 })
            + (if image.bss_size > 0 { 1 } else { 0 })
    } else {
        0
    };

    let id_cmd_size = align_up(24 + id_name.len() + 1, 8);
    let load_dylib_cmds_size: usize = dylibs
        .iter()
        .map(|(path, _)| align_up(24 + path.len() + 1, 8))
        .sum();
    // Fixed commands: __TEXT, [__DATA], __LINKEDIT, LC_ID_DYLIB, LC_DYLD_INFO_ONLY,
    // LC_SYMTAB, LC_DYSYMTAB, LC_LOAD_DYLIB..., LC_CODE_SIGNATURE
    let ncmds: u32 = 7 + (if has_data_seg { 1 } else { 0 }) + dylibs.len() as u32;
    let sizeofcmds: usize = (72 + 80 * text_sects as usize)
        + (if has_data_seg {
            72 + 80 * data_sects as usize
        } else {
            0
        })
        + 72 // __LINKEDIT
        + id_cmd_size
        + 48 // LC_DYLD_INFO_ONLY
        + 24 // LC_SYMTAB
        + 80 // LC_DYSYMTAB
        + load_dylib_cmds_size
        + 16; // LC_CODE_SIGNATURE

    let code_off = align_up((32 + sizeofcmds).max(TEXT_SECT_OFFSET), 16);
    let code_vaddr = code_off as u64;
    let mut text_cursor = code_off + image.code.len();

    let (stubs_off, stubs_size, stub_helper_off, stub_helper_size) = if has_imports {
        let s_off = align_up(text_cursor, 4);
        let s_sz = num_imports * STUB_STRIDE;
        let h_off = align_up(s_off + s_sz, 4);
        let h_sz = STUB_HELPER_COMMON_SIZE + num_imports * STUB_HELPER_ENTRY_SIZE;
        text_cursor = h_off + h_sz;
        (s_off, s_sz, h_off, h_sz)
    } else {
        (0, 0, 0, 0)
    };
    let text_seg_size = align_up(text_cursor.max(1), MACHO_SEG_ALIGN);
    let stubs_vaddr = stubs_off as u64;
    let stub_helper_vaddr = stub_helper_off as u64;

    // 3. Plan `__DATA` layout (segment index 1 when present, since no `__PAGEZERO`).
    let data_vmaddr = text_seg_size as u64;
    let data_fileoff = text_seg_size;
    let mut data_cursor = 0usize;

    let got_off_in_data = data_cursor;
    let got_size = if has_imports { 16 } else { 0 };
    data_cursor += got_size;

    let la_ptr_off_in_data = data_cursor;
    let la_ptr_size = num_imports * 8;
    data_cursor += la_ptr_size;

    let rw_data_off_in_data = align_up(data_cursor, 16);
    let rw_data_size = image.rw_data.len();
    if rw_data_size > 0 {
        data_cursor = rw_data_off_in_data + rw_data_size;
    }

    let data_filesize = if has_data_seg {
        align_up(data_cursor.max(1), MACHO_SEG_ALIGN)
    } else {
        0
    };
    let bss_off_in_data = align_up(data_cursor, 16);
    let data_vmsize = if has_data_seg {
        let mem_end = if image.bss_size > 0 {
            bss_off_in_data + image.bss_size
        } else {
            data_cursor.max(1)
        };
        align_up(mem_end, MACHO_SEG_ALIGN)
    } else {
        0
    };

    let got_vaddr = data_vmaddr + got_off_in_data as u64;
    let dyld_private_vaddr = got_vaddr + 8;
    let la_ptr_vaddr = data_vmaddr + la_ptr_off_in_data as u64;
    let rw_data_vaddr = data_vmaddr + rw_data_off_in_data as u64;
    let bss_vaddr = data_vmaddr + bss_off_in_data as u64;

    // Determine 1-based section index for `__data` / `__bss` in `nlist_64`.
    let rw_data_sect_num: u8 = if has_data_seg {
        1 + (if has_imports { 2 } else { 0 }) + 2 // __text(1) [+ __stubs + __stub_helper] [+ __got + __la_symbol_ptr] + __data
    } else {
        1
    };
    let bss_sect_num: u8 = if !image.rw_data.is_empty() {
        rw_data_sect_num + 1
    } else {
        rw_data_sect_num
    };

    // 4. Resolve export image offsets & build bind opcodes, export trie, and symtab.
    let mut resolved_exports: Vec<(String, u64, u8)> = Vec::with_capacity(image.exports.len());
    let data_total_vsize = rw_data_size + image.bss_size;
    let rw_vbase_compat = align_up(image.code.len(), 4096);
    for exp in &image.exports {
        let (img_off, sect_num) = if exp.is_data {
            if !has_data_seg || (rw_data_size == 0 && image.bss_size == 0) {
                return Err(format!(
                    "Data export `{}` has no __DATA/__bss in Mach-O dylib",
                    exp.name
                ));
            }
            let local_off = if exp.offset_in_code < data_total_vsize {
                exp.offset_in_code
            } else if exp.offset_in_code >= rw_vbase_compat
                && (exp.offset_in_code - rw_vbase_compat) < data_total_vsize
            {
                exp.offset_in_code - rw_vbase_compat
            } else {
                return Err(format!(
                    "Data export `{}` offset {} out of bounds for RW size {}",
                    exp.name, exp.offset_in_code, data_total_vsize
                ));
            };
            if rw_data_size > 0 && local_off < rw_data_size {
                (rw_data_vaddr + local_off as u64, rw_data_sect_num)
            } else {
                let bss_local = local_off.saturating_sub(rw_data_size);
                (bss_vaddr + bss_local as u64, bss_sect_num)
            }
        } else {
            if !image.code.is_empty() && exp.offset_in_code >= image.code.len() {
                return Err(format!(
                    "Code export `{}` offset {} exceeds code length {}",
                    exp.name,
                    exp.offset_in_code,
                    image.code.len()
                ));
            }
            (code_vaddr + exp.offset_in_code as u64, 1u8)
        };
        resolved_exports.push((to_macho_symbol(&exp.name), img_off, sect_num));
    }

    let (bind_bytes, lazy_bind_bytes, lazy_bind_offsets) = build_dylib_bind_opcodes(
        &imports,
        got_off_in_data,
        la_ptr_off_in_data,
        has_imports,
        has_adrp_ldr,
    );
    let export_bytes = build_dylib_export_trie(&resolved_exports);
    let (symtab_bytes, strtab_bytes, indirect_syms) =
        build_dylib_symtab(&imports, &resolved_exports);

    // 5. Plan `__LINKEDIT` offsets.
    let linkedit_fileoff = text_seg_size + data_filesize;
    let linkedit_vmaddr = data_vmaddr + data_vmsize as u64;
    let mut le_cursor = 0usize;

    let bind_off = if !bind_bytes.is_empty() {
        let off = linkedit_fileoff + le_cursor;
        le_cursor = align_up(le_cursor + bind_bytes.len(), 8);
        off
    } else {
        0
    };
    let lazy_bind_off = if !lazy_bind_bytes.is_empty() {
        let off = linkedit_fileoff + le_cursor;
        le_cursor = align_up(le_cursor + lazy_bind_bytes.len(), 8);
        off
    } else {
        0
    };
    let export_off = if !export_bytes.is_empty() {
        let off = linkedit_fileoff + le_cursor;
        le_cursor = align_up(le_cursor + export_bytes.len(), 8);
        off
    } else {
        0
    };
    let symoff = linkedit_fileoff + le_cursor;
    le_cursor = align_up(le_cursor + symtab_bytes.len(), 8);
    let indirectsymoff = if !indirect_syms.is_empty() {
        let off = linkedit_fileoff + le_cursor;
        le_cursor = align_up(le_cursor + indirect_syms.len() * 4, 8);
        off
    } else {
        0
    };
    let stroff = linkedit_fileoff + le_cursor;
    le_cursor = align_up(le_cursor + strtab_bytes.len(), 16);

    let sig_fileoff = linkedit_fileoff + le_cursor;
    let (cd_header_len, cd_hash_offset, cd_total_len, superblob_total_len, n_code_slots) =
        codesig_dimensions(sig_fileoff);
    let linkedit_filesize = le_cursor + superblob_total_len;
    let linkedit_vmsize = align_up(linkedit_filesize.max(1), MACHO_SEG_ALIGN);

    // 6. Synthesize `__stubs`, `__stub_helper`, `__la_symbol_ptr`, and patch `image.code`.
    let (stubs_bytes, stub_helper_bytes, la_ptr_bytes) = if has_imports {
        build_arm64_stubs(
            num_imports,
            stubs_vaddr,
            stub_helper_vaddr,
            la_ptr_vaddr,
            got_vaddr,
            dyld_private_vaddr,
            &lazy_bind_offsets,
        )?
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let mut patched_code = image.code.clone();
    for (g_idx, group) in image.ext_dyn_imports.iter().enumerate() {
        for patch in &group.patches {
            let slot_idx = resolve_patch_slot(&import_map, g_idx, patch)?;
            let stub_vaddr = stubs_vaddr + (slot_idx * STUB_STRIDE) as u64;
            let la_slot_vaddr = la_ptr_vaddr + (slot_idx * 8) as u64;
            apply_macho_patch(
                &mut patched_code,
                code_vaddr,
                patch,
                stub_vaddr,
                la_slot_vaddr,
            )?;
        }
    }

    // 7. Assemble Mach-O `MH_DYLIB` image buffer.
    let mut out = vec![0u8; linkedit_fileoff + le_cursor];
    let mut hdr = Vec::with_capacity(32 + sizeofcmds);

    push_le_u32(&mut hdr, MH_MAGIC_64);
    push_le_u32(&mut hdr, CPU_TYPE_ARM64);
    push_le_u32(&mut hdr, CPU_SUBTYPE_ARM64_ALL);
    push_le_u32(&mut hdr, MH_DYLIB);
    push_le_u32(&mut hdr, ncmds);
    push_le_u32(&mut hdr, sizeofcmds as u32);
    push_le_u32(
        &mut hdr,
        MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_NO_REEXPORTED_DYLIBS,
    );
    push_le_u32(&mut hdr, 0);

    // __TEXT (segment 0)
    push_segment_64(
        &mut hdr,
        72 + 80 * text_sects,
        b"__TEXT",
        0,
        text_seg_size as u64,
        0,
        text_seg_size as u64,
        VM_PROT_READ | VM_PROT_EXECUTE,
        VM_PROT_READ | VM_PROT_EXECUTE,
        text_sects,
        0,
    );
    push_section_64(
        &mut hdr,
        b"__text",
        b"__TEXT",
        code_vaddr,
        image.code.len() as u64,
        code_off as u32,
        2,
        0,
        0,
        S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
        0,
        0,
    );
    if has_imports {
        push_section_64(
            &mut hdr,
            b"__stubs",
            b"__TEXT",
            stubs_vaddr,
            stubs_size as u64,
            stubs_off as u32,
            2,
            0,
            0,
            S_SYMBOL_STUBS | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            0,
            STUB_STRIDE as u32,
        );
        push_section_64(
            &mut hdr,
            b"__stub_helper",
            b"__TEXT",
            stub_helper_vaddr,
            stub_helper_size as u64,
            stub_helper_off as u32,
            2,
            0,
            0,
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            0,
            0,
        );
    }

    // Optional __DATA (segment 1)
    if has_data_seg {
        push_segment_64(
            &mut hdr,
            72 + 80 * data_sects,
            b"__DATA",
            data_vmaddr,
            data_vmsize as u64,
            data_fileoff as u64,
            data_filesize as u64,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_PROT_READ | VM_PROT_WRITE,
            data_sects,
            0,
        );
        if has_imports {
            push_section_64(
                &mut hdr,
                b"__got",
                b"__DATA",
                got_vaddr,
                got_size as u64,
                (data_fileoff + got_off_in_data) as u32,
                3,
                0,
                0,
                S_NON_LAZY_SYMBOL_POINTERS,
                0,
                0,
            );
            push_section_64(
                &mut hdr,
                b"__la_symbol_ptr",
                b"__DATA",
                la_ptr_vaddr,
                la_ptr_size as u64,
                (data_fileoff + la_ptr_off_in_data) as u32,
                3,
                0,
                0,
                S_LAZY_SYMBOL_POINTERS,
                num_imports as u32,
                0,
            );
        }
        if !image.rw_data.is_empty() {
            push_section_64(
                &mut hdr,
                b"__data",
                b"__DATA",
                rw_data_vaddr,
                rw_data_size as u64,
                (data_fileoff + rw_data_off_in_data) as u32,
                4,
                0,
                0,
                S_REGULAR,
                0,
                0,
            );
        }
        if image.bss_size > 0 {
            push_section_64(
                &mut hdr,
                b"__bss",
                b"__DATA",
                bss_vaddr,
                image.bss_size as u64,
                0,
                4,
                0,
                0,
                S_ZEROFILL,
                0,
                0,
            );
        }
    }

    // __LINKEDIT
    push_segment_64(
        &mut hdr,
        72,
        b"__LINKEDIT",
        linkedit_vmaddr,
        linkedit_vmsize as u64,
        linkedit_fileoff as u64,
        linkedit_filesize as u64,
        VM_PROT_READ,
        VM_PROT_READ,
        0,
        0,
    );

    // LC_ID_DYLIB
    push_id_dylib(&mut hdr, id_name.as_bytes(), 0x0001_0000);

    // LC_DYLD_INFO_ONLY
    push_le_u32(&mut hdr, LC_DYLD_INFO_ONLY);
    push_le_u32(&mut hdr, 48);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, bind_off as u32);
    push_le_u32(&mut hdr, bind_bytes.len() as u32);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, lazy_bind_off as u32);
    push_le_u32(&mut hdr, lazy_bind_bytes.len() as u32);
    push_le_u32(&mut hdr, export_off as u32);
    push_le_u32(&mut hdr, export_bytes.len() as u32);

    // LC_SYMTAB
    let nsyms = (resolved_exports.len() + num_imports) as u32;
    push_le_u32(&mut hdr, LC_SYMTAB);
    push_le_u32(&mut hdr, 24);
    push_le_u32(&mut hdr, symoff as u32);
    push_le_u32(&mut hdr, nsyms);
    push_le_u32(&mut hdr, stroff as u32);
    push_le_u32(&mut hdr, strtab_bytes.len() as u32);

    // LC_DYSYMTAB
    push_le_u32(&mut hdr, LC_DYSYMTAB);
    push_le_u32(&mut hdr, 80);
    push_le_u32(&mut hdr, 0); // ilocalsym
    push_le_u32(&mut hdr, 0); // nlocalsym
    push_le_u32(&mut hdr, 0); // iextdefsym
    push_le_u32(&mut hdr, resolved_exports.len() as u32); // nextdefsym
    push_le_u32(&mut hdr, resolved_exports.len() as u32); // iundefsym
    push_le_u32(&mut hdr, num_imports as u32); // nundefsym
    for _ in 0..6 {
        push_le_u32(&mut hdr, 0);
    }
    push_le_u32(&mut hdr, indirectsymoff as u32);
    push_le_u32(&mut hdr, indirect_syms.len() as u32);
    for _ in 0..4 {
        push_le_u32(&mut hdr, 0);
    }

    // LC_LOAD_DYLIB list
    for (path, ver) in &dylibs {
        push_load_dylib(&mut hdr, path.as_bytes(), *ver);
    }
    let _ = LC_LOAD_DYLIB;

    // LC_CODE_SIGNATURE
    push_le_u32(&mut hdr, LC_CODE_SIGNATURE);
    push_le_u32(&mut hdr, 16);
    push_le_u32(&mut hdr, sig_fileoff as u32);
    push_le_u32(&mut hdr, superblob_total_len as u32);

    debug_assert_eq!(hdr.len(), 32 + sizeofcmds);
    out[..hdr.len()].copy_from_slice(&hdr);

    if !patched_code.is_empty() {
        out[code_off..code_off + patched_code.len()].copy_from_slice(&patched_code);
    }
    if has_imports {
        out[stubs_off..stubs_off + stubs_bytes.len()].copy_from_slice(&stubs_bytes);
        out[stub_helper_off..stub_helper_off + stub_helper_bytes.len()]
            .copy_from_slice(&stub_helper_bytes);
        out[data_fileoff + la_ptr_off_in_data..data_fileoff + la_ptr_off_in_data + la_ptr_bytes.len()]
            .copy_from_slice(&la_ptr_bytes);
    }
    if !image.rw_data.is_empty() {
        out[data_fileoff + rw_data_off_in_data..data_fileoff + rw_data_off_in_data + rw_data_size]
            .copy_from_slice(&image.rw_data);
    }

    if !bind_bytes.is_empty() {
        out[bind_off..bind_off + bind_bytes.len()].copy_from_slice(&bind_bytes);
    }
    if !lazy_bind_bytes.is_empty() {
        out[lazy_bind_off..lazy_bind_off + lazy_bind_bytes.len()]
            .copy_from_slice(&lazy_bind_bytes);
    }
    if !export_bytes.is_empty() {
        out[export_off..export_off + export_bytes.len()].copy_from_slice(&export_bytes);
    }
    if !symtab_bytes.is_empty() {
        out[symoff..symoff + symtab_bytes.len()].copy_from_slice(&symtab_bytes);
    }
    for (idx, sym_i) in indirect_syms.iter().enumerate() {
        let pos = indirectsymoff + idx * 4;
        out[pos..pos + 4].copy_from_slice(&sym_i.to_le_bytes());
    }
    out[stroff..stroff + strtab_bytes.len()].copy_from_slice(&strtab_bytes);

    let codesig = build_dylib_adhoc_signature(
        &out[..sig_fileoff],
        text_seg_size as u64,
        n_code_slots,
        cd_header_len,
        cd_hash_offset,
        cd_total_len,
        superblob_total_len,
    );
    out.extend_from_slice(&codesig);

    Ok(EmittedBinary {
        target: TargetTriple::AArch64MacOS,
        bytes: out,
        entry_vaddr: 0,
    })
}

fn push_id_dylib(out: &mut Vec<u8>, path: &[u8], current_version: u32) {
    let cmdsize = align_up(24 + path.len() + 1, 8);
    push_le_u32(out, LC_ID_DYLIB);
    push_le_u32(out, cmdsize as u32);
    push_le_u32(out, 24);
    push_le_u32(out, 2);
    push_le_u32(out, current_version);
    push_le_u32(out, 0x0001_0000);
    let start = out.len();
    out.extend_from_slice(path);
    out.push(0);
    out.resize(start + (cmdsize - 24), 0);
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_bind_dylib_ordinal(out: &mut Vec<u8>, ordinal: u32) {
    if ordinal <= 15 {
        out.push(BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | (ordinal as u8));
    } else {
        out.push(BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB);
        push_uleb128(out, ordinal as u64);
    }
}

fn build_dylib_bind_opcodes(
    imports: &[DynSymEntry],
    got_off_in_data: usize,
    la_ptr_off_in_data: usize,
    has_imports: bool,
    bind_la_eagerly: bool,
) -> (Vec<u8>, Vec<u8>, Vec<u32>) {
    if !has_imports {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    // Segment index 1 is `__DATA` in `MH_DYLIB` (0 is `__TEXT`).
    const DATA_SEG_IDX: u8 = 1;
    let mut bind = Vec::new();
    bind.push(BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | 1);
    bind.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
    bind.extend_from_slice(b"dyld_stub_binder\0");
    bind.push(BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER);
    bind.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | DATA_SEG_IDX);
    push_uleb128(&mut bind, got_off_in_data as u64);
    bind.push(BIND_OPCODE_DO_BIND);

    if bind_la_eagerly {
        for (i, imp) in imports.iter().enumerate() {
            push_bind_dylib_ordinal(&mut bind, imp.ordinal);
            bind.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
            bind.extend_from_slice(imp.mach_name.as_bytes());
            bind.push(0);
            bind.push(BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER);
            bind.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | DATA_SEG_IDX);
            push_uleb128(&mut bind, (la_ptr_off_in_data + i * 8) as u64);
            bind.push(BIND_OPCODE_DO_BIND);
        }
    }
    bind.push(BIND_OPCODE_DONE);

    let mut lazy_bind = Vec::new();
    let mut lazy_offsets = Vec::with_capacity(imports.len());
    for (i, imp) in imports.iter().enumerate() {
        lazy_offsets.push(lazy_bind.len() as u32);
        lazy_bind.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | DATA_SEG_IDX);
        push_uleb128(&mut lazy_bind, (la_ptr_off_in_data + i * 8) as u64);
        push_bind_dylib_ordinal(&mut lazy_bind, imp.ordinal);
        lazy_bind.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
        lazy_bind.extend_from_slice(imp.mach_name.as_bytes());
        lazy_bind.push(0);
        lazy_bind.push(BIND_OPCODE_DO_BIND);
        lazy_bind.push(BIND_OPCODE_DONE);
    }

    (bind, lazy_bind, lazy_offsets)
}

#[derive(Default)]
struct TrieNode {
    terminal_offset: Option<u64>,
    children: Vec<(Vec<u8>, TrieNode)>,
}

impl TrieNode {
    fn insert(&mut self, mut key: &[u8], img_off: u64) {
        if key.is_empty() {
            self.terminal_offset = Some(img_off);
            return;
        }
        for idx in 0..self.children.len() {
            let edge_len = self.children[idx].0.len();
            let common = self.children[idx]
                .0
                .iter()
                .zip(key.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if common == 0 {
                continue;
            }
            if common == edge_len {
                key = &key[common..];
                self.children[idx].1.insert(key, img_off);
                return;
            }
            let suffix_old = self.children[idx].0.split_off(common);
            let old_child = std::mem::take(&mut self.children[idx].1);
            let mut split_node = TrieNode::default();
            split_node.children.push((suffix_old, old_child));
            split_node.insert(&key[common..], img_off);
            self.children[idx].1 = split_node;
            return;
        }
        let mut leaf = TrieNode::default();
        leaf.terminal_offset = Some(img_off);
        self.children.push((key.to_vec(), leaf));
    }

    fn encode_node(&self, child_offsets: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(off) = self.terminal_offset {
            let mut info = Vec::new();
            push_uleb128(&mut info, 0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
            push_uleb128(&mut info, off);
            push_uleb128(&mut out, info.len() as u64);
            out.extend_from_slice(&info);
        } else {
            out.push(0); // non-terminal
        }
        out.push(self.children.len() as u8);
        for (i, (edge, _)) in self.children.iter().enumerate() {
            out.extend_from_slice(edge);
            out.push(0);
            push_uleb128(&mut out, child_offsets[i]);
        }
        out
    }
    fn flatten<'a>(&'a self, out: &mut Vec<&'a TrieNode>) {
        out.push(self);
        for (_, child) in &self.children {
            child.flatten(out);
        }
    }

    fn serialize(&self) -> Vec<u8> {
        let mut nodes = Vec::new();
        self.flatten(&mut nodes);
        let ptr_map: Vec<*const TrieNode> = nodes.iter().map(|&n| n as *const TrieNode).collect();
        let mut child_indices: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (idx, &node) in nodes.iter().enumerate() {
            for (_, child) in &node.children {
                let c_ptr = child as *const TrieNode;
                let c_idx = ptr_map.iter().position(|&p| p == c_ptr).unwrap();
                child_indices[idx].push(c_idx);
            }
        }

        let mut offsets = vec![0u64; nodes.len()];
        for _ in 0..8 {
            let mut cursor = 0u64;
            let mut changed = false;
            for (idx, node) in nodes.iter().enumerate() {
                if offsets[idx] != cursor {
                    offsets[idx] = cursor;
                    changed = true;
                }
                let c_offs: Vec<u64> = child_indices[idx].iter().map(|&c| offsets[c]).collect();
                cursor += node.encode_node(&c_offs).len() as u64;
            }
            if !changed {
                break;
            }
        }

        let mut out = Vec::new();
        for (idx, node) in nodes.iter().enumerate() {
            let c_offs: Vec<u64> = child_indices[idx].iter().map(|&c| offsets[c]).collect();
            out.extend_from_slice(&node.encode_node(&c_offs));
        }
        out
    }
}

fn build_dylib_export_trie(exports: &[(String, u64, u8)]) -> Vec<u8> {
    if exports.is_empty() {
        return Vec::new();
    }
    let mut items: Vec<(&str, u64)> = exports
        .iter()
        .map(|(n, off, _)| (n.as_str(), *off))
        .collect();
    items.sort_by(|a, b| a.0.cmp(b.0));

    let mut root = TrieNode::default();
    for (name, off) in items {
        root.insert(name.as_bytes(), off);
    }
    root.serialize()
}

fn build_dylib_symtab(
    imports: &[DynSymEntry],
    exports: &[(String, u64, u8)],
) -> (Vec<u8>, Vec<u8>, Vec<u32>) {
    let mut strtab = vec![0u8];
    let mut symtab = Vec::with_capacity((exports.len() + imports.len()) * 16);

    for (name, vaddr, sect_num) in exports {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&strx.to_le_bytes());
        symtab.push(0x0F); // N_EXT | N_SECT
        symtab.push(*sect_num);
        symtab.extend_from_slice(&0u16.to_le_bytes());
        symtab.extend_from_slice(&vaddr.to_le_bytes());
    }

    let undef_start = exports.len() as u32;
    for imp in imports {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(imp.mach_name.as_bytes());
        strtab.push(0);
        let n_desc = ((imp.ordinal as u16) & 0xFF) << 8;
        symtab.extend_from_slice(&strx.to_le_bytes());
        symtab.push(0x01); // N_EXT | N_UNDF
        symtab.push(0);
        symtab.extend_from_slice(&n_desc.to_le_bytes());
        symtab.extend_from_slice(&0u64.to_le_bytes());
    }

    let mut indirect = Vec::with_capacity(imports.len() * 2);
    for _pass in 0..2 {
        for i in 0..imports.len() {
            indirect.push(undef_start + i as u32);
        }
    }
    (symtab, strtab, indirect)
}

fn build_dylib_adhoc_signature(
    signed_bytes: &[u8],
    exec_seg_limit: u64,
    n_code_slots: usize,
    cd_header_len: usize,
    cd_hash_offset: usize,
    cd_total_len: usize,
    superblob_total_len: usize,
) -> Vec<u8> {
    let mut sig = Vec::with_capacity(superblob_total_len);
    sig.extend_from_slice(&CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
    sig.extend_from_slice(&(superblob_total_len as u32).to_be_bytes());
    sig.extend_from_slice(&1u32.to_be_bytes());
    sig.extend_from_slice(&CSSLOT_CODEDIRECTORY.to_be_bytes());
    sig.extend_from_slice(&20u32.to_be_bytes());

    let cd_start = sig.len();
    sig.extend_from_slice(&CSMAGIC_CODEDIRECTORY.to_be_bytes());
    sig.extend_from_slice(&(cd_total_len as u32).to_be_bytes());
    sig.extend_from_slice(&CD_VERSION_EXECSEG.to_be_bytes());
    sig.extend_from_slice(&(CS_ADHOC | CS_LINKER_SIGNED).to_be_bytes());
    sig.extend_from_slice(&(cd_hash_offset as u32).to_be_bytes());
    sig.extend_from_slice(&(cd_header_len as u32).to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&(n_code_slots as u32).to_be_bytes());
    sig.extend_from_slice(&(signed_bytes.len() as u32).to_be_bytes());
    sig.push(SHA256_HASH_SIZE);
    sig.push(CS_HASHTYPE_SHA256);
    sig.push(0);
    sig.push(CS_PAGE_SIZE_LOG2);
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&0u64.to_be_bytes());
    sig.extend_from_slice(&0u64.to_be_bytes());
    sig.extend_from_slice(&exec_seg_limit.to_be_bytes());
    sig.extend_from_slice(&0u64.to_be_bytes()); // execSegFlags = 0 for MH_DYLIB
    debug_assert_eq!(sig.len() - cd_start, cd_header_len);

    sig.extend_from_slice(IDENT_PADDED);
    debug_assert_eq!(sig.len() - cd_start, cd_hash_offset);

    for page in signed_bytes.chunks(CODESIG_PAGE_SIZE) {
        sig.extend_from_slice(&sha256(page));
    }
    debug_assert_eq!(sig.len(), superblob_total_len);
    sig
}

#[cfg(test)]
mod tests {
    use super::super::MachOEmitter;
    use crate::core::hash::sha256;
    use crate::core::{OptLevel, TargetTriple};
    use crate::link::{
        DynImportGroup, DynImportPatch, DynImportPatchKind, ExportSymbol, IcfReport,
        ImageLayoutStats, LinkedImage,
    };
    use std::collections::HashMap;

    fn read_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }
    fn read_be_u32(b: &[u8], off: usize) -> u32 {
        u32::from_be_bytes(b[off..off + 4].try_into().unwrap())
    }

    fn read_uleb128(b: &[u8], pos: &mut usize) -> u64 {
        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = b[*pos];
            *pos += 1;
            val |= ((byte & 0x7F) as u64) << shift;
            if (byte & 0x80) == 0 {
                return val;
            }
            shift += 7;
        }
    }

    fn lookup_export_trie(trie: &[u8], name: &str) -> Option<u64> {
        let mut node_off = 0usize;
        let mut rem = name.as_bytes();
        loop {
            let mut p = node_off;
            let term_len = read_uleb128(trie, &mut p) as usize;
            if rem.is_empty() {
                if term_len == 0 {
                    return None;
                }
                let _flags = read_uleb128(trie, &mut p);
                return Some(read_uleb128(trie, &mut p));
            }
            p += term_len;
            let child_count = trie[p];
            p += 1;
            let mut matched = None;
            for _ in 0..child_count {
                let end = trie[p..].iter().position(|&c| c == 0).unwrap() + p;
                let edge = &trie[p..end];
                p = end + 1;
                let child_off = read_uleb128(trie, &mut p) as usize;
                if rem.starts_with(edge) {
                    rem = &rem[edge.len()..];
                    matched = Some(child_off);
                    break;
                }
            }
            node_off = matched?;
        }
    }

    #[test]
    fn test_macho_dylib_mh_dylib_id_load_symtab_export_trie_and_codesig() {
        // +0: bl #0 (libSystem.B.dylib::puts)
        // +4: ret
        // +8: ret (second exported fn)
        let mut code = Vec::new();
        code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());

        let img = LinkedImage {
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
            ext_dyn_imports: vec![DynImportGroup {
                lib_name: "libSystem.B.dylib".to_string(),
                symbols: vec!["puts".to_string()],
                patches: vec![DynImportPatch {
                    patch_offset_in_code: 0,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::AArch64Bl26,
                }],
            }],
            rw_data: vec![7, 8, 9, 10],
            bss_size: 64,
            exports: vec![
                ExportSymbol {
                    name: "foo".to_string(),
                    offset_in_code: 0,
                    is_data: false,
                },
                ExportSymbol {
                    name: "foo_bar".to_string(),
                    offset_in_code: 8,
                    is_data: false,
                },
                ExportSymbol {
                    name: "my_data".to_string(),
                    offset_in_code: 0,
                    is_data: true,
                },
            ],
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
        };

        let bin = MachOEmitter::emit_dylib(&img, Some("@rpath/libdemo.dylib")).unwrap();
        assert_eq!(read_u32(&bin.bytes, 0), 0xFEED_FACF);
        assert_eq!(read_u32(&bin.bytes, 12), 6); // MH_DYLIB

        let ncmds = read_u32(&bin.bytes, 16) as usize;
        let mut off = 32usize;
        let mut cmds = Vec::new();
        for _ in 0..ncmds {
            let cmd = read_u32(&bin.bytes, off);
            let cmdsize = read_u32(&bin.bytes, off + 4) as usize;
            cmds.push((cmd, off, cmdsize));
            off += cmdsize;
        }

        // Verify LC_ID_DYLIB (0xD), LC_LOAD_DYLIB (0xC), LC_SYMTAB (0x2), LC_DYSYMTAB (0xB),
        // LC_DYLD_INFO_ONLY (0x8000_0022), LC_CODE_SIGNATURE (0x1D), and NO LC_MAIN (0x8000_0028).
        let id_cmd = cmds.iter().find(|&&(c, _, _)| c == 0xD).unwrap().1;
        assert!(bin.bytes[id_cmd + 24..id_cmd + 56].starts_with(b"@rpath/libdemo.dylib\0"));
        assert!(cmds.iter().any(|&(c, _, _)| c == 0xC));
        assert!(cmds.iter().any(|&(c, _, _)| c == 0x2));
        assert!(cmds.iter().any(|&(c, _, _)| c == 0xB));
        assert!(!cmds.iter().any(|&(c, _, _)| c == 0x8000_0028)); // No LC_MAIN
        assert!(!cmds.iter().any(|&(c, _, _)| c == 0xE)); // No LC_LOAD_DYLINKER

        let dyld_info = cmds.iter().find(|&&(c, _, _)| c == 0x8000_0022).unwrap().1;
        let exp_off = read_u32(&bin.bytes, dyld_info + 40) as usize;
        let exp_sz = read_u32(&bin.bytes, dyld_info + 44) as usize;
        assert!(exp_sz > 0);
        let exp_slice = &bin.bytes[exp_off..exp_off + exp_sz];
        let off_foo = lookup_export_trie(exp_slice, "_foo").expect("_foo in export trie");
        let off_foo_bar =
            lookup_export_trie(exp_slice, "_foo_bar").expect("_foo_bar in export trie");
        let off_my_data =
            lookup_export_trie(exp_slice, "_my_data").expect("_my_data in export trie");
        assert_eq!(off_foo_bar, off_foo + 8);
        assert!(off_my_data > off_foo_bar);

        let sig_cmd = cmds.iter().find(|&&(c, _, _)| c == 0x1D).unwrap().1;
        let sig_off = read_u32(&bin.bytes, sig_cmd + 8) as usize;
        let cd_off = sig_off + read_be_u32(&bin.bytes, sig_off + 16) as usize;
        let hash_off = cd_off + read_be_u32(&bin.bytes, cd_off + 16) as usize;
        let code_limit = read_be_u32(&bin.bytes, cd_off + 32) as usize;
        assert_eq!(code_limit, sig_off);
        for (idx, page) in bin.bytes[..code_limit].chunks(4096).enumerate() {
            assert_eq!(
                &bin.bytes[hash_off + idx * 32..hash_off + (idx + 1) * 32],
                &sha256(page)
            );
        }
    }
}
