//! Dynamic Mach-O 64 builder (`LC_LOAD_DYLIB`, `__DATA` `__got`/`__la_symbol_ptr`/`__data`/`__bss`,
//! `__TEXT` `__stubs`/`__stub_helper`, `LC_DYLD_INFO_ONLY` bind/lazy-bind/export opcodes,
//! `LC_SYMTAB`/`LC_DYSYMTAB`, and ad-hoc SHA-256 `LC_CODE_SIGNATURE`).

use crate::core::TargetTriple;
use crate::link::{DynImportPatchKind, LinkedImage};

use super::stubs::{
    align_up, apply_macho_patch, build_adhoc_signature, build_arm64_stubs, build_bind_opcodes,
    build_export_trie, build_symtab, codesig_dimensions, is_libsystem, push_le_u32, push_le_u64,
    push_load_dylib, push_load_dylinker, push_section_64, push_segment_64, resolve_patch_slot,
    to_macho_symbol, DynSymEntry, CPU_SUBTYPE_ARM64_ALL, CPU_TYPE_ARM64, LC_CODE_SIGNATURE,
    LC_DYLD_INFO_ONLY, LC_DYSYMTAB, LC_MAIN, LC_SYMTAB, MACHO_SEG_ALIGN, MH_DYLDLINK, MH_EXECUTE,
    MH_MAGIC_64, MH_NOUNDEFS, MH_PIE, MH_TWOLEVEL, PAGEZERO_VMSIZE, S_ATTR_PURE_INSTRUCTIONS,
    S_ATTR_SOME_INSTRUCTIONS, STUB_HELPER_COMMON_SIZE, STUB_HELPER_ENTRY_SIZE, STUB_STRIDE,
    TEXT_SECT_OFFSET, TEXT_VMADDR, VM_PROT_EXECUTE, VM_PROT_NONE, VM_PROT_READ, VM_PROT_WRITE,
};
use crate::emit::{ContainerBreakdown, EmittedBinary};

const S_REGULAR: u32 = 0x00;
const S_ZEROFILL: u32 = 0x01;
const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x06;
const S_LAZY_SYMBOL_POINTERS: u32 = 0x07;
const S_SYMBOL_STUBS: u32 = 0x08;

pub(super) fn dynamic_breakdown(
    image: &LinkedImage,
    stub: &[u8],
) -> Result<ContainerBreakdown, String> {
    let bin = emit_dynamic(image, stub)?;
    let startup_stub_bytes = stub.len();
    let text_sect_raw = startup_stub_bytes + image.code.len();
    Ok(ContainerBreakdown {
        target: TargetTriple::AArch64MacOS,
        header_bytes: TEXT_SECT_OFFSET,
        startup_stub_bytes,
        text_section_raw: text_sect_raw,
        idata_section_raw: 0,
        idata_payload_bytes: 0,
        rodata_bytes: image.sections.rodata_bytes,
        linkedit_bytes: bin.bytes.len().saturating_sub(text_sect_raw),
        total_bytes: bin.bytes.len(),
        active_imports: Vec::new(),
    })
}

pub(super) fn emit_dynamic(image: &LinkedImage, stub: &[u8]) -> Result<EmittedBinary, String> {
    // 1. Resolve `LC_LOAD_DYLIB` list (`libSystem.B.dylib` is always ordinal 1).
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

    // 2. Compute header + load commands size so `__TEXT,__text` never overlaps load commands.
    let text_sects: u32 = if has_imports { 3 } else { 1 };
    let data_sects: u32 = if has_data_seg {
        (if has_imports { 2 } else { 0 })
            + (if !image.rw_data.is_empty() { 1 } else { 0 })
            + (if image.bss_size > 0 { 1 } else { 0 })
    } else {
        0
    };

    let dylib_cmds_size: usize = dylibs
        .iter()
        .map(|(path, _)| align_up(24 + path.len() + 1, 8))
        .sum();
    // 9 fixed commands (__PAGEZERO, __TEXT, __LINKEDIT, DYLD_INFO_ONLY, SYMTAB, DYSYMTAB, LOAD_DYLINKER, MAIN, CODE_SIGNATURE)
    // plus optional __DATA and `dylibs.len()` LC_LOAD_DYLIB commands.
    let ncmds: u32 = 9 + (if has_data_seg { 1 } else { 0 }) + dylibs.len() as u32;
    let sizeofcmds: usize = 72
        + (72 + 80 * text_sects as usize)
        + (if has_data_seg {
            72 + 80 * data_sects as usize
        } else {
            0
        })
        + 72
        + 48
        + 24
        + 80
        + 32
        + 24
        + dylib_cmds_size
        + 16;

    let text_sect_off = align_up((32 + sizeofcmds).max(TEXT_SECT_OFFSET), 16);
    let stub_off = text_sect_off;
    let code_off = stub_off + stub.len();
    let text_sect_size = stub.len() + image.code.len();
    let entry_vaddr = TEXT_VMADDR + stub_off as u64;
    let code_vaddr = TEXT_VMADDR + code_off as u64;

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
    let text_seg_size = align_up(text_cursor, MACHO_SEG_ALIGN);
    let stubs_vaddr = TEXT_VMADDR + stubs_off as u64;
    let stub_helper_vaddr = TEXT_VMADDR + stub_helper_off as u64;

    // 3. Plan `__DATA` segment layout (segment index 2).
    let data_vmaddr = TEXT_VMADDR + text_seg_size as u64;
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

    // 4. Build `LC_DYLD_INFO_ONLY` byte streams and `symtab`/`strtab`.
    let (bind_bytes, lazy_bind_bytes, lazy_bind_offsets) = build_bind_opcodes(
        &imports,
        got_off_in_data,
        la_ptr_off_in_data,
        has_imports,
        has_adrp_ldr,
    );
    let export_bytes = build_export_trie(&image.exports, code_vaddr);
    let (symtab_bytes, strtab_bytes, indirect_syms) =
        build_symtab(&imports, &image.exports, code_vaddr);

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
            apply_macho_patch(&mut patched_code, code_vaddr, patch, stub_vaddr, la_slot_vaddr)?;
        }
    }

    // 7. Assemble Mach-O image buffer.
    let mut out = vec![0u8; linkedit_fileoff + le_cursor];
    let mut hdr = Vec::with_capacity(32 + sizeofcmds);

    push_le_u32(&mut hdr, MH_MAGIC_64);
    push_le_u32(&mut hdr, CPU_TYPE_ARM64);
    push_le_u32(&mut hdr, CPU_SUBTYPE_ARM64_ALL);
    push_le_u32(&mut hdr, MH_EXECUTE);
    push_le_u32(&mut hdr, ncmds);
    push_le_u32(&mut hdr, sizeofcmds as u32);
    push_le_u32(&mut hdr, MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE);
    push_le_u32(&mut hdr, 0);

    push_segment_64(
        &mut hdr,
        72,
        b"__PAGEZERO",
        0,
        PAGEZERO_VMSIZE,
        0,
        0,
        VM_PROT_NONE,
        VM_PROT_NONE,
        0,
        0,
    );

    push_segment_64(
        &mut hdr,
        72 + 80 * text_sects,
        b"__TEXT",
        TEXT_VMADDR,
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
        entry_vaddr,
        text_sect_size as u64,
        text_sect_off as u32,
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
                data_vmaddr + rw_data_off_in_data as u64,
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
                data_vmaddr + bss_off_in_data as u64,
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

    let nsyms = (image.exports.len() + num_imports) as u32;
    push_le_u32(&mut hdr, LC_SYMTAB);
    push_le_u32(&mut hdr, 24);
    push_le_u32(&mut hdr, symoff as u32);
    push_le_u32(&mut hdr, nsyms);
    push_le_u32(&mut hdr, stroff as u32);
    push_le_u32(&mut hdr, strtab_bytes.len() as u32);

    push_le_u32(&mut hdr, LC_DYSYMTAB);
    push_le_u32(&mut hdr, 80);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, 0);
    push_le_u32(&mut hdr, image.exports.len() as u32);
    push_le_u32(&mut hdr, image.exports.len() as u32);
    push_le_u32(&mut hdr, num_imports as u32);
    for _ in 0..6 {
        push_le_u32(&mut hdr, 0);
    }
    push_le_u32(&mut hdr, indirectsymoff as u32);
    push_le_u32(&mut hdr, indirect_syms.len() as u32);
    for _ in 0..4 {
        push_le_u32(&mut hdr, 0);
    }

    push_load_dylinker(&mut hdr);

    push_le_u32(&mut hdr, LC_MAIN);
    push_le_u32(&mut hdr, 24);
    push_le_u64(&mut hdr, stub_off as u64);
    push_le_u64(&mut hdr, 0);

    for (path, ver) in &dylibs {
        push_load_dylib(&mut hdr, path.as_bytes(), *ver);
    }

    push_le_u32(&mut hdr, LC_CODE_SIGNATURE);
    push_le_u32(&mut hdr, 16);
    push_le_u32(&mut hdr, sig_fileoff as u32);
    push_le_u32(&mut hdr, superblob_total_len as u32);

    debug_assert_eq!(hdr.len(), 32 + sizeofcmds);
    out[..hdr.len()].copy_from_slice(&hdr);

    out[stub_off..stub_off + stub.len()].copy_from_slice(stub);
    out[code_off..code_off + patched_code.len()].copy_from_slice(&patched_code);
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
    if !indirect_syms.is_empty() {
        for (idx, sym_i) in indirect_syms.iter().enumerate() {
            let pos = indirectsymoff + idx * 4;
            out[pos..pos + 4].copy_from_slice(&sym_i.to_le_bytes());
        }
    }
    out[stroff..stroff + strtab_bytes.len()].copy_from_slice(&strtab_bytes);

    let codesig = build_adhoc_signature(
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
        entry_vaddr,
    })
}
