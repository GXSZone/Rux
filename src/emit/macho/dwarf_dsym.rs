//! macOS ARM64 Mach-O debug metadata, `__TEXT,__eh_frame`, `LC_SYMTAB`, `LC_UUID`,
//! and standalone `MH_DSYM` (`__DWARF`) companion container emitter.

use std::collections::HashSet;

use crate::core::debug_info::{DebugFunctionInfo, IsaUnwindOp, SourceFileTable};
use crate::core::TargetTriple;
use crate::emit::{ContainerBreakdown, EmittedBinary};
use crate::link::{DynImportPatchKind, ExportSymbol, LinkedImage};

use super::stubs::{
    align_up, apply_macho_patch, build_adhoc_signature, build_arm64_stubs, build_bind_opcodes,
    build_export_trie, codesig_dimensions, is_libsystem, push_le_u32, push_le_u64,
    push_load_dylib, push_load_dylinker, push_section_64, push_segment_64, resolve_patch_slot,
    to_macho_symbol, DynSymEntry, CPU_SUBTYPE_ARM64_ALL, CPU_TYPE_ARM64, LC_CODE_SIGNATURE,
    LC_DYLD_INFO_ONLY, LC_DYSYMTAB, LC_MAIN, LC_SYMTAB, MACHO_SEG_ALIGN, MH_DYLDLINK, MH_EXECUTE,
    MH_MAGIC_64, MH_NOUNDEFS, MH_PIE, MH_TWOLEVEL, PAGEZERO_VMSIZE, STUB_HELPER_COMMON_SIZE,
    STUB_HELPER_ENTRY_SIZE, STUB_STRIDE, S_ATTR_PURE_INSTRUCTIONS, S_ATTR_SOME_INSTRUCTIONS,
    TEXT_SECT_OFFSET, TEXT_VMADDR, VM_PROT_EXECUTE, VM_PROT_NONE, VM_PROT_READ, VM_PROT_WRITE,
};

const MH_DSYM: u32 = 10;
const LC_UUID: u32 = 0x0000_001B;
const S_REGULAR: u32 = 0x00;
const S_ZEROFILL: u32 = 0x01;
const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x06;
const S_LAZY_SYMBOL_POINTERS: u32 = 0x07;
const S_SYMBOL_STUBS: u32 = 0x08;
const N_UNDF_EXT: u8 = 0x01;
const N_SECT: u8 = 0x0E;
const N_SECT_EXT: u8 = 0x0F;

const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNS_SET_FILE: u8 = 4;
const DW_LNS_SET_COLUMN: u8 = 5;
const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;

/// Decoded DWARF v4 line-table state-machine row for verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedLineRow {
    pub address: u64,
    pub file_id: u16,
    pub line: u32,
    pub col: u32,
    pub end_sequence: bool,
}

struct DynamicInputs {
    dylibs: Vec<(String, u32)>,
    import_map: Vec<Vec<usize>>,
    imports: Vec<DynSymEntry>,
    has_adrp_ldr: bool,
}

struct SymtabResult {
    symtab_bytes: Vec<u8>,
    strtab_bytes: Vec<u8>,
    indirect_syms: Vec<u32>,
    nlocalsym: u32,
    nextdefsym: u32,
    nundefsym: u32,
}

struct DataSegOffsets {
    has_data_seg: bool,
    got_size: usize,
    la_ptr_off: usize,
    la_ptr_size: usize,
    rw_data_off: usize,
    rw_data_size: usize,
    bss_off: usize,
    filesize: usize,
    vmsize: usize,
    vmaddr: u64,
    fileoff: usize,
}

struct DwarfUnitCtx<'a> {
    source_files: &'a SourceFileTable,
    funcs: &'a [DebugFunctionInfo],
    code_vaddr: u64,
    code_len: usize,
    dwarf_version: u16,
    emit_vars: bool,
    uuid: [u8; 16],
}

pub(super) fn debug_breakdown(image: &LinkedImage, stub: &[u8]) -> Result<ContainerBreakdown, String> {
    let (bin, _) = emit_debug_with_dsym(image, stub)?;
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

pub(super) fn emit_debug_with_dsym(
    image: &LinkedImage,
    stub: &[u8],
) -> Result<(EmittedBinary, Option<Vec<u8>>), String> {
    let debug_info = image
        .debug_info
        .as_ref()
        .ok_or_else(|| "Missing debug_info on debug Mach-O emission path".to_string())?;
    let mut sorted_funcs = debug_info.functions.clone();
    sorted_funcs.sort_by_key(|f| (f.code_offset, f.code_size));
    for func in &mut sorted_funcs {
        func.lines.sort_by_key(|l| l.code_offset);
    }
    let emit_vars = debug_info.level.has_variables();
    let dwarf_version = if debug_info.dwarf_version == 0 { 4 } else { debug_info.dwarf_version as u16 };
    let uuid = debug_info.image_guid;
    let source_files = &debug_info.source_files;

    let dyn_in = collect_dynamic_inputs(image);
    let num_imports = dyn_in.imports.len();
    let has_imports = num_imports > 0;
    let has_data_seg = has_imports || !image.rw_data.is_empty() || image.bss_size > 0;
    let has_dyld_info = has_imports || !image.exports.is_empty();

    let text_sects: u32 = if has_imports { 4 } else { 2 };
    let data_sects: u32 = if has_data_seg {
        (if has_imports { 2 } else { 0 }) + u32::from(!image.rw_data.is_empty()) + u32::from(image.bss_size > 0)
    } else {
        0
    };
    let dylib_cmds_size: usize = dyn_in.dylibs.iter().map(|(p, _)| align_up(24 + p.len() + 1, 8)).sum();
    let ncmds: u32 = 9 + u32::from(has_data_seg) + u32::from(has_dyld_info) + dyn_in.dylibs.len() as u32;
    let sizeofcmds: usize = 72 + (72 + 80 * text_sects as usize)
        + if has_data_seg { 72 + 80 * data_sects as usize } else { 0 }
        + 72 + if has_dyld_info { 48 } else { 0 } + 24 + 80 + 24 + 32 + 24 + dylib_cmds_size + 16;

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
    let eh_frame_off = align_up(text_cursor, 8);
    let eh_frame_vaddr = TEXT_VMADDR + eh_frame_off as u64;
    let eh_frame_bytes = build_eh_frame(&sorted_funcs, code_vaddr, eh_frame_vaddr);
    let text_seg_size = align_up(eh_frame_off + eh_frame_bytes.len(), MACHO_SEG_ALIGN);
    let stubs_vaddr = TEXT_VMADDR + stubs_off as u64;
    let stub_helper_vaddr = TEXT_VMADDR + stub_helper_off as u64;

    let data_layout = plan_data_segment(image, num_imports, has_data_seg, text_seg_size);
    let (bind_bytes, lazy_bind_bytes, lazy_bind_offsets) =
        build_bind_opcodes(&dyn_in.imports, 0, data_layout.la_ptr_off, has_imports, dyn_in.has_adrp_ldr);
    let export_bytes = if has_dyld_info { build_export_trie(&image.exports, code_vaddr) } else { Vec::new() };
    let symtab = build_debug_symtab(&sorted_funcs, &dyn_in.imports, &image.exports, code_vaddr, &data_layout);

    let linkedit_fileoff = text_seg_size + data_layout.filesize;
    let linkedit_vmaddr = data_layout.vmaddr + data_layout.vmsize as u64;
    let mut le_cursor = 0usize;
    let bind_off = reserve_blob(linkedit_fileoff, &mut le_cursor, &bind_bytes, 8);
    let lazy_bind_off = reserve_blob(linkedit_fileoff, &mut le_cursor, &lazy_bind_bytes, 8);
    let export_off = reserve_blob(linkedit_fileoff, &mut le_cursor, &export_bytes, 8);
    let symoff = linkedit_fileoff + le_cursor;
    le_cursor = align_up(le_cursor + symtab.symtab_bytes.len(), 8);
    let indirectsymoff = if !symtab.indirect_syms.is_empty() {
        let off = linkedit_fileoff + le_cursor;
        le_cursor = align_up(le_cursor + symtab.indirect_syms.len() * 4, 8);
        off
    } else {
        0
    };
    let stroff = linkedit_fileoff + le_cursor;
    le_cursor = align_up(le_cursor + symtab.strtab_bytes.len(), 16);

    let sig_fileoff = linkedit_fileoff + le_cursor;
    let (cd_header_len, cd_hash_offset, cd_total_len, superblob_total_len, n_code_slots) =
        codesig_dimensions(sig_fileoff);
    let linkedit_filesize = le_cursor + superblob_total_len;
    let linkedit_vmsize = align_up(linkedit_filesize.max(1), MACHO_SEG_ALIGN);

    let (stubs_bytes, stub_helper_bytes, la_ptr_bytes) = if has_imports {
        let la_ptr_vaddr = data_layout.vmaddr + data_layout.la_ptr_off as u64;
        build_arm64_stubs(
            num_imports, stubs_vaddr, stub_helper_vaddr, la_ptr_vaddr,
            data_layout.vmaddr, data_layout.vmaddr + 8, &lazy_bind_offsets,
        )?
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let mut patched_code = image.code.clone();
    let la_ptr_vaddr = data_layout.vmaddr + data_layout.la_ptr_off as u64;
    for (g_idx, group) in image.ext_dyn_imports.iter().enumerate() {
        for patch in &group.patches {
            let slot_idx = resolve_patch_slot(&dyn_in.import_map, g_idx, patch)?;
            apply_macho_patch(
                &mut patched_code, code_vaddr, patch,
                stubs_vaddr + (slot_idx * STUB_STRIDE) as u64,
                la_ptr_vaddr + (slot_idx * 8) as u64,
            )?;
        }
    }

    let mut out = vec![0u8; sig_fileoff];
    let mut hdr = Vec::with_capacity(32 + sizeofcmds);
    let flags = MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE;
    push_words(&mut hdr, &[MH_MAGIC_64, CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL, MH_EXECUTE, ncmds, sizeofcmds as u32, flags, 0]);
    push_segment_64(&mut hdr, 72, b"__PAGEZERO", 0, PAGEZERO_VMSIZE, 0, 0, VM_PROT_NONE, VM_PROT_NONE, 0, 0);
    push_segment_64(&mut hdr, 72 + 80 * text_sects, b"__TEXT", TEXT_VMADDR, text_seg_size as u64, 0, text_seg_size as u64, VM_PROT_READ | VM_PROT_EXECUTE, VM_PROT_READ | VM_PROT_EXECUTE, text_sects, 0);
    push_section_64(&mut hdr, b"__text", b"__TEXT", entry_vaddr, text_sect_size as u64, text_sect_off as u32, 2, 0, 0, S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS, 0, 0);
    if has_imports {
        push_section_64(&mut hdr, b"__stubs", b"__TEXT", stubs_vaddr, stubs_size as u64, stubs_off as u32, 2, 0, 0, S_SYMBOL_STUBS | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS, 0, STUB_STRIDE as u32);
        push_section_64(&mut hdr, b"__stub_helper", b"__TEXT", stub_helper_vaddr, stub_helper_size as u64, stub_helper_off as u32, 2, 0, 0, S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS, 0, 0);
    }
    push_section_64(&mut hdr, b"__eh_frame", b"__TEXT", eh_frame_vaddr, eh_frame_bytes.len() as u64, eh_frame_off as u32, 3, 0, 0, S_REGULAR, 0, 0);
    if has_data_seg {
        emit_data_segment_cmd(&mut hdr, image, &data_layout, data_sects, has_imports);
    }
    push_segment_64(&mut hdr, 72, b"__LINKEDIT", linkedit_vmaddr, linkedit_vmsize as u64, linkedit_fileoff as u64, linkedit_filesize as u64, VM_PROT_READ, VM_PROT_READ, 0, 0);
    if has_dyld_info {
        push_words(&mut hdr, &[LC_DYLD_INFO_ONLY, 48, 0, 0, bind_off as u32, bind_bytes.len() as u32, 0, 0, lazy_bind_off as u32, lazy_bind_bytes.len() as u32, export_off as u32, export_bytes.len() as u32]);
    }
    let nsyms = symtab.nlocalsym + symtab.nextdefsym + symtab.nundefsym;
    push_words(&mut hdr, &[LC_SYMTAB, 24, symoff as u32, nsyms, stroff as u32, symtab.strtab_bytes.len() as u32]);
    push_words(&mut hdr, &[LC_DYSYMTAB, 80, 0, symtab.nlocalsym, symtab.nlocalsym, symtab.nextdefsym, symtab.nlocalsym + symtab.nextdefsym, symtab.nundefsym, 0, 0, 0, 0, 0, 0, indirectsymoff as u32, symtab.indirect_syms.len() as u32, 0, 0, 0, 0]);
    push_uuid_cmd(&mut hdr, &uuid);
    push_load_dylinker(&mut hdr);
    push_le_u32(&mut hdr, LC_MAIN);
    push_le_u32(&mut hdr, 24);
    push_le_u64(&mut hdr, stub_off as u64);
    push_le_u64(&mut hdr, 0);
    for (path, ver) in &dyn_in.dylibs {
        push_load_dylib(&mut hdr, path.as_bytes(), *ver);
    }
    push_words(&mut hdr, &[LC_CODE_SIGNATURE, 16, sig_fileoff as u32, superblob_total_len as u32]);

    debug_assert_eq!(hdr.len(), 32 + sizeofcmds);
    out[..hdr.len()].copy_from_slice(&hdr);
    out[stub_off..stub_off + stub.len()].copy_from_slice(stub);
    out[code_off..code_off + patched_code.len()].copy_from_slice(&patched_code);
    if has_imports {
        out[stubs_off..stubs_off + stubs_bytes.len()].copy_from_slice(&stubs_bytes);
        out[stub_helper_off..stub_helper_off + stub_helper_bytes.len()].copy_from_slice(&stub_helper_bytes);
        let la_fileoff = data_layout.fileoff + data_layout.la_ptr_off;
        out[la_fileoff..la_fileoff + la_ptr_bytes.len()].copy_from_slice(&la_ptr_bytes);
    }
    out[eh_frame_off..eh_frame_off + eh_frame_bytes.len()].copy_from_slice(&eh_frame_bytes);
    if !image.rw_data.is_empty() {
        let rw_fileoff = data_layout.fileoff + data_layout.rw_data_off;
        out[rw_fileoff..rw_fileoff + data_layout.rw_data_size].copy_from_slice(&image.rw_data);
    }
    for (off, blob) in [(bind_off, &bind_bytes), (lazy_bind_off, &lazy_bind_bytes), (export_off, &export_bytes), (symoff, &symtab.symtab_bytes), (stroff, &symtab.strtab_bytes)] {
        if !blob.is_empty() {
            out[off..off + blob.len()].copy_from_slice(blob);
        }
    }
    for (idx, sym_i) in symtab.indirect_syms.iter().enumerate() {
        out[indirectsymoff + idx * 4..indirectsymoff + idx * 4 + 4].copy_from_slice(&sym_i.to_le_bytes());
    }

    let codesig = build_adhoc_signature(&out[..sig_fileoff], text_seg_size as u64, n_code_slots, cd_header_len, cd_hash_offset, cd_total_len, superblob_total_len);
    out.extend_from_slice(&codesig);

    let main_bin = EmittedBinary { target: TargetTriple::AArch64MacOS, bytes: out, entry_vaddr };
    let ctx = DwarfUnitCtx { source_files, funcs: &sorted_funcs, code_vaddr, code_len: image.code.len(), dwarf_version, emit_vars, uuid };
    Ok((main_bin, Some(build_dsym_binary(&ctx))))
}

#[inline]
fn push_words(out: &mut Vec<u8>, words: &[u32]) {
    for &w in words {
        push_le_u32(out, w);
    }
}

#[inline]
fn reserve_blob(base: usize, cursor: &mut usize, blob: &[u8], align: usize) -> usize {
    if blob.is_empty() { return 0; }
    let off = base + *cursor;
    *cursor = align_up(*cursor + blob.len(), align);
    off
}

#[inline]
fn push_uuid_cmd(out: &mut Vec<u8>, uuid: &[u8; 16]) {
    push_le_u32(out, LC_UUID);
    push_le_u32(out, 24);
    out.extend_from_slice(uuid);
}

fn collect_dynamic_inputs(image: &LinkedImage) -> DynamicInputs {
    let mut dylibs = vec![("/usr/lib/libSystem.B.dylib".to_string(), 0x0548_0000)];
    let mut import_map = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut imports = Vec::new();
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
            group_slots.push(imports.len());
            imports.push(DynSymEntry { ordinal, mach_name: to_macho_symbol(sym) });
        }
        has_adrp_ldr |= group.patches.iter().any(|p| matches!(p.kind, DynImportPatchKind::AArch64AdrpLdr));
        import_map.push(group_slots);
    }
    DynamicInputs { dylibs, import_map, imports, has_adrp_ldr }
}

fn plan_data_segment(image: &LinkedImage, num_imports: usize, has_data_seg: bool, text_seg_size: usize) -> DataSegOffsets {
    let got_size = if num_imports > 0 { 16 } else { 0 };
    let la_ptr_size = num_imports * 8;
    let mut cursor = got_size + la_ptr_size;
    let rw_data_off = align_up(cursor, 16);
    let rw_data_size = image.rw_data.len();
    if rw_data_size > 0 { cursor = rw_data_off + rw_data_size; }
    let filesize = if has_data_seg { align_up(cursor.max(1), MACHO_SEG_ALIGN) } else { 0 };
    let bss_off = align_up(cursor, 16);
    let vmsize = if has_data_seg { align_up(if image.bss_size > 0 { bss_off + image.bss_size } else { cursor.max(1) }, MACHO_SEG_ALIGN) } else { 0 };
    DataSegOffsets {
        has_data_seg, got_size, la_ptr_off: got_size, la_ptr_size,
        rw_data_off, rw_data_size, bss_off, filesize, vmsize,
        vmaddr: TEXT_VMADDR + text_seg_size as u64, fileoff: text_seg_size,
    }
}

fn emit_data_segment_cmd(hdr: &mut Vec<u8>, image: &LinkedImage, d: &DataSegOffsets, data_sects: u32, has_imports: bool) {
    push_segment_64(hdr, 72 + 80 * data_sects, b"__DATA", d.vmaddr, d.vmsize as u64, d.fileoff as u64, d.filesize as u64, VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, data_sects, 0);
    if has_imports {
        push_section_64(hdr, b"__got", b"__DATA", d.vmaddr, d.got_size as u64, d.fileoff as u32, 3, 0, 0, S_NON_LAZY_SYMBOL_POINTERS, 0, 0);
        push_section_64(hdr, b"__la_symbol_ptr", b"__DATA", d.vmaddr + d.la_ptr_off as u64, d.la_ptr_size as u64, (d.fileoff + d.la_ptr_off) as u32, 3, 0, 0, S_LAZY_SYMBOL_POINTERS, (d.la_ptr_size / 8) as u32, 0);
    }
    if !image.rw_data.is_empty() {
        push_section_64(hdr, b"__data", b"__DATA", d.vmaddr + d.rw_data_off as u64, d.rw_data_size as u64, (d.fileoff + d.rw_data_off) as u32, 4, 0, 0, S_REGULAR, 0, 0);
    }
    if image.bss_size > 0 {
        push_section_64(hdr, b"__bss", b"__DATA", d.vmaddr + d.bss_off as u64, image.bss_size as u64, 0, 4, 0, 0, S_ZEROFILL, 0, 0);
    }
}

fn build_debug_symtab(funcs: &[DebugFunctionInfo], imports: &[DynSymEntry], exports: &[ExportSymbol], code_vaddr: u64, data: &DataSegOffsets) -> SymtabResult {
    let mut strtab = vec![0u8];
    let mut symtab = Vec::new();
    let mut seen_locals = HashSet::new();
    let export_names: HashSet<String> = exports.iter().map(|e| to_macho_symbol(&e.name)).collect();

    let mut nlocalsym = 0u32;
    for func in funcs {
        let name = to_macho_symbol(&func.symbol_name);
        if export_names.contains(&name) || !seen_locals.insert(name.clone()) { continue; }
        let strx = push_strtab_entry(&mut strtab, &name);
        push_nlist_64(&mut symtab, strx, N_SECT, 1, 0, code_vaddr + func.code_offset as u64);
        nlocalsym += 1;
    }
    let mut nextdefsym = 0u32;
    for exp in exports {
        let name = to_macho_symbol(&exp.name);
        let strx = push_strtab_entry(&mut strtab, &name);
        let sym_vaddr = if exp.is_data && data.has_data_seg { data.vmaddr + data.rw_data_off as u64 + exp.offset_in_code as u64 } else { code_vaddr + exp.offset_in_code as u64 };
        push_nlist_64(&mut symtab, strx, N_SECT_EXT, 1, 0, sym_vaddr);
        nextdefsym += 1;
    }
    let undef_start = nlocalsym + nextdefsym;
    for imp in imports {
        let strx = push_strtab_entry(&mut strtab, &imp.mach_name);
        push_nlist_64(&mut symtab, strx, N_UNDF_EXT, 0, ((imp.ordinal as u16) & 0xFF) << 8, 0);
    }
    let mut indirect = Vec::with_capacity(imports.len() * 2);
    for _ in 0..2 {
        for i in 0..imports.len() { indirect.push(undef_start + i as u32); }
    }
    SymtabResult { symtab_bytes: symtab, strtab_bytes: strtab, indirect_syms: indirect, nlocalsym, nextdefsym, nundefsym: imports.len() as u32 }
}

#[inline]
fn push_strtab_entry(strtab: &mut Vec<u8>, s: &str) -> u32 {
    let idx = strtab.len() as u32;
    strtab.extend_from_slice(s.as_bytes());
    strtab.push(0);
    idx
}

#[inline]
fn push_nlist_64(out: &mut Vec<u8>, n_strx: u32, n_type: u8, n_sect: u8, n_desc: u16, n_value: u64) {
    push_le_u32(out, n_strx);
    out.push(n_type);
    out.push(n_sect);
    out.extend_from_slice(&n_desc.to_le_bytes());
    push_le_u64(out, n_value);
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 { out.push(byte); break; }
        out.push(byte | 0x80);
    }
}

fn push_sleb128(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0) { out.push(byte); break; }
        out.push(byte | 0x80);
    }
}

/// Emits ARM64 DWARF `.eh_frame` CIE and per-function FDE records.
fn build_eh_frame(functions: &[DebugFunctionInfo], code_vaddr: u64, eh_frame_vaddr: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + functions.len() * 48);
    let cie_start = out.len();
    push_words(&mut out, &[0, 0]);
    out.extend_from_slice(&[1, b'z', b'R', 0]);
    push_uleb128(&mut out, 1);
    push_sleb128(&mut out, -8);
    push_uleb128(&mut out, 30); // ARM64 LR (x30)
    push_uleb128(&mut out, 1);
    out.extend_from_slice(&[0x1B, 0x0C]); // DW_EH_PE_pcrel|sdata4, DW_CFA_def_cfa
    push_uleb128(&mut out, 31);
    push_uleb128(&mut out, 0);
    while out.len() % 8 != 0 { out.push(0); }
    let cie_len = (out.len() - cie_start - 4) as u32;
    out[cie_start..cie_start + 4].copy_from_slice(&cie_len.to_le_bytes());

    for func in functions {
        let fde_start = out.len();
        push_le_u32(&mut out, 0);
        let cie_ptr_off = out.len();
        push_le_u32(&mut out, (cie_ptr_off - cie_start) as u32);
        let init_loc_vaddr = eh_frame_vaddr + out.len() as u64;
        let pc_rel = ((code_vaddr + func.code_offset as u64) as i64 - init_loc_vaddr as i64) as i32;
        out.extend_from_slice(&pc_rel.to_le_bytes());
        push_le_u32(&mut out, func.code_size);
        push_uleb128(&mut out, 0);
        if let Some(unwind) = &func.unwind { emit_unwind_cfa_ops(&mut out, &unwind.ops); }
        while out.len() % 8 != 0 { out.push(0); }
        let fde_len = (out.len() - fde_start - 4) as u32;
        out[fde_start..fde_start + 4].copy_from_slice(&fde_len.to_le_bytes());
    }
    push_le_u32(&mut out, 0);
    out
}

fn unwind_op_offset(op: &IsaUnwindOp) -> u8 {
    match *op {
        IsaUnwindOp::PushReg { code_offset, .. } | IsaUnwindOp::SubSp { code_offset, .. }
        | IsaUnwindOp::SetFp { code_offset, .. } | IsaUnwindOp::SaveRegPair { code_offset, .. } => code_offset,
    }
}

fn emit_unwind_cfa_ops(out: &mut Vec<u8>, ops: &[IsaUnwindOp]) {
    let mut ordered = ops.to_vec();
    ordered.sort_by_key(unwind_op_offset);
    let (mut cur_off, mut cfa_reg, mut cfa_off) = (0u8, 31u8, 0i64);
    for op in ordered {
        let op_off = unwind_op_offset(&op);
        if op_off > cur_off {
            let delta = op_off - cur_off;
            if delta <= 63 { out.push(0x40 | delta); } else { out.extend_from_slice(&[0x02, delta]); }
            cur_off = op_off;
        }
        match op {
            IsaUnwindOp::SubSp { bytes, .. } => {
                cfa_off += bytes as i64;
                if cfa_reg == 31 { out.push(0x0E); push_uleb128(out, cfa_off.max(0) as u64); }
            }
            IsaUnwindOp::PushReg { reg, .. } => {
                cfa_off += 8;
                if cfa_reg == 31 { out.push(0x0E); push_uleb128(out, cfa_off as u64); }
                push_cfa_reg_offset(out, reg, (cfa_off / 8).max(1) as u64);
            }
            IsaUnwindOp::SaveRegPair { reg1, reg2, sp_offset, .. } => {
                let f1 = if cfa_off >= sp_offset as i64 + 8 { ((cfa_off - sp_offset as i64) / 8).max(1) as u64 } else { 2 };
                let f2 = if cfa_off >= sp_offset as i64 + 16 { ((cfa_off - (sp_offset as i64 + 8)) / 8).max(1) as u64 } else { 1 };
                push_cfa_reg_offset(out, reg1, f1);
                push_cfa_reg_offset(out, reg2, f2);
            }
            IsaUnwindOp::SetFp { fp_reg, fp_offset, .. } => {
                cfa_reg = fp_reg;
                cfa_off = (cfa_off - fp_offset as i64).max(0);
                out.push(0x0C);
                push_uleb128(out, fp_reg as u64);
                push_uleb128(out, cfa_off as u64);
            }
        }
    }
}

#[inline]
fn push_cfa_reg_offset(out: &mut Vec<u8>, reg: u8, factored: u64) {
    if reg <= 63 { out.push(0x80 | reg); } else { out.push(0x05); push_uleb128(out, reg as u64); }
    push_uleb128(out, factored);
}

fn build_dsym_binary(ctx: &DwarfUnitCtx<'_>) -> Vec<u8> {
    let mut debug_str = Vec::new();
    let producer = push_strtab_entry(&mut debug_str, "rux-macho-arm64");
    let primary_path = ctx.source_files.get(0).map(|f| f.path.as_str()).unwrap_or("module.rs");
    let (cu_dir, cu_name) = match primary_path.rfind(['/', '\\']) {
        Some(p) => (&primary_path[..p], &primary_path[p + 1..]),
        None => (".", primary_path),
    };
    let cu_name_strp = push_strtab_entry(&mut debug_str, cu_name);
    let cu_dir_strp = push_strtab_entry(&mut debug_str, if cu_dir.is_empty() { "." } else { cu_dir });

    let debug_abbrev = build_dwarf_abbrev();
    let debug_info_sec = build_dwarf_info(ctx, producer, cu_name_strp, cu_dir_strp, &mut debug_str);
    let debug_line = build_dwarf_line(ctx.source_files, ctx.funcs, ctx.code_vaddr, ctx.dwarf_version);

    let sizeofcmds: usize = 24 + 72 + 80 * 4;
    let dwarf_fileoff = align_up(32 + sizeofcmds, 16);
    let info_off = dwarf_fileoff;
    let abbrev_off = align_up(info_off + debug_info_sec.len(), 4);
    let line_off = align_up(abbrev_off + debug_abbrev.len(), 4);
    let str_off = align_up(line_off + debug_line.len(), 4);
    let total_len = str_off + debug_str.len();
    let dwarf_filesize = total_len - dwarf_fileoff;

    let mut out = vec![0u8; total_len];
    let mut hdr = Vec::with_capacity(32 + sizeofcmds);
    push_words(&mut hdr, &[MH_MAGIC_64, CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL, MH_DSYM, 2, sizeofcmds as u32, 0, 0]);
    push_uuid_cmd(&mut hdr, &ctx.uuid);
    push_segment_64(&mut hdr, 72 + 80 * 4, b"__DWARF", 0, align_up(dwarf_filesize.max(1), MACHO_SEG_ALIGN) as u64, dwarf_fileoff as u64, dwarf_filesize as u64, VM_PROT_READ, VM_PROT_READ, 4, 0);
    for (name, off, data) in [
        (b"__debug_info".as_slice(), info_off, &debug_info_sec),
        (b"__debug_abbrev".as_slice(), abbrev_off, &debug_abbrev),
        (b"__debug_line".as_slice(), line_off, &debug_line),
        (b"__debug_str".as_slice(), str_off, &debug_str),
    ] {
        push_section_64(&mut hdr, name, b"__DWARF", (off - dwarf_fileoff) as u64, data.len() as u64, off as u32, 2, 0, 0, S_REGULAR, 0, 0);
        out[off..off + data.len()].copy_from_slice(data);
    }
    debug_assert_eq!(hdr.len(), 32 + sizeofcmds);
    out[..hdr.len()].copy_from_slice(&hdr);
    out
}

fn push_abbrev_entry(out: &mut Vec<u8>, code: u64, tag: u64, children: u8, attrs: &[(u64, u64)]) {
    push_uleb128(out, code);
    push_uleb128(out, tag);
    out.push(children);
    for &(attr, form) in attrs {
        push_uleb128(out, attr);
        push_uleb128(out, form);
    }
    out.extend_from_slice(&[0, 0]);
}

fn build_dwarf_abbrev() -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    // Abbrev 1: DW_TAG_compile_unit (0x11), children = 1
    push_abbrev_entry(&mut out, 1, 0x11, 1, &[
        (0x25, 0x0E), (0x13, 0x05), (0x03, 0x0E), (0x1B, 0x0E), (0x11, 0x01), (0x12, 0x06), (0x10, 0x17),
    ]);
    let subprog = [(0x11, 0x01), (0x12, 0x06), (0x03, 0x0E), (0x3A, 0x05), (0x3B, 0x06), (0x3C, 0x06)];
    push_abbrev_entry(&mut out, 2, 0x2E, 0, &subprog); // DW_TAG_subprogram (leaf)
    push_abbrev_entry(&mut out, 3, 0x2E, 1, &subprog); // DW_TAG_subprogram (children)
    let var = [(0x03, 0x0E), (0x3A, 0x05), (0x3B, 0x06)];
    push_abbrev_entry(&mut out, 4, 0x05, 0, &var); // DW_TAG_formal_parameter
    push_abbrev_entry(&mut out, 5, 0x34, 0, &var); // DW_TAG_variable
    out.push(0);
    out
}

fn build_dwarf_info(ctx: &DwarfUnitCtx<'_>, producer: u32, cu_name: u32, cu_dir: u32, debug_str: &mut Vec<u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + ctx.funcs.len() * 32);
    push_le_u32(&mut out, 0);
    out.extend_from_slice(&ctx.dwarf_version.to_le_bytes());
    push_le_u32(&mut out, 0);
    out.push(8);
    push_uleb128(&mut out, 1);
    push_le_u32(&mut out, producer);
    out.extend_from_slice(&0x001Cu16.to_le_bytes()); // DW_LANG_Rust
    push_words(&mut out, &[cu_name, cu_dir]);
    push_le_u64(&mut out, ctx.code_vaddr);
    push_words(&mut out, &[ctx.code_len as u32, 0]);

    for func in ctx.funcs {
        let has_children = ctx.emit_vars && !func.locals.is_empty();
        push_uleb128(&mut out, if has_children { 3 } else { 2 });
        push_le_u64(&mut out, ctx.code_vaddr + func.code_offset as u64);
        push_words(&mut out, &[func.code_size, push_strtab_entry(debug_str, &func.symbol_name)]);
        out.extend_from_slice(&func.file_id.saturating_add(1).to_le_bytes());
        push_words(&mut out, &[func.decl_line.max(1), func.decl_col.max(1)]);
        if has_children {
            for local in &func.locals {
                push_uleb128(&mut out, if local.is_param { 4 } else { 5 });
                push_le_u32(&mut out, push_strtab_entry(debug_str, &local.name));
                out.extend_from_slice(&local.span.file_id.saturating_add(1).to_le_bytes());
                push_le_u32(&mut out, ctx.source_files.resolve_span(local.span).line.max(1));
            }
            out.push(0);
        }
    }
    out.push(0);
    let unit_len = (out.len() - 4) as u32;
    out[0..4].copy_from_slice(&unit_len.to_le_bytes());
    out
}

fn build_dwarf_line(source_files: &SourceFileTable, funcs: &[DebugFunctionInfo], code_vaddr: u64, dwarf_version: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    push_le_u32(&mut out, 0);
    out.extend_from_slice(&dwarf_version.to_le_bytes());
    let hdr_len_pos = out.len();
    push_le_u32(&mut out, 0);
    let hdr_body_start = out.len();
    out.extend_from_slice(&[1, 1, 1, (-5i8) as u8, 14, 13, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);

    let mut dirs: Vec<String> = Vec::new();
    let mut file_dir_indices = Vec::with_capacity(source_files.files().len());
    for entry in source_files.files() {
        let (dir, _) = entry.split_dir_and_name();
        let dir_idx = if dir.is_empty() { 0 } else if let Some(pos) = dirs.iter().position(|d| d == dir) { (pos + 1) as u64 } else { dirs.push(dir.to_string()); dirs.len() as u64 };
        file_dir_indices.push(dir_idx);
    }
    for dir in &dirs { out.extend_from_slice(dir.as_bytes()); out.push(0); }
    out.push(0);
    for (idx, entry) in source_files.files().iter().enumerate() {
        let (_, file_name) = entry.split_dir_and_name();
        out.extend_from_slice(if file_name.is_empty() { b"unknown" } else { file_name.as_bytes() });
        out.push(0);
        push_uleb128(&mut out, file_dir_indices[idx]);
        push_uleb128(&mut out, 0);
        push_uleb128(&mut out, entry.byte_len as u64);
    }
    out.push(0);
    let hdr_len = (out.len() - hdr_body_start) as u32;
    out[hdr_len_pos..hdr_len_pos + 4].copy_from_slice(&hdr_len.to_le_bytes());

    for func in funcs {
        let func_vaddr = code_vaddr + func.code_offset as u64;
        let (mut cur_addr, mut cur_file, mut cur_line, mut cur_col) = (func_vaddr, 1u64, 1i64, 0u64);
        out.push(0);
        push_uleb128(&mut out, 9);
        out.push(DW_LNE_SET_ADDRESS);
        push_le_u64(&mut out, func_vaddr);
        let fallback = if func.lines.is_empty() && func.code_size > 0 { vec![(0u32, func.file_id, func.decl_line, func.decl_col)] } else { Vec::new() };
        for (rel_off, file_id, line, col) in func.lines.iter().map(|l| (l.code_offset, l.file_id, l.line, l.col)).chain(fallback) {
            let target_addr = func_vaddr + rel_off as u64;
            if target_addr > cur_addr { out.push(DW_LNS_ADVANCE_PC); push_uleb128(&mut out, target_addr - cur_addr); cur_addr = target_addr; }
            let target_file = (file_id as u64) + 1;
            if target_file != cur_file { out.push(DW_LNS_SET_FILE); push_uleb128(&mut out, target_file); cur_file = target_file; }
            let target_line = line.max(1) as i64;
            if target_line != cur_line { out.push(DW_LNS_ADVANCE_LINE); push_sleb128(&mut out, target_line - cur_line); cur_line = target_line; }
            let target_col = col as u64;
            if target_col != cur_col { out.push(DW_LNS_SET_COLUMN); push_uleb128(&mut out, target_col); cur_col = target_col; }
            out.push(DW_LNS_COPY);
        }
        let end_addr = func_vaddr + func.code_size as u64;
        if end_addr > cur_addr { out.push(DW_LNS_ADVANCE_PC); push_uleb128(&mut out, end_addr - cur_addr); }
        out.extend_from_slice(&[0, 1, DW_LNE_END_SEQUENCE]);
    }
    let unit_len = (out.len() - 4) as u32;
    out[0..4].copy_from_slice(&unit_len.to_le_bytes());
    out
}

/// Extracts the raw byte slice of `(segname, sectname)` from a 64-bit Mach-O binary.
pub fn extract_macho_section<'a>(bytes: &'a [u8], segname: &str, sectname: &str) -> Option<&'a [u8]> {
    if bytes.len() < 32 { return None; }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let mut off = 32usize;
    for _ in 0..ncmds {
        if off + 8 > bytes.len() { return None; }
        let cmd = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
        let cmdsize = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
        if cmd == 0x19 && off + 72 <= bytes.len() && read_cstr16(&bytes[off + 8..off + 24]) == segname {
            let nsects = u32::from_le_bytes(bytes[off + 64..off + 68].try_into().ok()?) as usize;
            let mut s_off = off + 72;
            for _ in 0..nsects {
                if s_off + 80 > bytes.len() { return None; }
                if read_cstr16(&bytes[s_off..s_off + 16]) == sectname {
                    let size = u64::from_le_bytes(bytes[s_off + 40..s_off + 48].try_into().ok()?) as usize;
                    let foff = u32::from_le_bytes(bytes[s_off + 48..s_off + 52].try_into().ok()?) as usize;
                    return bytes.get(foff..foff + size);
                }
                s_off += 80;
            }
        }
        off += cmdsize;
    }
    None
}

#[inline]
fn read_cstr16(buf: &[u8]) -> &str {
    std::str::from_utf8(&buf[..buf.iter().position(|&b| b == 0).unwrap_or(buf.len())]).unwrap_or("")
}

fn read_leb128(buf: &[u8], pos: &mut usize, signed: bool) -> Result<i64, String> {
    let (mut res, mut shift) = (0i64, 0u32);
    loop {
        let byte = *buf.get(*pos).ok_or("Unexpected EOF in LEB128")?;
        *pos += 1;
        res |= ((byte & 0x7F) as i64) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if signed && shift < 64 && (byte & 0x40) != 0 { res |= !0i64 << shift; }
            return Ok(res);
        }
        if shift >= 64 { return Err("LEB128 overflow".to_string()); }
    }
}

fn read_zstr<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a str, String> {
    let start = *pos;
    let rel = buf[start..].iter().position(|&b| b == 0).ok_or("Unterminated string")?;
    *pos = start + rel + 1;
    std::str::from_utf8(&buf[start..start + rel]).map_err(|e| e.to_string())
}

/// Decodes a DWARF v4 `__debug_line` section back into file paths and `(addr, file_id, line, col)` rows.
pub fn decode_dwarf_v4_line_program(sec: &[u8]) -> Result<(Vec<String>, Vec<DecodedLineRow>), String> {
    if sec.len() < 16 { return Err("DWARF __debug_line section too short".to_string()); }
    let unit_end = 4 + u32::from_le_bytes(sec[0..4].try_into().unwrap()) as usize;
    if unit_end > sec.len() { return Err("DWARF __debug_line unit_length out of bounds".to_string()); }
    if u16::from_le_bytes(sec[4..6].try_into().unwrap()) != 4 { return Err("Expected DWARF v4".to_string()); }
    let header_len = u32::from_le_bytes(sec[6..10].try_into().unwrap()) as usize;
    let (min_inst_len, line_base, line_range, opcode_base) = (sec[10] as u64, sec[13] as i8 as i64, sec[14] as i64, sec[15]);
    let mut pos = 16usize;
    let std_len_count = (opcode_base as usize).saturating_sub(1);
    let std_lengths = sec.get(pos..pos + std_len_count).ok_or("Truncated opcode lengths")?.to_vec();
    pos += std_len_count;

    let mut dirs = Vec::new();
    while pos < unit_end && sec[pos] != 0 { dirs.push(read_zstr(sec, &mut pos)?.to_string()); }
    pos += 1;
    let mut files = Vec::new();
    while pos < unit_end && sec[pos] != 0 {
        let name = read_zstr(sec, &mut pos)?;
        let dir_idx = read_leb128(sec, &mut pos, false)? as usize;
        let _ = (read_leb128(sec, &mut pos, false)?, read_leb128(sec, &mut pos, false)?);
        files.push(if dir_idx == 0 { name.to_string() } else { format!("{}/{}", dirs[dir_idx - 1], name) });
    }
    pos = 10 + header_len;

    let mut rows = Vec::new();
    let (mut addr, mut file, mut line, mut col) = (0u64, 1u16, 1i64, 0u32);
    while pos < unit_end {
        let op = sec[pos];
        pos += 1;
        if op == 0 {
            let ext_len = read_leb128(sec, &mut pos, false)? as usize;
            let ext_end = pos + ext_len;
            let sub = *sec.get(pos).ok_or("Missing extended line opcode")?;
            pos += 1;
            if sub == DW_LNE_END_SEQUENCE {
                rows.push(DecodedLineRow { address: addr, file_id: file.saturating_sub(1), line: line.max(1) as u32, col, end_sequence: true });
                (addr, file, line, col) = (0, 1, 1, 0);
            } else if sub == DW_LNE_SET_ADDRESS {
                addr = u64::from_le_bytes(sec.get(pos..pos + 8).ok_or("Truncated address")?.try_into().unwrap());
            }
            pos = ext_end;
        } else if op < opcode_base {
            match op {
                DW_LNS_COPY => rows.push(DecodedLineRow { address: addr, file_id: file.saturating_sub(1), line: line.max(1) as u32, col, end_sequence: false }),
                DW_LNS_ADVANCE_PC => addr += read_leb128(sec, &mut pos, false)? as u64 * min_inst_len,
                DW_LNS_ADVANCE_LINE => line += read_leb128(sec, &mut pos, true)?,
                DW_LNS_SET_FILE => file = read_leb128(sec, &mut pos, false)? as u16,
                DW_LNS_SET_COLUMN => col = read_leb128(sec, &mut pos, false)? as u32,
                other => for _ in 0..std_lengths.get((other - 1) as usize).copied().unwrap_or(0) { let _ = read_leb128(sec, &mut pos, false)?; },
            }
        } else {
            let adj = (op - opcode_base) as i64;
            addr += ((adj / line_range) as u64) * min_inst_len;
            line += line_base + (adj % line_range);
            rows.push(DecodedLineRow { address: addr, file_id: file.saturating_sub(1), line: line.max(1) as u32, col, end_sequence: false });
        }
    }
    Ok((files, rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::debug_info::{
        DebugImageInfo, DebugInfoLevel, DebugLocalVar, DebugSpanRef, IsaDebugLine, IsaFrameUnwind,
    };
    use crate::core::hash::sha256;
    use crate::core::OptLevel;
    use crate::emit::macho::MachOEmitter;
    use crate::link::{DynImportGroup, DynImportPatch, IcfReport, ImageLayoutStats};
    use std::collections::HashMap;

    fn r32(b: &[u8], off: usize) -> u32 { u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) }
    fn r64(b: &[u8], off: usize) -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) }
    fn r32_be(b: &[u8], off: usize) -> u32 { u32::from_be_bytes(b[off..off + 4].try_into().unwrap()) }

    fn parse_cmds(bytes: &[u8]) -> Vec<(u32, usize)> {
        let n = r32(bytes, 16) as usize;
        let (mut off, mut cmds) = (32usize, Vec::with_capacity(n));
        for _ in 0..n {
            cmds.push((r32(bytes, off), off));
            off += r32(bytes, off + 4) as usize;
        }
        cmds
    }

    fn sample_debug_image(with_dyn: bool) -> LinkedImage {
        let code: Vec<u8> = [0xA9BF_7BFDu32, 0x9100_03FD, 0x9400_0002, 0xD65F_03C0, 0x5280_0540, 0xD65F_03C0, 0xD503_201F]
            .into_iter().flat_map(u32::to_le_bytes).collect();
        let mut files = SourceFileTable::new();
        let f0 = files.register_file("src/main.rs", "fn main() {\n    helper();\n}\n");
        let f1 = files.register_file("src/helper.rs", "pub fn helper() -> i32 {\n    42\n}\n");
        let guid = DebugImageInfo::derive_guid(&code, &files);
        let debug_info = DebugImageInfo {
            level: DebugInfoLevel::Full, dwarf_version: 4, source_files: files, image_guid: guid, pdb_age: 1,
            functions: vec![
                DebugFunctionInfo {
                    symbol_name: "helper".into(), code_offset: 16, code_size: 12, file_id: f1, decl_line: 1, decl_col: 1,
                    lines: vec![IsaDebugLine { code_offset: 0, file_id: f1, line: 2, col: 5 }, IsaDebugLine { code_offset: 4, file_id: f1, line: 3, col: 1 }],
                    locals: Vec::new(), unwind: Some(IsaFrameUnwind::default()),
                },
                DebugFunctionInfo {
                    symbol_name: "main".into(), code_offset: 0, code_size: 16, file_id: f0, decl_line: 1, decl_col: 1,
                    lines: vec![IsaDebugLine { code_offset: 0, file_id: f0, line: 1, col: 1 }, IsaDebugLine { code_offset: 8, file_id: f0, line: 2, col: 5 }, IsaDebugLine { code_offset: 12, file_id: f0, line: 3, col: 1 }],
                    locals: vec![DebugLocalVar { name: "arg".into(), slot: 0, type_name: "i32".into(), is_param: true, span: DebugSpanRef::new(f0, 3, 6) }],
                    unwind: Some(IsaFrameUnwind {
                        prologue_size: 8, stack_alloc: 16, saved_regs: vec![29, 30],
                        ops: vec![IsaUnwindOp::SubSp { code_offset: 4, bytes: 16 }, IsaUnwindOp::SaveRegPair { code_offset: 4, reg1: 29, reg2: 30, sp_offset: 0 }, IsaUnwindOp::SetFp { code_offset: 8, fp_reg: 29, fp_offset: 0 }],
                    }),
                },
            ],
        };
        let mut img = LinkedImage {
            target: TargetTriple::AArch64MacOS, opt_level: OptLevel::O2, code, entry_offset: 0,
            has_console_io: false, has_sys_io: false, uses_cli_args: false, win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(), icf: IcfReport::default(), sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(), rw_data: Vec::new(), bss_size: 0, exports: Vec::new(), std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: Some(debug_info),
        };
        if with_dyn {
            img.ext_dyn_imports = vec![DynImportGroup {
                lib_name: "libSystem.B.dylib".into(), symbols: vec!["puts".into()],
                patches: vec![DynImportPatch { patch_offset_in_code: 8, import_group_idx: 0, sym_idx: 0, kind: DynImportPatchKind::AArch64Bl26 }],
            }];
            img.exports = vec![ExportSymbol { name: "main".into(), offset_in_code: 0, is_data: false }];
            img.rw_data = b"RW".to_vec();
        }
        img
    }

    #[test]
    fn test_zero_bloat_fast_path_and_emit_with_dsym_none() {
        let img = LinkedImage {
            target: TargetTriple::AArch64MacOS, opt_level: OptLevel::O2, code: vec![0xC0, 0x03, 0x5F, 0xD6], entry_offset: 0,
            has_console_io: false, has_sys_io: false, uses_cli_args: false, win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(), icf: IcfReport::default(), sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(), rw_data: Vec::new(), bss_size: 0, exports: Vec::new(), std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
        };
        assert!(MachOEmitter::is_static_fast_path(&img));
        let bin = MachOEmitter::emit(&img, 1, 2).unwrap();
        let (bin2, dsym) = MachOEmitter::emit_with_dsym(&img, 1, 2).unwrap();
        assert!(dsym.is_none());
        assert_eq!(bin.bytes, bin2.bytes);
        assert_eq!((r32(&bin.bytes, 16), r32(&bin.bytes, 20)), (9, 528));
    }

    #[test]
    fn test_macho_debug_symtab_uuid_eh_frame_codesig_and_dsym_roundtrip() {
        for with_dyn in [false, true] {
            let img = sample_debug_image(with_dyn);
            assert!(!MachOEmitter::is_static_fast_path(&img));
            let bd = MachOEmitter::breakdown(&img).unwrap();
            let direct = MachOEmitter::emit(&img, 0, 0).unwrap();
            let (main_bin, dsym_opt) = MachOEmitter::emit_with_dsym(&img, 0, 0).unwrap();
            assert_eq!(direct.bytes, main_bin.bytes);
            assert_eq!(bd.total_bytes, main_bin.bytes.len());
            let dsym = dsym_opt.expect("MH_DSYM must be emitted");
            let di = img.debug_info.as_ref().unwrap();
            assert_eq!((di.level, di.source_files.len()), (DebugInfoLevel::Full, 2));

            let main_cmds = parse_cmds(&main_bin.bytes);
            let main_uuid = main_cmds.iter().find(|&&(c, _)| c == LC_UUID).unwrap().1;
            assert_eq!(&main_bin.bytes[main_uuid + 8..main_uuid + 24], &di.image_guid);
            assert_eq!((r32(&dsym, 0), r32(&dsym, 12)), (MH_MAGIC_64, MH_DSYM));
            let dsym_uuid = parse_cmds(&dsym).iter().find(|&&(c, _)| c == LC_UUID).unwrap().1;
            assert_eq!(&dsym[dsym_uuid + 8..dsym_uuid + 24], &di.image_guid);

            let sym_cmd = main_cmds.iter().find(|&&(c, _)| c == LC_SYMTAB).unwrap().1;
            let (symoff, nsyms, stroff, strsize) = (r32(&main_bin.bytes, sym_cmd + 8) as usize, r32(&main_bin.bytes, sym_cmd + 12) as usize, r32(&main_bin.bytes, sym_cmd + 16) as usize, r32(&main_bin.bytes, sym_cmd + 20) as usize);
            let strtab = &main_bin.bytes[stroff..stroff + strsize];
            let mut syms = HashMap::new();
            for i in 0..nsyms {
                let off = symoff + i * 16;
                let strx = r32(&main_bin.bytes, off) as usize;
                let end = strtab[strx..].iter().position(|&b| b == 0).unwrap();
                syms.insert(std::str::from_utf8(&strtab[strx..strx + end]).unwrap().to_string(), r64(&main_bin.bytes, off + 8));
            }
            let code_vaddr = main_bin.entry_vaddr + bd.startup_stub_bytes as u64;
            assert_eq!(syms.get("_main").copied(), Some(code_vaddr));
            assert_eq!(syms.get("_helper").copied(), Some(code_vaddr + 16));

            let eh = extract_macho_section(&main_bin.bytes, "__TEXT", "__eh_frame").unwrap();
            let cie_len = r32(eh, 0) as usize;
            assert!(cie_len > 0 && r32(eh, 4) == 0);
            let fde1_off = 4 + cie_len;
            let fde1_len = r32(eh, fde1_off) as usize;
            assert!(fde1_len > 0 && r32(eh, fde1_off + 4) == (fde1_off + 4) as u32);
            let fde2_off = fde1_off + 4 + fde1_len;
            assert_eq!(r32(eh, fde2_off + 4 + r32(eh, fde2_off) as usize), 0);

            let sig_cmd = main_cmds.iter().find(|&&(c, _)| c == LC_CODE_SIGNATURE).unwrap().1;
            let (sig_off, sig_sz) = (r32(&main_bin.bytes, sig_cmd + 8) as usize, r32(&main_bin.bytes, sig_cmd + 12) as usize);
            assert_eq!(sig_off + sig_sz, main_bin.bytes.len());
            let cd_off = sig_off + r32_be(&main_bin.bytes, sig_off + 16) as usize;
            let hash_off = cd_off + r32_be(&main_bin.bytes, cd_off + 16) as usize;
            assert_eq!(r32_be(&main_bin.bytes, cd_off + 32) as usize, sig_off);
            for (idx, page) in main_bin.bytes[..sig_off].chunks(4096).enumerate() {
                assert_eq!(&main_bin.bytes[hash_off + idx * 32..hash_off + (idx + 1) * 32], &sha256(page));
            }

            let d_info = extract_macho_section(&dsym, "__DWARF", "__debug_info").unwrap();
            assert_eq!(u16::from_le_bytes([d_info[4], d_info[5]]), 4);
            assert!(!extract_macho_section(&dsym, "__DWARF", "__debug_abbrev").unwrap().is_empty());
            assert!(extract_macho_section(&dsym, "__DWARF", "__debug_str").unwrap().windows(7).any(|w| w == b"helper\0"));
            let (files, rows) = decode_dwarf_v4_line_program(extract_macho_section(&dsym, "__DWARF", "__debug_line").unwrap()).unwrap();
            assert_eq!(files, vec!["src/main.rs", "src/helper.rs"]);
            assert!(rows.iter().any(|r| r.address == code_vaddr + 8 && r.file_id == 0 && r.line == 2 && r.col == 5));
            assert!(rows.iter().any(|r| r.address == code_vaddr + 16 && r.file_id == 1 && r.line == 2 && r.col == 5));
            assert!(rows.iter().any(|r| r.address == code_vaddr + 20 && r.file_id == 1 && r.line == 3 && r.col == 1));
            assert_eq!(rows.iter().filter(|r| r.end_sequence).count(), 2);
        }
    }
}
