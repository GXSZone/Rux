//! ELF64 DWARF v4 (`.debug_abbrev`, `.debug_info`, `.debug_str`, `.debug_line`),
//! `.eh_frame` (CIE/FDE), `.symtab`/`.strtab`, and section header emission.
//!
//! Also provides [`decode_dwarf_line_table`] and [`extract_elf_section`] for
//! zero-dependency roundtrip verification.

use std::collections::HashMap;

use crate::core::debug_info::{
    DebugFunctionInfo, DebugImageInfo, DebugInfoLevel, IsaUnwindOp, SourceFileTable,
};
use crate::core::TargetTriple;
use crate::link::LinkedImage;

use super::tables::{
    push_elf64_sym, write_ehdr, write_phdr, BASE_VADDR, EHDR_SIZE, HEADER_TOTAL_SIZE, PF_R, PF_X,
    PT_LOAD,
};
use super::EmittedBinary;

// ELF64 section header constants.
const SHDR_SIZE: usize = 64;
const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_MERGE: u64 = 0x10;
const SHF_STRINGS: u64 = 0x20;
const STB_GLOBAL: u8 = 1;
const STT_FUNC: u8 = 2;

// DWARF v4 constants.
const DW_CHILDREN_NO: u8 = 0x00;
const DW_CHILDREN_YES: u8 = 0x01;
const DW_TAG_FORMAL_PARAMETER: u8 = 0x05;
const DW_TAG_COMPILE_UNIT: u8 = 0x11;
const DW_TAG_BASE_TYPE: u8 = 0x24;
const DW_TAG_SUBPROGRAM: u8 = 0x2e;
const DW_TAG_VARIABLE: u8 = 0x34;
const DW_AT_LOCATION: u8 = 0x02;
const DW_AT_NAME: u8 = 0x03;
const DW_AT_BYTE_SIZE: u8 = 0x0b;
const DW_AT_STMT_LIST: u8 = 0x10;
const DW_AT_LOW_PC: u8 = 0x11;
const DW_AT_HIGH_PC: u8 = 0x12;
const DW_AT_LANGUAGE: u8 = 0x13;
const DW_AT_COMP_DIR: u8 = 0x1b;
const DW_AT_PRODUCER: u8 = 0x25;
const DW_AT_DECL_COLUMN: u8 = 0x39;
const DW_AT_DECL_FILE: u8 = 0x3a;
const DW_AT_DECL_LINE: u8 = 0x3b;
const DW_AT_ENCODING: u8 = 0x3e;
const DW_AT_EXTERNAL: u8 = 0x3f;
const DW_AT_TYPE: u8 = 0x49;
const DW_FORM_ADDR: u8 = 0x01;
const DW_FORM_DATA2: u8 = 0x05;
const DW_FORM_DATA4: u8 = 0x06;
const DW_FORM_DATA1: u8 = 0x0b;
const DW_FORM_STRP: u8 = 0x0e;
const DW_FORM_REF4: u8 = 0x13;
const DW_FORM_SEC_OFFSET: u8 = 0x17;
const DW_FORM_EXPRLOC: u8 = 0x18;
const DW_FORM_FLAG_PRESENT: u8 = 0x19;
const DW_LANG_RUST: u16 = 0x001c;
const DW_OP_FBREG: u8 = 0x91;
const DW_ATE_BOOLEAN: u8 = 0x02;
const DW_ATE_FLOAT: u8 = 0x04;
const DW_ATE_SIGNED: u8 = 0x05;
const DW_ATE_UNSIGNED: u8 = 0x07;
const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNS_SET_FILE: u8 = 4;
const DW_LNS_SET_COLUMN: u8 = 5;
const DW_LNS_NEGATE_STMT: u8 = 6;
const DW_LNS_SET_BASIC_BLOCK: u8 = 7;
const DW_LNS_CONST_ADD_PC: u8 = 8;
const DW_LNS_FIXED_ADVANCE_PC: u8 = 9;
const DW_LNS_SET_PROLOGUE_END: u8 = 10;
const DW_LNS_SET_EPILOGUE_BEGIN: u8 = 11;
const DW_LNS_SET_ISA: u8 = 12;
const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;
const DW_LNE_DEFINE_FILE: u8 = 3;
const DW_LNE_SET_DISCRIMINATOR: u8 = 4;
const DW_EH_PE_ABSPTR: u8 = 0x00;
const DW_EH_PE_PCREL_SDATA4: u8 = 0x1b;
const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_OFFSET_EXTENDED: u8 = 0x05;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
const DW_CFA_ADVANCE_LOC: u8 = 0x40;
const DW_CFA_OFFSET: u8 = 0x80;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 { value } else { value + (align - rem) }
}

#[inline]
fn patch_u32_len(out: &mut [u8], pos: usize, start: usize) {
    let len = (out.len() - start) as u32;
    out[pos..pos + 4].copy_from_slice(&len.to_le_bytes());
}

/// Decoded file entry from a DWARF v4 `.debug_line` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedDwarfFile {
    pub dir: String,
    pub name: String,
    pub mtime: u64,
    pub size: u64,
}

/// Single row emitted by the DWARF v4 line-number state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedDwarfLineRow {
    pub address: u64,
    pub file: u64,
    pub file_id: u16,
    pub line: u32,
    pub col: u32,
    pub is_stmt: bool,
    pub end_sequence: bool,
}

/// Decoded DWARF v4 `.debug_line` program and file table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedDwarfLineTable {
    pub version: u16,
    pub include_dirs: Vec<String>,
    pub files: Vec<DecodedDwarfFile>,
    pub rows: Vec<DecodedDwarfLineRow>,
}

impl DecodedDwarfLineTable {
    /// Resolves a runtime virtual address to `(file_id, line, col)` using DWARF sequence ranges.
    pub fn lookup_addr(&self, addr: u64) -> Option<(u16, u32, u32)> {
        let mut seq_start = 0usize;
        while seq_start < self.rows.len() {
            let rel_end = self.rows[seq_start..]
                .iter()
                .position(|r| r.end_sequence)
                .unwrap_or(self.rows.len() - seq_start - 1);
            let seq_end = seq_start + rel_end;
            let seq = &self.rows[seq_start..=seq_end];
            let end_addr = seq.last().map_or(0, |r| r.address);
            if let Some(first) = seq.first() {
                if addr >= first.address && addr < end_addr {
                    let mut active = None;
                    for row in seq {
                        if row.end_sequence { break; }
                        if row.address <= addr { active = Some((row.file_id, row.line, row.col)); } else { break; }
                    }
                    if active.is_some() { return active; }
                }
            }
            seq_start = seq_end + 1;
        }
        None
    }
}

/// Emits a static ELF64 `ET_EXEC` binary with full `.text`, `.eh_frame`, `.symtab`/`.strtab`,
/// DWARF v4 `.debug_*` sections, and section headers when `image.debug_info` is present.
pub(super) fn emit_static_debug_elf(
    image: &LinkedImage, debug_info: &DebugImageInfo, e_machine: u16, p_align: u64, stub: &[u8],
) -> Result<EmittedBinary, String> {
    let entry_vaddr = BASE_VADDR + (HEADER_TOTAL_SIZE as u64);
    let text_off = HEADER_TOTAL_SIZE;
    let text_size = stub.len() + image.code.len();
    let code_vaddr = entry_vaddr + stub.len() as u64;

    let mut out = vec![0u8; text_off + text_size];
    let mut hdr = Vec::with_capacity(HEADER_TOTAL_SIZE);
    write_ehdr(&mut hdr, e_machine, entry_vaddr, 1);
    write_phdr(&mut hdr, PT_LOAD, PF_R | PF_X, 0, BASE_VADDR, 0, 0, p_align);
    out[..HEADER_TOTAL_SIZE].copy_from_slice(&hdr);
    out[text_off..text_off + stub.len()].copy_from_slice(stub);
    out[text_off + stub.len()..text_off + text_size].copy_from_slice(&image.code);

    let eh_frame_end = finalize_debug_sections(
        &mut out, image.target, debug_info, text_off, entry_vaddr, text_size, code_vaddr, image.code.len() as u64, true,
    );
    let rx_end = (eh_frame_end as u64).to_le_bytes();
    out[EHDR_SIZE + 32..EHDR_SIZE + 40].copy_from_slice(&rx_end);
    out[EHDR_SIZE + 40..EHDR_SIZE + 48].copy_from_slice(&rx_end);
    Ok(EmittedBinary { target: image.target, bytes: out, entry_vaddr })
}

/// Appends `.eh_frame`, `.symtab`/`.strtab`, DWARF v4 `.debug_*` sections, and ELF64 section
/// headers to an already-linked dynamic/RW ELF64 binary.
pub(super) fn append_debug_sections_to_elf(
    image: &LinkedImage, debug_info: &DebugImageInfo, mut base_bin: EmittedBinary, stub_len: usize,
) -> Result<EmittedBinary, String> {
    let text_vaddr = base_bin.entry_vaddr;
    let text_off = text_vaddr.saturating_sub(BASE_VADDR) as usize;
    let text_size = stub_len + image.code.len();
    let code_vaddr = text_vaddr + stub_len as u64;
    finalize_debug_sections(
        &mut base_bin.bytes, image.target, debug_info, text_off, text_vaddr, text_size, code_vaddr, image.code.len() as u64, false,
    );
    Ok(base_bin)
}

#[allow(clippy::too_many_arguments)]
fn finalize_debug_sections(
    out: &mut Vec<u8>, target: TargetTriple, debug_info: &DebugImageInfo, text_off: usize,
    text_vaddr: u64, text_size: usize, code_vaddr: u64, code_size: u64, eh_frame_in_rx: bool,
) -> usize {
    let DebugImageInfo { level, source_files, functions, .. } = debug_info;
    let mut funcs: Vec<&DebugFunctionInfo> = functions.iter().collect();
    funcs.sort_by_key(|f| (f.code_offset, f.code_size));

    let eh_frame_off = align_up(out.len(), 8);
    out.resize(eh_frame_off, 0);
    let eh_frame_vaddr = if eh_frame_in_rx { Some(BASE_VADDR + eh_frame_off as u64) } else { None };
    let eh_frame = build_eh_frame(target, &funcs, code_vaddr, eh_frame_vaddr);
    out.extend_from_slice(&eh_frame);
    let eh_frame_end = out.len();

    let (symtab, strtab) = build_symtab_and_strtab(&funcs, code_vaddr);
    let debug_abbrev = build_debug_abbrev();
    let mut debug_str = Vec::new();
    let debug_info_bytes = build_debug_info(*level, source_files, &funcs, code_vaddr, code_size, &mut debug_str);
    let debug_line = build_debug_line(source_files, &funcs, code_vaddr);

    let symtab_off = align_up(out.len(), 8);
    out.resize(symtab_off, 0);
    out.extend_from_slice(&symtab);
    let strtab_off = out.len();
    out.extend_from_slice(&strtab);
    let abbrev_off = out.len();
    out.extend_from_slice(&debug_abbrev);
    let info_off = out.len();
    out.extend_from_slice(&debug_info_bytes);
    let debug_str_off = out.len();
    out.extend_from_slice(&debug_str);
    let line_off = out.len();
    out.extend_from_slice(&debug_line);

    let mut shstrtab = vec![0u8];
    let mut shdr_bytes = Vec::with_capacity(10 * SHDR_SIZE);
    let mut push_sec = |name: &str, ty: u32, flags: u64, addr: u64, off: usize, sz: usize, link: u32, info: u32, align: u64, ent: u64| {
        let name_off = if name.is_empty() { 0 } else { push_cstr(&mut shstrtab, name) };
        for v in [name_off, ty] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
        for v in [flags, addr, off as u64, sz as u64] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
        for v in [link, info] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
        for v in [align, ent] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
    };

    push_sec("", SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    push_sec(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_vaddr, text_off, text_size, 0, 0, 16, 0);
    push_sec(".eh_frame", SHT_PROGBITS, if eh_frame_in_rx { SHF_ALLOC } else { 0 }, eh_frame_vaddr.unwrap_or(0), eh_frame_off, eh_frame.len(), 0, 0, 8, 0);
    push_sec(".symtab", SHT_SYMTAB, 0, 0, symtab_off, symtab.len(), 4, 1, 8, 24);
    push_sec(".strtab", SHT_STRTAB, 0, 0, strtab_off, strtab.len(), 0, 0, 1, 0);
    push_sec(".debug_abbrev", SHT_PROGBITS, 0, 0, abbrev_off, debug_abbrev.len(), 0, 0, 1, 0);
    push_sec(".debug_info", SHT_PROGBITS, 0, 0, info_off, debug_info_bytes.len(), 0, 0, 1, 0);
    push_sec(".debug_str", SHT_PROGBITS, SHF_MERGE | SHF_STRINGS, 0, debug_str_off, debug_str.len(), 0, 0, 1, 1);
    push_sec(".debug_line", SHT_PROGBITS, 0, 0, line_off, debug_line.len(), 0, 0, 1, 0);
    let shstrtab_off = out.len();
    let shstr_name = push_cstr(&mut shstrtab, ".shstrtab");
    out.extend_from_slice(&shstrtab);
    for v in [shstr_name, SHT_STRTAB] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
    for v in [0u64, 0, shstrtab_off as u64, shstrtab.len() as u64] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
    for v in [0u32, 0] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }
    for v in [1u64, 0] { shdr_bytes.extend_from_slice(&v.to_le_bytes()); }

    let shoff = align_up(out.len(), 8);
    out.resize(shoff, 0);
    out.extend_from_slice(&shdr_bytes);
    out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    out[58..60].copy_from_slice(&(SHDR_SIZE as u16).to_le_bytes());
    out[60..62].copy_from_slice(&10u16.to_le_bytes());
    out[62..64].copy_from_slice(&9u16.to_le_bytes());
    eh_frame_end
}

fn build_symtab_and_strtab(funcs: &[&DebugFunctionInfo], code_vaddr: u64) -> (Vec<u8>, Vec<u8>) {
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for func in funcs {
        let name_off = push_cstr(&mut strtab, &func.symbol_name);
        push_elf64_sym(&mut symtab, name_off, (STB_GLOBAL << 4) | STT_FUNC, 1, code_vaddr + func.code_offset as u64, func.code_size as u64);
    }
    (symtab, strtab)
}

fn build_debug_abbrev() -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    push_abbrev(&mut out, 1, DW_TAG_COMPILE_UNIT, DW_CHILDREN_YES, &[
        (DW_AT_PRODUCER, DW_FORM_STRP), (DW_AT_LANGUAGE, DW_FORM_DATA2), (DW_AT_NAME, DW_FORM_STRP),
        (DW_AT_COMP_DIR, DW_FORM_STRP), (DW_AT_LOW_PC, DW_FORM_ADDR), (DW_AT_HIGH_PC, DW_FORM_ADDR),
        (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
    ]);
    let fn_attrs = [
        (DW_AT_LOW_PC, DW_FORM_ADDR), (DW_AT_HIGH_PC, DW_FORM_ADDR), (DW_AT_NAME, DW_FORM_STRP),
        (DW_AT_DECL_FILE, DW_FORM_DATA2), (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_DECL_COLUMN, DW_FORM_DATA4), (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
    ];
    push_abbrev(&mut out, 2, DW_TAG_SUBPROGRAM, DW_CHILDREN_NO, &fn_attrs);
    push_abbrev(&mut out, 3, DW_TAG_SUBPROGRAM, DW_CHILDREN_YES, &fn_attrs);
    let var_attrs = [
        (DW_AT_NAME, DW_FORM_STRP), (DW_AT_DECL_FILE, DW_FORM_DATA2), (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_TYPE, DW_FORM_REF4), (DW_AT_LOCATION, DW_FORM_EXPRLOC),
    ];
    push_abbrev(&mut out, 4, DW_TAG_FORMAL_PARAMETER, DW_CHILDREN_NO, &var_attrs);
    push_abbrev(&mut out, 5, DW_TAG_VARIABLE, DW_CHILDREN_NO, &var_attrs);
    push_abbrev(&mut out, 6, DW_TAG_BASE_TYPE, DW_CHILDREN_NO, &[
        (DW_AT_NAME, DW_FORM_STRP), (DW_AT_ENCODING, DW_FORM_DATA1), (DW_AT_BYTE_SIZE, DW_FORM_DATA1),
    ]);
    out.push(0);
    out
}

fn push_abbrev(out: &mut Vec<u8>, code: u64, tag: u8, children: u8, attrs: &[(u8, u8)]) {
    encode_uleb128(out, code);
    encode_uleb128(out, tag as u64);
    out.push(children);
    for &(attr, form) in attrs {
        encode_uleb128(out, attr as u64);
        encode_uleb128(out, form as u64);
    }
    out.extend_from_slice(&[0, 0]);
}

fn build_debug_info(
    level: DebugInfoLevel, source_files: &SourceFileTable, funcs: &[&DebugFunctionInfo],
    code_vaddr: u64, code_size: u64, debug_str: &mut Vec<u8>,
) -> Vec<u8> {
    let mut cache = HashMap::new();
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&0u32.to_le_bytes()); // unit_length placeholder
    out.extend_from_slice(&4u16.to_le_bytes()); // DWARF v4
    out.extend_from_slice(&0u32.to_le_bytes()); // debug_abbrev_offset
    out.push(8);

    let (comp_dir, main_name) = source_files
        .get(0)
        .map(|f| { let (d, n) = f.split_dir_and_name(); (if d.is_empty() { "." } else { d }, n) })
        .unwrap_or((".", "<unknown>"));

    encode_uleb128(&mut out, 1);
    out.extend_from_slice(&push_dedup_str(debug_str, &mut cache, "rux-0.1.0").to_le_bytes());
    out.extend_from_slice(&DW_LANG_RUST.to_le_bytes());
    out.extend_from_slice(&push_dedup_str(debug_str, &mut cache, main_name).to_le_bytes());
    out.extend_from_slice(&push_dedup_str(debug_str, &mut cache, comp_dir).to_le_bytes());
    out.extend_from_slice(&code_vaddr.to_le_bytes());
    out.extend_from_slice(&(code_vaddr + code_size).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let include_vars = level.has_variables();
    let mut type_dies: HashMap<String, u32> = HashMap::new();
    if include_vars {
        for func in funcs {
            for local in &func.locals {
                if !type_dies.contains_key(&local.type_name) {
                    let die_off = out.len() as u32;
                    let (enc, sz) = classify_base_type(&local.type_name);
                    encode_uleb128(&mut out, 6);
                    out.extend_from_slice(&push_dedup_str(debug_str, &mut cache, &local.type_name).to_le_bytes());
                    out.extend_from_slice(&[enc, sz]);
                    type_dies.insert(local.type_name.clone(), die_off);
                }
            }
        }
    }

    for func in funcs {
        let has_children = include_vars && !func.locals.is_empty();
        encode_uleb128(&mut out, if has_children { 3 } else { 2 });
        let fn_low = code_vaddr + func.code_offset as u64;
        out.extend_from_slice(&fn_low.to_le_bytes());
        out.extend_from_slice(&(fn_low + func.code_size as u64).to_le_bytes());
        out.extend_from_slice(&push_dedup_str(debug_str, &mut cache, &func.symbol_name).to_le_bytes());
        out.extend_from_slice(&(func.file_id.saturating_add(1)).to_le_bytes());
        out.extend_from_slice(&func.decl_line.to_le_bytes());
        out.extend_from_slice(&func.decl_col.to_le_bytes());

        if has_children {
            for local in &func.locals {
                encode_uleb128(&mut out, if local.is_param { 4 } else { 5 });
                let decl_lc = source_files.resolve_span(local.span);
                out.extend_from_slice(&push_dedup_str(debug_str, &mut cache, &local.name).to_le_bytes());
                out.extend_from_slice(&(local.span.file_id.saturating_add(1)).to_le_bytes());
                out.extend_from_slice(&decl_lc.line.to_le_bytes());
                out.extend_from_slice(&type_dies.get(&local.type_name).copied().unwrap_or(0).to_le_bytes());
                let mut expr = vec![DW_OP_FBREG];
                encode_sleb128(&mut expr, -((local.slot as i64 + 1) * 8));
                encode_uleb128(&mut out, expr.len() as u64);
                out.extend_from_slice(&expr);
            }
            out.push(0);
        }
    }

    out.push(0);
    patch_u32_len(&mut out, 0, 4);
    out
}

fn classify_base_type(type_name: &str) -> (u8, u8) {
    match type_name.trim() {
        "bool" => (DW_ATE_BOOLEAN, 1),
        "f32" => (DW_ATE_FLOAT, 4),
        "f64" => (DW_ATE_FLOAT, 8),
        "i8" => (DW_ATE_SIGNED, 1),
        "i16" => (DW_ATE_SIGNED, 2),
        "i32" => (DW_ATE_SIGNED, 4),
        "i64" | "isize" => (DW_ATE_SIGNED, 8),
        "u8" => (DW_ATE_UNSIGNED, 1),
        "u16" => (DW_ATE_UNSIGNED, 2),
        "u32" => (DW_ATE_UNSIGNED, 4),
        _ => (DW_ATE_UNSIGNED, 8),
    }
}

fn build_eh_frame(target: TargetTriple, funcs: &[&DebugFunctionInfo], code_vaddr: u64, eh_frame_vaddr: Option<u64>) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 + funcs.len() * 48);
    let cie_offset = out.len();
    let fde_enc = if eh_frame_vaddr.is_some() { DW_EH_PE_PCREL_SDATA4 } else { DW_EH_PE_ABSPTR };
    write_eh_frame_cie(&mut out, target, fde_enc);
    for func in funcs { write_eh_frame_fde(&mut out, target, cie_offset, func, code_vaddr, eh_frame_vaddr); }
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

fn write_eh_frame_cie(out: &mut Vec<u8>, target: TargetTriple, fde_encoding: u8) {
    let start = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(1);
    out.extend_from_slice(b"zR\0");
    encode_uleb128(out, 1);
    encode_sleb128(out, -8);

    match target {
        TargetTriple::X86_64Linux => {
            encode_uleb128(out, 16);
            encode_uleb128(out, 1);
            out.push(fde_encoding);
            out.push(DW_CFA_DEF_CFA);
            encode_uleb128(out, 7);
            encode_uleb128(out, 8);
            emit_cfa_offset(out, 16, 1);
        }
        TargetTriple::AArch64Linux => {
            encode_uleb128(out, 30);
            encode_uleb128(out, 1);
            out.push(fde_encoding);
            out.push(DW_CFA_DEF_CFA);
            encode_uleb128(out, 31);
            encode_uleb128(out, 0);
        }
        _ => {}
    }
    pad_cfi_record(out, start);
}

fn write_eh_frame_fde(
    out: &mut Vec<u8>, target: TargetTriple, cie_offset: usize,
    func: &DebugFunctionInfo, code_vaddr: u64, eh_frame_vaddr: Option<u64>,
) {
    let start = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let cie_back_delta = (out.len() - cie_offset) as u32;
    out.extend_from_slice(&cie_back_delta.to_le_bytes());

    let func_vaddr = code_vaddr + func.code_offset as u64;
    if let Some(base_vaddr) = eh_frame_vaddr {
        let rel = (func_vaddr as i64 - (base_vaddr + out.len() as u64) as i64) as i32;
        out.extend_from_slice(&rel.to_le_bytes());
        out.extend_from_slice(&func.code_size.to_le_bytes());
    } else {
        out.extend_from_slice(&func_vaddr.to_le_bytes());
        out.extend_from_slice(&(func.code_size as u64).to_le_bytes());
    }
    encode_uleb128(out, 0);
    if let Some(unwind) = func.unwind.as_ref() { emit_fde_cfi_ops(out, target, &unwind.ops); }
    pad_cfi_record(out, start);
}

fn emit_fde_cfi_ops(out: &mut Vec<u8>, target: TargetTriple, ops: &[IsaUnwindOp]) {
    let mut cur_pc: u8 = 0;
    let mut cfa_offset: u32 = if target == TargetTriple::X86_64Linux { 8 } else { 0 };
    let mut using_fp = false;

    for &op in ops {
        let op_pc = match op {
            IsaUnwindOp::PushReg { code_offset, .. } | IsaUnwindOp::SubSp { code_offset, .. }
            | IsaUnwindOp::SetFp { code_offset, .. } | IsaUnwindOp::SaveRegPair { code_offset, .. } => code_offset,
        };
        if op_pc > cur_pc {
            let delta = op_pc - cur_pc;
            if delta < 64 { out.push(DW_CFA_ADVANCE_LOC | delta); } else { out.extend_from_slice(&[DW_CFA_ADVANCE_LOC1, delta]); }
            cur_pc = op_pc;
        }
        match op {
            IsaUnwindOp::PushReg { reg, .. } => {
                cfa_offset = cfa_offset.saturating_add(8);
                if !using_fp { out.push(DW_CFA_DEF_CFA_OFFSET); encode_uleb128(out, cfa_offset as u64); }
                emit_cfa_offset(out, isa_to_dwarf_reg(target, reg), (cfa_offset / 8) as u64);
            }
            IsaUnwindOp::SubSp { bytes, .. } => {
                cfa_offset = cfa_offset.saturating_add(bytes);
                if !using_fp { out.push(DW_CFA_DEF_CFA_OFFSET); encode_uleb128(out, cfa_offset as u64); }
            }
            IsaUnwindOp::SetFp { fp_reg, fp_offset, .. } => {
                using_fp = true;
                out.push(DW_CFA_DEF_CFA);
                encode_uleb128(out, isa_to_dwarf_reg(target, fp_reg) as u64);
                encode_uleb128(out, cfa_offset.saturating_sub(fp_offset as u32) as u64);
            }
            IsaUnwindOp::SaveRegPair { reg1, reg2, sp_offset, .. } => {
                emit_cfa_offset(out, isa_to_dwarf_reg(target, reg1), (cfa_offset.saturating_sub(sp_offset as u32) / 8) as u64);
                emit_cfa_offset(out, isa_to_dwarf_reg(target, reg2), (cfa_offset.saturating_sub(sp_offset as u32 + 8) / 8) as u64);
            }
        }
    }
}

fn emit_cfa_offset(out: &mut Vec<u8>, dwarf_reg: u8, factored_offset: u64) {
    if dwarf_reg < 64 {
        out.push(DW_CFA_OFFSET | dwarf_reg);
    } else {
        out.push(DW_CFA_OFFSET_EXTENDED);
        encode_uleb128(out, dwarf_reg as u64);
    }
    encode_uleb128(out, factored_offset);
}

fn pad_cfi_record(out: &mut Vec<u8>, record_start: usize) {
    let aligned_end = align_up(out.len() - record_start, 8) + record_start;
    out.resize(aligned_end, DW_CFA_NOP);
    patch_u32_len(out, record_start, record_start + 4);
}

fn isa_to_dwarf_reg(target: TargetTriple, hw_reg: u8) -> u8 {
    match target {
        TargetTriple::X86_64Linux => match hw_reg { 0 => 0, 1 => 2, 2 => 1, 3 => 3, 4 => 7, 5 => 6, 6 => 4, 7 => 5, r => r },
        _ => hw_reg,
    }
}

fn build_debug_line(source_files: &SourceFileTable, funcs: &[&DebugFunctionInfo], code_vaddr: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    let hdr_len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let hdr_start = out.len();

    out.extend_from_slice(&[1, 1, 1, (-5i8) as u8, 14, 13, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);

    let mut dirs: Vec<&str> = Vec::new();
    let mut dir_indices = HashMap::new();
    for entry in source_files.files() {
        let (dir, _) = entry.split_dir_and_name();
        if !dir.is_empty() && !dir_indices.contains_key(dir) {
            dirs.push(dir);
            dir_indices.insert(dir, dirs.len() as u64);
        }
    }
    for dir in dirs { push_cstr(&mut out, dir); }
    out.push(0);

    for entry in source_files.files() {
        let (dir, name) = entry.split_dir_and_name();
        let dir_idx = if dir.is_empty() { 0 } else { dir_indices.get(dir).copied().unwrap_or(0) };
        push_cstr(&mut out, name);
        for v in [dir_idx, 0, entry.byte_len as u64] { encode_uleb128(&mut out, v); }
    }
    out.push(0);
    patch_u32_len(&mut out, hdr_len_pos, hdr_start);

    for func in funcs {
        let fn_start = code_vaddr + func.code_offset as u64;
        out.push(0);
        encode_uleb128(&mut out, 9);
        out.push(DW_LNE_SET_ADDRESS);
        out.extend_from_slice(&fn_start.to_le_bytes());

        let mut sm = (fn_start, 1u64, 1i64, 0u64);
        let mut sorted_lines = func.lines.clone();
        sorted_lines.sort_by_key(|l| l.code_offset);
        if sorted_lines.is_empty() {
            emit_line_row(&mut out, &mut sm, fn_start, func.file_id, func.decl_line, func.decl_col);
        } else {
            for l in sorted_lines {
                emit_line_row(&mut out, &mut sm, fn_start + l.code_offset as u64, l.file_id, l.line, l.col);
            }
        }
        let fn_end = fn_start + func.code_size as u64;
        if fn_end > sm.0 { out.push(DW_LNS_ADVANCE_PC); encode_uleb128(&mut out, fn_end - sm.0); }
        out.push(0);
        encode_uleb128(&mut out, 1);
        out.push(DW_LNE_END_SEQUENCE);
    }

    patch_u32_len(&mut out, 0, 4);
    out
}

fn emit_line_row(out: &mut Vec<u8>, sm: &mut (u64, u64, i64, u64), addr: u64, file_id: u16, line: u32, col: u32) {
    if addr > sm.0 { out.push(DW_LNS_ADVANCE_PC); encode_uleb128(out, addr - sm.0); sm.0 = addr; }
    let target_file = file_id as u64 + 1;
    if target_file != sm.1 { out.push(DW_LNS_SET_FILE); encode_uleb128(out, target_file); sm.1 = target_file; }
    let target_line = line as i64;
    if target_line != sm.2 { out.push(DW_LNS_ADVANCE_LINE); encode_sleb128(out, target_line - sm.2); sm.2 = target_line; }
    let target_col = col as u64;
    if target_col != sm.3 { out.push(DW_LNS_SET_COLUMN); encode_uleb128(out, target_col); sm.3 = target_col; }
    out.push(DW_LNS_COPY);
}

/// Decodes a DWARF v4 `.debug_line` byte stream into its file table and `(address -> file_id, line, col)` rows.
pub fn decode_dwarf_line_table(bytes: &[u8]) -> Result<DecodedDwarfLineTable, String> {
    let mut root = ByteReader::new(bytes);
    let mut unit = root.subreader_u32()?;
    let version = unit.read_u16()?;
    if !(2..=4).contains(&version) {
        return Err(format!("Unsupported DWARF .debug_line version {}", version));
    }
    let header_len = unit.read_u32()? as usize;
    let mut hdr = unit.subreader(header_len)?;

    let min_insn_len = hdr.read_u8()? as u64;
    let max_ops_per_insn = if version >= 4 { hdr.read_u8()? as u64 } else { 1 };
    let default_is_stmt = hdr.read_u8()? != 0;
    let line_base = hdr.read_u8()? as i8 as i64;
    let line_range = hdr.read_u8()? as i64;
    let opcode_base = hdr.read_u8()?;
    let std_lengths = hdr.read_slice(opcode_base.saturating_sub(1) as usize)?.to_vec();

    let mut include_dirs = Vec::new();
    loop {
        let dir = hdr.read_cstr()?;
        if dir.is_empty() { break; }
        include_dirs.push(dir);
    }
    let mut files = Vec::new();
    while let Some(file) = read_line_file_entry(&mut hdr, &include_dirs)? {
        files.push(file);
    }

    let mut rows = Vec::new();
    let mut sm = LineStateMachine::new(default_is_stmt);
    while !unit.is_eof() {
        let opcode = unit.read_u8()?;
        if opcode == 0 {
            let mut ext = unit.subreader_uleb()?;
            match ext.read_u8()? {
                DW_LNE_END_SEQUENCE => { rows.push(sm.emit_row(true)); sm.reset(default_is_stmt); }
                DW_LNE_SET_ADDRESS => { sm.address = ext.read_u64()?; sm.op_index = 0; }
                DW_LNE_DEFINE_FILE => {
                    if let Some(f) = read_line_file_entry(&mut ext, &include_dirs)? { files.push(f); }
                }
                DW_LNE_SET_DISCRIMINATOR => { let _ = ext.read_uleb128()?; }
                _ => {}
            }
        } else if opcode < opcode_base {
            match opcode {
                DW_LNS_COPY => rows.push(sm.emit_row(false)),
                DW_LNS_ADVANCE_PC => sm.advance_pc(unit.read_uleb128()?, min_insn_len, max_ops_per_insn),
                DW_LNS_ADVANCE_LINE => sm.line = sm.line.saturating_add(unit.read_sleb128()?),
                DW_LNS_SET_FILE => sm.file = unit.read_uleb128()?,
                DW_LNS_SET_COLUMN => sm.column = unit.read_uleb128()?,
                DW_LNS_NEGATE_STMT => sm.is_stmt = !sm.is_stmt,
                DW_LNS_SET_BASIC_BLOCK | DW_LNS_SET_PROLOGUE_END | DW_LNS_SET_EPILOGUE_BEGIN => {}
                DW_LNS_CONST_ADD_PC => sm.advance_pc(((255 - opcode_base) as u64) / (line_range.max(1) as u64), min_insn_len, max_ops_per_insn),
                DW_LNS_FIXED_ADVANCE_PC => { sm.address = sm.address.saturating_add(unit.read_u16()? as u64); sm.op_index = 0; }
                DW_LNS_SET_ISA => { let _ = unit.read_uleb128()?; }
                other => {
                    let arg_count = std_lengths.get((other - 1) as usize).copied().unwrap_or(0);
                    for _ in 0..arg_count { let _ = unit.read_uleb128()?; }
                }
            }
        } else {
            let adjusted = (opcode - opcode_base) as i64;
            sm.advance_pc((adjusted / line_range.max(1)) as u64, min_insn_len, max_ops_per_insn);
            sm.line = sm.line.saturating_add(line_base + (adjusted % line_range.max(1)));
            rows.push(sm.emit_row(false));
        }
    }

    Ok(DecodedDwarfLineTable { version, include_dirs, files, rows })
}

fn read_line_file_entry(cur: &mut ByteReader<'_>, dirs: &[String]) -> Result<Option<DecodedDwarfFile>, String> {
    let name = cur.read_cstr()?;
    if name.is_empty() {
        return Ok(None);
    }
    let dir_idx = cur.read_uleb128()? as usize;
    let mtime = cur.read_uleb128()?;
    let size = cur.read_uleb128()?;
    let dir = if dir_idx == 0 { String::new() } else { dirs.get(dir_idx - 1).cloned().unwrap_or_default() };
    Ok(Some(DecodedDwarfFile { dir, name, mtime, size }))
}

/// Extracts the raw slice for ELF64 section `name` from a complete ELF64 binary.
pub fn extract_elf_section<'a>(elf: &'a [u8], name: &str) -> Option<&'a [u8]> {
    if elf.len() < EHDR_SIZE || &elf[0..4] != b"\x7FELF" { return None; }
    let shoff = u64::from_le_bytes(elf[40..48].try_into().ok()?) as usize;
    let shentsize = u16::from_le_bytes([elf[58], elf[59]]) as usize;
    let shnum = u16::from_le_bytes([elf[60], elf[61]]) as usize;
    let shstrndx = u16::from_le_bytes([elf[62], elf[63]]) as usize;
    if shentsize < SHDR_SIZE || shnum == 0 || shstrndx >= shnum { return None; }
    let str_hdr = shoff + shstrndx * shentsize;
    let str_off = u64::from_le_bytes(elf.get(str_hdr + 24..str_hdr + 32)?.try_into().ok()?) as usize;
    let str_sz = u64::from_le_bytes(elf.get(str_hdr + 32..str_hdr + 40)?.try_into().ok()?) as usize;
    let shstrtab = elf.get(str_off..str_off + str_sz)?;

    for idx in 0..shnum {
        let hdr = shoff + idx * shentsize;
        let sh_name = u32::from_le_bytes(elf.get(hdr..hdr + 4)?.try_into().ok()?) as usize;
        let sec_name_bytes = shstrtab.get(sh_name..)?;
        let nul = sec_name_bytes.iter().position(|&b| b == 0)?;
        if &sec_name_bytes[..nul] == name.as_bytes() {
            let sec_off = u64::from_le_bytes(elf.get(hdr + 24..hdr + 32)?.try_into().ok()?) as usize;
            let sec_sz = u64::from_le_bytes(elf.get(hdr + 32..hdr + 40)?.try_into().ok()?) as usize;
            return elf.get(sec_off..sec_off + sec_sz);
        }
    }
    None
}

struct LineStateMachine {
    address: u64,
    op_index: u64,
    file: u64,
    line: i64,
    column: u64,
    is_stmt: bool,
}

impl LineStateMachine {
    fn new(default_is_stmt: bool) -> Self { Self { address: 0, op_index: 0, file: 1, line: 1, column: 0, is_stmt: default_is_stmt } }
    fn reset(&mut self, default_is_stmt: bool) { *self = Self::new(default_is_stmt); }
    fn advance_pc(&mut self, op_adv: u64, min_insn_len: u64, max_ops_per_insn: u64) {
        let total = self.op_index + op_adv;
        self.address = self.address.saturating_add(min_insn_len * (total / max_ops_per_insn.max(1)));
        self.op_index = total % max_ops_per_insn.max(1);
    }
    fn emit_row(&self, end_sequence: bool) -> DecodedDwarfLineRow {
        DecodedDwarfLineRow {
            address: self.address,
            file: self.file,
            file_id: self.file.saturating_sub(1).min(u16::MAX as u64) as u16,
            line: self.line.max(0).min(u32::MAX as i64) as u32,
            col: self.column.min(u32::MAX as u64) as u32,
            is_stmt: self.is_stmt,
            end_sequence,
        }
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, pos: 0 } }
    fn is_eof(&self) -> bool { self.pos >= self.bytes.len() }
    fn subreader(&mut self, len: usize) -> Result<ByteReader<'a>, String> { Ok(ByteReader::new(self.read_slice(len)?)) }
    fn subreader_u32(&mut self) -> Result<ByteReader<'a>, String> { let len = self.read_u32()? as usize; self.subreader(len) }
    fn subreader_uleb(&mut self) -> Result<ByteReader<'a>, String> { let len = self.read_uleb128()? as usize; self.subreader(len) }

    fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self.bytes.get(self.pos).ok_or_else(|| "Unexpected EOF reading u8".to_string())?;
        self.pos += 1;
        Ok(b)
    }
    fn read_u16(&mut self) -> Result<u16, String> { let s = self.read_slice(2)?; Ok(u16::from_le_bytes([s[0], s[1]])) }
    fn read_u32(&mut self) -> Result<u32, String> { let s = self.read_slice(4)?; Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]])) }
    fn read_u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.read_slice(8)?.try_into().unwrap())) }
    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or_else(|| "DWARF slice length overflow".to_string())?;
        let s = self.bytes.get(self.pos..end).ok_or_else(|| "Unexpected EOF reading DWARF slice".to_string())?;
        self.pos = end;
        Ok(s)
    }
    fn read_cstr(&mut self) -> Result<String, String> {
        let start = self.pos;
        let nul_rel = self.bytes[start..].iter().position(|&b| b == 0).ok_or_else(|| "Unterminated DWARF C string".to_string())?;
        let s = std::str::from_utf8(&self.bytes[start..start + nul_rel]).map_err(|e| format!("Invalid UTF-8 in DWARF string: {}", e))?.to_string();
        self.pos = start + nul_rel + 1;
        Ok(s)
    }
    fn read_uleb128(&mut self) -> Result<u64, String> {
        let (mut result, mut shift) = (0u64, 0u32);
        loop {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 { return Ok(result); }
            shift += 7;
            if shift >= 64 { return Err("ULEB128 overflow".to_string()); }
        }
    }
    fn read_sleb128(&mut self) -> Result<i64, String> {
        let (mut result, mut shift) = (0i64, 0u32);
        loop {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as i64) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 { result |= !0i64 << shift; }
                return Ok(result);
            }
            if shift >= 64 { return Err("SLEB128 overflow".to_string()); }
        }
    }
}

fn push_cstr(buf: &mut Vec<u8>, s: &str) -> u32 {
    let off = buf.len() as u32;
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
    off
}

fn push_dedup_str(buf: &mut Vec<u8>, cache: &mut HashMap<String, u32>, s: &str) -> u32 {
    if let Some(&off) = cache.get(s) { return off; }
    let off = push_cstr(buf, s);
    cache.insert(s.to_string(), off);
    off
}

fn encode_uleb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 { byte |= 0x80; }
        out.push(byte);
        if value == 0 { break; }
    }
}

fn encode_sleb128(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        let sign_bit = (byte & 0x40) != 0;
        if (value == 0 && !sign_bit) || (value == -1 && sign_bit) { out.push(byte); break; }
        out.push(byte | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::debug_info::{DebugLocalVar, DebugSpanRef, IsaDebugLine, IsaFrameUnwind};
    use crate::core::OptLevel;
    use crate::emit::elf::ElfEmitter;
    use crate::link::{IcfReport, ImageLayoutStats};

    fn make_test_image(target: TargetTriple, debug_info: Option<DebugImageInfo>) -> LinkedImage {
        LinkedImage {
            target, opt_level: OptLevel::O2,
            code: vec![0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x10, 0xC9, 0xC3, 0x90, 0x90],
            entry_offset: 0, has_console_io: false, has_sys_io: false, uses_cli_args: false,
            win64_iat_patches: Vec::new(), symbol_offsets: HashMap::new(),
            icf: IcfReport::default(), sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(), rw_data: Vec::new(), bss_size: 0, exports: Vec::new(),
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info,
        }
    }

    fn sample_debug_info() -> DebugImageInfo {
        let mut files = SourceFileTable::new();
        let f0 = files.register_file("src/main.rs", "fn main() -> i32 {\n    helper()\n}\n");
        let f1 = files.register_file("src/helper.rs", "pub fn helper() -> i32 {\n    42\n}\n");
        let mut info = DebugImageInfo {
            level: DebugInfoLevel::Full, dwarf_version: 4, source_files: files,
            functions: vec![
                DebugFunctionInfo {
                    symbol_name: "main".to_string(), code_offset: 0, code_size: 8, file_id: f0, decl_line: 1, decl_col: 1,
                    lines: vec![
                        IsaDebugLine { code_offset: 0, file_id: f0, line: 1, col: 1 },
                        IsaDebugLine { code_offset: 4, file_id: f0, line: 2, col: 5 },
                    ],
                    locals: vec![DebugLocalVar { name: "arg_a".to_string(), slot: 0, type_name: "i32".to_string(), is_param: true, span: DebugSpanRef::new(f0, 3, 7) }],
                    unwind: Some(IsaFrameUnwind {
                        prologue_size: 4, stack_alloc: 16, saved_regs: vec![5],
                        ops: vec![IsaUnwindOp::PushReg { code_offset: 1, reg: 5 }, IsaUnwindOp::SetFp { code_offset: 4, fp_reg: 5, fp_offset: 0 }, IsaUnwindOp::SubSp { code_offset: 8, bytes: 16 }],
                    }),
                },
                DebugFunctionInfo {
                    symbol_name: "helper".to_string(), code_offset: 8, code_size: 4, file_id: f1, decl_line: 1, decl_col: 1,
                    lines: vec![IsaDebugLine { code_offset: 0, file_id: f1, line: 2, col: 5 }],
                    locals: vec![DebugLocalVar { name: "res".to_string(), slot: 1, type_name: "i64".to_string(), is_param: false, span: DebugSpanRef::new(f1, 29, 31) }],
                    unwind: Some(IsaFrameUnwind {
                        prologue_size: 4, stack_alloc: 32, saved_regs: vec![29, 30],
                        ops: vec![IsaUnwindOp::SubSp { code_offset: 4, bytes: 32 }, IsaUnwindOp::SaveRegPair { code_offset: 4, reg1: 29, reg2: 30, sp_offset: 0 }, IsaUnwindOp::SetFp { code_offset: 8, fp_reg: 29, fp_offset: 0 }],
                    }),
                },
            ],
            image_guid: [0xAB; 16], pdb_age: 1,
        };
        info.sort_functions_by_offset();
        info
    }

    #[test]
    fn test_zero_bloat_fast_path_unchanged_when_debug_info_is_none() {
        for target in [TargetTriple::X86_64Linux, TargetTriple::AArch64Linux] {
            let img = make_test_image(target, None);
            let bin = ElfEmitter::emit(&img, 3, 4).unwrap();
            assert_eq!(u64::from_le_bytes(bin.bytes[40..48].try_into().unwrap()), 0);
            assert_eq!(u16::from_le_bytes([bin.bytes[60], bin.bytes[61]]), 0);
            assert!(extract_elf_section(&bin.bytes, ".debug_line").is_none());
        }
    }

    #[test]
    fn test_elf_x64_and_aarch64_dwarf_sections_and_line_roundtrip() {
        for (target, expected_machine) in [(TargetTriple::X86_64Linux, 62u16), (TargetTriple::AArch64Linux, 183u16)] {
            let img = make_test_image(target, Some(sample_debug_info()));
            let bd = ElfEmitter::breakdown(&img).unwrap();
            let bin = ElfEmitter::emit(&img, 0, 0).unwrap();
            assert_eq!(bd.total_bytes, bin.bytes.len());
            assert_eq!(u16::from_le_bytes([bin.bytes[18], bin.bytes[19]]), expected_machine);
            assert_eq!(u16::from_le_bytes([bin.bytes[58], bin.bytes[59]]), 64);

            for sec in [".text", ".eh_frame", ".symtab", ".strtab", ".debug_abbrev", ".debug_info", ".debug_str", ".debug_line", ".shstrtab"] {
                assert!(extract_elf_section(&bin.bytes, sec).is_some(), "missing {} for {:?}", sec, target);
            }

            let strtab = extract_elf_section(&bin.bytes, ".strtab").unwrap();
            assert!(strtab.windows(5).any(|w| w == b"main\0"));
            assert!(strtab.windows(7).any(|w| w == b"helper\0"));

            let symtab = extract_elf_section(&bin.bytes, ".symtab").unwrap();
            assert_eq!(symtab.len(), 3 * 24);
            assert_eq!(symtab[24 + 4] & 0x0F, STT_FUNC);
            assert_eq!(symtab[48 + 4] & 0x0F, STT_FUNC);

            let eh_frame = extract_elf_section(&bin.bytes, ".eh_frame").unwrap();
            assert_eq!(u32::from_le_bytes(eh_frame[4..8].try_into().unwrap()), 0);
            assert_eq!(u32::from_le_bytes(eh_frame[eh_frame.len() - 4..].try_into().unwrap()), 0);

            let debug_info = extract_elf_section(&bin.bytes, ".debug_info").unwrap();
            assert_eq!(u16::from_le_bytes([debug_info[4], debug_info[5]]), 4);
            assert!(extract_elf_section(&bin.bytes, ".debug_str").unwrap().windows(8).any(|w| w == b"main.rs\0"));

            let decoded = decode_dwarf_line_table(extract_elf_section(&bin.bytes, ".debug_line").unwrap()).unwrap();
            assert_eq!(decoded.version, 4);
            assert_eq!(decoded.files.len(), 2);
            assert_eq!(decoded.files[0].name, "main.rs");
            assert_eq!(decoded.files[1].name, "helper.rs");

            let code_vaddr = bin.entry_vaddr + bd.startup_stub_bytes as u64;
            assert_eq!(decoded.lookup_addr(code_vaddr), Some((0, 1, 1)));
            assert_eq!(decoded.lookup_addr(code_vaddr + 5), Some((0, 2, 5)));
            assert_eq!(decoded.lookup_addr(code_vaddr + 8), Some((1, 2, 5)));
            assert_eq!(decoded.lookup_addr(code_vaddr + 11), Some((1, 2, 5)));
            assert_eq!(decoded.lookup_addr(code_vaddr + 12), None);
        }
    }

    #[test]
    fn test_elf_rw_data_with_debug_info_emits_dwarf_and_shdrs() {
        let mut img = make_test_image(TargetTriple::X86_64Linux, Some(sample_debug_info()));
        img.rw_data = b"HELLO_RW".to_vec();
        img.bss_size = 16;
        let bd = ElfEmitter::breakdown(&img).unwrap();
        let bin = ElfEmitter::emit(&img, 0, 0).unwrap();
        assert_eq!(bd.total_bytes, bin.bytes.len());
        let decoded = decode_dwarf_line_table(extract_elf_section(&bin.bytes, ".debug_line").unwrap()).unwrap();
        let code_vaddr = bin.entry_vaddr + bd.startup_stub_bytes as u64;
        assert_eq!(decoded.lookup_addr(code_vaddr + 4), Some((0, 2, 5)));
        assert_eq!(decoded.lookup_addr(code_vaddr + 8), Some((1, 2, 5)));
    }

    #[test]
    fn test_sleb128_and_uleb128_roundtrip_edge_cases() {
        for v in [0u64, 1, 127, 128, 16384, u32::MAX as u64, u64::MAX] {
            let mut buf = Vec::new();
            encode_uleb128(&mut buf, v);
            assert_eq!(ByteReader::new(&buf).read_uleb128().unwrap(), v);
        }
        for v in [0i64, -1, 1, -64, 63, -65, 64, -100_000, 100_000, i64::MIN / 2, i64::MAX / 2] {
            let mut buf = Vec::new();
            encode_sleb128(&mut buf, v);
            assert_eq!(ByteReader::new(&buf).read_sleb128().unwrap(), v);
        }
    }
}
