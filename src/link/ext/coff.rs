//! COFF `.obj` (AMD64 & ARM64) relocatable object parser.
//!
//! Parses `IMAGE_FILE_HEADER`, `.text`/`.rdata`/`.data`/`.bss` sections,
//! COFF symbol tables with long string tables (`>8` chars), `IMAGE_REL_AMD64_*`
//! / `IMAGE_REL_ARM64_*` relocations, COMDAT sections, and weak externals.

use super::{
    ExtObject, ExtObjectArch, ExtReloc, ExtRelocKind, ExtSection, ExtSectionKind, ExtSymBinding,
    ExtSymbol,
};
use std::collections::HashMap;

pub const IMAGE_FILE_MACHINE_UNKNOWN: u16 = 0x0000;
pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
pub const IMAGE_FILE_MACHINE_ARM64: u16 = 0xAA64;

const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
const IMAGE_SCN_LNK_REMOVE: u32 = 0x0000_0800;
const IMAGE_SCN_LNK_COMDAT: u32 = 0x0000_1000;
const IMAGE_SCN_LNK_NRELOC_OVFL: u32 = 0x0100_0000;
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const IMAGE_SYM_UNDEFINED: i16 = 0;
const IMAGE_SYM_ABSOLUTE: i16 = -1;
const IMAGE_SYM_DEBUG: i16 = -2;

const IMAGE_SYM_CLASS_EXTERNAL: u8 = 2;
const IMAGE_SYM_CLASS_STATIC: u8 = 3;
const IMAGE_SYM_CLASS_LABEL: u8 = 6;
const IMAGE_SYM_CLASS_WEAK_EXTERNAL: u8 = 105;

const IMAGE_COMDAT_SELECT_ASSOCIATIVE: u8 = 5;

// AMD64 relocation types
const IMAGE_REL_AMD64_ABSOLUTE: u16 = 0x0000;
const IMAGE_REL_AMD64_ADDR64: u16 = 0x0001;
const IMAGE_REL_AMD64_ADDR32: u16 = 0x0002;
const IMAGE_REL_AMD64_ADDR32NB: u16 = 0x0003;
const IMAGE_REL_AMD64_REL32: u16 = 0x0004;
const IMAGE_REL_AMD64_REL32_1: u16 = 0x0005;
const IMAGE_REL_AMD64_REL32_2: u16 = 0x0006;
const IMAGE_REL_AMD64_REL32_3: u16 = 0x0007;
const IMAGE_REL_AMD64_REL32_4: u16 = 0x0008;
const IMAGE_REL_AMD64_REL32_5: u16 = 0x0009;
const IMAGE_REL_AMD64_SECTION: u16 = 0x000A;
const IMAGE_REL_AMD64_SECREL: u16 = 0x000B;
const IMAGE_REL_AMD64_PC64: u16 = 0x0018;

// ARM64 relocation types
const IMAGE_REL_ARM64_ABSOLUTE: u16 = 0x0000;
const IMAGE_REL_ARM64_ADDR32: u16 = 0x0001;
const IMAGE_REL_ARM64_ADDR32NB: u16 = 0x0002;
const IMAGE_REL_ARM64_BRANCH26: u16 = 0x0003;
const IMAGE_REL_ARM64_PAGEBASE_REL21: u16 = 0x0004;
const IMAGE_REL_ARM64_REL21: u16 = 0x0005;
const IMAGE_REL_ARM64_PAGEOFFSET_12A: u16 = 0x0006;
const IMAGE_REL_ARM64_PAGEOFFSET_12L: u16 = 0x0007;
const IMAGE_REL_ARM64_SECREL: u16 = 0x0008;
const IMAGE_REL_ARM64_SECTION: u16 = 0x000D;
const IMAGE_REL_ARM64_ADDR64: u16 = 0x000E;

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| format!("COFF truncated u16 at offset {}", off))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_i16_le(bytes: &[u8], off: usize) -> Result<i16, String> {
    Ok(read_u16_le(bytes, off)? as i16)
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("COFF truncated u32 at offset {}", off))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_coff_strtab_entry(strtab: &[u8], offset: u32) -> Result<String, String> {
    let off = offset as usize;
    if off < 4 || off >= strtab.len() {
        return Err(format!(
            "COFF string table offset {} out of bounds (len={})",
            offset,
            strtab.len()
        ));
    }
    let tail = &strtab[off..];
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

fn parse_coff_short_or_long_name(name_bytes: &[u8; 8], strtab: &[u8]) -> Result<String, String> {
    if name_bytes[0] == b'/' {
        let end = name_bytes[1..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| 1 + p)
            .unwrap_or(8);
        let digits = std::str::from_utf8(&name_bytes[1..end])
            .map_err(|_| "Invalid UTF-8 in COFF section string table offset".to_string())?;
        let off: u32 = digits
            .parse()
            .map_err(|_| format!("Invalid COFF section name offset `/{}`", digits))?;
        return read_coff_strtab_entry(strtab, off);
    }
    let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(8);
    Ok(String::from_utf8_lossy(&name_bytes[..end]).into_owned())
}

fn parse_coff_symbol_name(name_bytes: &[u8; 8], strtab: &[u8]) -> Result<String, String> {
    if name_bytes[0..4] == [0, 0, 0, 0] {
        let off = u32::from_le_bytes([name_bytes[4], name_bytes[5], name_bytes[6], name_bytes[7]]);
        return read_coff_strtab_entry(strtab, off);
    }
    let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(8);
    Ok(String::from_utf8_lossy(&name_bytes[..end]).into_owned())
}

#[inline]
fn coff_section_align(characteristics: u32) -> u32 {
    let enc = (characteristics & 0x00F0_0000) >> 20;
    if enc == 0 {
        16
    } else {
        1u32.checked_shl(enc - 1).unwrap_or(16)
    }
}

fn map_coff_reloc_kind(arch: ExtObjectArch, raw_type: u16) -> Result<Option<ExtRelocKind>, String> {
    match arch {
        ExtObjectArch::X86_64 => match raw_type {
            IMAGE_REL_AMD64_ABSOLUTE => Ok(None),
            IMAGE_REL_AMD64_ADDR64 => Ok(Some(ExtRelocKind::Abs64)),
            IMAGE_REL_AMD64_ADDR32 => Ok(Some(ExtRelocKind::Abs32)),
            IMAGE_REL_AMD64_ADDR32NB => Ok(Some(ExtRelocKind::Addr32Nb)),
            IMAGE_REL_AMD64_REL32 => Ok(Some(ExtRelocKind::X64CoffRel32 { adjust: 0 })),
            IMAGE_REL_AMD64_REL32_1 => Ok(Some(ExtRelocKind::X64CoffRel32 { adjust: 1 })),
            IMAGE_REL_AMD64_REL32_2 => Ok(Some(ExtRelocKind::X64CoffRel32 { adjust: 2 })),
            IMAGE_REL_AMD64_REL32_3 => Ok(Some(ExtRelocKind::X64CoffRel32 { adjust: 3 })),
            IMAGE_REL_AMD64_REL32_4 => Ok(Some(ExtRelocKind::X64CoffRel32 { adjust: 4 })),
            IMAGE_REL_AMD64_REL32_5 => Ok(Some(ExtRelocKind::X64CoffRel32 { adjust: 5 })),
            IMAGE_REL_AMD64_SECTION => Ok(Some(ExtRelocKind::CoffSectionIdx)),
            IMAGE_REL_AMD64_SECREL => Ok(Some(ExtRelocKind::CoffSecRel32)),
            IMAGE_REL_AMD64_PC64 => Ok(Some(ExtRelocKind::Pc64)),
            other => Err(format!("Unsupported COFF AMD64 relocation type 0x{:04X}", other)),
        },
        ExtObjectArch::AArch64 => match raw_type {
            IMAGE_REL_ARM64_ABSOLUTE => Ok(None),
            IMAGE_REL_ARM64_ADDR32 => Ok(Some(ExtRelocKind::Abs32)),
            IMAGE_REL_ARM64_ADDR32NB => Ok(Some(ExtRelocKind::Addr32Nb)),
            IMAGE_REL_ARM64_BRANCH26 => Ok(Some(ExtRelocKind::AArch64Call26)),
            IMAGE_REL_ARM64_PAGEBASE_REL21 => Ok(Some(ExtRelocKind::AArch64AdrpPgHi21)),
            IMAGE_REL_ARM64_REL21 => Ok(Some(ExtRelocKind::AArch64AdrLo21)),
            IMAGE_REL_ARM64_PAGEOFFSET_12A => Ok(Some(ExtRelocKind::AArch64AddLo12)),
            IMAGE_REL_ARM64_PAGEOFFSET_12L => Ok(Some(ExtRelocKind::AArch64LdstLo12 { shift: 0 })),
            IMAGE_REL_ARM64_SECREL => Ok(Some(ExtRelocKind::CoffSecRel32)),
            IMAGE_REL_ARM64_SECTION => Ok(Some(ExtRelocKind::CoffSectionIdx)),
            IMAGE_REL_ARM64_ADDR64 => Ok(Some(ExtRelocKind::Abs64)),
            other => Err(format!("Unsupported COFF ARM64 relocation type 0x{:04X}", other)),
        },
    }
}

struct RawCoffSection {
    name: String,
    characteristics: u32,
    raw_data_ptr: u32,
    raw_data_size: u32,
    reloc_ptr: u32,
    num_relocs: u16,
    is_comdat: bool,
    comdat_selection: u8,
    comdat_assoc_section: Option<usize>,
    comdat_symbol: Option<String>,
}

/// Parses a Windows COFF `.obj` byte slice into a normalized [`ExtObject`].
pub fn parse_coff_obj(obj_name: &str, bytes: &[u8]) -> Result<ExtObject, String> {
    if bytes.len() < 20 {
        return Err(format!("COFF object `{}` smaller than 20B header", obj_name));
    }

    let machine = read_u16_le(bytes, 0)?;
    let num_sections = read_u16_le(bytes, 2)?;
    if machine == IMAGE_FILE_MACHINE_UNKNOWN && num_sections == 0xFFFF {
        return Err(format!(
            "COFF `{}` is an import library header (`Sig1=0, Sig2=0xFFFF`), not a COFF .obj",
            obj_name
        ));
    }
    let arch = match machine {
        IMAGE_FILE_MACHINE_AMD64 => ExtObjectArch::X86_64,
        IMAGE_FILE_MACHINE_ARM64 => ExtObjectArch::AArch64,
        other => {
            return Err(format!(
                "Unsupported COFF machine 0x{:04X} in `{}`",
                other, obj_name
            ));
        }
    };

    let symtab_ptr = read_u32_le(bytes, 8)? as usize;
    let num_symbols = read_u32_le(bytes, 12)? as usize;
    let opt_header_size = read_u16_le(bytes, 16)? as usize;

    let sec_table_start = 20 + opt_header_size;
    let sec_table_end = sec_table_start
        .checked_add((num_sections as usize) * 40)
        .ok_or_else(|| "COFF section header table overflow".to_string())?;
    if sec_table_end > bytes.len() {
        return Err(format!("COFF `{}` section headers out of bounds", obj_name));
    }

    // Locate string table immediately after the COFF symbol table.
    let strtab: &[u8] = if symtab_ptr > 0 && num_symbols > 0 {
        let symtab_bytes = num_symbols
            .checked_mul(18)
            .ok_or_else(|| "COFF symbol table size overflow".to_string())?;
        let strtab_start = symtab_ptr
            .checked_add(symtab_bytes)
            .ok_or_else(|| "COFF string table offset overflow".to_string())?;
        if strtab_start > bytes.len() {
            return Err(format!("COFF `{}` symbol table out of bounds", obj_name));
        }
        if strtab_start + 4 <= bytes.len() {
            let st_size = read_u32_le(bytes, strtab_start)? as usize;
            let st_end = strtab_start.saturating_add(st_size).min(bytes.len());
            &bytes[strtab_start..st_end]
        } else {
            &[]
        }
    } else {
        &[]
    };

    let mut raw_sections = Vec::with_capacity(num_sections as usize);
    for s_idx in 0..num_sections as usize {
        let sh_off = sec_table_start + s_idx * 40;
        let mut name_arr = [0u8; 8];
        name_arr.copy_from_slice(&bytes[sh_off..sh_off + 8]);
        let name = parse_coff_short_or_long_name(&name_arr, strtab)?;
        let raw_data_size = read_u32_le(bytes, sh_off + 16)?;
        let raw_data_ptr = read_u32_le(bytes, sh_off + 20)?;
        let reloc_ptr = read_u32_le(bytes, sh_off + 24)?;
        let num_relocs = read_u16_le(bytes, sh_off + 32)?;
        let characteristics = read_u32_le(bytes, sh_off + 36)?;
        raw_sections.push(RawCoffSection {
            name,
            characteristics,
            raw_data_ptr,
            raw_data_size,
            reloc_ptr,
            num_relocs,
            is_comdat: (characteristics & IMAGE_SCN_LNK_COMDAT) != 0,
            comdat_selection: 0,
            comdat_assoc_section: None,
            comdat_symbol: None,
        });
    }

    // Parse COFF symbol table (18 bytes per entry, preserving raw symbol indices for relocations).
    let mut symbols: Vec<ExtSymbol> = Vec::new();
    let mut raw_sym_to_parsed: HashMap<usize, usize> = HashMap::new();
    let mut pending_weak_defaults: Vec<(usize, usize)> = Vec::new();

    if symtab_ptr > 0 && num_symbols > 0 {
        let mut raw_idx = 0usize;
        while raw_idx < num_symbols {
            let sym_off = symtab_ptr + raw_idx * 18;
            let mut name_arr = [0u8; 8];
            name_arr.copy_from_slice(&bytes[sym_off..sym_off + 8]);
            let sym_name = parse_coff_symbol_name(&name_arr, strtab)?;
            let value = read_u32_le(bytes, sym_off + 8)?;
            let sec_num = read_i16_le(bytes, sym_off + 12)?;
            let sym_type = read_u16_le(bytes, sym_off + 14)?;
            let storage_class = bytes[sym_off + 16];
            let num_aux = bytes[sym_off + 17] as usize;
            if raw_idx + 1 + num_aux > num_symbols {
                return Err(format!(
                    "COFF `{}` auxiliary symbol count exceeds symbol table",
                    obj_name
                ));
            }

            // Capture COMDAT selection metadata from section aux records.
            if storage_class == IMAGE_SYM_CLASS_STATIC
                && value == 0
                && sec_num > 0
                && (sec_num as usize) <= raw_sections.len()
                && num_aux >= 1
            {
                let aux_off = sym_off + 18;
                let sec_idx = (sec_num as usize) - 1;
                if raw_sections[sec_idx].is_comdat {
                    let assoc_num = read_i16_le(bytes, aux_off + 12)?;
                    let selection = bytes[aux_off + 14];
                    raw_sections[sec_idx].comdat_selection = selection;
                    if selection == IMAGE_COMDAT_SELECT_ASSOCIATIVE && assoc_num > 0 {
                        raw_sections[sec_idx].comdat_assoc_section = Some((assoc_num as usize) - 1);
                    }
                }
            } else if sec_num > 0
                && (sec_num as usize) <= raw_sections.len()
                && storage_class == IMAGE_SYM_CLASS_EXTERNAL
            {
                let sec_idx = (sec_num as usize) - 1;
                if raw_sections[sec_idx].is_comdat && raw_sections[sec_idx].comdat_symbol.is_none() {
                    raw_sections[sec_idx].comdat_symbol = Some(sym_name.clone());
                }
            }

            let is_func = (sym_type & 0xF0) == 0x20;
            let (binding, section_idx, sym_val, common_size) = match storage_class {
                IMAGE_SYM_CLASS_WEAK_EXTERNAL => {
                    if num_aux >= 1 {
                        let aux_off = sym_off + 18;
                        let tag_index = read_u32_le(bytes, aux_off)? as usize;
                        let parsed_idx = symbols.len();
                        pending_weak_defaults.push((parsed_idx, tag_index));
                    }
                    (ExtSymBinding::WeakExternal, None, 0u64, 0usize)
                }
                IMAGE_SYM_CLASS_EXTERNAL => {
                    if sec_num == IMAGE_SYM_UNDEFINED {
                        if value > 0 {
                            (ExtSymBinding::Common, None, 0u64, value as usize)
                        } else {
                            (ExtSymBinding::Undefined, None, 0u64, 0usize)
                        }
                    } else if sec_num == IMAGE_SYM_ABSOLUTE {
                        (ExtSymBinding::Absolute, None, value as u64, 0usize)
                    } else if sec_num > 0 && (sec_num as usize) <= raw_sections.len() {
                        (
                            ExtSymBinding::Global,
                            Some((sec_num as usize) - 1),
                            value as u64,
                            0usize,
                        )
                    } else {
                        (ExtSymBinding::Local, None, value as u64, 0usize)
                    }
                }
                IMAGE_SYM_CLASS_STATIC | IMAGE_SYM_CLASS_LABEL => {
                    if sec_num > 0 && (sec_num as usize) <= raw_sections.len() {
                        (
                            ExtSymBinding::Local,
                            Some((sec_num as usize) - 1),
                            value as u64,
                            0usize,
                        )
                    } else {
                        (ExtSymBinding::Local, None, value as u64, 0usize)
                    }
                }
                _ => {
                    let sidx = if sec_num > 0 && (sec_num as usize) <= raw_sections.len() {
                        Some((sec_num as usize) - 1)
                    } else {
                        None
                    };
                    (ExtSymBinding::Local, sidx, value as u64, 0usize)
                }
            };

            let parsed_idx = symbols.len();
            raw_sym_to_parsed.insert(raw_idx, parsed_idx);
            symbols.push(ExtSymbol {
                name: sym_name,
                section_idx,
                offset: sym_val,
                size: common_size,
                binding,
                is_func,
                weak_default_sym_idx: None,
                is_section_sym: storage_class == IMAGE_SYM_CLASS_STATIC && value == 0 && sec_num > 0 && sec_num != IMAGE_SYM_DEBUG,
            });

            raw_idx += 1 + num_aux;
        }
    }

    for (parsed_idx, raw_tag_idx) in pending_weak_defaults {
        if let Some(&target_parsed) = raw_sym_to_parsed.get(&raw_tag_idx) {
            symbols[parsed_idx].weak_default_sym_idx = Some(target_parsed);
        }
    }

    // Build normalized sections and map raw section indices -> kept ExtSection indices.
    let mut sections = Vec::new();
    let mut raw_to_kept: Vec<Option<usize>> = vec![None; raw_sections.len()];
    let mut relocs = Vec::new();

    for (raw_idx, rsec) in raw_sections.iter().enumerate() {
        let ch = rsec.characteristics;
        let is_removed = (ch & (IMAGE_SCN_LNK_REMOVE | IMAGE_SCN_MEM_DISCARDABLE)) != 0
            || rsec.name == ".drectve"
            || rsec.name.starts_with(".debug");
        if is_removed {
            continue;
        }

        let kind = if (ch & IMAGE_SCN_CNT_CODE) != 0 || (ch & IMAGE_SCN_MEM_EXECUTE) != 0 {
            ExtSectionKind::Code
        } else if (ch & IMAGE_SCN_CNT_UNINITIALIZED_DATA) != 0 {
            ExtSectionKind::Bss
        } else if (ch & IMAGE_SCN_MEM_WRITE) != 0 && (ch & IMAGE_SCN_CNT_INITIALIZED_DATA) != 0 {
            ExtSectionKind::Data
        } else if (ch & IMAGE_SCN_CNT_INITIALIZED_DATA) != 0 {
            ExtSectionKind::Rodata
        } else if rsec.name.starts_with(".text") {
            ExtSectionKind::Code
        } else if rsec.name.starts_with(".bss") {
            ExtSectionKind::Bss
        } else if rsec.name.starts_with(".data") {
            ExtSectionKind::Data
        } else if rsec.name.starts_with(".rdata") || rsec.name.starts_with(".rodata") {
            ExtSectionKind::Rodata
        } else {
            continue;
        };

        let (data, bss_size) = if kind == ExtSectionKind::Bss {
            (Vec::new(), rsec.raw_data_size as usize)
        } else if rsec.raw_data_ptr > 0 && rsec.raw_data_size > 0 {
            let start = rsec.raw_data_ptr as usize;
            let end = start
                .checked_add(rsec.raw_data_size as usize)
                .ok_or_else(|| "COFF section raw data overflow".to_string())?;
            if end > bytes.len() {
                return Err(format!(
                    "COFF `{}` section `{}` data {}..{} out of bounds",
                    obj_name, rsec.name, start, end
                ));
            }
            (bytes[start..end].to_vec(), 0)
        } else {
            (Vec::new(), 0)
        };

        let kept_idx = sections.len();
        raw_to_kept[raw_idx] = Some(kept_idx);
        let comdat_key = if rsec.is_comdat {
            rsec.comdat_symbol
                .clone()
                .or_else(|| Some(format!("{}@{}", rsec.name, raw_idx)))
        } else {
            None
        };

        sections.push(ExtSection {
            name: rsec.name.clone(),
            kind,
            data,
            bss_size,
            align: coff_section_align(ch),
            comdat_key,
            comdat_selection: rsec.comdat_selection,
            comdat_assoc_section: None,
            coff_section_number: (raw_idx + 1) as u16,
        });

        // Parse section relocations (including IMAGE_SCN_LNK_NRELOC_OVFL extended count).
        let has_ovfl = (ch & IMAGE_SCN_LNK_NRELOC_OVFL) != 0 && rsec.num_relocs == 0xFFFF;
        if rsec.reloc_ptr > 0 && (rsec.num_relocs > 0 || has_ovfl) {
            let mut r_off = rsec.reloc_ptr as usize;
            let total_relocs = if has_ovfl {
                let count = read_u32_le(bytes, r_off)? as usize;
                r_off += 10;
                count.saturating_sub(1)
            } else {
                rsec.num_relocs as usize
            };

            let r_end = r_off
                .checked_add(total_relocs * 10)
                .ok_or_else(|| "COFF relocations overflow".to_string())?;
            if r_end > bytes.len() {
                return Err(format!(
                    "COFF `{}` relocations for `{}` out of bounds",
                    obj_name, rsec.name
                ));
            }

            for i in 0..total_relocs {
                let entry_off = r_off + i * 10;
                let vaddr = read_u32_le(bytes, entry_off)? as usize;
                let raw_sym_idx = read_u32_le(bytes, entry_off + 4)? as usize;
                let raw_type = read_u16_le(bytes, entry_off + 8)?;
                let Some(rel_kind) = map_coff_reloc_kind(arch, raw_type)? else {
                    continue;
                };
                let parsed_sym_idx = *raw_sym_to_parsed.get(&raw_sym_idx).ok_or_else(|| {
                    format!(
                        "COFF `{}` reloc references invalid symbol index {}",
                        obj_name, raw_sym_idx
                    )
                })?;
                relocs.push(ExtReloc {
                    section_idx: kept_idx,
                    offset: vaddr,
                    kind: rel_kind,
                    sym_idx: parsed_sym_idx,
                    addend: 0,
                });
            }
        }
    }

    // Remap associative COMDAT parent section indices and symbol section indices.
    for (raw_idx, rsec) in raw_sections.iter().enumerate() {
        if let (Some(kept_idx), Some(raw_assoc)) = (raw_to_kept[raw_idx], rsec.comdat_assoc_section) {
            sections[kept_idx].comdat_assoc_section = raw_to_kept.get(raw_assoc).copied().flatten();
        }
    }
    for sym in &mut symbols {
        if let Some(raw_sidx) = sym.section_idx {
            sym.section_idx = raw_to_kept.get(raw_sidx).copied().flatten();
        }
    }

    Ok(ExtObject {
        name: obj_name.to_string(),
        arch,
        sections,
        symbols,
        relocs,
    })
}
