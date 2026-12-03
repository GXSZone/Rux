//! ELF64 `ET_REL` (`.o`) relocatable object parser for x86_64 and AArch64.
//!
//! Parses `Elf64_Ehdr`, `Elf64_Shdr` (`SHT_SYMTAB`, `SHT_STRTAB`, `SHT_RELA`, `SHT_GROUP`,
//! `.text`/`.rodata`/`.data`/`.bss`), symbols (`STB_LOCAL`/`GLOBAL`/`WEAK`, `SHN_COMMON`),
//! and x86_64 / AArch64 relocations.

use super::{
    ExtObject, ExtObjectArch, ExtReloc, ExtRelocKind, ExtSection, ExtSectionKind, ExtSymBinding,
    ExtSymbol,
};
use std::collections::HashMap;

const ET_REL: u16 = 1;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_GROUP: u32 = 17;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const GRP_COMDAT: u32 = 0x1;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;

const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;

const SHN_UNDEF: u16 = 0;
const SHN_LORESERVE: u16 = 0xFF00;
const SHN_ABS: u16 = 0xFFF1;
const SHN_COMMON: u16 = 0xFFF2;

// x86_64 ELF relocations
const R_X86_64_NONE: u32 = 0;
const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;
const R_X86_64_PC64: u32 = 24;
const R_X86_64_GOTPCRELX: u32 = 41;
const R_X86_64_REX_GOTPCRELX: u32 = 42;

// AArch64 ELF relocations
const R_AARCH64_NONE: u32 = 0;
const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_ABS32: u32 = 258;
const R_AARCH64_PREL32: u32 = 261;
const R_AARCH64_ADR_PREL_LO21: u32 = 274;
const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
const R_AARCH64_LDST8_ABS_LO12_NC: u32 = 278;
const R_AARCH64_JUMP26: u32 = 282;
const R_AARCH64_CALL26: u32 = 283;
const R_AARCH64_LDST16_ABS_LO12_NC: u32 = 284;
const R_AARCH64_LDST32_ABS_LO12_NC: u32 = 285;
const R_AARCH64_LDST64_ABS_LO12_NC: u32 = 286;
const R_AARCH64_LDST128_ABS_LO12_NC: u32 = 299;
const R_AARCH64_ADR_GOT_PAGE: u32 = 311;
const R_AARCH64_LD64_GOT_LO12_NC: u32 = 312;

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| format!("ELF64 truncated u16 at offset {}", off))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("ELF64 truncated u32 at offset {}", off))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("ELF64 truncated u64 at offset {}", off))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
fn read_i64_le(bytes: &[u8], off: usize) -> Result<i64, String> {
    Ok(read_u64_le(bytes, off)? as i64)
}

fn read_strtab(strtab: &[u8], offset: u32) -> String {
    let off = offset as usize;
    if off >= strtab.len() {
        return String::new();
    }
    let tail = &strtab[off..];
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

struct RawElfShdr {
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

fn read_shdr(bytes: &[u8], off: usize) -> Result<RawElfShdr, String> {
    if off + 64 > bytes.len() {
        return Err(format!("ELF64 section header at {} out of bounds", off));
    }
    Ok(RawElfShdr {
        sh_name: read_u32_le(bytes, off)?,
        sh_type: read_u32_le(bytes, off + 4)?,
        sh_flags: read_u64_le(bytes, off + 8)?,
        sh_offset: read_u64_le(bytes, off + 24)?,
        sh_size: read_u64_le(bytes, off + 32)?,
        sh_link: read_u32_le(bytes, off + 40)?,
        sh_info: read_u32_le(bytes, off + 44)?,
        sh_addralign: read_u64_le(bytes, off + 48)?,
        sh_entsize: read_u64_le(bytes, off + 56)?,
    })
}

fn section_slice<'a>(bytes: &'a [u8], sh: &RawElfShdr) -> Result<&'a [u8], String> {
    if sh.sh_type == SHT_NOBITS || sh.sh_size == 0 {
        return Ok(&[]);
    }
    let start = usize::try_from(sh.sh_offset).map_err(|_| "ELF64 sh_offset overflow".to_string())?;
    let size = usize::try_from(sh.sh_size).map_err(|_| "ELF64 sh_size overflow".to_string())?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| "ELF64 section end overflow".to_string())?;
    bytes
        .get(start..end)
        .ok_or_else(|| format!("ELF64 section data {}..{} out of bounds", start, end))
}

fn map_elf_reloc_kind(arch: ExtObjectArch, rel_type: u32) -> Result<Option<ExtRelocKind>, String> {
    match arch {
        ExtObjectArch::X86_64 => match rel_type {
            R_X86_64_NONE => Ok(None),
            R_X86_64_64 => Ok(Some(ExtRelocKind::Abs64)),
            R_X86_64_32 => Ok(Some(ExtRelocKind::Abs32)),
            R_X86_64_32S => Ok(Some(ExtRelocKind::Abs32Signed)),
            R_X86_64_PC32 => Ok(Some(ExtRelocKind::X64Pc32)),
            R_X86_64_PLT32 => Ok(Some(ExtRelocKind::X64Plt32)),
            R_X86_64_PC64 => Ok(Some(ExtRelocKind::Pc64)),
            R_X86_64_GOTPCREL => Ok(Some(ExtRelocKind::X64GotPcRel { relaxable: false })),
            R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
                Ok(Some(ExtRelocKind::X64GotPcRel { relaxable: true }))
            }
            other => Err(format!("Unsupported ELF64 x86_64 relocation type {}", other)),
        },
        ExtObjectArch::AArch64 => match rel_type {
            R_AARCH64_NONE => Ok(None),
            R_AARCH64_ABS64 => Ok(Some(ExtRelocKind::Abs64)),
            R_AARCH64_ABS32 => Ok(Some(ExtRelocKind::Abs32)),
            R_AARCH64_PREL32 => Ok(Some(ExtRelocKind::Prel32)),
            R_AARCH64_ADR_PREL_LO21 => Ok(Some(ExtRelocKind::AArch64AdrLo21)),
            R_AARCH64_ADR_PREL_PG_HI21 => Ok(Some(ExtRelocKind::AArch64AdrpPgHi21)),
            R_AARCH64_ADD_ABS_LO12_NC => Ok(Some(ExtRelocKind::AArch64AddLo12)),
            R_AARCH64_LDST8_ABS_LO12_NC => Ok(Some(ExtRelocKind::AArch64LdstLo12 { shift: 0 })),
            R_AARCH64_LDST16_ABS_LO12_NC => Ok(Some(ExtRelocKind::AArch64LdstLo12 { shift: 1 })),
            R_AARCH64_LDST32_ABS_LO12_NC => Ok(Some(ExtRelocKind::AArch64LdstLo12 { shift: 2 })),
            R_AARCH64_LDST64_ABS_LO12_NC => Ok(Some(ExtRelocKind::AArch64LdstLo12 { shift: 3 })),
            R_AARCH64_LDST128_ABS_LO12_NC => Ok(Some(ExtRelocKind::AArch64LdstLo12 { shift: 4 })),
            R_AARCH64_JUMP26 => Ok(Some(ExtRelocKind::AArch64Jump26)),
            R_AARCH64_CALL26 => Ok(Some(ExtRelocKind::AArch64Call26)),
            R_AARCH64_ADR_GOT_PAGE => Ok(Some(ExtRelocKind::AArch64AdrpGotPage)),
            R_AARCH64_LD64_GOT_LO12_NC => Ok(Some(ExtRelocKind::AArch64Ld64GotLo12)),
            other => Err(format!("Unsupported ELF64 AArch64 relocation type {}", other)),
        },
    }
}

/// Parses an ELF64 little-endian `ET_REL` `.o` byte slice into a normalized [`ExtObject`].
pub fn parse_elf_obj(obj_name: &str, bytes: &[u8]) -> Result<ExtObject, String> {
    if bytes.len() < 64 {
        return Err(format!("ELF64 object `{}` smaller than 64B header", obj_name));
    }
    if &bytes[0..4] != b"\x7FELF" {
        return Err(format!("ELF64 `{}` invalid magic", obj_name));
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(format!(
            "ELF64 `{}` must be 64-bit little-endian (class={}, data={})",
            obj_name, bytes[4], bytes[5]
        ));
    }
    let e_type = read_u16_le(bytes, 16)?;
    if e_type != ET_REL {
        return Err(format!(
            "ELF64 `{}` must be ET_REL (e_type=1), got {}",
            obj_name, e_type
        ));
    }
    let e_machine = read_u16_le(bytes, 18)?;
    let arch = match e_machine {
        EM_X86_64 => ExtObjectArch::X86_64,
        EM_AARCH64 => ExtObjectArch::AArch64,
        other => {
            return Err(format!(
                "Unsupported ELF64 e_machine {} in `{}`",
                other, obj_name
            ));
        }
    };

    let e_shoff = usize::try_from(read_u64_le(bytes, 40)?)
        .map_err(|_| "ELF64 e_shoff overflow".to_string())?;
    let e_shentsize = read_u16_le(bytes, 58)? as usize;
    let raw_shnum = read_u16_le(bytes, 60)? as usize;
    let raw_shstrndx = read_u16_le(bytes, 62)? as usize;

    if raw_shnum == 0 && e_shoff == 0 {
        return Ok(ExtObject {
            name: obj_name.to_string(),
            arch,
            sections: Vec::new(),
            symbols: Vec::new(),
            relocs: Vec::new(),
        });
    }
    if e_shentsize < 64 {
        return Err(format!(
            "ELF64 `{}` invalid e_shentsize {}",
            obj_name, e_shentsize
        ));
    }

    let first_sh = read_shdr(bytes, e_shoff)?;
    let shnum = if raw_shnum == 0 {
        first_sh.sh_size as usize
    } else {
        raw_shnum
    };
    let shstrndx = if raw_shstrndx == 0xFFFF {
        first_sh.sh_link as usize
    } else {
        raw_shstrndx
    };

    let mut shdrs = Vec::with_capacity(shnum);
    for idx in 0..shnum {
        shdrs.push(read_shdr(bytes, e_shoff + idx * e_shentsize)?);
    }

    let shstrtab: &[u8] = if shstrndx < shdrs.len() && shdrs[shstrndx].sh_type == SHT_STRTAB {
        section_slice(bytes, &shdrs[shstrndx])?
    } else {
        &[]
    };

    // Locate primary SHT_SYMTAB and its linked SHT_STRTAB.
    let symtab_sh_idx = shdrs.iter().position(|s| s.sh_type == SHT_SYMTAB);
    let mut symbols: Vec<ExtSymbol> = Vec::new();
    let mut sym_raw_shndx: Vec<u16> = Vec::new();

    if let Some(st_idx) = symtab_sh_idx {
        let sym_sh = &shdrs[st_idx];
        let str_sh_idx = sym_sh.sh_link as usize;
        let strtab: &[u8] = if str_sh_idx < shdrs.len() {
            section_slice(bytes, &shdrs[str_sh_idx])?
        } else {
            &[]
        };
        let sym_bytes = section_slice(bytes, sym_sh)?;
        let entsize = if sym_sh.sh_entsize >= 24 {
            sym_sh.sh_entsize as usize
        } else {
            24
        };
        let count = sym_bytes.len() / entsize;
        symbols.reserve(count);
        sym_raw_shndx.reserve(count);

        for i in 0..count {
            let off = i * entsize;
            let st_name = read_u32_le(sym_bytes, off)?;
            let st_info = sym_bytes[off + 4];
            let st_shndx = read_u16_le(sym_bytes, off + 6)?;
            let st_value = read_u64_le(sym_bytes, off + 8)?;
            let st_size = read_u64_le(sym_bytes, off + 16)?;

            let bind_raw = st_info >> 4;
            let type_raw = st_info & 0x0F;
            let is_func = type_raw == STT_FUNC;
            let is_section_sym = type_raw == STT_SECTION;

            let name = if is_section_sym && st_name == 0 && (st_shndx as usize) < shdrs.len() {
                read_strtab(shstrtab, shdrs[st_shndx as usize].sh_name)
            } else {
                read_strtab(strtab, st_name)
            };

            let (binding, sec_idx, sym_offset, common_size) = if st_shndx == SHN_UNDEF {
                let b = if bind_raw == STB_WEAK {
                    ExtSymBinding::Weak
                } else {
                    ExtSymBinding::Undefined
                };
                (b, None, 0u64, 0usize)
            } else if st_shndx == SHN_ABS {
                (ExtSymBinding::Absolute, None, st_value, 0usize)
            } else if st_shndx == SHN_COMMON {
                (ExtSymBinding::Common, None, st_value, st_size as usize)
            } else if st_shndx >= SHN_LORESERVE {
                (ExtSymBinding::Local, None, st_value, st_size as usize)
            } else {
                let b = match bind_raw {
                    STB_LOCAL => ExtSymBinding::Local,
                    STB_WEAK => ExtSymBinding::Weak,
                    STB_GLOBAL => ExtSymBinding::Global,
                    _ => ExtSymBinding::Local,
                };
                (b, Some(st_shndx as usize), st_value, st_size as usize)
            };

            symbols.push(ExtSymbol {
                name,
                section_idx: sec_idx,
                offset: sym_offset,
                size: common_size,
                binding,
                is_func,
                weak_default_sym_idx: None,
                is_section_sym,
            });
            sym_raw_shndx.push(st_shndx);
        }
    }

    // Track COMDAT section group signatures via SHT_GROUP.
    let mut section_comdat: HashMap<usize, String> = HashMap::new();
    for sh in &shdrs {
        if sh.sh_type != SHT_GROUP {
            continue;
        }
        let gbytes = section_slice(bytes, sh)?;
        if gbytes.len() < 4 {
            continue;
        }
        let flags = read_u32_le(gbytes, 0)?;
        if (flags & GRP_COMDAT) == 0 {
            continue;
        }
        let sig_sym = symbols.get(sh.sh_info as usize).map(|s| s.name.clone());
        let Some(sig_name) = sig_sym else {
            continue;
        };
        if sig_name.is_empty() {
            continue;
        }
        for pos in (4..gbytes.len()).step_by(4) {
            if pos + 4 <= gbytes.len() {
                let member_sec = read_u32_le(gbytes, pos)? as usize;
                if member_sec < shdrs.len() {
                    section_comdat.insert(member_sec, sig_name.clone());
                }
            }
        }
    }

    // Build normalized allocated sections.
    let mut sections = Vec::new();
    let mut raw_to_kept: Vec<Option<usize>> = vec![None; shdrs.len()];

    for (raw_idx, sh) in shdrs.iter().enumerate() {
        if (sh.sh_flags & SHF_ALLOC) == 0 {
            continue;
        }
        let sec_name = read_strtab(shstrtab, sh.sh_name);
        let kind = if (sh.sh_flags & SHF_EXECINSTR) != 0 && sh.sh_type == SHT_PROGBITS {
            ExtSectionKind::Code
        } else if sh.sh_type == SHT_NOBITS && (sh.sh_flags & SHF_WRITE) != 0 {
            ExtSectionKind::Bss
        } else if (sh.sh_flags & SHF_WRITE) != 0 && sh.sh_type == SHT_PROGBITS {
            ExtSectionKind::Data
        } else if sh.sh_type == SHT_PROGBITS {
            ExtSectionKind::Rodata
        } else {
            continue;
        };

        let (data, bss_size) = if kind == ExtSectionKind::Bss {
            (Vec::new(), sh.sh_size as usize)
        } else {
            (section_slice(bytes, sh)?.to_vec(), 0)
        };

        let kept_idx = sections.len();
        raw_to_kept[raw_idx] = Some(kept_idx);
        let align = u32::try_from(sh.sh_addralign.max(1)).unwrap_or(16);
        let comdat_key = section_comdat.get(&raw_idx).cloned();

        sections.push(ExtSection {
            name: sec_name,
            kind,
            data,
            bss_size,
            align,
            comdat_key: comdat_key.clone(),
            comdat_selection: if comdat_key.is_some() { 2 } else { 0 },
            comdat_assoc_section: None,
            coff_section_number: 0,
        });
    }

    // Remap symbol section indices from raw ELF section index to kept ExtSection index.
    for (idx, sym) in symbols.iter_mut().enumerate() {
        if let Some(raw_sidx) = sym.section_idx {
            sym.section_idx = raw_to_kept.get(raw_sidx).copied().flatten();
            if sym.section_idx.is_none() && sym_raw_shndx[idx] < SHN_LORESERVE {
                // Symbol belonged to a non-alloc section (e.g. .comment/.note); treat as local.
                sym.binding = ExtSymBinding::Local;
            }
        }
    }

    // Parse SHT_RELA (and SHT_REL) targeting kept sections.
    let mut relocs = Vec::new();
    for sh in &shdrs {
        if sh.sh_type != SHT_RELA && sh.sh_type != SHT_REL {
            continue;
        }
        let target_raw_sec = sh.sh_info as usize;
        let Some(kept_sec_idx) = raw_to_kept.get(target_raw_sec).copied().flatten() else {
            continue;
        };
        let rbytes = section_slice(bytes, sh)?;
        let default_entsize: usize = if sh.sh_type == SHT_RELA { 24 } else { 16 };
        let entsize = if (sh.sh_entsize as usize) >= default_entsize {
            sh.sh_entsize as usize
        } else {
            default_entsize
        };
        let count = rbytes.len() / entsize;
        for i in 0..count {
            let off = i * entsize;
            let r_offset = read_u64_le(rbytes, off)? as usize;
            let r_info = read_u64_le(rbytes, off + 8)?;
            let r_addend = if sh.sh_type == SHT_RELA {
                read_i64_le(rbytes, off + 16)?
            } else {
                0
            };
            let sym_idx = (r_info >> 32) as usize;
            let rel_type = (r_info & 0xFFFF_FFFF) as u32;
            let Some(kind) = map_elf_reloc_kind(arch, rel_type)? else {
                continue;
            };
            if sym_idx >= symbols.len() {
                return Err(format!(
                    "ELF64 `{}` relocation references invalid symbol index {}",
                    obj_name, sym_idx
                ));
            }
            relocs.push(ExtReloc {
                section_idx: kept_sec_idx,
                offset: r_offset,
                kind,
                sym_idx,
                addend: r_addend,
            });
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
