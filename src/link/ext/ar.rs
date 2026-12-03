//! Universal AR (`!<arch>\n`) archive and Windows COFF import library reader.
//!
//! Supports:
//! - GNU / SVR4 archives (`/` 32-bit symtab, `/SYM64/` 64-bit symtab, `//` long names)
//! - BSD / macOS archives (`__.SYMDEF`, `__.SYMDEF SORTED`, `#1/<len>` extended names)
//! - Windows COFF import libraries (`Sig1 = 0x0000, Sig2 = 0xFFFF` short/long import headers)
//! - Lazy member extraction pulling only members that resolve undefined symbols.

use super::{
    coff::parse_coff_obj, elf_obj::parse_elf_obj, ArExtractedMember, ExtImportEntry, ExtObject,
    ExtSymBinding,
};
use std::collections::{BTreeSet, HashMap, HashSet};

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const AR_HEADER_LEN: usize = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArVariant {
    GnuSvr4,
    Bsd,
    CoffImportLib,
}

#[derive(Debug, Clone)]
struct ArRawMember {
    name: String,
    payload_start: usize,
    payload_end: usize,
}

#[derive(Debug, Clone)]
pub struct CoffImportHeader {
    pub machine: u16,
    pub ordinal_or_hint: u16,
    pub import_type: u8,
    pub name_type: u8,
    pub raw_name: String,
    pub exposed_name: String,
    pub dll_name: String,
}

/// Parsed universal AR archive index supporting lazy member extraction.
#[derive(Debug, Clone)]
pub struct ArArchive<'a> {
    pub name: String,
    pub variant: ArVariant,
    bytes: &'a [u8],
    members: Vec<ArRawMember>,
    /// Maps exported symbol name -> candidate member indices in `members`.
    symbol_index: HashMap<String, Vec<usize>>,
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| format!("AR truncated u16 at {}", off))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("AR truncated u32 at {}", off))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u32_be(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("AR truncated BE u32 at {}", off))?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_be(bytes: &[u8], off: usize) -> Result<u64, String> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("AR truncated BE u64 at {}", off))?;
    Ok(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(bytes: &[u8], off: usize) -> (&str, usize) {
    if off >= bytes.len() {
        return ("", bytes.len());
    }
    let tail = &bytes[off..];
    let len = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    let s = std::str::from_utf8(&tail[..len]).unwrap_or("");
    (s, off + len + 1)
}

fn decode_import_symbol_name(raw_name: &str, name_type: u8) -> String {
    match name_type {
        // IMPORT_ORDINAL (0) / IMPORT_NAME (1)
        0 | 1 => raw_name.to_string(),
        // IMPORT_NAME_NOPREFIX (2): strip single leading ?, @, or _
        2 => raw_name
            .strip_prefix(['?', '@', '_'])
            .unwrap_or(raw_name)
            .to_string(),
        // IMPORT_NAME_UNDECORATE (3): strip leading prefix and trailing @<ordinal/bytes>
        3 => {
            let no_prefix = raw_name.strip_prefix(['?', '@', '_']).unwrap_or(raw_name);
            match no_prefix.rfind('@') {
                Some(pos) if no_prefix[pos + 1..].chars().all(|c| c.is_ascii_digit()) => {
                    no_prefix[..pos].to_string()
                }
                _ => no_prefix.to_string(),
            }
        }
        _ => raw_name.to_string(),
    }
}

/// Parses a Windows COFF short/long import header (`Sig1 == 0x0000, Sig2 == 0xFFFF`).
pub fn parse_coff_import_header(payload: &[u8]) -> Result<Option<CoffImportHeader>, String> {
    if payload.len() < 20 {
        return Ok(None);
    }
    let sig1 = read_u16_le(payload, 0)?;
    let sig2 = read_u16_le(payload, 2)?;
    if sig1 != 0x0000 || sig2 != 0xFFFF {
        return Ok(None);
    }
    let machine = read_u16_le(payload, 6)?;
    let ordinal_or_hint = read_u16_le(payload, 16)?;
    let flags = read_u16_le(payload, 18)?;
    let import_type = (flags & 0b11) as u8;
    let name_type = ((flags >> 2) & 0b111) as u8;

    let (raw_sym, next_off) = read_cstr(payload, 20);
    let (dll_name, _) = read_cstr(payload, next_off);
    if raw_sym.is_empty() || dll_name.is_empty() {
        return Err("COFF import header missing symbol or DLL name".to_string());
    }
    let exposed_name = decode_import_symbol_name(raw_sym, name_type);

    Ok(Some(CoffImportHeader {
        machine,
        ordinal_or_hint,
        import_type,
        name_type,
        raw_name: raw_sym.to_string(),
        exposed_name,
        dll_name: dll_name.to_string(),
    }))
}

fn read_gnu_long_name(longnames: &[u8], off: usize) -> String {
    if off >= longnames.len() {
        return String::new();
    }
    let tail = &longnames[off..];
    let end = tail
        .iter()
        .position(|&b| b == b'/' || b == b'\n' || b == 0)
        .unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

fn parse_gnu_symtab(
    payload: &[u8],
    is_64: bool,
    offset_to_member: &HashMap<usize, usize>,
    symbol_index: &mut HashMap<String, Vec<usize>>,
) -> Result<bool, String> {
    if payload.len() < if is_64 { 8 } else { 4 } {
        return Ok(false);
    }
    let count = if is_64 {
        read_u64_be(payload, 0)? as usize
    } else {
        read_u32_be(payload, 0)? as usize
    };
    let elem_size: usize = if is_64 { 8 } else { 4 };
    let offsets_start = elem_size;
    let strtab_start = offsets_start
        .checked_add(count.saturating_mul(elem_size))
        .ok_or_else(|| "AR GNU symtab offset table overflow".to_string())?;
    if strtab_start > payload.len() {
        return Ok(false);
    }

    let mut str_pos = strtab_start;
    for i in 0..count {
        let member_off = if is_64 {
            read_u64_be(payload, offsets_start + i * 8)? as usize
        } else {
            read_u32_be(payload, offsets_start + i * 4)? as usize
        };
        let (sym, next) = read_cstr(payload, str_pos);
        str_pos = next;
        if let Some(&member_idx) = offset_to_member.get(&member_off) {
            if !sym.is_empty() {
                symbol_index
                    .entry(sym.to_string())
                    .or_default()
                    .push(member_idx);
            }
        }
    }
    Ok(true)
}

fn parse_bsd_symtab(
    payload: &[u8],
    is_64: bool,
    offset_to_member: &HashMap<usize, usize>,
    symbol_index: &mut HashMap<String, Vec<usize>>,
) -> Result<(), String> {
    let hdr_bytes = if is_64 { 8 } else { 4 };
    if payload.len() < hdr_bytes * 2 {
        return Ok(());
    }
    let ranlib_bytes = if is_64 {
        u64::from_le_bytes(payload[0..8].try_into().unwrap()) as usize
    } else {
        read_u32_le(payload, 0)? as usize
    };
    let entry_size = if is_64 { 16 } else { 8 };
    let entries_start = hdr_bytes;
    let str_len_off = entries_start
        .checked_add(ranlib_bytes)
        .ok_or_else(|| "AR BSD symtab overflow".to_string())?;
    if str_len_off + hdr_bytes > payload.len() {
        return Err("AR BSD __.SYMDEF table truncated".to_string());
    }
    let strtab_start = str_len_off + hdr_bytes;
    let strtab = &payload[strtab_start..];
    let count = ranlib_bytes / entry_size;
    for i in 0..count {
        let off = entries_start + i * entry_size;
        let (strx, ran_off) = if is_64 {
            (
                u64::from_le_bytes(payload[off..off + 8].try_into().unwrap()) as usize,
                u64::from_le_bytes(payload[off + 8..off + 16].try_into().unwrap()) as usize,
            )
        } else {
            (
                read_u32_le(payload, off)? as usize,
                read_u32_le(payload, off + 4)? as usize,
            )
        };
        let (sym, _) = read_cstr(strtab, strx);
        if let Some(&member_idx) = offset_to_member.get(&ran_off) {
            if !sym.is_empty() {
                symbol_index
                    .entry(sym.to_string())
                    .or_default()
                    .push(member_idx);
            }
        }
    }
    Ok(())
}

impl<'a> ArArchive<'a> {
    /// Parses an AR archive (`!<arch>\n`) and builds a lazy symbol lookup index.
    pub fn parse(archive_name: &str, bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < AR_MAGIC.len() || &bytes[..8] != AR_MAGIC {
            return Err(format!("AR archive `{}` invalid magic header", archive_name));
        }

        let mut raw_entries: Vec<(usize, String, usize, usize)> = Vec::new();
        let mut longnames: &[u8] = &[];
        let mut pos = 8usize;

        while pos < bytes.len() {
            // Skip optional 2-byte alignment padding if needed.
            if pos + AR_HEADER_LEN > bytes.len() {
                break;
            }
            let hdr = &bytes[pos..pos + AR_HEADER_LEN];
            if &hdr[58..60] != b"`\n" {
                return Err(format!(
                    "AR `{}` invalid member header magic at offset {}",
                    archive_name, pos
                ));
            }
            let size_str = std::str::from_utf8(&hdr[48..58])
                .map_err(|_| format!("AR `{}` invalid member size UTF-8", archive_name))?
                .trim();
            let member_size: usize = size_str.parse().map_err(|_| {
                format!(
                    "AR `{}` invalid member size `{}` at {}",
                    archive_name, size_str, pos
                )
            })?;

            let payload_start = pos + AR_HEADER_LEN;
            let payload_end = payload_start
                .checked_add(member_size)
                .ok_or_else(|| "AR member size overflow".to_string())?;
            if payload_end > bytes.len() {
                return Err(format!(
                    "AR `{}` member payload {}..{} exceeds archive length {}",
                    archive_name,
                    payload_start,
                    payload_end,
                    bytes.len()
                ));
            }

            let raw_name = std::str::from_utf8(&hdr[0..16]).unwrap_or("").trim_end();
            let mut decoded_name = raw_name.to_string();
            let mut obj_start = payload_start;

            if let Some(bsd_len_str) = raw_name.strip_prefix("#1/") {
                let name_len: usize = bsd_len_str.trim().parse().map_err(|_| {
                    format!("AR `{}` invalid BSD #1/ length `{}`", archive_name, raw_name)
                })?;
                if payload_start + name_len > payload_end {
                    return Err(format!(
                        "AR `{}` BSD extended name exceeds member size",
                        archive_name
                    ));
                }
                let name_slice = &bytes[payload_start..payload_start + name_len];
                let end = name_slice
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(name_slice.len());
                decoded_name = String::from_utf8_lossy(&name_slice[..end]).into_owned();
                obj_start += name_len;
            } else if raw_name == "//" {
                longnames = &bytes[payload_start..payload_end];
                decoded_name = "//".to_string();
            }

            raw_entries.push((pos, decoded_name, obj_start, payload_end));
            pos = payload_end + (member_size & 1);
        }

        // Resolve GNU `//` long names and separate special index members from object/import members.
        let mut members = Vec::new();
        let mut offset_to_member = HashMap::new();
        let mut gnu_symtabs: Vec<(usize, usize, bool)> = Vec::new();
        let mut bsd_symtabs: Vec<(usize, usize, bool)> = Vec::new();
        let mut seen_bsd = false;
        let mut seen_import_hdr = false;

        for (hdr_off, name, obj_start, obj_end) in raw_entries {
            let final_name = if name == "/" || name == "/SYM64/" || name == "//" {
                name
            } else if let Some(off_str) = name.strip_prefix('/') {
                if let Ok(off) = off_str.trim_end_matches('/').parse::<usize>() {
                    read_gnu_long_name(longnames, off)
                } else {
                    name
                }
            } else {
                name.trim_end_matches('/').to_string()
            };

            if final_name == "//" {
                continue;
            }
            if final_name == "/" {
                gnu_symtabs.push((obj_start, obj_end, false));
                continue;
            }
            if final_name == "/SYM64/" {
                gnu_symtabs.push((obj_start, obj_end, true));
                continue;
            }
            if final_name == "__.SYMDEF" || final_name == "__.SYMDEF SORTED" {
                seen_bsd = true;
                bsd_symtabs.push((obj_start, obj_end, false));
                continue;
            }
            if final_name == "__.SYMDEF_64" || final_name == "__.SYMDEF_64 SORTED" {
                seen_bsd = true;
                bsd_symtabs.push((obj_start, obj_end, true));
                continue;
            }

            let payload = &bytes[obj_start..obj_end];
            if payload.len() >= 4 && payload[0..2] == [0, 0] && payload[2..4] == [0xFF, 0xFF] {
                seen_import_hdr = true;
            }

            let member_idx = members.len();
            offset_to_member.insert(hdr_off, member_idx);
            members.push(ArRawMember {
                name: final_name,
                payload_start: obj_start,
                payload_end: obj_end,
            });
        }

        let mut symbol_index: HashMap<String, Vec<usize>> = HashMap::new();
        let mut has_symtab = false;

        // Parse first valid GNU symbol table (second `/` in Windows `.lib` is LE sorted table).
        for (start, end, is_64) in gnu_symtabs {
            if !has_symtab {
                if parse_gnu_symtab(&bytes[start..end], is_64, &offset_to_member, &mut symbol_index)?
                {
                    has_symtab = true;
                }
            }
        }
        for (start, end, is_64) in bsd_symtabs {
            parse_bsd_symtab(&bytes[start..end], is_64, &offset_to_member, &mut symbol_index)?;
            has_symtab = true;
        }

        // Index COFF import headers directly for both `<sym>` and `__imp_<sym>` lookup.
        for (m_idx, member) in members.iter().enumerate() {
            let payload = &bytes[member.payload_start..member.payload_end];
            if let Some(imp) = parse_coff_import_header(payload)? {
                let imp_prefixed = format!("__imp_{}", imp.exposed_name);
                symbol_index.entry(imp_prefixed).or_default().push(m_idx);
                if imp.import_type == 0 {
                    symbol_index
                        .entry(imp.exposed_name)
                        .or_default()
                        .push(m_idx);
                }
            } else if !has_symtab {
                // Fallback for archives created without a symbol directory (`ar qc`).
                Self::index_member_object_symbols(member, payload, m_idx, &mut symbol_index);
            }
        }

        let variant = if seen_import_hdr {
            ArVariant::CoffImportLib
        } else if seen_bsd {
            ArVariant::Bsd
        } else {
            ArVariant::GnuSvr4
        };

        Ok(Self {
            name: archive_name.to_string(),
            variant,
            bytes,
            members,
            symbol_index,
        })
    }

    fn index_member_object_symbols(
        member: &ArRawMember,
        payload: &[u8],
        m_idx: usize,
        symbol_index: &mut HashMap<String, Vec<usize>>,
    ) {
        let parsed = if payload.starts_with(b"\x7FELF") {
            parse_elf_obj(&member.name, payload).ok()
        } else if payload.len() >= 20 {
            parse_coff_obj(&member.name, payload).ok()
        } else {
            None
        };
        if let Some(obj) = parsed {
            for sym in obj.symbols {
                if !sym.name.is_empty()
                    && matches!(
                        sym.binding,
                        ExtSymBinding::Global
                            | ExtSymBinding::Weak
                            | ExtSymBinding::WeakExternal
                            | ExtSymBinding::Common
                            | ExtSymBinding::Absolute
                    )
                {
                    symbol_index.entry(sym.name).or_default().push(m_idx);
                }
            }
        }
    }

    #[inline]
    pub fn member_count(&self) -> usize {
        self.members.len()
    }

    /// Lazily extracts only archive members needed to resolve `undefined` symbols.
    ///
    /// Returns extracted members (`ExtObject` or `ExtImportEntry`) and updates
    /// `defined` / `undefined` sets transitively across pulled members.
    pub fn extract_needed_members(
        &self,
        defined: &mut HashSet<String>,
        undefined: &mut BTreeSet<String>,
    ) -> Result<Vec<ArExtractedMember>, String> {
        let mut extracted_indices = HashSet::new();
        let mut out = Vec::new();

        loop {
            let mut progress = false;
            let current_undefs: Vec<String> = undefined.iter().cloned().collect();

            for sym_name in current_undefs {
                if defined.contains(&sym_name) {
                    undefined.remove(&sym_name);
                    continue;
                }
                let Some(candidates) = self.symbol_index.get(&sym_name) else {
                    continue;
                };
                for &m_idx in candidates {
                    if extracted_indices.contains(&m_idx) {
                        continue;
                    }
                    extracted_indices.insert(m_idx);
                    progress = true;

                    let member = &self.members[m_idx];
                    let payload = &self.bytes[member.payload_start..member.payload_end];
                    if let Some(imp) = parse_coff_import_header(payload)? {
                        let imp_sym = format!("__imp_{}", imp.exposed_name);
                        defined.insert(imp_sym.clone());
                        undefined.remove(&imp_sym);
                        if imp.import_type == 0 {
                            defined.insert(imp.exposed_name.clone());
                            undefined.remove(&imp.exposed_name);
                        }
                        out.push(ArExtractedMember::Import(ExtImportEntry {
                            symbol: imp.exposed_name,
                            raw_import_name: imp.raw_name,
                            dll_name: imp.dll_name,
                            is_data: imp.import_type != 0,
                            ordinal: (imp.name_type == 0).then_some(imp.ordinal_or_hint),
                        }));
                    } else {
                        let obj = parse_member_object(&member.name, payload)?;
                        register_object_symbols(&obj, defined, undefined);
                        out.push(ArExtractedMember::Object(obj));
                    }
                    break;
                }
            }

            if !progress {
                break;
            }
        }

        Ok(out)
    }
}

fn parse_member_object(name: &str, payload: &[u8]) -> Result<ExtObject, String> {
    if payload.starts_with(b"\x7FELF") {
        parse_elf_obj(name, payload)
    } else {
        parse_coff_obj(name, payload)
    }
}

pub(super) fn register_object_symbols(
    obj: &ExtObject,
    defined: &mut HashSet<String>,
    undefined: &mut BTreeSet<String>,
) {
    for sym in &obj.symbols {
        if sym.name.is_empty() {
            continue;
        }
        match sym.binding {
            ExtSymBinding::Global
            | ExtSymBinding::Weak
            | ExtSymBinding::WeakExternal
            | ExtSymBinding::Common
            | ExtSymBinding::Absolute => {
                defined.insert(sym.name.clone());
                undefined.remove(&sym.name);
            }
            ExtSymBinding::Undefined => {
                if !defined.contains(&sym.name) {
                    undefined.insert(sym.name.clone());
                }
            }
            ExtSymBinding::Local => {}
        }
    }
}
