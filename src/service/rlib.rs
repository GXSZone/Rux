//! # `service::rlib` -- GNU/SVR4 `!<arch>\n` `.rlib` Packager & Unpacker
//!
//! Packages `lib.rmeta` (`RUXM01`) alongside native COFF `.obj` / ELF64 `.o` / Mach-O `.o`
//! members into a standard GNU/SVR4 `!<arch>\n` archive with a big-endian `/` symbol table
//! and optional `//` long-filename table, compatible with `crate::link::ext::ar::ArArchive`.

use crate::core::rmeta::{CrateMetadataBlob, RmetaHeader};
use crate::core::TargetTriple;
use crate::link::ext::ar::ArArchive;
use crate::link::ext::{parse_ext_object, ExtSymBinding};
use crate::service::rmeta::decode_rmeta_artifact;
use std::collections::HashSet;

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const AR_HEADER_LEN: usize = 60;
const AR_MAX_SHORT_NAME: usize = 15;
const RMETA_MEMBER_NAME: &str = "lib.rmeta";

/// Native object member extracted from a `.rlib` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RlibObjectMember {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Decoded contents of a `.rlib` archive (`lib.rmeta` + all native `.o`/`.obj` members).
#[derive(Debug, Clone)]
pub struct RlibContents {
    pub metadata: CrateMetadataBlob,
    pub rmeta_bytes: Vec<u8>,
    pub objects: Vec<RlibObjectMember>,
}

/// Generates the canonical primary object filename `<crate>_<svh8>.o` (or `.obj` on Windows).
pub fn default_rlib_object_name(crate_name: &str, svh: u64, target: TargetTriple) -> String {
    let mut sanitized = String::with_capacity(crate_name.len());
    for ch in crate_name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            sanitized.push(ch);
        } else {
            sanitized.push('_');
        }
    }
    let ext = match target {
        TargetTriple::X86_64Windows => "obj",
        TargetTriple::X86_64Linux | TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => "o",
    };
    format!("{}_{:08x}.{}", sanitized, (svh & 0xffff_ffff) as u32, ext)
}

#[inline]
fn is_coff_object(bytes: &[u8]) -> bool {
    if bytes.len() < 20 {
        return false;
    }
    let machine = u16::from_le_bytes([bytes[0], bytes[1]]);
    machine == 0x8664 || machine == 0xAA64
}

#[inline]
fn is_macho64_object(bytes: &[u8]) -> bool {
    bytes.len() >= 32 && bytes[0..4] == [0xCF, 0xFA, 0xED, 0xFE]
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let s = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("Truncated u32 at offset {}", off))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn extract_macho64_export_symbols(name: &str, bytes: &[u8]) -> Result<Vec<String>, String> {
    let ncmds = read_u32_le(bytes, 16)? as usize;
    let sizeofcmds = read_u32_le(bytes, 20)? as usize;
    if 32 + sizeofcmds > bytes.len() {
        return Err(format!("Mach-O `{}` load commands out of bounds", name));
    }

    let mut syms = Vec::new();
    let mut seen = HashSet::new();
    let mut cur = 32usize;

    for _ in 0..ncmds {
        if cur + 8 > bytes.len() {
            return Err(format!("Mach-O `{}` truncated load command", name));
        }
        let cmd = read_u32_le(bytes, cur)?;
        let cmdsize = read_u32_le(bytes, cur + 4)? as usize;
        if cmdsize < 8 || cur + cmdsize > bytes.len() {
            return Err(format!("Mach-O `{}` invalid load command size", name));
        }
        // LC_SYMTAB = 0x2
        if cmd == 0x2 && cmdsize >= 24 {
            let symoff = read_u32_le(bytes, cur + 8)? as usize;
            let nsyms = read_u32_le(bytes, cur + 12)? as usize;
            let stroff = read_u32_le(bytes, cur + 16)? as usize;
            let strsize = read_u32_le(bytes, cur + 20)? as usize;
            let sym_end = symoff
                .checked_add(nsyms * 16)
                .ok_or_else(|| "Mach-O symtab overflow".to_string())?;
            let str_end = stroff
                .checked_add(strsize)
                .ok_or_else(|| "Mach-O strtab overflow".to_string())?;
            if sym_end > bytes.len() || str_end > bytes.len() {
                return Err(format!("Mach-O `{}` symtab/strtab out of bounds", name));
            }
            let strtab = &bytes[stroff..str_end];
            for i in 0..nsyms {
                let n_off = symoff + i * 16;
                let n_strx = read_u32_le(bytes, n_off)? as usize;
                let n_type = bytes[n_off + 4];
                let is_ext = (n_type & 0x01) != 0;
                let sym_kind = n_type & 0x0E;
                let is_stab = (n_type & 0xE0) != 0;
                if !is_stab && is_ext && sym_kind != 0 && n_strx < strtab.len() {
                    let tail = &strtab[n_strx..];
                    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                    let sym_name = String::from_utf8_lossy(&tail[..end]).into_owned();
                    if !sym_name.is_empty() && seen.insert(sym_name.clone()) {
                        syms.push(sym_name);
                    }
                }
            }
        }
        cur += cmdsize;
    }

    Ok(syms)
}

fn extract_object_export_symbols(name: &str, bytes: &[u8]) -> Result<Vec<String>, String> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.starts_with(b"\x7FELF") || is_coff_object(bytes) {
        let obj = parse_ext_object(name, bytes)?;
        let mut syms = Vec::new();
        let mut seen = HashSet::new();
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
                && seen.insert(sym.name.clone())
            {
                syms.push(sym.name);
            }
        }
        return Ok(syms);
    }
    if is_macho64_object(bytes) {
        return extract_macho64_export_symbols(name, bytes);
    }
    Err(format!(
        "Unsupported native object format for `.rlib` member `{}`",
        name
    ))
}

fn format_ar_header(field_name: &str, payload_len: usize) -> Result<[u8; AR_HEADER_LEN], String> {
    if field_name.len() > 16 {
        return Err(format!("AR header field name `{}` exceeds 16 bytes", field_name));
    }
    let size_str = payload_len.to_string();
    if size_str.len() > 10 {
        return Err(format!("AR member size {} exceeds 10 digits", payload_len));
    }
    let mut hdr = [b' '; AR_HEADER_LEN];
    hdr[..field_name.len()].copy_from_slice(field_name.as_bytes());
    // Standard deterministic timestamps/ownership for reproducible builds: mtime=0, uid=0, gid=0, mode=100644
    hdr[16] = b'0';
    hdr[28] = b'0';
    hdr[34] = b'0';
    hdr[40..46].copy_from_slice(b"100644");
    hdr[48..48 + size_str.len()].copy_from_slice(size_str.as_bytes());
    hdr[58..60].copy_from_slice(b"`\n");
    Ok(hdr)
}

fn push_ar_member(out: &mut Vec<u8>, field_name: &str, payload: &[u8]) -> Result<usize, String> {
    let hdr_off = out.len();
    let hdr = format_ar_header(field_name, payload.len())?;
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(b'\n');
    }
    Ok(hdr_off)
}

fn infer_default_obj_name(crate_name: &str, svh: u64, obj_bytes: &[u8]) -> String {
    let target = if is_coff_object(obj_bytes) {
        TargetTriple::X86_64Windows
    } else {
        TargetTriple::X86_64Linux
    };
    default_rlib_object_name(crate_name, svh, target)
}

struct PendingMember<'a> {
    name: String,
    payload: &'a [u8],
    symbols: Vec<String>,
}

/// Packages `lib.rmeta` and native object files into a GNU/SVR4 `!<arch>\n` `.rlib` archive.
///
/// Emits a big-endian `/` symbol directory, optional `//` long-name table (`> 15` chars),
/// `lib.rmeta`, the primary object (`<crate>_<svh8>.o`/`.obj`), and any `extra_static_objects`.
pub fn pack_rlib_archive(
    crate_name: &str,
    svh: u64,
    rmeta_bytes: &[u8],
    obj_name: &str,
    obj_bytes: &[u8],
    extra_static_objects: &[(String, Vec<u8>)],
) -> Result<Vec<u8>, String> {
    let _hdr = RmetaHeader::decode(rmeta_bytes)?;

    let mut pending = Vec::with_capacity(2 + extra_static_objects.len());
    pending.push(PendingMember {
        name: RMETA_MEMBER_NAME.to_string(),
        payload: rmeta_bytes,
        symbols: Vec::new(),
    });

    if !obj_bytes.is_empty() {
        let resolved_name = if obj_name.trim().is_empty() {
            infer_default_obj_name(crate_name, svh, obj_bytes)
        } else {
            obj_name.to_string()
        };
        if matches!(resolved_name.as_str(), "/" | "//" | RMETA_MEMBER_NAME) {
            return Err(format!("Reserved .rlib member name `{}`", resolved_name));
        }
        let symbols = extract_object_export_symbols(&resolved_name, obj_bytes)?;
        pending.push(PendingMember {
            name: resolved_name,
            payload: obj_bytes,
            symbols,
        });
    }

    for (extra_name, extra_bytes) in extra_static_objects {
        if extra_name.is_empty() || matches!(extra_name.as_str(), "/" | "//" | RMETA_MEMBER_NAME) {
            return Err(format!("Invalid extra static object name `{}`", extra_name));
        }
        let symbols = extract_object_export_symbols(extra_name, extra_bytes)?;
        pending.push(PendingMember {
            name: extra_name.clone(),
            payload: extra_bytes,
            symbols,
        });
    }

    // Build GNU `//` long filename table and assign AR header names.
    let mut longnames = Vec::new();
    let mut field_names = Vec::with_capacity(pending.len());
    for member in &pending {
        if member.name.len() > AR_MAX_SHORT_NAME {
            let off = longnames.len();
            longnames.extend_from_slice(member.name.as_bytes());
            longnames.extend_from_slice(b"/\n");
            field_names.push(format!("/{}", off));
        } else {
            field_names.push(format!("{}/", member.name));
        }
    }

    // Precompute `/` symbol table byte length to place members at exact final offsets.
    let mut sym_count = 0usize;
    let mut strtab_bytes = 0usize;
    for member in &pending {
        for sym in &member.symbols {
            sym_count += 1;
            strtab_bytes += sym.len() + 1;
        }
    }
    let symtab_len = 4 + sym_count * 4 + strtab_bytes;
    let symtab_padded = symtab_len + (symtab_len & 1);

    let mut out = Vec::with_capacity(
        AR_MAGIC.len()
            + AR_HEADER_LEN
            + symtab_padded
            + if longnames.is_empty() {
                0
            } else {
                AR_HEADER_LEN + longnames.len() + (longnames.len() & 1)
            }
            + pending
                .iter()
                .map(|m| AR_HEADER_LEN + m.payload.len() + 1)
                .sum::<usize>(),
    );
    out.extend_from_slice(AR_MAGIC);

    let symtab_hdr_off = out.len();
    out.resize(symtab_hdr_off + AR_HEADER_LEN + symtab_padded, 0);

    if !longnames.is_empty() {
        push_ar_member(&mut out, "//", &longnames)?;
    }

    let mut member_hdr_offsets = Vec::with_capacity(pending.len());
    for (idx, member) in pending.iter().enumerate() {
        let off = push_ar_member(&mut out, &field_names[idx], member.payload)?;
        let off_u32 = u32::try_from(off)
            .map_err(|_| "Archive member offset exceeded 32-bit GNU AR limit".to_string())?;
        member_hdr_offsets.push(off_u32);
    }

    // Populate `/` big-endian symbol directory in-place.
    let mut symtab = Vec::with_capacity(symtab_len);
    let sym_count_u32 = u32::try_from(sym_count)
        .map_err(|_| "Archive symbol count exceeded 32-bit GNU AR limit".to_string())?;
    symtab.extend_from_slice(&sym_count_u32.to_be_bytes());
    for (m_idx, member) in pending.iter().enumerate() {
        let off_be = member_hdr_offsets[m_idx].to_be_bytes();
        for _ in &member.symbols {
            symtab.extend_from_slice(&off_be);
        }
    }
    for member in &pending {
        for sym in &member.symbols {
            symtab.extend_from_slice(sym.as_bytes());
            symtab.push(0);
        }
    }

    let symtab_hdr = format_ar_header("/", symtab.len())?;
    out[symtab_hdr_off..symtab_hdr_off + AR_HEADER_LEN].copy_from_slice(&symtab_hdr);
    out[symtab_hdr_off + AR_HEADER_LEN..symtab_hdr_off + AR_HEADER_LEN + symtab.len()]
        .copy_from_slice(&symtab);
    if symtab.len() % 2 == 1 {
        out[symtab_hdr_off + AR_HEADER_LEN + symtab.len()] = b'\n';
    }

    Ok(out)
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

/// Unpacks a `.rlib` (`!<arch>\n`) archive into decoded `lib.rmeta` metadata and native objects.
///
/// Validates archive structure directly through `crate::link::ext::ar::ArArchive::parse` so
/// `.rlib` files produced by [`pack_rlib_archive`] are guaranteed linkable via `StaticLinker`.
pub fn unpack_rlib_archive(raw: &[u8]) -> Result<RlibContents, String> {
    let _validated = ArArchive::parse("crate.rlib", raw)?;

    let mut pos = AR_MAGIC.len();
    let mut longnames: &[u8] = &[];
    let mut raw_members: Vec<(String, &[u8])> = Vec::new();

    while pos + AR_HEADER_LEN <= raw.len() {
        let hdr = &raw[pos..pos + AR_HEADER_LEN];
        if &hdr[58..60] != b"`\n" {
            return Err(format!("Invalid AR member header magic at offset {}", pos));
        }
        let size_str = std::str::from_utf8(&hdr[48..58])
            .map_err(|_| "Invalid UTF-8 in AR member size".to_string())?
            .trim();
        let member_size: usize = size_str
            .parse()
            .map_err(|_| format!("Invalid AR member size `{}` at {}", size_str, pos))?;
        let payload_start = pos + AR_HEADER_LEN;
        let payload_end = payload_start
            .checked_add(member_size)
            .ok_or_else(|| "AR member size overflow".to_string())?;
        if payload_end > raw.len() {
            return Err("AR member payload exceeds archive bounds".to_string());
        }

        let raw_name = std::str::from_utf8(&hdr[0..16]).unwrap_or("").trim_end();
        let mut obj_start = payload_start;
        let mut decoded_name = raw_name.to_string();

        if let Some(bsd_len_str) = raw_name.strip_prefix("#1/") {
            let name_len: usize = bsd_len_str
                .trim()
                .parse()
                .map_err(|_| format!("Invalid BSD #1/ name length `{}`", raw_name))?;
            if payload_start + name_len > payload_end {
                return Err("BSD #1/ extended name exceeds member payload".to_string());
            }
            let slice = &raw[payload_start..payload_start + name_len];
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            decoded_name = String::from_utf8_lossy(&slice[..end]).into_owned();
            obj_start += name_len;
        } else if raw_name == "//" {
            longnames = &raw[payload_start..payload_end];
            decoded_name = "//".to_string();
        }

        raw_members.push((decoded_name, &raw[obj_start..payload_end]));
        pos = payload_end + (member_size & 1);
    }

    let mut rmeta_bytes: Option<Vec<u8>> = None;
    let mut objects = Vec::new();

    for (raw_name, payload) in raw_members {
        let final_name = if raw_name == "/" || raw_name == "/SYM64/" || raw_name == "//" {
            raw_name
        } else if let Some(off_str) = raw_name.strip_prefix('/') {
            if let Ok(off) = off_str.trim_end_matches('/').parse::<usize>() {
                read_gnu_long_name(longnames, off)
            } else {
                raw_name
            }
        } else {
            raw_name.trim_end_matches('/').to_string()
        };

        if matches!(
            final_name.as_str(),
            "/" | "/SYM64/" | "//" | "__.SYMDEF" | "__.SYMDEF SORTED" | "__.SYMDEF_64" | "__.SYMDEF_64 SORTED"
        ) {
            continue;
        }

        if final_name == RMETA_MEMBER_NAME || (rmeta_bytes.is_none() && final_name.ends_with(".rmeta"))
        {
            rmeta_bytes = Some(payload.to_vec());
        } else {
            objects.push(RlibObjectMember {
                name: final_name,
                bytes: payload.to_vec(),
            });
        }
    }

    let rmeta_bytes = rmeta_bytes
        .ok_or_else(|| "Archive is not a valid .rlib: missing `lib.rmeta` member".to_string())?;
    let metadata = decode_rmeta_artifact(&rmeta_bytes)?;
    Ok(RlibContents {
        metadata,
        rmeta_bytes,
        objects,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ext_meta::CrateType;
    use crate::core::pod_ast::{AstTable, FunctionDef};
    use crate::core::rmeta::mangle_crate_pub_symbol;
    use crate::core::{OptLevel, Span, TypeId};
    use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
    use crate::link::ext::{ExtInput, ExtLinkOptions};
    use crate::link::StaticLinker;
    use crate::mir::regalloc::RegAllocPlan;
    use crate::service::rmeta::{
        compute_input_svh, encode_rmeta_artifact, RmetaBuildInput, EDITION_2021,
    };
    use std::collections::BTreeSet;

    fn build_minimal_elf64_ret_obj(sym_name: &str, ret_val: u8) -> Vec<u8> {
        let code = vec![0xB8, ret_val, 0, 0, 0, 0xC3]; // mov eax, ret_val; ret
        let mut strtab = vec![0u8];
        let sym_name_off = strtab.len() as u32;
        strtab.extend_from_slice(sym_name.as_bytes());
        strtab.push(0);

        let mut symtab = Vec::new();
        symtab.extend_from_slice(&[0u8; 24]); // STN_UNDEF
        symtab.extend_from_slice(&sym_name_off.to_le_bytes());
        symtab.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
        symtab.push(0);
        symtab.extend_from_slice(&1u16.to_le_bytes()); // section 1 (.text)
        symtab.extend_from_slice(&0u64.to_le_bytes());
        symtab.extend_from_slice(&(code.len() as u64).to_le_bytes());

        let shstrtab = b"\0.text\0.symtab\0.strtab\0.shstrtab\0".to_vec();
        // Section offsets after 64B ELF header
        let text_off = 64u64;
        let symtab_off = text_off + 8; // align to 8
        let strtab_off = symtab_off + symtab.len() as u64;
        let shstr_off = strtab_off + strtab.len() as u64;
        let shdr_off = (shstr_off + shstrtab.len() as u64 + 7) & !7;

        let mut out = vec![0u8; shdr_off as usize + 5 * 64];
        out[0..4].copy_from_slice(b"\x7FELF");
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&shdr_off.to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&5u16.to_le_bytes());
        out[62..64].copy_from_slice(&4u16.to_le_bytes());

        out[text_off as usize..text_off as usize + code.len()].copy_from_slice(&code);
        out[symtab_off as usize..symtab_off as usize + symtab.len()].copy_from_slice(&symtab);
        out[strtab_off as usize..strtab_off as usize + strtab.len()].copy_from_slice(&strtab);
        out[shstr_off as usize..shstr_off as usize + shstrtab.len()].copy_from_slice(&shstrtab);

        let write_shdr = |buf: &mut [u8],
                          idx: usize,
                          sh_name: u32,
                          sh_type: u32,
                          sh_flags: u64,
                          sh_off: u64,
                          sh_size: u64,
                          sh_link: u32,
                          sh_info: u32,
                          sh_entsize: u64| {
            let b = shdr_off as usize + idx * 64;
            buf[b..b + 4].copy_from_slice(&sh_name.to_le_bytes());
            buf[b + 4..b + 8].copy_from_slice(&sh_type.to_le_bytes());
            buf[b + 8..b + 16].copy_from_slice(&sh_flags.to_le_bytes());
            buf[b + 24..b + 32].copy_from_slice(&sh_off.to_le_bytes());
            buf[b + 32..b + 40].copy_from_slice(&sh_size.to_le_bytes());
            buf[b + 40..b + 44].copy_from_slice(&sh_link.to_le_bytes());
            buf[b + 44..b + 48].copy_from_slice(&sh_info.to_le_bytes());
            buf[b + 48..b + 56].copy_from_slice(&8u64.to_le_bytes());
            buf[b + 56..b + 64].copy_from_slice(&sh_entsize.to_le_bytes());
        };
        write_shdr(&mut out, 1, 1, 1, 0x6, text_off, code.len() as u64, 0, 0, 0);
        write_shdr(&mut out, 2, 7, 2, 0, symtab_off, symtab.len() as u64, 3, 1, 24);
        write_shdr(&mut out, 3, 15, 3, 0, strtab_off, strtab.len() as u64, 0, 0, 0);
        write_shdr(&mut out, 4, 23, 3, 0, shstr_off, shstrtab.len() as u64, 0, 0, 0);
        out
    }

    fn build_minimal_coff_ret_obj(sym_name: &str, ret_val: u8) -> Vec<u8> {
        let code = vec![0xB8, ret_val, 0, 0, 0, 0xC3];
        let mut strtab = vec![0u8; 4];
        let mut name8 = [0u8; 8];
        if sym_name.len() <= 8 {
            name8[..sym_name.len()].copy_from_slice(sym_name.as_bytes());
        } else {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(sym_name.as_bytes());
            strtab.push(0);
            name8[4..8].copy_from_slice(&off.to_le_bytes());
        }
        let strtab_len = strtab.len() as u32;
        strtab[0..4].copy_from_slice(&strtab_len.to_le_bytes());

        let text_off = 20u32 + 40u32;
        let symtab_off = text_off + code.len() as u32;
        let mut out = vec![0u8; symtab_off as usize + 18 + strtab.len()];
        // COFF Header
        out[0..2].copy_from_slice(&0x8664u16.to_le_bytes()); // IMAGE_FILE_MACHINE_AMD64
        out[2..4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        out[8..12].copy_from_slice(&symtab_off.to_le_bytes());
        out[12..16].copy_from_slice(&1u32.to_le_bytes()); // NumberOfSymbols

        // .text Section Header
        out[20..25].copy_from_slice(b".text");
        out[20 + 16..20 + 20].copy_from_slice(&(code.len() as u32).to_le_bytes());
        out[20 + 20..20 + 24].copy_from_slice(&text_off.to_le_bytes());
        out[20 + 36..20 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

        // .text data
        out[text_off as usize..text_off as usize + code.len()].copy_from_slice(&code);

        // COFF Symbol (18B)
        let sb = symtab_off as usize;
        out[sb..sb + 8].copy_from_slice(&name8);
        out[sb + 12..sb + 14].copy_from_slice(&1i16.to_le_bytes()); // Section 1
        out[sb + 14..sb + 16].copy_from_slice(&0x20u16.to_le_bytes()); // DT_FUNC
        out[sb + 16] = 2; // IMAGE_SYM_CLASS_EXTERNAL
        out[sb + 18..sb + 18 + strtab.len()].copy_from_slice(&strtab);
        out
    }

    #[test]
    fn rlib_pack_unpack_roundtrip_with_long_names_and_static_linker() {
        let mut ast = AstTable::default();
        let fn_sym = ast.symbols.intern("compute_magic");
        ast.functions.push(FunctionDef {
            name: fn_sym,
            name_span: Span::new(0, 13),
            params: vec![],
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: 0,
            stmt_len: 0,
            span: Span::new(0, 20),
        });

        let input = RmetaBuildInput {
            ast: &ast,
            crate_name: "super_long_crate_name",
            target: TargetTriple::X86_64Linux,
            edition: EDITION_2021,
            metadata_flag: None,
            crate_type: CrateType::Rlib,
            deps: &[],
            macro_rules: &[],
            exported_symbols: &[],
        };
        let svh = compute_input_svh(&input);
        let rmeta_bytes = encode_rmeta_artifact(&input);
        let mangled = mangle_crate_pub_symbol(svh, "super_long_crate_name", "", "compute_magic");

        let primary_obj_name =
            default_rlib_object_name("super_long_crate_name", svh, TargetTriple::X86_64Linux);
        assert!(primary_obj_name.len() > 15);
        let primary_obj = build_minimal_elf64_ret_obj(&mangled, 77);
        let extra_obj = build_minimal_elf64_ret_obj("extra_c_helper", 12);

        let rlib = pack_rlib_archive(
            "super_long_crate_name",
            svh,
            &rmeta_bytes,
            &primary_obj_name,
            &primary_obj,
            &[("extra_c_helper_object.o".to_string(), extra_obj.clone())],
        )
        .expect("pack rlib");

        // Verify ArArchive::parse compatibility and lazy extraction for StaticLinker.
        let parsed = ArArchive::parse("libsuper_long_crate_name.rlib", &rlib).expect("ArArchive parse");
        assert_eq!(parsed.member_count(), 3);
        let mut defined = HashSet::new();
        let mut undefined = BTreeSet::from([mangled.clone()]);
        let extracted = parsed
            .extract_needed_members(&mut defined, &mut undefined)
            .expect("extract needed");
        assert_eq!(extracted.len(), 1);
        assert!(defined.contains(&mangled));
        assert!(undefined.is_empty());

        // Verify full unpack_rlib_archive extraction.
        let contents = unpack_rlib_archive(&rlib).expect("unpack rlib");
        assert_eq!(contents.metadata.crate_name, "super_long_crate_name");
        assert_eq!(contents.metadata.header.crate_svh, svh);
        assert_eq!(contents.objects.len(), 2);
        assert_eq!(contents.objects[0].name, primary_obj_name);
        assert_eq!(contents.objects[1].name, "extra_c_helper_object.o");

        // Link end-to-end through StaticLinker using ExtInput::ArchiveBytes.
        let main_obj = ObjectCode {
            symbol_name: "main".into(),
            code: vec![0xE8, 0, 0, 0, 0, 0xC3],
            relocs: vec![CodeReloc {
                call_offset: 0,
                target: RelocTarget::UserFn(mangled.clone()),
                addr_load_offset: None,
                aux_addr_load_offset: None,
            }],
            strings: Vec::new(),
            regalloc: RegAllocPlan::default(),
            data_sections: Vec::new(),
            ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
        };
        let linked = StaticLinker::link_standalone_objects_with_ext(
            &[main_obj],
            &[],
            0,
            TargetTriple::X86_64Linux,
            OptLevel::O0,
            &ExtLinkOptions {
                inputs: vec![ExtInput::ArchiveBytes {
                    name: "libsuper_long_crate_name.rlib".into(),
                    bytes: rlib,
                }],
                ..Default::default()
            },
        )
        .expect("StaticLinker links against .rlib");
        assert!(linked.symbol_offsets.contains_key(&mangled));
        assert!(!linked.symbol_offsets.contains_key("extra_c_helper"));
    }

    #[test]
    fn rlib_supports_windows_coff_obj_and_empty_obj_metadata_only() {
        let ast = AstTable::default();
        let input = RmetaBuildInput::new(&ast, "win_dep", TargetTriple::X86_64Windows);
        let svh = compute_input_svh(&input);
        let rmeta_bytes = encode_rmeta_artifact(&input);
        let coff_obj = build_minimal_coff_ret_obj("_R12345678_win_dep_hi", 55);
        let coff_name = default_rlib_object_name("win_dep", svh, TargetTriple::X86_64Windows);
        assert!(coff_name.ends_with(".obj"));

        let rlib_win =
            pack_rlib_archive("win_dep", svh, &rmeta_bytes, "", &coff_obj, &[]).expect("win rlib");
        let parsed_win = ArArchive::parse("win_dep.rlib", &rlib_win).expect("parse win rlib");
        assert_eq!(parsed_win.member_count(), 2);
        let unpacked_win = unpack_rlib_archive(&rlib_win).expect("unpack win rlib");
        assert_eq!(unpacked_win.objects.len(), 1);
        assert_eq!(unpacked_win.objects[0].name, coff_name);

        // Metadata-only (header/generic-only) .rlib with empty obj_bytes.
        let rlib_meta_only =
            pack_rlib_archive("win_dep", svh, &rmeta_bytes, "", &[], &[]).expect("meta-only rlib");
        let parsed_meta = ArArchive::parse("meta_only.rlib", &rlib_meta_only).unwrap();
        assert_eq!(parsed_meta.member_count(), 1);
        let unpacked_meta = unpack_rlib_archive(&rlib_meta_only).unwrap();
        assert!(unpacked_meta.objects.is_empty());
        assert_eq!(unpacked_meta.metadata.crate_name, "win_dep");
    }
}
