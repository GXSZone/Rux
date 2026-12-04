//! `proc-macro` C-ABI wrapper synthesis and native shared-library export discovery
//! for `RUSTC=rux` Cargo multi-crate builds.

use rux::core::cold_meta::ProcMacroKind;
use rux::core::rmeta::ExportedMacroRule;
use rux::syntax::macro_exp::proc_bridge::ProcMacroEntry;
use rux::syntax::{SwarLexer, TokenKind};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

const PM_FN_PREFIX: &str = "__rux_pm_str_fn_";
const PM_DERIVE_PREFIX: &str = "__rux_pm_str_derive_";
const PM_ATTR_PREFIX: &str = "__rux_pm_str_attr_";

struct ParsedProcMacroStub {
    kind: ProcMacroKind,
    macro_name: String,
    fn_name: String,
}

fn scan_rust_abi_proc_macros(source: &str) -> Vec<ParsedProcMacroStub> {
    let tokens = SwarLexer::tokenize(source);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].kind != TokenKind::Hash || tokens.get(i + 1).map(|t| t.kind) != Some(TokenKind::LBracket) {
            i += 1;
            continue;
        }
        let mut kind = None;
        let mut derive_name = None;
        let mut j = i + 2;
        while j < tokens.len() && tokens[j].kind != TokenKind::RBracket {
            if tokens[j].kind == TokenKind::Ident {
                match tokens[j].lexeme(source) {
                    "proc_macro" => kind = Some(ProcMacroKind::Function),
                    "proc_macro_attribute" => kind = Some(ProcMacroKind::Attribute),
                    "proc_macro_derive" => {
                        kind = Some(ProcMacroKind::Derive);
                        if tokens.get(j + 1).map(|t| t.kind) == Some(TokenKind::LParen)
                            && tokens.get(j + 2).map(|t| t.kind) == Some(TokenKind::Ident)
                        {
                            derive_name = Some(tokens[j + 2].lexeme(source).to_string());
                        }
                    }
                    _ => {}
                }
            }
            j += 1;
        }
        let Some(pm_kind) = kind else {
            i += 1;
            continue;
        };
        let mut k = j + 1;
        let mut is_extern_c = false;
        while k < tokens.len() && tokens[k].kind != TokenKind::KwFn {
            if tokens[k].kind == TokenKind::Ident && tokens[k].lexeme(source) == "extern" {
                is_extern_c = true;
            }
            if tokens[k].kind == TokenKind::LBrace || tokens[k].kind == TokenKind::Semi {
                break;
            }
            k += 1;
        }
        if !is_extern_c
            && tokens.get(k).map(|t| t.kind) == Some(TokenKind::KwFn)
            && tokens.get(k + 1).map(|t| t.kind) == Some(TokenKind::Ident)
        {
            let fn_name = tokens[k + 1].lexeme(source).to_string();
            let macro_name = match pm_kind {
                ProcMacroKind::Derive => derive_name.unwrap_or_else(|| fn_name.clone()),
                _ => fn_name.clone(),
            };
            out.push(ParsedProcMacroStub {
                kind: pm_kind,
                macro_name,
                fn_name,
            });
        }
        i = k.max(i + 1);
    }
    out
}

/// Appends C-ABI `RuxProcDispatchFn` UTF-8 entrypoints for Rust-ABI `#[proc_macro*]`
/// functions when compiling a `--crate-type proc-macro` crate.
pub(super) fn augment_proc_macro_source(source: &str) -> String {
    let stubs = scan_rust_abi_proc_macros(source);
    if stubs.is_empty() {
        return source.to_string();
    }
    let mut out = String::from(source);
    out.push('\n');
    for stub in stubs {
        let sym_name = match stub.kind {
            ProcMacroKind::Function => format!("{}{}", PM_FN_PREFIX, stub.macro_name),
            ProcMacroKind::Derive => format!("{}{}", PM_DERIVE_PREFIX, stub.macro_name),
            ProcMacroKind::Attribute => format!("{}{}", PM_ATTR_PREFIX, stub.macro_name),
        };
        let call_expr = if stub.kind == ProcMacroKind::Attribute {
            format!("{}(proc_macro::TokenStream::new(), input_ts)", stub.fn_name)
        } else {
            format!("{}(input_ts)", stub.fn_name)
        };
        out.push_str(&format!(
            "#[no_mangle]\n\
             pub unsafe extern \"C\" fn {sym}(\n\
                 in_ptr: *const u8,\n\
                 in_len: usize,\n\
                 out_ptr: *mut u8,\n\
                 out_cap: usize,\n\
                 out_len: *mut usize,\n\
             ) -> i32 {{\n\
                 let mut in_str: String = String::new();\n\
                 let mut i: usize = 0usize;\n\
                 while i < in_len {{\n\
                     let b: u8 = *in_ptr.byte_add(i);\n\
                     in_str.push_byte(b);\n\
                     i += 1usize;\n\
                 }}\n\
                 let input_ts: proc_macro::TokenStream = proc_macro::TokenStream {{ src: in_str }};\n\
                 let out_ts: proc_macro::TokenStream = {call};\n\
                 let out_s: String = out_ts.src;\n\
                 let need: usize = out_s.len();\n\
                 *out_len = need;\n\
                 if out_cap < need {{\n\
                     return 1;\n\
                 }}\n\
                 if need > 0usize {{\n\
                     core::ptr::copy_nonoverlapping(out_s.as_ptr(), out_ptr, need);\n\
                 }}\n\
                 0\n\
             }}\n",
            sym = sym_name,
            call = call_expr,
        ));
    }
    out
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_cstr_at(b: &[u8], off: usize) -> Option<String> {
    let tail = b.get(off..)?;
    let nul = tail.iter().position(|&c| c == 0)?;
    std::str::from_utf8(&tail[..nul]).ok().map(str::to_string)
}

fn pe_rva_to_offset(bytes: &[u8], sec_off: usize, num_secs: usize, rva: u32) -> Option<usize> {
    for i in 0..num_secs {
        let sh = sec_off + i * 40;
        let vsize = read_u32_le(bytes, sh + 8)?;
        let vaddr = read_u32_le(bytes, sh + 12)?;
        let rsize = read_u32_le(bytes, sh + 16)?;
        let rptr = read_u32_le(bytes, sh + 20)?;
        let span = vsize.max(rsize);
        if rva >= vaddr && rva < vaddr.saturating_add(span) {
            return Some((rptr as usize) + ((rva - vaddr) as usize));
        }
    }
    None
}

fn collect_pe_export_names(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return out;
    }
    let Some(pe_off) = read_u32_le(bytes, 0x3C).map(|v| v as usize) else {
        return out;
    };
    if bytes.get(pe_off..pe_off + 4) != Some(b"PE\0\0") {
        return out;
    }
    let coff = pe_off + 4;
    let Some(num_secs) = read_u16_le(bytes, coff + 2).map(usize::from) else {
        return out;
    };
    let Some(opt_size) = read_u16_le(bytes, coff + 16).map(usize::from) else {
        return out;
    };
    let opt = coff + 20;
    let sec_off = opt + opt_size;
    if read_u16_le(bytes, opt) != Some(0x020B) {
        return out;
    }
    let Some(exp_rva) = read_u32_le(bytes, opt + 112) else {
        return out;
    };
    let Some(exp_size) = read_u32_le(bytes, opt + 116) else {
        return out;
    };
    if exp_rva == 0 || exp_size == 0 {
        return out;
    }
    let Some(exp_off) = pe_rva_to_offset(bytes, sec_off, num_secs, exp_rva) else {
        return out;
    };
    let Some(num_names) = read_u32_le(bytes, exp_off + 24).map(|v| v as usize) else {
        return out;
    };
    let Some(names_rva) = read_u32_le(bytes, exp_off + 32) else {
        return out;
    };
    let Some(names_off) = pe_rva_to_offset(bytes, sec_off, num_secs, names_rva) else {
        return out;
    };
    for i in 0..num_names {
        let Some(name_rva) = read_u32_le(bytes, names_off + i * 4) else {
            break;
        };
        if let Some(noff) = pe_rva_to_offset(bytes, sec_off, num_secs, name_rva) {
            if let Some(name) = read_cstr_at(bytes, noff) {
                out.push(name);
            }
        }
    }
    out
}

fn collect_elf_dynsym_names(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    if bytes.len() < 64 || &bytes[0..4] != b"\x7FELF" || bytes[4] != 2 {
        return out;
    }
    let shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap_or([0; 8])) as usize;
    let shentsize = read_u16_le(bytes, 58).unwrap_or(0) as usize;
    let shnum = read_u16_le(bytes, 60).unwrap_or(0) as usize;
    if shoff == 0 || shentsize < 64 {
        return out;
    }
    for i in 0..shnum {
        let sh = shoff + i * shentsize;
        if read_u32_le(bytes, sh + 4) != Some(11) {
            continue;
        }
        let sym_off = u64::from_le_bytes(bytes.get(sh + 24..sh + 32).unwrap_or(&[0; 8]).try_into().unwrap_or([0; 8])) as usize;
        let sym_sz = u64::from_le_bytes(bytes.get(sh + 32..sh + 40).unwrap_or(&[0; 8]).try_into().unwrap_or([0; 8])) as usize;
        let link = read_u32_le(bytes, sh + 40).unwrap_or(0) as usize;
        let entsize = u64::from_le_bytes(bytes.get(sh + 56..sh + 64).unwrap_or(&[0; 8]).try_into().unwrap_or([0; 8])) as usize;
        let str_sh = shoff + link * shentsize;
        let str_off = u64::from_le_bytes(bytes.get(str_sh + 24..str_sh + 32).unwrap_or(&[0; 8]).try_into().unwrap_or([0; 8])) as usize;
        if entsize < 24 || sym_off == 0 || str_off == 0 {
            continue;
        }
        let count = sym_sz / entsize;
        for j in 0..count {
            if let Some(st_name) = read_u32_le(bytes, sym_off + j * entsize) {
                if st_name != 0 {
                    if let Some(name) = read_cstr_at(bytes, str_off + st_name as usize) {
                        out.push(name);
                    }
                }
            }
        }
    }
    out
}

/// Discovers exported `__rux_pm_str_*` procedural macros from a compiled `.dll` / `.so` / `.dylib`.
pub(super) fn discover_dylib_proc_macros(path: &Path) -> Vec<ProcMacroEntry> {
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    let names = if bytes.starts_with(b"MZ") {
        collect_pe_export_names(&bytes)
    } else if bytes.starts_with(b"\x7FELF") {
        collect_elf_dynsym_names(&bytes)
    } else {
        Vec::new()
    };

    let mut entries = Vec::new();
    for raw in names {
        let sym = raw.strip_prefix('_').filter(|s| s.starts_with("__rux_pm_str_")).unwrap_or(&raw);
        let parsed = if let Some(m) = sym.strip_prefix(PM_FN_PREFIX) {
            Some((ProcMacroKind::Function, m))
        } else if let Some(m) = sym.strip_prefix(PM_DERIVE_PREFIX) {
            Some((ProcMacroKind::Derive, m))
        } else if let Some(m) = sym.strip_prefix(PM_ATTR_PREFIX) {
            Some((ProcMacroKind::Attribute, m))
        } else {
            None
        };
        if let Some((kind, macro_name)) = parsed {
            entries.push(ProcMacroEntry {
                kind,
                macro_name: macro_name.to_string(),
                fn_name: macro_name.to_string(),
                helper_attrs: Vec::new(),
                plugin_exe: Some(path.to_path_buf()),
                handler: None,
                fn_body: None,
            });
        }
    }
    entries
}

/// Strips `use <pm_crate>::...;` declarations for proc-macro dylib crates while preserving line numbers.
pub(super) fn mask_proc_macro_crate_uses(source: &str, pm_crates: &HashSet<String>) -> String {
    if pm_crates.is_empty() {
        return source.to_string();
    }
    let mut out = String::with_capacity(source.len());
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let rest = trimmed
            .strip_prefix("pub ")
            .map(str::trim_start)
            .unwrap_or(trimmed);
        let is_pm_use = rest
            .strip_prefix("use ")
            .and_then(|r| r.trim_start().split("::").next())
            .is_some_and(|head| pm_crates.contains(head.trim()));
        if is_pm_use {
            if line.ends_with('\n') {
                out.push('\n');
            }
        } else {
            out.push_str(line);
        }
    }
    out
}

/// Extracts `#[macro_export] macro_rules! <name> { ... }` raw definitions from `source`.
pub(super) fn extract_exported_macro_rules(source: &str) -> Vec<ExportedMacroRule> {
    let tokens = SwarLexer::tokenize(source);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].kind != TokenKind::Hash || tokens.get(i + 1).map(|t| t.kind) != Some(TokenKind::LBracket) {
            i += 1;
            continue;
        }
        let attr_start = tokens[i].span.start as usize;
        let mut j = i + 2;
        let mut has_export = false;
        while j < tokens.len() && tokens[j].kind != TokenKind::RBracket {
            if tokens[j].kind == TokenKind::Ident && tokens[j].lexeme(source) == "macro_export" {
                has_export = true;
            }
            j += 1;
        }
        let k = j + 1;
        if !has_export
            || j >= tokens.len()
            || tokens.get(k).map(|t| t.lexeme(source)) != Some("macro_rules")
            || tokens.get(k + 1).map(|t| t.kind) != Some(TokenKind::Bang)
            || tokens.get(k + 2).map(|t| t.kind) != Some(TokenKind::Ident)
        {
            i += 1;
            continue;
        }
        let macro_name = tokens[k + 2].lexeme(source).to_string();
        let Some(open_tok) = tokens.get(k + 3) else { break };
        let close_kind = match open_tok.kind {
            TokenKind::LBrace => TokenKind::RBrace,
            TokenKind::LParen => TokenKind::RParen,
            TokenKind::LBracket => TokenKind::RBracket,
            _ => {
                i = k + 3;
                continue;
            }
        };
        let (open_kind, mut depth, mut m) = (open_tok.kind, 1usize, k + 4);
        while m < tokens.len() && depth > 0 {
            if tokens[m].kind == open_kind {
                depth += 1;
            } else if tokens[m].kind == close_kind {
                depth -= 1;
            }
            m += 1;
        }
        if depth == 0 {
            let mut end_byte = tokens[m - 1].span.end as usize;
            if close_kind != TokenKind::RBrace && tokens.get(m).map(|t| t.kind) == Some(TokenKind::Semi) {
                end_byte = tokens[m].span.end as usize;
                m += 1;
            }
            if let Some(snippet) = source.get(attr_start..end_byte) {
                out.push(ExportedMacroRule { name: macro_name, raw_source: snippet.to_string() });
            }
        }
        i = m;
    }
    out
}
