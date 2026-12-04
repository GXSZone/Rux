//! `.rlib` (`!<arch>\n`) `lib.rmeta` extraction, `ExternCrateTable`, and path resolution.

use crate::core::cold_meta::{AstColdMeta, InlineHint, ProcMacroKind, ProcMacroMeta};
use crate::core::ext_meta::ExternAbi;
use crate::core::pod_ast::{FunctionDef, FunctionSignature, TraitImplDef};
use crate::core::pod_pool::PodPool;
use crate::core::rmeta::{
    decode_rmeta_blob, mangle_crate_pub_symbol, CrateMetadataBlob, ExportItemKind, RUXM01_MAGIC,
};
use crate::core::SymbolId;
use std::collections::HashMap;
use std::path::Path;

pub(super) const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
pub(super) const AR_HEADER_LEN: usize = 60;

/// Extracts the `lib.rmeta` (or `*.rmeta`) payload directly from an AR (`!<arch>\n`) `.rlib` archive.
pub fn extract_rmeta_from_rlib(rlib_bytes: &[u8]) -> Result<Vec<u8>, String> {
    if rlib_bytes.len() < AR_MAGIC.len() || &rlib_bytes[..8] != AR_MAGIC {
        return Err("Invalid `.rlib` AR magic header (`!<arch>\\n` expected)".to_string());
    }
    let mut longnames: &[u8] = &[];
    let mut pos = AR_MAGIC.len();
    while pos + AR_HEADER_LEN <= rlib_bytes.len() {
        let hdr = &rlib_bytes[pos..pos + AR_HEADER_LEN];
        if &hdr[58..60] != b"`\n" {
            return Err(format!("Invalid AR member header trailer at offset {}", pos));
        }
        let size_str = std::str::from_utf8(&hdr[48..58])
            .map_err(|_| "Invalid UTF-8 AR member size".to_string())?
            .trim();
        let member_size: usize = size_str
            .parse()
            .map_err(|_| format!("Invalid AR member size `{}` at {}", size_str, pos))?;
        let payload_start = pos + AR_HEADER_LEN;
        let payload_end = payload_start
            .checked_add(member_size)
            .ok_or_else(|| "AR member size overflow".to_string())?;
        if payload_end > rlib_bytes.len() {
            return Err("AR member payload extends beyond end of archive".to_string());
        }
        let raw_name = std::str::from_utf8(&hdr[0..16]).unwrap_or("").trim_end();
        let (decoded, data_start) = decode_ar_member_name(
            raw_name,
            rlib_bytes,
            payload_start,
            payload_end,
            &mut longnames,
        )?;
        let clean = decoded.trim_end_matches('/');
        if clean == "lib.rmeta" || clean.ends_with(".rmeta") {
            return Ok(rlib_bytes[data_start..payload_end].to_vec());
        }
        pos = payload_end + (member_size & 1);
    }
    Err("No `lib.rmeta` member found in `.rlib` archive".to_string())
}

fn decode_ar_member_name<'a>(
    raw_name: &str,
    archive: &'a [u8],
    payload_start: usize,
    payload_end: usize,
    longnames: &mut &'a [u8],
) -> Result<(String, usize), String> {
    if raw_name == "//" {
        *longnames = &archive[payload_start..payload_end];
        return Ok(("//".to_string(), payload_start));
    }
    if let Some(bsd_len) = raw_name.strip_prefix("#1/") {
        let len: usize = bsd_len
            .trim()
            .parse()
            .map_err(|_| format!("Invalid BSD AR extended name `{}`", raw_name))?;
        let end = payload_start
            .checked_add(len)
            .ok_or_else(|| "BSD AR name length overflow".to_string())?;
        if end > payload_end {
            return Err("BSD AR extended name exceeds member payload".to_string());
        }
        let slice = &archive[payload_start..end];
        let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        return Ok((String::from_utf8_lossy(&slice[..nul]).into_owned(), end));
    }
    if raw_name != "/" && raw_name != "/SYM64/" {
        if let Some(off_str) = raw_name.strip_prefix('/') {
            if let Ok(off) = off_str.trim_end_matches('/').parse::<usize>() {
                if off < longnames.len() {
                    let tail = &longnames[off..];
                    let end = tail
                        .iter()
                        .position(|&b| b == b'/' || b == b'\n' || b == 0)
                        .unwrap_or(tail.len());
                    return Ok((
                        String::from_utf8_lossy(&tail[..end]).into_owned(),
                        payload_start,
                    ));
                }
            }
        }
    }
    Ok((raw_name.to_string(), payload_start))
}

/// Decoded upstream crate metadata, AST POD pool, and cold pool keyed by `--extern` name.
#[derive(Debug, Clone)]
pub struct ExternCrateEntry {
    pub crate_name: String,
    pub svh: u64,
    pub blob: CrateMetadataBlob,
    pub pod: PodPool,
    pub cold: AstColdMeta,
}

impl ExternCrateEntry {
    /// Constructs an entry from an already-decoded [`CrateMetadataBlob`].
    pub fn from_blob(crate_name: &str, blob: CrateMetadataBlob) -> Result<Self, String> {
        let pod = if blob.ruxast_bytes.is_empty() {
            PodPool::default()
        } else {
            PodPool::decode_ruxast_full_snapshot(&blob.ruxast_bytes)?
        };
        let cold = if blob.cold_bytes.is_empty() {
            AstColdMeta::new()
        } else {
            AstColdMeta::decode_snapshot(&blob.cold_bytes)?
        };
        Ok(Self {
            crate_name: crate_name.to_string(),
            svh: blob.header.crate_svh,
            blob,
            pod,
            cold,
        })
    }
}

/// Table of `--extern crate_name=...` metadata blobs and decoded AST/cold snapshots.
#[derive(Debug, Default, Clone)]
pub struct ExternCrateTable {
    crates: HashMap<String, ExternCrateEntry>,
    order: Vec<String>,
}

impl ExternCrateTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an upstream crate from raw `.rmeta` (`RUXM01`) bytes.
    pub fn insert_rmeta_bytes(
        &mut self,
        crate_name: &str,
        raw: &[u8],
    ) -> Result<&ExternCrateEntry, String> {
        self.insert_blob(crate_name, decode_rmeta_blob(raw)?)
    }

    /// Registers an upstream crate by extracting `lib.rmeta` from `.rlib` (`!<arch>\n`) bytes.
    pub fn insert_rlib_bytes(
        &mut self,
        crate_name: &str,
        raw: &[u8],
    ) -> Result<&ExternCrateEntry, String> {
        let rmeta = extract_rmeta_from_rlib(raw)?;
        self.insert_rmeta_bytes(crate_name, &rmeta)
    }

    /// Registers an upstream crate from either `.rlib` or `.rmeta` bytes based on header magic.
    pub fn insert_auto_bytes(
        &mut self,
        crate_name: &str,
        raw: &[u8],
    ) -> Result<&ExternCrateEntry, String> {
        if raw.starts_with(AR_MAGIC) {
            self.insert_rlib_bytes(crate_name, raw)
        } else if raw.starts_with(&RUXM01_MAGIC) {
            self.insert_rmeta_bytes(crate_name, raw)
        } else {
            Err(format!(
                "Unrecognized extern artifact format for crate `{}`",
                crate_name
            ))
        }
    }

    /// Loads an `.rmeta` or `.rlib` artifact from disk and registers it under `crate_name`.
    pub fn insert_from_path(
        &mut self,
        crate_name: &str,
        path: &Path,
    ) -> Result<&ExternCrateEntry, String> {
        let bytes = std::fs::read(path).map_err(|e| {
            format!(
                "Failed to read extern crate `{}` at `{}`: {}",
                crate_name,
                path.display(),
                e
            )
        })?;
        self.insert_auto_bytes(crate_name, &bytes)
    }

    /// Parses a `--extern name=path` specification and registers the artifact.
    pub fn register_extern_spec(&mut self, spec: &str) -> Result<&ExternCrateEntry, String> {
        let (name, path) = spec.split_once('=').ok_or_else(|| {
            format!(
                "Invalid `--extern` specification `{}` (expected `name=path`)",
                spec
            )
        })?;
        let (name, path) = (name.trim(), path.trim());
        if name.is_empty() || path.is_empty() {
            return Err(format!("Empty crate name or path in `--extern {}`", spec));
        }
        self.insert_from_path(name, Path::new(path))
    }

    /// Inserts an already-decoded [`CrateMetadataBlob`] under `crate_name`.
    pub fn insert_blob(
        &mut self,
        crate_name: &str,
        blob: CrateMetadataBlob,
    ) -> Result<&ExternCrateEntry, String> {
        let entry = ExternCrateEntry::from_blob(crate_name, blob)?;
        if !self.crates.contains_key(crate_name) {
            self.order.push(crate_name.to_string());
        }
        self.crates.insert(crate_name.to_string(), entry);
        Ok(self.crates.get(crate_name).expect("inserted"))
    }

    #[inline]
    pub fn get(&self, crate_name: &str) -> Option<&ExternCrateEntry> {
        self.crates.get(crate_name)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ExternCrateEntry> {
        self.order.iter().filter_map(|k| self.crates.get(k))
    }

    pub fn blobs(&self) -> Vec<CrateMetadataBlob> {
        self.iter().map(|e| e.blob.clone()).collect()
    }
}

/// Kind of item resolved via [`resolve_extern_path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternItemKind {
    Function,
    Struct,
    Enum,
    Union,
    Trait,
    Const,
    MacroRules,
    ProcMacro,
}

/// Resolution result for a qualified cross-crate path such as `dep::foo` or `dep::Struct`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedExternItem {
    pub crate_name: String,
    pub item_path: String,
    pub kind: ExternItemKind,
    pub link_name: String,
    pub abi: ExternAbi,
    pub inline_hint: InlineHint,
    pub is_generic: bool,
    pub sig_hash: u64,
    pub proc_macro_kind: Option<ProcMacroKind>,
    pub macro_raw_source: Option<String>,
}

/// Staged upstream generic or `#[inline]` function template remapped into the downstream `AstTable`.
#[derive(Debug, Clone)]
pub struct StagedExternFnTemplate {
    pub crate_name: String,
    pub qual_name: String,
    pub upstream_fn_idx: usize,
    pub downstream_fn_idx: usize,
    pub def: FunctionDef,
    pub inline_hint: InlineHint,
    pub is_generic: bool,
}

/// Summary of items injected into a downstream `AstTable` by [`super::inject_extern_crate_items`].
#[derive(Debug, Default, Clone)]
pub struct InjectedExternState {
    pub extern_fn_sigs: HashMap<SymbolId, FunctionSignature>,
    pub staged_templates: Vec<StagedExternFnTemplate>,
    pub imported_trait_impls: Vec<(String, TraitImplDef)>,
    pub macro_rules_sources: Vec<(String, String, String)>,
    pub proc_macros: Vec<(String, ProcMacroMeta)>,
}

pub(super) fn qualify_extern_name(crate_name: &str, raw: &str) -> String {
    let prefix = format!("{}::", crate_name);
    if raw.starts_with(&prefix) {
        raw.to_string()
    } else {
        format!("{}{}", prefix, raw)
    }
}

pub(super) fn up_sym_str<'a>(blob: &'a CrateMetadataBlob, sym: SymbolId) -> &'a str {
    if sym == SymbolId::NONE {
        return "";
    }
    blob.symbols
        .get(sym.0 as usize)
        .map(String::as_str)
        .unwrap_or("")
}

fn matches_item_name(candidate: &str, crate_name: &str, sub_path: &str) -> bool {
    candidate == sub_path
        || candidate == qualify_extern_name(crate_name, sub_path)
        || candidate
            .rsplit_once("::")
            .is_some_and(|(_, t)| !sub_path.contains("::") && t == sub_path)
}

/// Resolves a qualified path like `dep::foo`, `dep::sub::bar`, or `dep::MyMacro` against `externs`.
pub fn resolve_extern_path(
    externs: &ExternCrateTable,
    path: &str,
) -> Option<ResolvedExternItem> {
    let (crate_name, sub_path) = path.split_once("::")?;
    let entry = externs.get(crate_name)?;
    let blob = &entry.blob;

    for exp in &blob.exports {
        let sym_name = up_sym_str(blob, exp.name_sym);
        if !matches_item_name(sym_name, crate_name, sub_path) {
            continue;
        }
        let kind = match exp.kind {
            ExportItemKind::Function => ExternItemKind::Function,
            ExportItemKind::Struct => ExternItemKind::Struct,
            ExportItemKind::Enum => ExternItemKind::Enum,
            ExportItemKind::Union => ExternItemKind::Union,
            ExportItemKind::Trait => ExternItemKind::Trait,
            ExportItemKind::Const | ExportItemKind::Static => ExternItemKind::Const,
            ExportItemKind::MacroRules => ExternItemKind::MacroRules,
            ExportItemKind::ProcMacro => ExternItemKind::ProcMacro,
            ExportItemKind::TraitImpl | ExportItemKind::ReExport => continue,
        };
        let proc_macro_kind = (kind == ExternItemKind::ProcMacro)
            .then(|| {
                entry
                    .cold
                    .pools()
                    .proc_macro_defs
                    .get(exp.item_idx as usize)
                    .map(|p| p.kind)
            })
            .flatten();
        let macro_raw_source = (kind == ExternItemKind::MacroRules)
            .then(|| {
                blob.macro_rules
                    .get(exp.item_idx as usize)
                    .map(|m| m.raw_source.clone())
            })
            .flatten();
        let link_name = if !exp.link_name.is_empty() {
            exp.link_name.clone()
        } else {
            mangle_crate_pub_symbol(blob.header.crate_svh, &blob.crate_name, "", sym_name)
        };
        return Some(ResolvedExternItem {
            crate_name: crate_name.to_string(),
            item_path: qualify_extern_name(crate_name, sym_name),
            kind,
            link_name,
            abi: exp.abi,
            inline_hint: exp.inline_hint,
            is_generic: exp.is_generic,
            sig_hash: exp.sig_hash,
            proc_macro_kind,
            macro_raw_source,
        });
    }

    if let Some(mr) = blob
        .macro_rules
        .iter()
        .find(|m| matches_item_name(&m.name, crate_name, sub_path))
    {
        return Some(ResolvedExternItem {
            crate_name: crate_name.to_string(),
            item_path: qualify_extern_name(crate_name, &mr.name),
            kind: ExternItemKind::MacroRules,
            link_name: String::new(),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: 0,
            proc_macro_kind: None,
            macro_raw_source: Some(mr.raw_source.clone()),
        });
    }

    for pm in entry.cold.pools().proc_macro_defs {
        let mname = up_sym_str(blob, pm.macro_name);
        if matches_item_name(mname, crate_name, sub_path) {
            return Some(ResolvedExternItem {
                crate_name: crate_name.to_string(),
                item_path: qualify_extern_name(crate_name, mname),
                kind: ExternItemKind::ProcMacro,
                link_name: mangle_crate_pub_symbol(
                    blob.header.crate_svh,
                    &blob.crate_name,
                    "",
                    up_sym_str(blob, pm.fn_name),
                ),
                abi: ExternAbi::Rust,
                inline_hint: InlineHint::None,
                is_generic: false,
                sig_hash: 0,
                proc_macro_kind: Some(pm.kind),
                macro_raw_source: None,
            });
        }
    }
    None
}
