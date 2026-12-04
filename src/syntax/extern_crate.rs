//! Cross-crate `--extern` metadata loading, pure-Rust `!<arch>\n` `.rlib` extraction,
//! path resolution, and AST/ColdMeta/macro injection for `rux::syntax`.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::syntax`.

use crate::core::cold_meta::{
    AsmOperand, AssocBindingSpec, AssocProjMeta, AssocTypeSpec, AstColdMeta, ColdReprTarget,
    Const64Kind, DynTraitSpec, FnColdAttr, FnPtrSig, FnTraitBoundsMeta, GenericParamSpec,
    ImplTraitBoundsMeta, InlineAsmSpec, InlineHint, ProcMacroKind, ProcMacroMeta, TraitBoundSpec,
    TraitDefExt, TraitExtEntry, TraitExtKey, TraitImplExt, TraitMethodSig, TupleMeta, UnionDef,
    WherePredicateSpec,
};
use crate::core::ext_meta::{ExternAbi, ExternFnDecl};
use crate::core::pod_ast::{
    AstTable, ConstDef, EnumDef, EnumVariantDef, ExprView, FunctionDef, FunctionSignature,
    ImportDecl, MatchArm, StmtView, StructDef, TraitDef, TraitImplDef,
};
use crate::core::pod_pool::PodPool;
use crate::core::rmeta::{
    decode_rmeta_blob, mangle_crate_pub_symbol, CrateExportEntry, CrateMetadataBlob,
    ExportItemKind, RUXM01_MAGIC,
};
use crate::core::{
    BorrowKind, ExprId, Span, StmtId, StructFieldDef, SymbolId, TypeId, TypeKind, FN_FLAG_EXPORTED,
    FN_FLAG_EXTERN,
};
use crate::syntax::macro_exp::proc_bridge::ProcMacroEntry;
use crate::syntax::macro_exp::tt::MacroError;
use crate::syntax::macro_exp::MacroExpander;
use crate::syntax::parser::state::ParseError;
use crate::syntax::PodParser;
use std::collections::{HashMap, HashSet};
use std::path::Path;

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const AR_HEADER_LEN: usize = 60;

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
        let end = payload_start.checked_add(len).ok_or_else(|| "BSD AR name length overflow".to_string())?;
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
                    let end = tail.iter().position(|&b| b == b'/' || b == b'\n' || b == 0).unwrap_or(tail.len());
                    return Ok((String::from_utf8_lossy(&tail[..end]).into_owned(), payload_start));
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
        Ok(Self { crate_name: crate_name.to_string(), svh: blob.header.crate_svh, blob, pod, cold })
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
    pub fn insert_rmeta_bytes(&mut self, crate_name: &str, raw: &[u8]) -> Result<&ExternCrateEntry, String> {
        self.insert_blob(crate_name, decode_rmeta_blob(raw)?)
    }

    /// Registers an upstream crate by extracting `lib.rmeta` from `.rlib` (`!<arch>\n`) bytes.
    pub fn insert_rlib_bytes(&mut self, crate_name: &str, raw: &[u8]) -> Result<&ExternCrateEntry, String> {
        let rmeta = extract_rmeta_from_rlib(raw)?;
        self.insert_rmeta_bytes(crate_name, &rmeta)
    }

    /// Registers an upstream crate from either `.rlib` or `.rmeta` bytes based on header magic.
    pub fn insert_auto_bytes(&mut self, crate_name: &str, raw: &[u8]) -> Result<&ExternCrateEntry, String> {
        if raw.starts_with(AR_MAGIC) {
            self.insert_rlib_bytes(crate_name, raw)
        } else if raw.starts_with(&RUXM01_MAGIC) {
            self.insert_rmeta_bytes(crate_name, raw)
        } else {
            Err(format!("Unrecognized extern artifact format for crate `{}`", crate_name))
        }
    }

    /// Loads an `.rmeta` or `.rlib` artifact from disk and registers it under `crate_name`.
    pub fn insert_from_path(&mut self, crate_name: &str, path: &Path) -> Result<&ExternCrateEntry, String> {
        let bytes = std::fs::read(path).map_err(|e| {
            format!("Failed to read extern crate `{}` at `{}`: {}", crate_name, path.display(), e)
        })?;
        self.insert_auto_bytes(crate_name, &bytes)
    }

    /// Parses a `--extern name=path` specification and registers the artifact.
    pub fn register_extern_spec(&mut self, spec: &str) -> Result<&ExternCrateEntry, String> {
        let (name, path) = spec.split_once('=').ok_or_else(|| {
            format!("Invalid `--extern` specification `{}` (expected `name=path`)", spec)
        })?;
        let (name, path) = (name.trim(), path.trim());
        if name.is_empty() || path.is_empty() {
            return Err(format!("Empty crate name or path in `--extern {}`", spec));
        }
        self.insert_from_path(name, Path::new(path))
    }

    /// Inserts an already-decoded [`CrateMetadataBlob`] under `crate_name`.
    pub fn insert_blob(&mut self, crate_name: &str, blob: CrateMetadataBlob) -> Result<&ExternCrateEntry, String> {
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

/// Summary of items injected into a downstream `AstTable` by [`inject_extern_crate_items`].
#[derive(Debug, Default, Clone)]
pub struct InjectedExternState {
    pub extern_fn_sigs: HashMap<SymbolId, FunctionSignature>,
    pub staged_templates: Vec<StagedExternFnTemplate>,
    pub imported_trait_impls: Vec<(String, TraitImplDef)>,
    pub macro_rules_sources: Vec<(String, String, String)>,
    pub proc_macros: Vec<(String, ProcMacroMeta)>,
}

fn qualify_extern_name(crate_name: &str, raw: &str) -> String {
    let prefix = format!("{}::", crate_name);
    if raw.starts_with(&prefix) { raw.to_string() } else { format!("{}{}", prefix, raw) }
}

fn up_sym_str<'a>(blob: &'a CrateMetadataBlob, sym: SymbolId) -> &'a str {
    if sym == SymbolId::NONE {
        return "";
    }
    blob.symbols.get(sym.0 as usize).map(String::as_str).unwrap_or("")
}

fn matches_item_name(candidate: &str, crate_name: &str, sub_path: &str) -> bool {
    candidate == sub_path
        || candidate == qualify_extern_name(crate_name, sub_path)
        || candidate.rsplit_once("::").is_some_and(|(_, t)| !sub_path.contains("::") && t == sub_path)
}

/// Resolves a qualified path like `dep::foo`, `dep::sub::bar`, or `dep::MyMacro` against `externs`.
pub fn resolve_extern_path(externs: &ExternCrateTable, path: &str) -> Option<ResolvedExternItem> {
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
            .then(|| entry.cold.pools().proc_macro_defs.get(exp.item_idx as usize).map(|p| p.kind))
            .flatten();
        let macro_raw_source = (kind == ExternItemKind::MacroRules)
            .then(|| blob.macro_rules.get(exp.item_idx as usize).map(|m| m.raw_source.clone()))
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

    if let Some(mr) = blob.macro_rules.iter().find(|m| matches_item_name(&m.name, crate_name, sub_path)) {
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
                link_name: mangle_crate_pub_symbol(blob.header.crate_svh, &blob.crate_name, "", up_sym_str(blob, pm.fn_name)),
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

struct CrateAstRemapper<'a> {
    crate_name: &'a str,
    blob: &'a CrateMetadataBlob,
    up_pod: &'a PodPool,
    up_cold: &'a AstColdMeta,
    dst: &'a mut AstTable,
    sym_map: HashMap<SymbolId, SymbolId>,
    qual_sym_map: HashMap<SymbolId, SymbolId>,
    struct_map: HashMap<usize, usize>,
    enum_map: HashMap<usize, usize>,
    union_map: HashMap<usize, usize>,
    pending_unions: Vec<(usize, bool)>,
    float_map: HashMap<(u8, u32), u32>,
    asm_map: HashMap<u32, u32>,
    expr_map: HashMap<ExprId, ExprId>,
}

impl<'a> CrateAstRemapper<'a> {
    fn new(crate_name: &'a str, blob: &'a CrateMetadataBlob, up_pod: &'a PodPool, up_cold: &'a AstColdMeta, dst: &'a mut AstTable) -> Self {
        Self {
            crate_name, blob, up_pod, up_cold, dst,
            sym_map: HashMap::new(), qual_sym_map: HashMap::new(),
            struct_map: HashMap::new(), enum_map: HashMap::new(), union_map: HashMap::new(),
            pending_unions: Vec::new(), float_map: HashMap::new(), asm_map: HashMap::new(), expr_map: HashMap::new(),
        }
    }

    fn remap_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE { return SymbolId::NONE; }
        if let Some(&m) = self.sym_map.get(&sym) { return m; }
        let s = up_sym_str(self.blob, sym);
        let mapped = if s.is_empty() { SymbolId::NONE } else { self.dst.symbols.intern(s) };
        self.sym_map.insert(sym, mapped);
        mapped
    }

    fn remap_qual_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE { return SymbolId::NONE; }
        if let Some(&m) = self.qual_sym_map.get(&sym) { return m; }
        let qual = qualify_extern_name(self.crate_name, up_sym_str(self.blob, sym));
        let mapped = self.dst.symbols.intern(&qual);
        self.qual_sym_map.insert(sym, mapped);
        mapped
    }

    fn remap_item_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE { return SymbolId::NONE; }
        let is_decl = self.blob.structs.iter().any(|s| s.name == sym)
            || self.blob.enums.iter().any(|e| e.name == sym)
            || self.blob.traits.iter().any(|t| t.name == sym)
            || self.blob.constants.iter().any(|c| c.name == sym)
            || self.blob.functions.iter().any(|f| f.name == sym);
        if is_decl { self.remap_qual_sym(sym) } else { self.remap_sym(sym) }
    }

    fn remap_type(&mut self, ty: TypeId, depth: usize) -> TypeId {
        if depth >= 32 { return ty; }
        if let Some(bk) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            if inner != ty { return TypeId::ref_of_elem(self.remap_type(inner, depth + 1), bk); }
            return ty;
        }
        if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
            return TypeId::raw_ptr_of(self.remap_type(inner, depth + 1), mutable);
        }
        if let Some(inner) = ty.pin_inner_ty() { return TypeId::pin_ty(self.remap_type(inner, depth + 1)); }
        if let Some(elem) = ty.slice_elem_ty() { return TypeId::slice_of(self.remap_type(elem, depth + 1)); }
        if let Some(sym) = ty.extern_opaque_sym() { return TypeId::extern_opaque(self.remap_qual_sym(sym)); }
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(meta) = self.up_cold.tuple_meta(tidx).cloned() {
                let elems = meta.elem_types.iter().map(|&e| self.remap_type(e, depth + 1)).collect();
                return self.dst.cold.intern_tuple(TupleMeta { elem_types: elems, ..meta });
            }
            return ty;
        }
        if let Some(fidx) = ty.fn_ptr_idx() {
            if let Some(sig) = self.up_cold.fn_ptr_sig(fidx).cloned() {
                let (abi, is_var) = self.up_cold.fn_ptr_abi(fidx);
                let fp = FnPtrSig {
                    param_types: sig.param_types.iter().map(|&p| self.remap_type(p, depth + 1)).collect(),
                    return_ty: self.remap_type(sig.return_ty, depth + 1),
                    is_unsafe: sig.is_unsafe,
                    hrtb_lifetimes: sig.hrtb_lifetimes.iter().map(|&s| self.remap_sym(s)).collect(),
                    span: sig.span,
                };
                return self.dst.cold.intern_fn_ptr_with_abi(fp, abi, is_var);
            }
            return ty;
        }
        if let Some(didx) = ty.dyn_trait_idx() {
            if let Some(spec) = self.up_cold.pools().dyn_traits.get(didx as usize).cloned() {
                let d = DynTraitSpec {
                    trait_name: self.remap_qual_sym(spec.trait_name),
                    trait_args: spec.trait_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
                    assoc_bindings: spec.assoc_bindings.iter().map(|ab| AssocBindingSpec {
                        name: self.remap_sym(ab.name), ty: self.remap_type(ab.ty, depth + 1), span: ab.span,
                    }).collect(),
                    auto_bounds: spec.auto_bounds.iter().map(|&s| self.remap_sym(s)).collect(),
                    lifetime_bound: spec.lifetime_bound.map(|s| self.remap_sym(s)),
                    span: spec.span,
                };
                return self.dst.cold.intern_dyn_trait(d);
            }
            return ty;
        }
        if let Some(pidx) = ty.assoc_proj_idx() {
            if let Some(meta) = self.up_cold.pools().assoc_projs.get(pidx as usize).cloned() {
                let p = AssocProjMeta {
                    self_ty: self.remap_type(meta.self_ty, depth + 1),
                    trait_name: meta.trait_name.map(|s| self.remap_qual_sym(s)),
                    trait_args: meta.trait_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
                    assoc_name: self.remap_sym(meta.assoc_name),
                    gat_args: meta.gat_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
                    resolved_ty: meta.resolved_ty.map(|t| self.remap_type(t, depth + 1)),
                    span: meta.span,
                };
                return self.dst.cold.intern_assoc_proj(p);
            }
            return ty;
        }
        if let Some(bidx) = ty.impl_trait_idx() {
            if let Some(meta) = self.up_cold.pools().impl_trait_bounds.get(bidx as usize).cloned() {
                let itb = ImplTraitBoundsMeta {
                    bounds: meta.bounds.iter().map(|b| self.remap_trait_bound(b, depth + 1)).collect(),
                    lifetime_bounds: meta.lifetime_bounds.iter().map(|&s| self.remap_sym(s)).collect(),
                    resolved_ty: meta.resolved_ty.map(|t| self.remap_type(t, depth + 1)),
                    is_return_position: meta.is_return_position,
                    span: meta.span,
                };
                return self.dst.cold.intern_impl_trait_bounds(itb);
            }
            return ty;
        }
        match ty.classify() {
            TypeKind::Struct(idx) => self.struct_map.get(&idx).map(|&m| TypeId::struct_type(m as u32)).unwrap_or(ty),
            TypeKind::Enum(idx) => self.enum_map.get(&idx).map(|&m| TypeId::enum_type(m as u32)).unwrap_or(ty),
            TypeKind::Union(idx) => self.union_map.get(&idx).map(|&m| TypeId::union_type(m as u32)).unwrap_or(ty),
            TypeKind::Vec(e) => TypeId::vec_of(self.remap_type(e, depth + 1)),
            TypeKind::Map(k, v) => TypeId::map_of(self.remap_type(k, depth + 1), self.remap_type(v, depth + 1)),
            TypeKind::Array(e, n) => TypeId::array_of(self.remap_type(e, depth + 1), n as u32),
            TypeKind::ArrayI32(_) | TypeKind::RawPtr { .. } | TypeKind::Primitive(_) => ty,
        }
    }

    fn remap_trait_bound(&mut self, b: &TraitBoundSpec, depth: usize) -> TraitBoundSpec {
        TraitBoundSpec {
            trait_name: self.remap_qual_sym(b.trait_name),
            type_args: b.type_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
            assoc_bindings: b.assoc_bindings.iter().map(|ab| AssocBindingSpec {
                name: self.remap_sym(ab.name), ty: self.remap_type(ab.ty, depth + 1), span: ab.span,
            }).collect(),
            higher_ranked_lifetimes: b.higher_ranked_lifetimes.iter().map(|&s| self.remap_sym(s)).collect(),
            is_negative: b.is_negative, is_maybe: b.is_maybe, span: b.span,
        }
    }

    fn remap_generic_param(&mut self, g: &GenericParamSpec, depth: usize) -> GenericParamSpec {
        GenericParamSpec {
            name: self.remap_sym(g.name), kind: g.kind, is_maybe_unsized: g.is_maybe_unsized,
            bounds: g.bounds.iter().map(|b| self.remap_trait_bound(b, depth + 1)).collect(),
            default_ty: g.default_ty.map(|t| self.remap_type(t, depth + 1)), span: g.span,
        }
    }

    fn remap_where_pred(&mut self, w: &WherePredicateSpec, depth: usize) -> WherePredicateSpec {
        WherePredicateSpec {
            target_ty: self.remap_type(w.target_ty, depth + 1), target_name: self.remap_sym(w.target_name),
            bounds: w.bounds.iter().map(|b| self.remap_trait_bound(b, depth + 1)).collect(),
            lifetime_bounds: w.lifetime_bounds.iter().map(|&s| self.remap_sym(s)).collect(),
            hrtb_lifetimes: w.hrtb_lifetimes.iter().map(|&s| self.remap_sym(s)).collect(), span: w.span,
        }
    }

    fn remap_assoc_type(&mut self, a: &AssocTypeSpec, depth: usize) -> AssocTypeSpec {
        AssocTypeSpec {
            name: self.remap_sym(a.name),
            generic_params: a.generic_params.iter().map(|g| self.remap_generic_param(g, depth + 1)).collect(),
            bounds: a.bounds.iter().map(|b| self.remap_trait_bound(b, depth + 1)).collect(),
            where_clauses: a.where_clauses.iter().map(|w| self.remap_where_pred(w, depth + 1)).collect(),
            default_ty: a.default_ty.map(|t| self.remap_type(t, depth + 1)),
            assigned_ty: a.assigned_ty.map(|t| self.remap_type(t, depth + 1)), span: a.span,
        }
    }

    fn remap_const64_pool(&mut self, kind: Const64Kind, idx: u32) -> u32 {
        let key = (match kind { Const64Kind::Float => 0, Const64Kind::Int => 1 }, idx);
        if let Some(&m) = self.float_map.get(&key) { return m; }
        let bits = self.up_cold.const64_bits(kind, idx).unwrap_or(0);
        let mapped = self.dst.cold.intern_const64(kind, bits);
        self.float_map.insert(key, mapped);
        mapped
    }

    fn remap_asm_pool(&mut self, idx: u32) -> u32 {
        if let Some(&m) = self.asm_map.get(&idx) { return m; }
        let Some(spec) = self.up_cold.inline_asm(idx).cloned() else { return idx; };
        let operands = spec.operands.into_iter().map(|op| AsmOperand {
            dir: op.dir, fixed_reg: op.fixed_reg, expr: self.remap_expr(op.expr, 0),
            out_target: op.out_target.map(|s| self.remap_sym(s)),
        }).collect();
        let mapped = self.dst.cold.push_inline_asm(InlineAsmSpec { template: spec.template, operands, options: spec.options });
        self.asm_map.insert(idx, mapped);
        mapped
    }

    fn remap_expr_list(&mut self, start: u32, len: u16, depth: usize) -> (u32, u16) {
        let items = self.up_pod.expr_list(start, len).to_vec();
        let mapped: Vec<ExprId> = items.into_iter().map(|e| self.remap_expr(e, depth + 1)).collect();
        self.dst.pod.push_expr_list(&mapped)
    }

    fn remap_expr(&mut self, eid: ExprId, depth: usize) -> ExprId {
        if eid == ExprId::NONE || depth >= 128 { return ExprId::NONE; }
        if let Some(&m) = self.expr_map.get(&eid) { return m; }
        let Some((view, span)) = self.up_pod.expr_node(eid) else { return ExprId::NONE; };
        let new_view = match view {
            ExprView::Tombstone => ExprView::Tombstone,
            ExprView::IntLit(v) => ExprView::IntLit(v),
            ExprView::BoolLit(b) => ExprView::BoolLit(b),
            ExprView::StrLit(s) => ExprView::StrLit(self.remap_sym(s)),
            ExprView::ByteStrLit(s) => ExprView::ByteStrLit(self.remap_sym(s)),
            ExprView::Var(s) => ExprView::Var(self.remap_sym(s)),
            ExprView::Binary { op, lhs, rhs } => ExprView::Binary { op, lhs: self.remap_expr(lhs, depth + 1), rhs: self.remap_expr(rhs, depth + 1) },
            ExprView::Borrow { kind, target } => ExprView::Borrow { kind, target: self.remap_sym(target) },
            ExprView::BorrowField { kind, base, field } => ExprView::BorrowField { kind, base: self.remap_sym(base), field: self.remap_sym(field) },
            ExprView::Deref(i) => ExprView::Deref(self.remap_expr(i, depth + 1)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess { base: self.remap_expr(base, depth + 1), field: self.remap_sym(field) },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex { base: self.remap_sym(base), index: self.remap_expr(index, depth + 1) },
            ExprView::SliceLen(i) => ExprView::SliceLen(self.remap_expr(i, depth + 1)),
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex { base: self.remap_expr(base, depth + 1), index: self.remap_expr(index, depth + 1) },
            ExprView::StructInit { struct_name, list_start, list_len } => {
                let (ls, ll) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::StructInit { struct_name: self.remap_item_sym(struct_name), list_start: ls, list_len: ll }
            }
            ExprView::EnumInit { enum_name, variant, list_start, payload_len } => {
                let (ls, ll) = self.remap_expr_list(list_start, payload_len as u16, depth + 1);
                ExprView::EnumInit { enum_name: self.remap_item_sym(enum_name), variant: self.remap_sym(variant), list_start: ls, payload_len: ll.min(255) as u8 }
            }
            ExprView::ArrayLit { list_start, list_len } => {
                let (ls, ll) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::ArrayLit { list_start: ls, list_len: ll }
            }
            ExprView::Call { callee, list_start, arg_count } => {
                let (ls, ac) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::Call { callee: self.remap_item_sym(callee), list_start: ls, arg_count: ac }
            }
            ExprView::If { cond, then_expr, else_expr, has_else } => ExprView::If {
                cond: self.remap_expr(cond, depth + 1), then_expr: self.remap_expr(then_expr, depth + 1),
                else_expr: self.remap_expr(else_expr, depth + 1), has_else,
            },
            ExprView::Match { scrutinee, arm_start, arm_count } => {
                let scrut = self.remap_expr(scrutinee, depth + 1);
                let orig = self.up_pod.match_arms(arm_start, arm_count).to_vec();
                let mut_m = self.up_pod.match_arm_mut_masks(arm_start, arm_count).to_vec();
                let ref_m = self.up_pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
                let mut arms = Vec::with_capacity(orig.len());
                for arm in orig {
                    let mut bindings = [SymbolId(0); crate::core::pod_ast::MAX_MATCH_BINDINGS];
                    for (i, &b) in arm.bindings.iter().enumerate() { bindings[i] = self.remap_sym(b); }
                    arms.push(MatchArm {
                        enum_name: self.remap_item_sym(arm.enum_name), variant_name: self.remap_sym(arm.variant_name),
                        is_wildcard: arm.is_wildcard, bindings, binding_count: arm.binding_count,
                        body: self.remap_expr(arm.body, depth + 1), span: arm.span,
                    });
                }
                let (as_, ac) = self.dst.pod.push_match_arms_with_muts_and_refs(&arms, &mut_m, &ref_m);
                ExprView::Match { scrutinee: scrut, arm_start: as_, arm_count: ac }
            }
            ExprView::SubSlice { base, start, end } => ExprView::SubSlice {
                base: self.remap_expr(base, depth + 1), start: self.remap_expr(start, depth + 1), end: self.remap_expr(end, depth + 1),
            },
            ExprView::Try(i) => ExprView::Try(self.remap_expr(i, depth + 1)),
            ExprView::Block { stmt_start, stmt_len, tail } => {
                let (ns, nl) = self.remap_stmt_range(stmt_start, stmt_len as u32, depth + 1);
                ExprView::Block { stmt_start: ns, stmt_len: nl.min(u16::MAX as u32) as u16, tail: self.remap_expr(tail, depth + 1) }
            }
            ExprView::Cast { expr, ty } => ExprView::Cast { expr: self.remap_expr(expr, depth + 1), ty: self.remap_type(ty, depth + 1) },
            ExprView::FloatLit { is_f64, pool_idx } => ExprView::FloatLit { is_f64, pool_idx: self.remap_const64_pool(Const64Kind::Float, pool_idx) },
            ExprView::UnaryNeg(i) => ExprView::UnaryNeg(self.remap_expr(i, depth + 1)),
            ExprView::UnsafeBlock(i) => ExprView::UnsafeBlock(self.remap_expr(i, depth + 1)),
            ExprView::RawAddrOf { is_mut, target } => ExprView::RawAddrOf { is_mut, target: self.remap_expr(target, depth + 1) },
            ExprView::SizeOf(ty) => ExprView::SizeOf(self.remap_type(ty, depth + 1)),
            ExprView::AlignOf(ty) => ExprView::AlignOf(self.remap_type(ty, depth + 1)),
            ExprView::UnionInit { union_name, field, value } => ExprView::UnionInit {
                union_name: self.remap_item_sym(union_name), field: self.remap_sym(field), value: self.remap_expr(value, depth + 1),
            },
            ExprView::InlineAsm(idx) => ExprView::InlineAsm(self.remap_asm_pool(idx)),
            ExprView::Int64Lit { is_unsigned, pool_idx } => ExprView::Int64Lit { is_unsigned, pool_idx: self.remap_const64_pool(Const64Kind::Int, pool_idx) },
            ExprView::Transmute { expr, target_ty } => ExprView::Transmute { expr: self.remap_expr(expr, depth + 1), target_ty: self.remap_type(target_ty, depth + 1) },
            ExprView::Closure { closure_idx, env_init, is_move } => ExprView::Closure { closure_idx, env_init: self.remap_expr(env_init, depth + 1), is_move },
            ExprView::DynCoerce { expr, vtable_spec_idx, is_mut } => ExprView::DynCoerce { expr: self.remap_expr(expr, depth + 1), vtable_spec_idx, is_mut },
            ExprView::DynCall { dyn_call_idx, receiver, list_start, arg_count } => {
                let (ls, ac) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::DynCall { dyn_call_idx, receiver: self.remap_expr(receiver, depth + 1), list_start: ls, arg_count: ac }
            }
            ExprView::AsyncBlock { machine_idx, env_init, is_move } => ExprView::AsyncBlock { machine_idx, env_init: self.remap_expr(env_init, depth + 1), is_move },
            ExprView::Await { future_expr, suspend_id } => ExprView::Await { future_expr: self.remap_expr(future_expr, depth + 1), suspend_id },
            ExprView::TupleLit { list_start, list_len } => {
                let (ls, ll) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::TupleLit { list_start: ls, list_len: ll }
            }
            ExprView::FnPtrCall { fn_expr, list_start, arg_count } => {
                let (ls, ac) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::FnPtrCall { fn_expr: self.remap_expr(fn_expr, depth + 1), list_start: ls, arg_count: ac }
            }
        };
        let out_id = self.dst.pod.push_expr(new_view, span);
        self.expr_map.insert(eid, out_id);
        out_id
    }

    fn remap_stmt_range(&mut self, start: u32, len: u32, depth: usize) -> (u32, u32) {
        if len == 0 || depth >= 128 { return (0, 0); }
        let mut out = Vec::with_capacity(len as usize);
        for off in 0..len {
            let Some((sv, sp)) = self.up_pod.stmt_node(StmtId(start + off)) else { continue; };
            let mapped = match sv {
                StmtView::Let { name, mutable, ty, init } => StmtView::Let {
                    name: self.remap_sym(name), mutable, ty: self.remap_type(ty, depth + 1), init: self.remap_expr(init, depth + 1),
                },
                StmtView::Assign { target, value } => StmtView::Assign { target: self.remap_sym(target), value: self.remap_expr(value, depth + 1) },
                StmtView::FieldAssign { base, field, value } => StmtView::FieldAssign {
                    base: self.remap_sym(base), field: self.remap_sym(field), value: self.remap_expr(value, depth + 1),
                },
                StmtView::IndexAssign { base, index, value } => StmtView::IndexAssign {
                    base: self.remap_sym(base), index: self.remap_expr(index, depth + 1), value: self.remap_expr(value, depth + 1),
                },
                StmtView::DerefAssign { target, value } => StmtView::DerefAssign { target: self.remap_sym(target), value: self.remap_expr(value, depth + 1) },
                StmtView::Move { source, dest } => StmtView::Move { source: self.remap_sym(source), dest: self.remap_sym(dest) },
                StmtView::While { cond, body_start, body_len } => {
                    let (bs, bl) = self.remap_stmt_range(body_start, body_len, depth + 1);
                    StmtView::While { cond: self.remap_expr(cond, depth + 1), body_start: bs, body_len: bl }
                }
                StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                    let c = self.remap_expr(cond, depth + 1);
                    let mut items = Vec::with_capacity((then_len + else_len) as usize);
                    for i in 0..then_len as u32 {
                        let (bs, bl) = self.remap_stmt_range(then_start + i, 1, depth + 1);
                        if bl == 1 { if let Some(pair) = self.dst.pod.stmt_node(StmtId(bs)) { items.push(pair); } }
                    }
                    let new_then_len = items.len() as u16;
                    for i in 0..else_len as u32 {
                        let (bs, bl) = self.remap_stmt_range(then_start + then_len as u32 + i, 1, depth + 1);
                        if bl == 1 { if let Some(pair) = self.dst.pod.stmt_node(StmtId(bs)) { items.push(pair); } }
                    }
                    let new_else_len = (items.len() as u16).saturating_sub(new_then_len);
                    let (ts, _) = self.dst.pod.push_stmts(&items);
                    StmtView::IfStmt { cond: c, then_start: ts, then_len: new_then_len, else_len: new_else_len }
                }
                StmtView::Print { value, newline } => StmtView::Print { value: self.remap_expr(value, depth + 1), newline },
                StmtView::Return(v) => StmtView::Return(self.remap_expr(v, depth + 1)),
                StmtView::Expr(v) => StmtView::Expr(self.remap_expr(v, depth + 1)),
                StmtView::PathFieldAssign { target_expr, value } => StmtView::PathFieldAssign {
                    target_expr: self.remap_expr(target_expr, depth + 1), value: self.remap_expr(value, depth + 1),
                },
                StmtView::RawDerefAssign { ptr_expr, value } => StmtView::RawDerefAssign {
                    ptr_expr: self.remap_expr(ptr_expr, depth + 1), value: self.remap_expr(value, depth + 1),
                },
                StmtView::Break => StmtView::Break,
                StmtView::Continue => StmtView::Continue,
            };
            out.push((mapped, sp));
        }
        self.dst.pod.push_stmts(&out)
    }

    fn preallocate_types(&mut self, dst_imports: &mut Vec<SymbolId>) {
        for (up_idx, st) in self.blob.structs.iter().enumerate() {
            let name = self.remap_qual_sym(st.name);
            dst_imports.push(name);
            let pos = self.dst.structs.iter().position(|d| d.name == name).unwrap_or_else(|| {
                let i = self.dst.structs.len();
                self.dst.structs.push(StructDef {
                    name, name_span: st.name_span, fields: Vec::new(), size_bytes: st.size_bytes,
                    align_bytes: st.align_bytes, total_slots: st.total_slots, is_copy: st.is_copy, span: st.span,
                });
                i
            });
            self.struct_map.insert(up_idx, pos);
        }
        for (up_idx, en) in self.blob.enums.iter().enumerate() {
            let name = self.remap_qual_sym(en.name);
            dst_imports.push(name);
            let pos = self.dst.enums.iter().position(|d| d.name == name).unwrap_or_else(|| {
                let i = self.dst.enums.len();
                self.dst.enums.push(EnumDef {
                    name, name_span: en.name_span, variants: Vec::new(),
                    max_payload_slots: en.max_payload_slots, total_slots: en.total_slots, span: en.span,
                });
                i
            });
            self.enum_map.insert(up_idx, pos);
        }
        let mut next_union_idx = self.dst.cold.pools().unions.len();
        for (up_idx, un) in self.up_cold.pools().unions.iter().enumerate() {
            let name = self.remap_qual_sym(un.name);
            dst_imports.push(name);
            if let Some(existing) = self.dst.cold.pools().unions.iter().position(|d| d.name == name) {
                self.union_map.insert(up_idx, existing);
                self.pending_unions.push((up_idx, false));
            } else {
                self.union_map.insert(up_idx, next_union_idx);
                next_union_idx += 1;
                self.pending_unions.push((up_idx, true));
            }
        }
    }

    fn populate_types_and_traits(&mut self, dst_imports: &mut Vec<SymbolId>, state: &mut InjectedExternState) {
        for up_idx in 0..self.blob.structs.len() {
            let st = self.blob.structs[up_idx].clone();
            let dst_idx = self.struct_map[&up_idx];
            let fields = st.fields.iter().map(|f| StructFieldDef {
                name: self.remap_sym(f.name), ty: self.remap_type(f.ty, 0),
                offset_bytes: f.offset_bytes, slot_index: f.slot_index, span: f.span,
            }).collect();
            self.dst.structs[dst_idx].fields = fields;
            self.dst.structs[dst_idx].size_bytes = st.size_bytes;
            self.dst.structs[dst_idx].align_bytes = st.align_bytes;
            self.dst.structs[dst_idx].total_slots = st.total_slots;
            self.dst.structs[dst_idx].is_copy = st.is_copy;
            self.dst.set_struct_has_drop(dst_idx, self.blob.struct_has_drop.get(up_idx).copied().unwrap_or(false));
            if let Some(b) = self.blob.struct_field_borrows.get(up_idx).cloned() { self.dst.set_struct_field_borrows(dst_idx, b); }
            let repr = self.up_cold.repr(ColdReprTarget::Struct(up_idx));
            self.dst.cold.set_repr(ColdReprTarget::Struct(dst_idx), repr);
        }
        for up_idx in 0..self.blob.enums.len() {
            let en = self.blob.enums[up_idx].clone();
            let dst_idx = self.enum_map[&up_idx];
            let variants = en.variants.iter().map(|v| EnumVariantDef {
                name: self.remap_sym(v.name), name_span: v.name_span, discriminant: v.discriminant,
                payload_types: v.payload_types.iter().map(|&t| self.remap_type(t, 0)).collect(), span: v.span,
            }).collect();
            self.dst.enums[dst_idx].variants = variants;
            self.dst.enums[dst_idx].max_payload_slots = en.max_payload_slots;
            self.dst.enums[dst_idx].total_slots = en.total_slots;
            let repr = self.up_cold.repr(ColdReprTarget::Enum(up_idx));
            self.dst.cold.set_repr(ColdReprTarget::Enum(dst_idx), repr);
        }
        let pending_unions = self.pending_unions.clone();
        for (up_idx, should_push) in pending_unions {
            if !should_push { continue; }
            let Some(un) = self.up_cold.union_def(up_idx).cloned() else { continue; };
            let name = self.remap_qual_sym(un.name);
            let fields = un.fields.iter().map(|f| StructFieldDef {
                name: self.remap_sym(f.name), ty: self.remap_type(f.ty, 0),
                offset_bytes: f.offset_bytes, slot_index: f.slot_index, span: f.span,
            }).collect();
            self.dst.cold.push_union(UnionDef {
                name, name_span: un.name_span, fields, size_bytes: un.size_bytes,
                align_bytes: un.align_bytes, total_slots: un.total_slots, repr: un.repr, span: un.span,
            });
        }
        for tr in &self.blob.traits.clone() {
            let name = self.remap_qual_sym(tr.name);
            dst_imports.push(name);
            let required_methods = tr.required_methods.iter().map(|&m| self.remap_sym(m)).collect();
            let dst_trait_idx = self.dst.traits.iter().position(|t| t.name == name).unwrap_or_else(|| {
                let i = self.dst.traits.len();
                self.dst.traits.push(TraitDef { name, name_span: tr.name_span, required_methods, span: tr.span });
                i
            }) as u32;
            if let Some(ext) = self.up_cold.find_trait_ext(TraitExtKey::Name(tr.name)).cloned() {
                let methods = ext.methods.iter().map(|m| TraitMethodSig {
                    name: self.remap_sym(m.name),
                    generic_params: m.generic_params.iter().map(|g| self.remap_generic_param(g, 0)).collect(),
                    receiver_borrow: m.receiver_borrow, takes_self_value: m.takes_self_value,
                    param_names: m.param_names.iter().map(|&s| self.remap_sym(s)).collect(),
                    param_types: m.param_types.iter().map(|&t| self.remap_type(t, 0)).collect(),
                    return_ty: self.remap_type(m.return_ty, 0),
                    where_clauses: m.where_clauses.iter().map(|w| self.remap_where_pred(w, 0)).collect(),
                    default_body_tokens: m.default_body_tokens.clone(), is_unsafe: m.is_unsafe, span: m.span,
                }).collect();
                let trait_ext = TraitDefExt {
                    trait_idx: dst_trait_idx, name,
                    generic_params: ext.generic_params.iter().map(|g| self.remap_generic_param(g, 0)).collect(),
                    super_traits: ext.super_traits.iter().map(|b| self.remap_trait_bound(b, 0)).collect(),
                    where_clauses: ext.where_clauses.iter().map(|w| self.remap_where_pred(w, 0)).collect(),
                    assoc_types: ext.assoc_types.iter().map(|a| self.remap_assoc_type(a, 0)).collect(),
                    methods, is_unsafe: ext.is_unsafe, is_auto: ext.is_auto, span: ext.span,
                };
                self.dst.cold.register_trait_ext(TraitExtEntry::Trait(trait_ext));
            }
        }
        for ti in &self.blob.trait_impls.clone() {
            let def = TraitImplDef {
                trait_name: self.remap_qual_sym(ti.trait_name), struct_name: self.remap_qual_sym(ti.struct_name),
                implemented_methods: ti.implemented_methods.iter().map(|&s| self.remap_sym(s)).collect(), span: ti.span,
            };
            state.imported_trait_impls.push((self.crate_name.to_string(), def));
        }
        for imp_ext in self.up_cold.pools().trait_impl_exts.to_vec() {
            let impl_idx = self.dst.cold.pools().trait_impl_exts.len() as u32;
            let remapped_imp = TraitImplExt {
                impl_idx, trait_name: self.remap_qual_sym(imp_ext.trait_name),
                trait_args: imp_ext.trait_args.iter().map(|&t| self.remap_type(t, 0)).collect(),
                target_ty: self.remap_type(imp_ext.target_ty, 0), target_name: self.remap_qual_sym(imp_ext.target_name),
                generic_params: imp_ext.generic_params.iter().map(|g| self.remap_generic_param(g, 0)).collect(),
                where_clauses: imp_ext.where_clauses.iter().map(|w| self.remap_where_pred(w, 0)).collect(),
                assoc_types: imp_ext.assoc_types.iter().map(|a| self.remap_assoc_type(a, 0)).collect(),
                is_negative: imp_ext.is_negative, is_unsafe: imp_ext.is_unsafe, span: imp_ext.span,
            };
            self.dst.cold.register_trait_ext(TraitExtEntry::TraitImpl(remapped_imp));
        }
        for c in &self.blob.constants.clone() {
            let name = self.remap_qual_sym(c.name);
            if !self.dst.constants.iter().any(|existing| existing.name == name) {
                self.dst.constants.push(ConstDef { name, value: c.value, span: c.span });
            }
        }
    }

    fn inject_functions_and_macros(&mut self, state: &mut InjectedExternState) {
        let export_by_fn_idx: HashMap<usize, CrateExportEntry> = self
            .blob
            .exports
            .iter()
            .filter(|e| e.kind == ExportItemKind::Function)
            .map(|e| (e.item_idx as usize, e.clone()))
            .collect();

        for up_idx in 0..self.blob.functions.len() {
            let func = self.blob.functions[up_idx].clone();
            let exp_opt = export_by_fn_idx.get(&up_idx).cloned();
            let cold_attrs = self.up_cold.fn_attrs(up_idx);
            let inline_hint = exp_opt.as_ref().map(|e| e.inline_hint).filter(|&h| h != InlineHint::None).unwrap_or(cold_attrs.inline_hint);
            let is_generic = func.is_generic || exp_opt.as_ref().is_some_and(|e| e.is_generic);
            let is_inline = inline_hint == InlineHint::Always;

            let qual_sym = self.remap_qual_sym(func.name);
            let qual_name = self.dst.symbols.resolve(qual_sym).to_string();
            let remapped_params: Vec<(SymbolId, TypeId)> = func.params.iter().map(|&(ps, pt)| (self.remap_sym(ps), self.remap_type(pt, 0))).collect();
            let remapped_ret = self.remap_type(func.return_ty, 0);
            let remapped_recv_struct = func.receiver_struct.and_then(|s| self.struct_map.get(&s).copied());

            if is_generic || is_inline {
                let (stmt_start, stmt_len) = self.remap_stmt_range(func.stmt_start, func.stmt_len, 0);
                let new_def = FunctionDef {
                    name: qual_sym, name_span: func.name_span, params: remapped_params, return_ty: remapped_ret,
                    is_generic, receiver_struct: remapped_recv_struct, receiver_borrow: func.receiver_borrow,
                    self_read_mask: func.self_read_mask, self_write_mask: func.self_write_mask,
                    stmt_start, stmt_len, span: func.span,
                };
                let dst_fn_idx = if let Some(pos) = self.dst.functions.iter().position(|e| e.name == qual_sym) {
                    self.dst.functions[pos] = new_def.clone();
                    pos
                } else {
                    let pos = self.dst.functions.len();
                    self.dst.functions.push(new_def.clone());
                    pos
                };
                if let Some(bounds) = self.up_cold.fn_trait_bounds(up_idx).cloned() {
                    let remapped_bounds = FnTraitBoundsMeta {
                        fn_idx: dst_fn_idx as u32,
                        generic_params: bounds.generic_params.iter().map(|g| self.remap_generic_param(g, 0)).collect(),
                        where_clauses: bounds.where_clauses.iter().map(|w| self.remap_where_pred(w, 0)).collect(),
                        span: bounds.span,
                    };
                    self.dst.cold.register_trait_ext(TraitExtEntry::FnBounds(remapped_bounds));
                }
                if cold_attrs.is_unsafe { self.dst.cold.set_fn_attr(dst_fn_idx, FnColdAttr::Unsafe(true)); }
                if inline_hint != InlineHint::None { self.dst.cold.set_fn_attr(dst_fn_idx, FnColdAttr::Inline(inline_hint)); }
                self.dst.set_fn_attrs(dst_fn_idx, self.blob.fn_attrs.get(up_idx).copied().unwrap_or_default());
                if let Some(pb) = self.blob.fn_param_borrows.get(up_idx).cloned() { self.dst.set_fn_param_borrows(dst_fn_idx, pb); }
                if let Some(pm) = self.blob.fn_param_muts.get(up_idx).cloned() { self.dst.set_fn_param_muts(dst_fn_idx, pm); }
                if let Some(rb) = self.blob.fn_ret_borrows.get(up_idx).copied() { self.dst.set_fn_ret_borrow(dst_fn_idx, rb); }
                state.staged_templates.push(StagedExternFnTemplate {
                    crate_name: self.crate_name.to_string(), qual_name, upstream_fn_idx: up_idx,
                    downstream_fn_idx: dst_fn_idx, def: new_def, inline_hint, is_generic,
                });
                continue;
            }

            let Some(exp) = exp_opt else { continue; };
            let link_name = if !exp.link_name.is_empty() {
                exp.link_name
            } else {
                mangle_crate_pub_symbol(self.blob.header.crate_svh, &self.blob.crate_name, "", up_sym_str(self.blob, func.name))
            };
            let param_tys: Vec<TypeId> = remapped_params.iter().map(|&(_, t)| t).collect();
            self.dst.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
                local_name: qual_sym, link_name, lib_name: Some(self.crate_name.to_string()),
                abi: exp.abi, params: param_tys, return_ty: remapped_ret,
                is_variadic: false, is_unsafe: cold_attrs.is_unsafe, span: func.span,
            });
            let stub = FunctionDef {
                name: qual_sym, name_span: func.name_span, params: remapped_params, return_ty: remapped_ret,
                is_generic: false, receiver_struct: remapped_recv_struct, receiver_borrow: func.receiver_borrow,
                self_read_mask: func.self_read_mask, self_write_mask: func.self_write_mask,
                stmt_start: 0, stmt_len: 0, span: func.span,
            };
            let mut sig = self.dst.signature(&qual_name, Some(&stub));
            sig.set_fn_flag(FN_FLAG_EXTERN, true);
            sig.set_fn_flag(FN_FLAG_EXPORTED, true);
            if cold_attrs.is_unsafe { sig.set_fn_flag(FunctionSignature::FN_FLAG_UNSAFE, true); }
            state.extern_fn_sigs.insert(qual_sym, sig);
        }

        for mr in &self.blob.macro_rules {
            state.macro_rules_sources.push((self.crate_name.to_string(), mr.name.clone(), mr.raw_source.clone()));
        }
        for pm in self.up_cold.pools().proc_macro_defs.to_vec() {
            let remapped = ProcMacroMeta {
                kind: pm.kind, macro_name: self.remap_sym(pm.macro_name),
                fn_name: self.remap_qual_sym(pm.fn_name), fn_idx: pm.fn_idx,
                helper_attrs: pm.helper_attrs.iter().map(|&s| self.remap_sym(s)).collect(), span: pm.span,
            };
            self.dst.cold.push_proc_macro(remapped.clone());
            state.proc_macros.push((self.crate_name.to_string(), remapped));
        }
    }
}

/// Injects exported structs, enums, unions, traits, constants, non-generic extern fn decls,
/// staged generic/`#[inline]` AST templates, `macro_rules!`, and `ProcMacroMeta` into `dst`.
pub fn inject_extern_crate_items(externs: &ExternCrateTable, dst: &mut AstTable) -> InjectedExternState {
    let mut state = InjectedExternState::default();
    for entry in externs.iter() {
        for lib in &entry.blob.link_libs {
            dst.cold.pools_mut().ext.register_link_lib(lib.clone());
        }
        let crate_sym = dst.symbols.intern(&entry.crate_name);
        let mut imported_syms = Vec::new();
        {
            let mut remapper = CrateAstRemapper::new(&entry.crate_name, &entry.blob, &entry.pod, &entry.cold, dst);
            remapper.preallocate_types(&mut imported_syms);
            remapper.populate_types_and_traits(&mut imported_syms, &mut state);
            remapper.inject_functions_and_macros(&mut state);
        }
        for sym in imported_syms {
            if !dst.imports.iter().any(|imp| imp.module_name == crate_sym && imp.item_name == Some(sym)) {
                dst.imports.push(ImportDecl { module_name: crate_sym, item_name: Some(sym), span: Span::default() });
            }
        }
    }
    state
}

/// Registers all `#[macro_export] macro_rules!` and `ProcMacroMeta` descriptors from `externs`.
pub fn register_extern_macros(externs: &ExternCrateTable, expander: &mut MacroExpander) -> Result<usize, MacroError> {
    let mut count = 0usize;
    for entry in externs.iter() {
        for mr in &entry.blob.macro_rules {
            count += expander.register_macro_rules(&mr.raw_source)?.len();
        }
        for pm in entry.cold.pools().proc_macro_defs {
            let macro_name = up_sym_str(&entry.blob, pm.macro_name).to_string();
            let fn_name = qualify_extern_name(&entry.crate_name, up_sym_str(&entry.blob, pm.fn_name));
            let helper_attrs = pm.helper_attrs.iter().map(|&s| up_sym_str(&entry.blob, s).to_string()).collect();
            expander.register_proc_macro(ProcMacroEntry {
                kind: pm.kind, macro_name, fn_name, helper_attrs,
                plugin_exe: None, handler: None, fn_body: None,
            });
            count += 1;
        }
    }
    Ok(count)
}

/// Expands `source` using all `#[macro_export] macro_rules!` and proc macros from `externs`.
pub fn expand_source_with_externs(source: &str, externs: &ExternCrateTable) -> Result<String, MacroError> {
    if externs.is_empty() { return Ok(source.to_string()); }
    let mut expander = MacroExpander::new();
    let registered = register_extern_macros(externs, &mut expander)?;
    if registered == 0 && !source.contains("macro_rules") { return Ok(source.to_string()); }
    expander.expand_source_macros(source)
}

fn render_extern_type_predecls(externs: &ExternCrateTable) -> String {
    let mut out = String::new();
    let mut seen_crates = HashSet::new();
    for entry in externs.iter() {
        if !seen_crates.insert(entry.crate_name.clone()) { continue; }
        if entry.blob.structs.is_empty() && entry.blob.enums.is_empty() && entry.blob.traits.is_empty() && entry.blob.constants.is_empty() {
            continue;
        }
        out.push_str(&format!("mod {} {{\n", entry.crate_name));
        for st in &entry.blob.structs {
            let short = up_sym_str(&entry.blob, st.name).rsplit("::").next().unwrap_or("S");
            out.push_str(&format!("  pub struct {} {{ ", short));
            for f in &st.fields {
                out.push_str(&format!("pub {}: {}, ", up_sym_str(&entry.blob, f.name), format_upstream_type(&entry.blob, &entry.cold, f.ty)));
            }
            out.push_str("}\n");
        }
        for en in &entry.blob.enums {
            let short = up_sym_str(&entry.blob, en.name).rsplit("::").next().unwrap_or("E");
            out.push_str(&format!("  pub enum {} {{ ", short));
            for v in &en.variants {
                out.push_str(up_sym_str(&entry.blob, v.name));
                if !v.payload_types.is_empty() {
                    let args: Vec<String> = v.payload_types.iter().map(|&t| format_upstream_type(&entry.blob, &entry.cold, t)).collect();
                    out.push_str(&format!("({})", args.join(", ")));
                }
                out.push_str(", ");
            }
            out.push_str("}\n");
        }
        for tr in &entry.blob.traits {
            let short = up_sym_str(&entry.blob, tr.name).rsplit("::").next().unwrap_or("T");
            out.push_str(&format!("  pub trait {} {{}}\n", short));
        }
        for c in &entry.blob.constants {
            let short = up_sym_str(&entry.blob, c.name).rsplit("::").next().unwrap_or("C");
            out.push_str(&format!("  pub const {}: i32 = {};\n", short, c.value));
        }
        out.push_str("}\n");
    }
    out
}

fn format_upstream_type(blob: &CrateMetadataBlob, cold: &AstColdMeta, ty: TypeId) -> String {
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            return format!("{}{}", if bk == BorrowKind::Mutable { "&mut " } else { "&" }, format_upstream_type(blob, cold, inner));
        }
    }
    if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
        return format!("{}{}", if mutable { "*mut " } else { "*const " }, format_upstream_type(blob, cold, inner));
    }
    match ty.classify() {
        TypeKind::Struct(idx) => blob.structs.get(idx).map(|s| up_sym_str(blob, s.name).rsplit("::").next().unwrap_or("i32").to_string()).unwrap_or_else(|| "i32".to_string()),
        TypeKind::Enum(idx) => blob.enums.get(idx).map(|e| up_sym_str(blob, e.name).rsplit("::").next().unwrap_or("i32").to_string()).unwrap_or_else(|| "i32".to_string()),
        TypeKind::Union(idx) => cold.union_def(idx).map(|u| up_sym_str(blob, u.name).rsplit("::").next().unwrap_or("i32").to_string()).unwrap_or_else(|| "i32".to_string()),
        TypeKind::Vec(e) => format!("Vec<{}>", format_upstream_type(blob, cold, e)),
        TypeKind::Map(k, v) => format!("HashMap<{}, {}>", format_upstream_type(blob, cold, k), format_upstream_type(blob, cold, v)),
        TypeKind::ArrayI32(n) => format!("[i32; {}]", n),
        TypeKind::Array(e, n) => format!("[{}; {}]", format_upstream_type(blob, cold, e), n),
        TypeKind::RawPtr { inner, mutable } => format!("{}{}", if mutable { "*mut " } else { "*const " }, format_upstream_type(blob, cold, inner)),
        TypeKind::Primitive(lbl) => if matches!(lbl, "?" | "Custom" | "T" | "Self") { "i32".to_string() } else { lbl.to_string() },
    }
}

/// Parses downstream `source` with all `--extern` macros expanded and upstream items injected.
pub fn parse_module_with_externs(source: &str, externs: &ExternCrateTable) -> Result<(AstTable, InjectedExternState), Vec<ParseError>> {
    let expanded = expand_source_with_externs(source, externs).map_err(|err| {
        vec![ParseError { message: err.message().to_string(), span: err.span() }]
    })?;
    let pre = render_extern_type_predecls(externs);
    let combined = if pre.is_empty() { expanded } else { format!("{}\n{}", pre, expanded) };
    let mut table = PodParser::parse_module(&combined)?;
    let state = inject_extern_crate_items(externs, &mut table);
    Ok((table, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ext_meta::{ExternLinkLib, LinkLibKind};
    use crate::core::rmeta::{
        compute_crate_svh, encode_cold_meta_snapshot, encode_exports_section, ExportedMacroRule,
        RmetaHeader, RUXM01_VERSION,
    };

    fn make_ar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::from(*AR_MAGIC);
        for &(name, data) in members {
            let mut hdr = [b' '; AR_HEADER_LEN];
            let name_bytes = format!("{}/", name);
            let nlen = name_bytes.len().min(16);
            hdr[0..nlen].copy_from_slice(&name_bytes.as_bytes()[..nlen]);
            let sz_str = format!("{}", data.len());
            hdr[48..48 + sz_str.len()].copy_from_slice(sz_str.as_bytes());
            hdr[58..60].copy_from_slice(b"`\n");
            out.extend_from_slice(&hdr);
            out.extend_from_slice(data);
            if data.len() % 2 == 1 { out.push(b'\n'); }
        }
        out
    }

    fn build_sample_dep_rmeta(crate_name: &str, svh_seed: &str) -> Vec<u8> {
        let src = r#"
            pub struct Pair { pub left: i32, pub right: i32 }
            pub fn add_pair(p: Pair) -> i32 { p.left + p.right }
            #[inline(always)]
            pub fn inc(x: i32) -> i32 { x + 1 }
            pub fn id<T>(v: T) -> T { v }
        "#;
        let mut up = PodParser::parse_module(src).expect("parse upstream");
        let derive_sym = up.symbols.intern("MyDerive");
        let derive_fn = up.symbols.intern("derive_my");
        up.cold.push_proc_macro(ProcMacroMeta {
            kind: ProcMacroKind::Derive, macro_name: derive_sym, fn_name: derive_fn,
            fn_idx: None, helper_attrs: vec![up.symbols.intern("helper_attr")], span: Span::new(0, 10),
        });
        let svh = compute_crate_svh(crate_name, Some(svh_seed), b"iface", &[]);
        let mut exports = Vec::new();
        for (i, st) in up.structs.iter().enumerate() {
            exports.push(CrateExportEntry {
                kind: ExportItemKind::Struct, item_idx: i as u32, name_sym: st.name,
                link_name: mangle_crate_pub_symbol(svh, crate_name, "", up.symbols.resolve(st.name)),
                abi: ExternAbi::Rust, inline_hint: InlineHint::None, is_generic: false, sig_hash: 0x1111,
            });
        }
        for (i, f) in up.functions.iter().enumerate() {
            exports.push(CrateExportEntry {
                kind: ExportItemKind::Function, item_idx: i as u32, name_sym: f.name,
                link_name: mangle_crate_pub_symbol(svh, crate_name, "", up.symbols.resolve(f.name)),
                abi: ExternAbi::Rust, inline_hint: up.cold.fn_attrs(i).inline_hint, is_generic: f.is_generic, sig_hash: 0x2222 + i as u64,
            });
        }
        exports.push(CrateExportEntry {
            kind: ExportItemKind::ProcMacro, item_idx: 0, name_sym: derive_sym,
            link_name: mangle_crate_pub_symbol(svh, crate_name, "", "derive_my"),
            abi: ExternAbi::Rust, inline_hint: InlineHint::None, is_generic: false, sig_hash: 0x3333,
        });
        let ruxast_bytes = up.pod.encode_ruxast_full_snapshot();
        let cold_bytes = encode_cold_meta_snapshot(&up.cold);
        let blob = CrateMetadataBlob {
            header: RmetaHeader {
                magic: RUXM01_MAGIC, version: RUXM01_VERSION, target_id: 0, crate_type: 2, edition: 21, flags: 0,
                crate_svh: svh, crate_name_off: 64, crate_name_len: crate_name.len() as u32,
                exports_off: 0, exports_len: 0, ruxast_off: 0, ruxast_len: ruxast_bytes.len() as u32,
                cold_off: 0, cold_len: cold_bytes.len() as u32, header_checksum: 0,
            },
            crate_name: crate_name.to_string(), deps: Vec::new(),
            link_libs: vec![ExternLinkLib { name: "m".to_string(), kind: LinkLibKind::Dylib, modifiers: Vec::new() }],
            symbols: up.symbols.iter_strings().to_vec(), exports, functions: up.functions, fn_attrs: up.fn_attrs,
            structs: up.structs, enums: up.enums, traits: up.traits, trait_impls: up.trait_impls,
            constants: up.constants, imports: up.imports,
            macro_rules: vec![ExportedMacroRule {
                name: "make_val".to_string(),
                raw_source: "#[macro_export] macro_rules! make_val { ($e:expr) => { $e + 40 }; }".to_string(),
            }],
            fn_param_borrows: up.fn_param_borrows, fn_param_muts: up.fn_param_muts, fn_ret_borrows: up.fn_ret_borrows,
            struct_has_drop: up.struct_has_drop, struct_field_borrows: up.struct_field_borrows,
            ruxast_bytes, cold_bytes,
        };
        let exports_bytes = encode_exports_section(&blob);
        let exports_off = 64 + crate_name.len() as u32;
        let ruxast_off = exports_off + exports_bytes.len() as u32;
        let cold_off = ruxast_off + blob.ruxast_bytes.len() as u32;
        let hdr = RmetaHeader {
            exports_off, exports_len: exports_bytes.len() as u32,
            ruxast_off, ruxast_len: blob.ruxast_bytes.len() as u32,
            cold_off, cold_len: blob.cold_bytes.len() as u32, ..blob.header
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(&hdr.finalize_bytes());
        raw.extend_from_slice(crate_name.as_bytes());
        raw.extend_from_slice(&exports_bytes);
        raw.extend_from_slice(&blob.ruxast_bytes);
        raw.extend_from_slice(&blob.cold_bytes);
        raw
    }

    #[test]
    fn rlib_ar_extraction_and_extern_crate_injection() {
        let rmeta_bytes = build_sample_dep_rmeta("dep", "v1");
        let rlib_bytes = make_ar_archive(&[("dep.o", b"\x7fELF"), ("lib.rmeta", &rmeta_bytes)]);
        let mut externs = ExternCrateTable::new();
        let entry = externs.insert_auto_bytes("dep", &rlib_bytes).expect("decode rlib");
        assert_eq!(entry.crate_name, "dep");
        assert!(!entry.blob.macro_rules.is_empty());

        let resolved_fn = resolve_extern_path(&externs, "dep::add_pair").expect("resolve fn");
        assert_eq!(resolved_fn.kind, ExternItemKind::Function);
        assert!(resolved_fn.link_name.starts_with("_R"));
        let resolved_macro = resolve_extern_path(&externs, "dep::make_val").expect("resolve macro");
        assert_eq!(resolved_macro.kind, ExternItemKind::MacroRules);

        let downstream_src = r#"
            use dep::add_pair;
            fn main() -> i32 {
                let p = dep::Pair { left: dep::make_val!(2), right: 3 };
                add_pair(p)
            }
        "#;
        let (table, state) = parse_module_with_externs(downstream_src, &externs).expect("parse with externs");
        assert!(table.structs.iter().any(|s| table.symbols.resolve(s.name) == "dep::Pair"));
        let add_pair_sym = table.symbols.lookup("dep::add_pair").expect("dep::add_pair sym");
        assert!(table.cold.pools().ext.view().extern_fns.iter().any(|ef| ef.local_name == add_pair_sym && ef.link_name.starts_with("_R")));
        assert!((state.extern_fn_sigs.get(&add_pair_sym).expect("sig").fn_flags() & FN_FLAG_EXTERN) != 0);
        assert!(state.staged_templates.iter().any(|t| t.qual_name == "dep::inc"));
        assert!(table.cold.pools().proc_macro_defs.iter().any(|pm| table.symbols.resolve(pm.macro_name) == "MyDerive"));
    }
}
