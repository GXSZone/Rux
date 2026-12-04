//! # `service::rmeta` -- `.rmeta` (`RUXM01`) Artifact Codec & SVH Verification
//!
//! Serializes a compiled crate's public declarations, `RUXAST01`+`RUXAUX01` POD pool,
//! `AstColdMeta` snapshot, deterministic SVH, and mangled export table into a compact
//! `.rmeta` (`RUXM01`) binary artifact, and verifies transitive dependency SVHs (`E0460`).

use crate::core::cold_meta::{CrateAttrQuery, InlineHint};
use crate::core::ext_meta::{CrateType, ExternAbi, FnExportMeta};
use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{validate_ruxast_bytes, AstTable};
use crate::core::rmeta::{
    compute_crate_svh, decode_rmeta_blob, encode_cold_meta_snapshot, encode_exports_section,
    mangle_crate_pub_symbol, mangle_mono_symbol, CrateExportEntry, CrateMetadataBlob,
    ExportItemKind, ExportedMacroRule, ExternCrateRef, RmetaHeader, RMETA_FLAG_HAS_EXTERN_LIBS,
    RMETA_FLAG_HAS_GENERICS, RMETA_FLAG_HAS_PROC_MACROS, RMETA_FLAG_NO_STD, RUXM01_MAGIC,
    RUXM01_VERSION,
};
use crate::core::{SymbolId, TargetTriple};
use std::collections::HashMap;

pub const EDITION_2015: u8 = 0;
pub const EDITION_2018: u8 = 1;
pub const EDITION_2021: u8 = 2;
pub const EDITION_2024: u8 = 3;

/// Parses a Rust edition string (`"2015"`, `"2018"`, `"2021"`, `"2024"`) into its wire code.
pub fn parse_edition_code(edition: &str) -> Result<u8, String> {
    match edition.trim() {
        "2015" => Ok(EDITION_2015),
        "2018" => Ok(EDITION_2018),
        "2021" => Ok(EDITION_2021),
        "2024" => Ok(EDITION_2024),
        other => Err(format!(
            "Unsupported Rust edition `{}`; expected 2015, 2018, 2021, or 2024",
            other
        )),
    }
}

/// Returns the canonical edition year string for a wire edition code.
#[inline]
pub const fn edition_label(code: u8) -> &'static str {
    match code {
        EDITION_2015 => "2015",
        EDITION_2018 => "2018",
        EDITION_2021 => "2021",
        EDITION_2024 => "2024",
        _ => "unknown",
    }
}

/// Converts a [`TargetTriple`] into its compact `RmetaHeader::target_id` wire byte.
#[inline]
pub const fn triple_to_target_id(target: TargetTriple) -> u8 {
    match target {
        TargetTriple::X86_64Windows => 0,
        TargetTriple::X86_64Linux => 1,
        TargetTriple::AArch64Linux => 2,
        TargetTriple::AArch64MacOS => 3,
    }
}

/// Converts a `RmetaHeader::target_id` wire byte back into [`TargetTriple`].
pub fn target_id_to_triple(target_id: u8) -> Result<TargetTriple, String> {
    match target_id {
        0 => Ok(TargetTriple::X86_64Windows),
        1 => Ok(TargetTriple::X86_64Linux),
        2 => Ok(TargetTriple::AArch64Linux),
        3 => Ok(TargetTriple::AArch64MacOS),
        other => Err(format!("Unknown RUXM01 target_id {}", other)),
    }
}

/// Inputs required to build a `.rmeta` (`RUXM01`) binary artifact for a compiled crate.
#[derive(Debug, Clone)]
pub struct RmetaBuildInput<'a> {
    pub ast: &'a AstTable,
    pub crate_name: &'a str,
    pub target: TargetTriple,
    pub edition: u8,
    pub metadata_flag: Option<&'a str>,
    pub crate_type: CrateType,
    pub deps: &'a [ExternCrateRef],
    pub macro_rules: &'a [ExportedMacroRule],
    /// Optional explicit `(local_name, mangled_symbol)` pairs overriding auto-mangling.
    pub exported_symbols: &'a [(String, String)],
}

impl<'a> RmetaBuildInput<'a> {
    /// Creates a build descriptor with default 2021 edition and empty optional slices.
    #[inline]
    pub fn new(ast: &'a AstTable, crate_name: &'a str, target: TargetTriple) -> Self {
        Self {
            ast,
            crate_name,
            target,
            edition: EDITION_2021,
            metadata_flag: None,
            crate_type: CrateType::Rlib,
            deps: &[],
            macro_rules: &[],
            exported_symbols: &[],
        }
    }
}

/// Computes the deterministic Strict Version Hash (`SVH`) for an `RmetaBuildInput`.
pub fn compute_input_svh(input: &RmetaBuildInput<'_>) -> u64 {
    let mut iface = Vec::with_capacity(64);
    iface.extend_from_slice(&input.ast.interface_hash().to_le_bytes());
    iface.push(triple_to_target_id(input.target));
    iface.push(input.crate_type as u8);
    iface.push(input.edition);
    for mr in input.macro_rules {
        iface.extend_from_slice(&(mr.name.len() as u32).to_le_bytes());
        iface.extend_from_slice(mr.name.as_bytes());
        iface.extend_from_slice(&(mr.raw_source.len() as u32).to_le_bytes());
        iface.extend_from_slice(mr.raw_source.as_bytes());
    }
    for (local, mangled) in input.exported_symbols {
        iface.extend_from_slice(&(local.len() as u32).to_le_bytes());
        iface.extend_from_slice(local.as_bytes());
        iface.extend_from_slice(&(mangled.len() as u32).to_le_bytes());
        iface.extend_from_slice(mangled.as_bytes());
    }
    compute_crate_svh(input.crate_name, input.metadata_flag, &iface, input.deps)
}

fn compute_fn_sig_hash(
    ast: &AstTable,
    crate_name: &str,
    fn_idx: usize,
    abi: ExternAbi,
) -> u64 {
    let func = &ast.functions[fn_idx];
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(crate_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(ast.symbols.resolve(func.name).as_bytes());
    buf.push(0);
    buf.push(abi as u8);
    buf.push(u8::from(func.is_generic));
    if let Some(st_idx) = func.receiver_struct {
        buf.push(1);
        if let Some(st) = ast.structs.get(st_idx) {
            buf.extend_from_slice(ast.symbols.resolve(st.name).as_bytes());
        }
    } else {
        buf.push(0);
    }
    buf.extend_from_slice(&(func.params.len() as u32).to_le_bytes());
    for &(param_sym, param_ty) in &func.params {
        buf.extend_from_slice(ast.symbols.resolve(param_sym).as_bytes());
        buf.push(0);
        buf.extend_from_slice(ast.format_type(param_ty).as_bytes());
        buf.push(0);
    }
    buf.extend_from_slice(ast.format_type(func.return_ty).as_bytes());
    if let Some(bounds) = ast.cold.fn_trait_bounds(fn_idx) {
        buf.extend_from_slice(&(bounds.generic_params.len() as u32).to_le_bytes());
        for gp in &bounds.generic_params {
            buf.extend_from_slice(ast.symbols.resolve(gp.name).as_bytes());
            buf.push(gp.kind as u8);
        }
    }
    fnv1a_64(&buf)
}

fn compute_named_item_sig_hash(crate_name: &str, kind_tag: u8, name: &str) -> u64 {
    let mut buf = Vec::with_capacity(crate_name.len() + name.len() + 4);
    buf.push(kind_tag);
    buf.extend_from_slice(crate_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(name.as_bytes());
    fnv1a_64(&buf)
}

fn resolve_fn_export_spec(
    ast: &AstTable,
    fn_idx: usize,
) -> (ExternAbi, Option<&FnExportMeta>) {
    let idx_u32 = fn_idx as u32;
    let export_meta = ast
        .cold
        .pools()
        .ext
        .fn_exports
        .iter()
        .find(|meta| meta.fn_idx == idx_u32);
    let abi = export_meta.map_or(ExternAbi::Rust, |m| m.abi);
    (abi, export_meta)
}

fn fn_has_generic_params(ast: &AstTable, fn_idx: usize) -> bool {
    if ast.functions[fn_idx].is_generic {
        return true;
    }
    ast.cold
        .fn_trait_bounds(fn_idx)
        .is_some_and(|b| !b.generic_params.is_empty())
}

/// Collects deterministic `(local_name, mangled_link_name)` pairs for all non-generic
/// exported functions in `ast` (matching `_R<svh8>_...` or explicit `#[no_mangle]`/`#[export_name]`).
pub fn collect_exported_fn_symbols(
    ast: &AstTable,
    crate_name: &str,
    svh: u64,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (idx, func) in ast.functions.iter().enumerate() {
        if ast.fn_attrs(idx).is_test || fn_has_generic_params(ast, idx) {
            continue;
        }
        let fn_name = ast.symbols.resolve(func.name);
        let (_, export_meta) = resolve_fn_export_spec(ast, idx);
        let link_name = if let Some(meta) = export_meta {
            if let Some(ref custom) = meta.export_name {
                custom.clone()
            } else if meta.no_mangle {
                fn_name.to_string()
            } else {
                let mod_path = func
                    .receiver_struct
                    .and_then(|s_idx| ast.structs.get(s_idx))
                    .map(|s| ast.symbols.resolve(s.name))
                    .unwrap_or("");
                mangle_crate_pub_symbol(svh, crate_name, mod_path, fn_name)
            }
        } else {
            let mod_path = func
                .receiver_struct
                .and_then(|s_idx| ast.structs.get(s_idx))
                .map(|s| ast.symbols.resolve(s.name))
                .unwrap_or("");
            mangle_crate_pub_symbol(svh, crate_name, mod_path, fn_name)
        };
        let local_key = if let Some(st_idx) = func.receiver_struct {
            if let Some(st) = ast.structs.get(st_idx) {
                format!("{}::{}", ast.symbols.resolve(st.name), fn_name)
            } else {
                fn_name.to_string()
            }
        } else {
            fn_name.to_string()
        };
        out.push((local_key, link_name));
    }
    out
}

fn build_export_entries(
    input: &RmetaBuildInput<'_>,
    svh: u64,
) -> (Vec<CrateExportEntry>, bool) {
    let ast = input.ast;
    let override_map: HashMap<&str, &str> = input
        .exported_symbols
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let mut exports = Vec::new();
    let mut has_generics = !ast.cold.pools().trait_exts.is_empty();

    for (idx, func) in ast.functions.iter().enumerate() {
        if ast.fn_attrs(idx).is_test {
            continue;
        }
        let fn_name = ast.symbols.resolve(func.name);
        let is_generic = fn_has_generic_params(ast, idx);
        if is_generic {
            has_generics = true;
        }
        let (abi, export_meta) = resolve_fn_export_spec(ast, idx);
        let inline_hint = ast.cold.fn_attrs(idx).inline_hint;
        let sig_hash = compute_fn_sig_hash(ast, input.crate_name, idx, abi);

        let mod_path = func
            .receiver_struct
            .and_then(|s_idx| ast.structs.get(s_idx))
            .map(|s| ast.symbols.resolve(s.name))
            .unwrap_or("");
        let qualified_key = if mod_path.is_empty() {
            fn_name.to_string()
        } else {
            format!("{}::{}", mod_path, fn_name)
        };

        let link_name = if let Some(&ov) = override_map
            .get(qualified_key.as_str())
            .or_else(|| override_map.get(fn_name))
        {
            ov.to_string()
        } else if is_generic {
            mangle_mono_symbol(sig_hash, &qualified_key)
        } else if let Some(meta) = export_meta {
            if let Some(ref custom) = meta.export_name {
                custom.clone()
            } else if meta.no_mangle {
                fn_name.to_string()
            } else {
                mangle_crate_pub_symbol(svh, input.crate_name, mod_path, fn_name)
            }
        } else {
            mangle_crate_pub_symbol(svh, input.crate_name, mod_path, fn_name)
        };

        exports.push(CrateExportEntry {
            kind: ExportItemKind::Function,
            item_idx: idx as u32,
            name_sym: func.name,
            link_name,
            abi,
            inline_hint,
            is_generic,
            sig_hash,
        });
    }

    for (idx, st) in ast.structs.iter().enumerate() {
        let name = ast.symbols.resolve(st.name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Struct,
            item_idx: idx as u32,
            name_sym: st.name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, "", name),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 1, name),
        });
    }

    for (idx, en) in ast.enums.iter().enumerate() {
        let name = ast.symbols.resolve(en.name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Enum,
            item_idx: idx as u32,
            name_sym: en.name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, "", name),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 2, name),
        });
    }

    for (idx, un) in ast.cold.pools().unions.iter().enumerate() {
        let name = ast.symbols.resolve(un.name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Union,
            item_idx: idx as u32,
            name_sym: un.name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, "", name),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 3, name),
        });
    }

    for (idx, tr) in ast.traits.iter().enumerate() {
        let name = ast.symbols.resolve(tr.name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Trait,
            item_idx: idx as u32,
            name_sym: tr.name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, "", name),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 4, name),
        });
    }

    for (idx, ti) in ast.trait_impls.iter().enumerate() {
        let t_name = ast.symbols.resolve(ti.trait_name);
        let s_name = ast.symbols.resolve(ti.struct_name);
        let combined = format!("{}::{}", t_name, s_name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::TraitImpl,
            item_idx: idx as u32,
            name_sym: ti.trait_name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, t_name, s_name),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 5, &combined),
        });
    }

    for (idx, c) in ast.constants.iter().enumerate() {
        let name = ast.symbols.resolve(c.name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Const,
            item_idx: idx as u32,
            name_sym: c.name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, "", name),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 6, name),
        });
    }

    for (idx, pm) in ast.cold.pools().proc_macro_defs.iter().enumerate() {
        let macro_name = ast.symbols.resolve(pm.macro_name);
        let fn_name = ast.symbols.resolve(pm.fn_name);
        exports.push(CrateExportEntry {
            kind: ExportItemKind::ProcMacro,
            item_idx: idx as u32,
            name_sym: pm.macro_name,
            link_name: mangle_crate_pub_symbol(svh, input.crate_name, "", fn_name),
            abi: ExternAbi::C,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 9, macro_name),
        });
    }

    for (idx, mr) in input.macro_rules.iter().enumerate() {
        let sym = ast.symbols.lookup(&mr.name).unwrap_or(SymbolId(0));
        exports.push(CrateExportEntry {
            kind: ExportItemKind::MacroRules,
            item_idx: idx as u32,
            name_sym: sym,
            link_name: mr.name.clone(),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: compute_named_item_sig_hash(input.crate_name, 10, &mr.name),
        });
    }

    (exports, has_generics)
}

#[inline]
fn pad_align_8(buf: &mut Vec<u8>) {
    let rem = buf.len() % 8;
    if rem != 0 {
        buf.resize(buf.len() + (8 - rem), 0);
    }
}

/// Encodes a complete `.rmeta` (`RUXM01`) binary artifact from `RmetaBuildInput`.
pub fn encode_rmeta_artifact(input: &RmetaBuildInput<'_>) -> Vec<u8> {
    let ast = input.ast;
    let svh = compute_input_svh(input);
    let (exports, has_generics) = build_export_entries(input, svh);

    let mut flags = 0u8;
    if ast.cold.query_crate_attr(CrateAttrQuery::NoStd) {
        flags |= RMETA_FLAG_NO_STD;
    }
    if !ast.cold.pools().proc_macro_defs.is_empty() || input.crate_type == CrateType::ProcMacro {
        flags |= RMETA_FLAG_HAS_PROC_MACROS;
    }
    if has_generics {
        flags |= RMETA_FLAG_HAS_GENERICS;
    }
    if !ast.cold.pools().ext.link_libs.is_empty() {
        flags |= RMETA_FLAG_HAS_EXTERN_LIBS;
    }

    let placeholder_hdr = RmetaHeader {
        magic: RUXM01_MAGIC,
        version: RUXM01_VERSION,
        target_id: triple_to_target_id(input.target),
        crate_type: input.crate_type as u8,
        edition: input.edition,
        flags,
        crate_svh: svh,
        crate_name_off: 0,
        crate_name_len: 0,
        exports_off: 0,
        exports_len: 0,
        ruxast_off: 0,
        ruxast_len: 0,
        cold_off: 0,
        cold_len: 0,
        header_checksum: 0,
    };

    let blob = CrateMetadataBlob {
        header: placeholder_hdr,
        crate_name: input.crate_name.to_string(),
        deps: input.deps.to_vec(),
        link_libs: ast.cold.pools().ext.link_libs.clone(),
        symbols: ast.symbols.iter_strings().to_vec(),
        exports,
        functions: ast.functions.clone(),
        fn_attrs: ast.fn_attrs.clone(),
        structs: ast.structs.clone(),
        enums: ast.enums.clone(),
        traits: ast.traits.clone(),
        trait_impls: ast.trait_impls.clone(),
        constants: ast.constants.clone(),
        imports: ast.imports.clone(),
        macro_rules: input.macro_rules.to_vec(),
        fn_param_borrows: ast.fn_param_borrows.clone(),
        fn_param_muts: ast.fn_param_muts.clone(),
        fn_ret_borrows: ast.fn_ret_borrows.clone(),
        struct_has_drop: ast.struct_has_drop.clone(),
        struct_field_borrows: ast.struct_field_borrows.clone(),
        ruxast_bytes: Vec::new(),
        cold_bytes: Vec::new(),
    };

    let exports_bytes = encode_exports_section(&blob);
    let ruxast_bytes = ast.pod.encode_ruxast_full_snapshot();
    let cold_bytes = encode_cold_meta_snapshot(&ast.cold);
    let name_bytes = input.crate_name.as_bytes();

    let total_est = 64 + name_bytes.len() + exports_bytes.len() + ruxast_bytes.len() + cold_bytes.len() + 32;
    let mut out = Vec::with_capacity(total_est);
    out.resize(64, 0);

    let crate_name_off = out.len() as u32;
    let crate_name_len = name_bytes.len() as u32;
    out.extend_from_slice(name_bytes);
    pad_align_8(&mut out);

    let exports_off = out.len() as u32;
    let exports_len = exports_bytes.len() as u32;
    out.extend_from_slice(&exports_bytes);
    pad_align_8(&mut out);

    let ruxast_off = out.len() as u32;
    let ruxast_len = ruxast_bytes.len() as u32;
    out.extend_from_slice(&ruxast_bytes);
    pad_align_8(&mut out);

    let cold_off = out.len() as u32;
    let cold_len = cold_bytes.len() as u32;
    out.extend_from_slice(&cold_bytes);

    let finalized_hdr = RmetaHeader {
        magic: RUXM01_MAGIC,
        version: RUXM01_VERSION,
        target_id: triple_to_target_id(input.target),
        crate_type: input.crate_type as u8,
        edition: input.edition,
        flags,
        crate_svh: svh,
        crate_name_off,
        crate_name_len,
        exports_off,
        exports_len,
        ruxast_off,
        ruxast_len,
        cold_off,
        cold_len,
        header_checksum: 0,
    }
    .finalize_bytes();
    out[0..64].copy_from_slice(&finalized_hdr);
    out
}

/// Decodes and validates a `.rmeta` (`RUXM01`) binary artifact into [`CrateMetadataBlob`].
pub fn decode_rmeta_artifact(raw: &[u8]) -> Result<CrateMetadataBlob, String> {
    let blob = decode_rmeta_blob(raw)?;
    if !blob.ruxast_bytes.is_empty() {
        validate_ruxast_bytes(&blob.ruxast_bytes)?;
    }
    Ok(blob)
}

/// Verifies direct (`expected`) and transitive (`provided[*].deps`) SVH compatibility.
///
/// Emits rustc-style `error[E0460]` diagnostics whenever a dependency's actual SVH
/// diverges from the SVH recorded when the dependent crate was compiled.
pub fn verify_extern_svh(
    expected: &[ExternCrateRef],
    provided: &[CrateMetadataBlob],
) -> Result<(), String> {
    let by_name: HashMap<&str, &CrateMetadataBlob> = provided
        .iter()
        .map(|blob| (blob.crate_name.as_str(), blob))
        .collect();

    for dep in expected {
        match by_name.get(dep.name.as_str()) {
            None => {
                return Err(format!(
                    "error[E0463]: can't find crate for `{}` (expected SVH `{:016x}`)",
                    dep.name, dep.svh
                ));
            }
            Some(found) if found.header.crate_svh != dep.svh => {
                return Err(format!(
                    "error[E0460]: found possibly newer version of crate `{}` which the current crate depends on (expected SVH `{:016x}`, found SVH `{:016x}`)",
                    dep.name, dep.svh, found.header.crate_svh
                ));
            }
            Some(_) => {}
        }
    }

    for consumer in provided {
        for dep in &consumer.deps {
            if let Some(found) = by_name.get(dep.name.as_str()) {
                if found.header.crate_svh != dep.svh {
                    return Err(format!(
                        "error[E0460]: found possibly newer version of crate `{}` which `{}` depends on (expected SVH `{:016x}`, found SVH `{:016x}`)",
                        dep.name, consumer.crate_name, dep.svh, found.header.crate_svh
                    ));
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cold_meta::{CrateAttrOp, FnColdAttr};
    use crate::core::ext_meta::{ExternLinkLib, LinkLibKind};
    use crate::core::pod_ast::{ConstDef, ExprView, FunctionDef, StmtView, StructDef};
    use crate::core::pod_pool::PodPool;
    use crate::core::{Span, StructFieldDef, TypeId};

    fn sample_ast() -> AstTable {
        let mut ast = AstTable::default();
        let foo_sym = ast.symbols.intern("add_one");
        let gen_sym = ast.symbols.intern("identity");
        let x_sym = ast.symbols.intern("x");
        let pt_sym = ast.symbols.intern("Point");
        let c_sym = ast.symbols.intern("MAGIC");

        let e_x = ast.pod.push_expr(ExprView::Var(x_sym), Span::new(0, 1));
        let e_one = ast.pod.push_expr(ExprView::IntLit(1), Span::new(2, 3));
        let e_add = ast.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Add,
                lhs: e_x,
                rhs: e_one,
            },
            Span::new(0, 3),
        );
        let (stmt_start, stmt_len) = ast
            .pod
            .push_stmts(&[(StmtView::Return(e_add), Span::new(0, 4))]);

        ast.functions.push(FunctionDef {
            name: foo_sym,
            name_span: Span::new(0, 7),
            params: vec![(x_sym, TypeId::I32)],
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: Span::new(0, 10),
        });
        ast.functions.push(FunctionDef {
            name: gen_sym,
            name_span: Span::new(11, 19),
            params: vec![(x_sym, TypeId::I32)],
            return_ty: TypeId::I32,
            is_generic: true,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: Span::new(11, 25),
        });
        ast.structs.push(StructDef {
            name: pt_sym,
            name_span: Span::new(30, 35),
            fields: vec![StructFieldDef {
                name: x_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(36, 42),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: Span::new(30, 44),
        });
        ast.constants.push(ConstDef {
            name: c_sym,
            value: 42,
            span: Span::new(45, 55),
        });
        ast.cold.apply_crate_attr(CrateAttrOp::NoStd(true));
        ast.cold.set_fn_attr(1, FnColdAttr::Inline(InlineHint::Always));
        ast.cold.pools_mut().ext.register_link_lib(ExternLinkLib {
            name: "m".into(),
            kind: LinkLibKind::Dylib,
            modifiers: Vec::new(),
        });
        ast
    }

    #[test]
    fn rmeta_encode_decode_roundtrip_preserves_ast_cold_and_exports() {
        let ast = sample_ast();
        let deps = vec![ExternCrateRef {
            name: "core_dep".into(),
            svh: 0x0102_0304_0506_0708,
        }];
        let macros = vec![ExportedMacroRule {
            name: "make_val".into(),
            raw_source: "($v:expr) => { $v + 1 };".into(),
        }];
        let input = RmetaBuildInput {
            ast: &ast,
            crate_name: "math_lib",
            target: TargetTriple::X86_64Linux,
            edition: EDITION_2021,
            metadata_flag: Some("meta_v1"),
            crate_type: CrateType::Rlib,
            deps: &deps,
            macro_rules: &macros,
            exported_symbols: &[],
        };

        let raw = encode_rmeta_artifact(&input);
        let blob = decode_rmeta_artifact(&raw).expect("decode rmeta");
        assert_eq!(blob.crate_name, "math_lib");
        assert_eq!(blob.header.version, RUXM01_VERSION);
        assert_eq!(
            target_id_to_triple(blob.header.target_id).unwrap(),
            TargetTriple::X86_64Linux
        );
        assert_eq!(blob.header.edition, EDITION_2021);
        assert_ne!(blob.header.flags & RMETA_FLAG_NO_STD, 0);
        assert_ne!(blob.header.flags & RMETA_FLAG_HAS_GENERICS, 0);
        assert_ne!(blob.header.flags & RMETA_FLAG_HAS_EXTERN_LIBS, 0);
        assert_eq!(blob.deps, deps);
        assert_eq!(blob.macro_rules, macros);
        assert_eq!(blob.functions.len(), 2);
        assert_eq!(blob.structs.len(), 1);
        assert_eq!(blob.constants.len(), 1);

        let fn_export = blob
            .exports
            .iter()
            .find(|e| e.kind == ExportItemKind::Function && !e.is_generic)
            .expect("non-generic fn export");
        assert!(fn_export.link_name.starts_with("_R"));
        assert!(fn_export.link_name.ends_with("_math_lib_add_one"));

        let gen_export = blob
            .exports
            .iter()
            .find(|e| e.kind == ExportItemKind::Function && e.is_generic)
            .expect("generic fn export");
        assert!(gen_export.link_name.starts_with("_RM_"));
        assert_eq!(gen_export.inline_hint, InlineHint::Always);

        let restored_pod = PodPool::decode_ruxast_full_snapshot(&blob.ruxast_bytes).unwrap();
        assert_eq!(restored_pod.footprint().0, ast.pod.footprint().0);
        assert_eq!(restored_pod.footprint().1, ast.pod.footprint().1);

        let restored_cold =
            crate::core::rmeta::decode_cold_meta_snapshot(&blob.cold_bytes).unwrap();
        assert_eq!(restored_cold, ast.cold);
    }

    #[test]
    fn rmeta_svh_changes_on_metadata_flag_and_triggers_e0460() {
        let ast = sample_ast();
        let input_v1 = RmetaBuildInput {
            ast: &ast,
            crate_name: "dep_a",
            target: TargetTriple::X86_64Windows,
            edition: EDITION_2021,
            metadata_flag: Some("v1"),
            crate_type: CrateType::Rlib,
            deps: &[],
            macro_rules: &[],
            exported_symbols: &[],
        };
        let mut input_v2 = input_v1.clone();
        input_v2.metadata_flag = Some("v2");

        let blob_v1 = decode_rmeta_artifact(&encode_rmeta_artifact(&input_v1)).unwrap();
        let blob_v2 = decode_rmeta_artifact(&encode_rmeta_artifact(&input_v2)).unwrap();
        assert_ne!(blob_v1.header.crate_svh, blob_v2.header.crate_svh);

        let expected = vec![ExternCrateRef {
            name: "dep_a".into(),
            svh: blob_v1.header.crate_svh,
        }];
        verify_extern_svh(&expected, &[blob_v1.clone()]).expect("matching SVH");

        let err = verify_extern_svh(&expected, &[blob_v2.clone()])
            .expect_err("mismatched SVH should trigger E0460");
        assert!(err.contains("E0460"), "unexpected error: {}", err);
        assert!(err.contains("dep_a"));

        // Verify transitive SVH mismatch across dependent blobs.
        let consumer_input = RmetaBuildInput {
            ast: &ast,
            crate_name: "consumer",
            target: TargetTriple::X86_64Windows,
            edition: EDITION_2021,
            metadata_flag: None,
            crate_type: CrateType::Bin,
            deps: &expected,
            macro_rules: &[],
            exported_symbols: &[],
        };
        let consumer_blob = decode_rmeta_artifact(&encode_rmeta_artifact(&consumer_input)).unwrap();
        let trans_err = verify_extern_svh(&[], &[consumer_blob, blob_v2])
            .expect_err("transitive SVH mismatch must fail with E0460");
        assert!(trans_err.contains("E0460"), "unexpected error: {}", trans_err);
        assert!(trans_err.contains("consumer"));
    }

    #[test]
    fn rmeta_rejects_corrupted_checksum() {
        let ast = sample_ast();
        let input = RmetaBuildInput::new(&ast, "corrupt_test", TargetTriple::AArch64MacOS);
        let mut raw = encode_rmeta_artifact(&input);
        raw[16] ^= 0xFF;
        let err = decode_rmeta_artifact(&raw).expect_err("corrupted header must fail");
        assert!(err.contains("checksum"));
    }
}
