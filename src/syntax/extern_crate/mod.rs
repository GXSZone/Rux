//! Cross-crate `--extern` metadata loading, pure-Rust `!<arch>\n` `.rlib` extraction,
//! path resolution, and AST/ColdMeta/macro injection for `rux::syntax`.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::syntax`.

mod remap;
mod remap_ast;
mod table;
#[cfg(test)]
mod tests;

pub use remap::inject_extern_crate_items;
pub use table::{
    extract_rmeta_from_rlib, resolve_extern_path, ExternCrateEntry, ExternCrateTable,
    ExternItemKind, InjectedExternState, ResolvedExternItem, StagedExternFnTemplate,
};

use self::table::{qualify_extern_name, up_sym_str};
use crate::core::cold_meta::AstColdMeta;
use crate::core::pod_ast::AstTable;
use crate::core::rmeta::CrateMetadataBlob;
use crate::core::{BorrowKind, TypeId, TypeKind};
use crate::syntax::macro_exp::proc_bridge::ProcMacroEntry;
use crate::syntax::macro_exp::tt::MacroError;
use crate::syntax::macro_exp::MacroExpander;
use crate::syntax::parser::state::ParseError;
use crate::syntax::PodParser;
use std::collections::HashSet;

/// Registers all `#[macro_export] macro_rules!` and `ProcMacroMeta` descriptors from `externs`.
pub fn register_extern_macros(
    externs: &ExternCrateTable,
    expander: &mut MacroExpander,
) -> Result<usize, MacroError> {
    let mut count = 0usize;
    for entry in externs.iter() {
        for mr in &entry.blob.macro_rules {
            count += expander.register_macro_rules(&mr.raw_source)?.len();
        }
        for pm in entry.cold.pools().proc_macro_defs {
            let macro_name = up_sym_str(&entry.blob, pm.macro_name).to_string();
            let fn_name =
                qualify_extern_name(&entry.crate_name, up_sym_str(&entry.blob, pm.fn_name));
            let helper_attrs = pm
                .helper_attrs
                .iter()
                .map(|&s| up_sym_str(&entry.blob, s).to_string())
                .collect();
            expander.register_proc_macro(ProcMacroEntry {
                kind: pm.kind,
                macro_name,
                fn_name,
                helper_attrs,
                plugin_exe: None,
                handler: None,
                fn_body: None,
            });
            count += 1;
        }
    }
    Ok(count)
}

/// Expands `source` using all `#[macro_export] macro_rules!` and proc macros from `externs`
/// with `base_dir` for relative `include*!` path resolution.
pub fn expand_source_with_externs_in_dir(
    source: &str,
    externs: &ExternCrateTable,
    base_dir: Option<&std::path::Path>,
) -> Result<String, MacroError> {
    if externs.is_empty() {
        return Ok(source.to_string());
    }
    let mut expander = MacroExpander::new();
    if let Some(dir) = base_dir {
        expander.set_base_dir(dir);
    }
    let registered = register_extern_macros(externs, &mut expander)?;
    if registered == 0 && !source.contains("macro_rules") {
        return Ok(source.to_string());
    }
    expander.expand_source_macros(source)
}

/// Expands `source` using all `#[macro_export] macro_rules!` and proc macros from `externs`.
pub fn expand_source_with_externs(
    source: &str,
    externs: &ExternCrateTable,
) -> Result<String, MacroError> {
    expand_source_with_externs_in_dir(source, externs, None)
}

fn render_extern_type_predecls(externs: &ExternCrateTable) -> String {
    let mut out = String::new();
    let mut seen_crates = HashSet::new();
    for entry in externs.iter() {
        if !seen_crates.insert(entry.crate_name.clone()) {
            continue;
        }
        if entry.blob.structs.is_empty()
            && entry.blob.enums.is_empty()
            && entry.blob.traits.is_empty()
            && entry.blob.constants.is_empty()
        {
            continue;
        }
        out.push_str(&format!("mod {} {{\n", entry.crate_name));
        for st in &entry.blob.structs {
            let short = up_sym_str(&entry.blob, st.name)
                .rsplit("::")
                .next()
                .unwrap_or("S");
            out.push_str(&format!("  pub struct {} {{ ", short));
            for f in &st.fields {
                out.push_str(&format!(
                    "pub {}: {}, ",
                    up_sym_str(&entry.blob, f.name),
                    format_upstream_type(&entry.blob, &entry.cold, f.ty)
                ));
            }
            out.push_str("}\n");
        }
        for en in &entry.blob.enums {
            let short = up_sym_str(&entry.blob, en.name)
                .rsplit("::")
                .next()
                .unwrap_or("E");
            out.push_str(&format!("  pub enum {} {{ ", short));
            for v in &en.variants {
                out.push_str(up_sym_str(&entry.blob, v.name));
                if !v.payload_types.is_empty() {
                    let args: Vec<String> = v
                        .payload_types
                        .iter()
                        .map(|&t| format_upstream_type(&entry.blob, &entry.cold, t))
                        .collect();
                    out.push_str(&format!("({})", args.join(", ")));
                }
                out.push_str(", ");
            }
            out.push_str("}\n");
        }
        for tr in &entry.blob.traits {
            let short = up_sym_str(&entry.blob, tr.name)
                .rsplit("::")
                .next()
                .unwrap_or("T");
            out.push_str(&format!("  pub trait {} {{}}\n", short));
        }
        for c in &entry.blob.constants {
            let short = up_sym_str(&entry.blob, c.name)
                .rsplit("::")
                .next()
                .unwrap_or("C");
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
            return format!(
                "{}{}",
                if bk == BorrowKind::Mutable { "&mut " } else { "&" },
                format_upstream_type(blob, cold, inner)
            );
        }
    }
    if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
        return format!(
            "{}{}",
            if mutable { "*mut " } else { "*const " },
            format_upstream_type(blob, cold, inner)
        );
    }
    match ty.classify() {
        TypeKind::Struct(idx) => blob
            .structs
            .get(idx)
            .map(|s| {
                up_sym_str(blob, s.name)
                    .rsplit("::")
                    .next()
                    .unwrap_or("i32")
                    .to_string()
            })
            .unwrap_or_else(|| "i32".to_string()),
        TypeKind::Enum(idx) => blob
            .enums
            .get(idx)
            .map(|e| {
                up_sym_str(blob, e.name)
                    .rsplit("::")
                    .next()
                    .unwrap_or("i32")
                    .to_string()
            })
            .unwrap_or_else(|| "i32".to_string()),
        TypeKind::Union(idx) => cold
            .union_def(idx)
            .map(|u| {
                up_sym_str(blob, u.name)
                    .rsplit("::")
                    .next()
                    .unwrap_or("i32")
                    .to_string()
            })
            .unwrap_or_else(|| "i32".to_string()),
        TypeKind::Vec(e) => format!("Vec<{}>", format_upstream_type(blob, cold, e)),
        TypeKind::Map(k, v) => format!(
            "HashMap<{}, {}>",
            format_upstream_type(blob, cold, k),
            format_upstream_type(blob, cold, v)
        ),
        TypeKind::ArrayI32(n) => format!("[i32; {}]", n),
        TypeKind::Array(e, n) => format!("[{}; {}]", format_upstream_type(blob, cold, e), n),
        TypeKind::RawPtr { inner, mutable } => format!(
            "{}{}",
            if mutable { "*mut " } else { "*const " },
            format_upstream_type(blob, cold, inner)
        ),
        TypeKind::Primitive(lbl) => {
            if matches!(lbl, "?" | "Custom" | "T" | "Self") {
                "i32".to_string()
            } else {
                lbl.to_string()
            }
        }
    }
}

/// Parses downstream `source` with all `--extern` macros expanded and upstream items injected.
pub fn parse_module_with_externs(
    source: &str,
    externs: &ExternCrateTable,
) -> Result<(AstTable, InjectedExternState), Vec<ParseError>> {
    let expanded = expand_source_with_externs(source, externs).map_err(|err| {
        vec![ParseError {
            message: err.message().to_string(),
            span: err.span(),
        }]
    })?;
    let pre = render_extern_type_predecls(externs);
    let combined = if pre.is_empty() {
        expanded
    } else {
        format!("{}\n{}", pre, expanded)
    };
    let mut table = PodParser::parse_module(&combined)?;
    let state = inject_extern_crate_items(externs, &mut table);
    Ok((table, state))
}
