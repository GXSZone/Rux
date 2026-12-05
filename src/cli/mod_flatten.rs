//! Shared submodule file resolution (including `#[path = "..."]`) and crate-level
//! external-module flattening for unified multi-file `PodParser`/`SemaAnalyzer` visibility.

use rux::core::ext_meta::CfgEnv;
use rux::syntax::{collect_external_mod_decls, SwarLexer, TokenKind};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Resolves a `mod <name>;` declaration to a `.rs` file path, honoring `#[path = "..."]`
/// before falling back to `<dir>/<name>.rs`, `<dir>/<name>/mod.rs`, or `<dir>/<stem>/<name>.rs`.
pub(super) fn resolve_rust_submodule(
    base_dir: &Path,
    entry_stem: Option<&str>,
    mod_name: &str,
    path_override: Option<&str>,
) -> Option<PathBuf> {
    if let Some(rel) = path_override {
        let direct_override = base_dir.join(rel);
        if direct_override.is_file() {
            return Some(direct_override);
        }
        if let Some(stem) = entry_stem.filter(|s| !matches!(*s, "main" | "lib" | "mod")) {
            let nested_override = base_dir.join(stem).join(rel);
            if nested_override.is_file() {
                return Some(nested_override);
            }
        }
        return None;
    }

    let direct_rs = base_dir.join(format!("{mod_name}.rs"));
    if direct_rs.is_file() {
        return Some(direct_rs);
    }
    let nested_mod_rs = base_dir.join(mod_name).join("mod.rs");
    if nested_mod_rs.is_file() {
        return Some(nested_mod_rs);
    }
    entry_stem
        .filter(|s| !matches!(*s, "main" | "lib" | "mod"))
        .map(|s| base_dir.join(s).join(format!("{mod_name}.rs")))
        .filter(|p| p.is_file())
}

fn strip_leading_inner_attrs(src: &str) -> String {
    let toks = SwarLexer::tokenize(src);
    let mut i = 0usize;
    let mut cut = 0usize;
    while i + 2 < toks.len()
        && toks[i].kind == TokenKind::Hash
        && toks[i + 1].kind == TokenKind::Bang
        && toks[i + 2].kind == TokenKind::LBracket
    {
        i += 3;
        let mut depth = 1usize;
        while i < toks.len() && depth > 0 {
            match toks[i].kind {
                TokenKind::LBracket => depth += 1,
                TokenKind::RBracket => depth -= 1,
                TokenKind::Eof => break,
                _ => {}
            }
            cut = toks[i].span.end as usize;
            i += 1;
        }
    }
    if cut == 0 {
        src.to_string()
    } else {
        src[cut..].to_string()
    }
}

fn collect_crate_mod_refs(src: &str) -> HashSet<String> {
    let toks = SwarLexer::tokenize(src);
    let mut refs = HashSet::new();
    let mut i = 0usize;
    while i + 2 < toks.len() {
        if toks[i].kind == TokenKind::Ident
            && toks[i].lexeme(src) == "crate"
            && toks[i + 1].kind == TokenKind::ColonColon
            && toks[i + 2].kind == TokenKind::Ident
        {
            refs.insert(toks[i + 2].lexeme(src).to_string());
        }
        i += 1;
    }
    refs
}

fn topo_order_modules(names: &[String], bodies: &[String]) -> Vec<usize> {
    let n = names.len();
    if n <= 1 {
        return (0..n).collect();
    }
    let name_to_idx: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut indeg = vec![0usize; n];
    for (idx, body) in bodies.iter().enumerate() {
        for dep in collect_crate_mod_refs(body) {
            if let Some(&dep_idx) = name_to_idx.get(dep.as_str()) {
                if dep_idx != idx && !adj[dep_idx].contains(&idx) {
                    adj[dep_idx].push(idx);
                    indeg[idx] += 1;
                }
            }
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut used = vec![false; n];
    while order.len() < n {
        let next = (0..n).find(|&i| !used[i] && indeg[i] == 0).or_else(|| {
            (0..n).find(|&i| !used[i])
        });
        let Some(u) = next else { break };
        used[u] = true;
        order.push(u);
        for &v in &adj[u] {
            indeg[v] = indeg[v].saturating_sub(1);
        }
    }
    order
}

struct FlattenedChild {
    decl_idx: usize,
    name: String,
    vis_prefix: String,
    body: String,
}

fn flatten_source_recursive(
    file_path: &Path,
    src: &str,
    cfg_env: &CfgEnv,
    dep_paths: &mut Vec<PathBuf>,
    active_stack: &mut HashSet<PathBuf>,
    is_entry: bool,
) -> String {
    let decls = collect_external_mod_decls(src, cfg_env);
    if decls.is_empty() {
        return if is_entry {
            src.to_string()
        } else {
            strip_leading_inner_attrs(src)
        };
    }

    let base_dir = file_path.parent().unwrap_or_else(|| Path::new("."));
    let entry_stem = file_path.file_stem().and_then(|s| s.to_str());
    let mut children: Vec<FlattenedChild> = Vec::new();
    let mut active_decl_indices = HashSet::new();
    let mut disabled_decl_indices = HashSet::new();

    for (idx, decl) in decls.iter().enumerate() {
        if decl.cfg_disabled {
            disabled_decl_indices.insert(idx);
            continue;
        }
        let Some(sub_path) = resolve_rust_submodule(
            base_dir,
            entry_stem,
            &decl.name,
            decl.path_override.as_deref(),
        ) else {
            continue;
        };
        let canon = fs::canonicalize(&sub_path).unwrap_or_else(|_| sub_path.clone());
        if !active_stack.insert(canon.clone()) {
            continue;
        }
        let Ok(sub_src) = fs::read_to_string(&sub_path) else {
            active_stack.remove(&canon);
            continue;
        };
        if !dep_paths.contains(&sub_path) {
            dep_paths.push(sub_path.clone());
        }
        let body = flatten_source_recursive(&sub_path, &sub_src, cfg_env, dep_paths, active_stack, false);
        active_stack.remove(&canon);
        active_decl_indices.insert(idx);
        children.push(FlattenedChild {
            decl_idx: idx,
            name: decl.name.clone(),
            vis_prefix: decl.vis_prefix.clone(),
            body,
        });
    }

    if children.is_empty() && disabled_decl_indices.is_empty() {
        return if is_entry {
            src.to_string()
        } else {
            strip_leading_inner_attrs(src)
        };
    }

    let names: Vec<String> = children.iter().map(|c| c.name.clone()).collect();
    let bodies: Vec<String> = children.iter().map(|c| c.body.clone()).collect();
    let order = topo_order_modules(&names, &bodies);
    let first_active_decl = children.first().map(|c| c.decl_idx);

    let mut out = String::with_capacity(src.len() + bodies.iter().map(|b| b.len() + 32).sum::<usize>());
    let mut cursor = 0usize;
    for (idx, decl) in decls.iter().enumerate() {
        if decl.span_start < cursor || decl.span_end > src.len() {
            continue;
        }
        if disabled_decl_indices.contains(&idx) {
            out.push_str(&src[cursor..decl.span_start]);
            cursor = decl.span_end;
            continue;
        }
        if !active_decl_indices.contains(&idx) {
            continue;
        }
        out.push_str(&src[cursor..decl.span_start]);
        if Some(idx) == first_active_decl {
            for &ord_i in &order {
                let ch = &children[ord_i];
                if !ch.vis_prefix.is_empty() {
                    out.push_str(&ch.vis_prefix);
                    out.push(' ');
                }
                out.push_str("mod ");
                out.push_str(&ch.name);
                out.push_str(" {\n");
                out.push_str(&ch.body);
                if !ch.body.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("}\n");
            }
        }
        cursor = decl.span_end;
    }
    if cursor < src.len() {
        out.push_str(&src[cursor..]);
    }
    if is_entry {
        out
    } else {
        strip_leading_inner_attrs(&out)
    }
}

/// Enqueues unvisited external `mod <name>;` declarations from `table` with optional `#[path]` overrides.
pub(super) fn collect_submod_imports(
    table: &rux::core::pod_ast::AstTable,
    visited: &HashSet<String>,
    queue: &mut Vec<(String, Option<String>)>,
) {
    for imp in &table.imports {
        if imp.item_name.is_some() {
            continue;
        }
        let dep = table.symbols.resolve(imp.module_name).to_string();
        if !visited.contains(&dep) {
            let path_ov = table
                .cold
                .mod_path_by_name(imp.module_name)
                .map(|m| m.file_path.clone());
            queue.push((dep, path_ov));
        }
    }
}

/// Recursively flattens external `mod <name>;` and `#[path = "..."] mod <name>;`
/// files into inline modules in topological dependency order, recording loaded files in `dep_paths`.
pub(super) fn flatten_crate_source(
    entry_path: &Path,
    entry_src: &str,
    cfg_env: &CfgEnv,
    dep_paths: &mut Vec<PathBuf>,
) -> String {
    let mut active_stack = HashSet::new();
    let canon = fs::canonicalize(entry_path).unwrap_or_else(|_| entry_path.to_path_buf());
    active_stack.insert(canon);
    flatten_source_recursive(entry_path, entry_src, cfg_env, dep_paths, &mut active_stack, true)
}
