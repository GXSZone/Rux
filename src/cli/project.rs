//! Project discovery, source parsing, semantic analysis, and read-only cache helpers for the CLI.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use rux::core::ext_meta::CfgEnv;
use rux::core::hash::fnv1a_64;
use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::link::ext::ExtLinkOptions;
use rux::mir::{MirLowerer, MirModule};
use rux::sema::{populate_ast_view_masks, DiagnosticRenderer, SemaAnalyzer, SemaReport};
use rux::service::RuxCacheFile;
use rux::syntax::PodParser;

pub fn die(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    std::process::exit(1);
}

pub struct ModuleUnit {
    pub name: String,
    pub rel_path: String,
    pub source_hash: u64,
    pub table: AstTable,
}

pub struct LoadedProject {
    pub project_root: PathBuf,
    pub resolved_entry: PathBuf,
    pub entry_rel_path: String,
    pub entry_source_hash: u64,
    pub entry_table: AstTable,
    pub entry_report: SemaReport,
    pub extra_modules: Vec<ModuleUnit>,
}

impl LoadedProject {
    pub fn lower_mir(&self, opt: OptLevel) -> MirModule {
        if self.extra_modules.is_empty() {
            MirLowerer::lower_module(&self.entry_table, opt)
        } else {
            let mut mods: Vec<(String, AstTable)> =
                Vec::with_capacity(1 + self.extra_modules.len());
            mods.push(("__entry__".to_string(), self.entry_table.clone()));
            for u in &self.extra_modules {
                mods.push((u.name.clone(), u.table.clone()));
            }
            MirLowerer::lower_program("__entry__", &mods, opt)
        }
    }

    pub fn cache_path(&self) -> PathBuf {
        self.project_root.join("target").join(".ruxcache")
    }

    pub fn has_ext_metadata(&self) -> bool {
        let has_ext = |t: &AstTable| {
            let v = t.cold.pools().ext.view();
            !v.extern_fns.is_empty()
                || !v.extern_statics.is_empty()
                || !v.fn_exports.is_empty()
                || !v.link_libs.is_empty()
        };
        has_ext(&self.entry_table) || self.extra_modules.iter().any(|u| has_ext(&u.table))
    }

    pub fn ext_link_options(&self) -> ExtLinkOptions {
        let mut opts = ExtLinkOptions::default();
        let collect = |t: &AstTable, out: &mut ExtLinkOptions| {
            for lib in t.cold.pools().ext.view().link_libs {
                if !out
                    .link_libs
                    .iter()
                    .any(|(name, kind)| name == &lib.name && *kind == lib.kind)
                {
                    out.link_libs.push((lib.name.clone(), lib.kind));
                }
            }
        };
        collect(&self.entry_table, &mut opts);
        for u in &self.extra_modules {
            collect(&u.table, &mut opts);
        }
        opts
    }

    pub fn default_entry_ab(&self, explicit: Option<(i32, i32)>) -> (i32, i32) {
        if let Some(pair) = explicit {
            return pair;
        }
        let main_has_params = self
            .entry_table
            .functions
            .iter()
            .find(|f| self.entry_table.symbols.resolve(f.name) == "main")
            .or_else(|| self.entry_table.functions.first())
            .map(|f| !f.params.is_empty())
            .unwrap_or(false);
        if main_has_params {
            (10, 4)
        } else {
            (0, 0)
        }
    }
}

pub fn resolve_project_root(raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_dir() {
        return p.to_path_buf();
    }
    if p.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") {
        return p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    }
    if let Some(parent) = p.parent() {
        if matches!(
            parent.file_name().and_then(|s| s.to_str()),
            Some("src") | Some("tests")
        ) {
            return parent.parent().unwrap_or(parent).to_path_buf();
        }
        if !parent.as_os_str().is_empty() {
            return parent.to_path_buf();
        }
    }
    PathBuf::from(".")
}

pub fn relative_display_path(root: &Path, file: &Path) -> String {
    file.strip_prefix(root)
        .unwrap_or(file)
        .to_string_lossy()
        .replace('\\', "/")
}

fn resolve_entry_rs_path(raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") {
        let dir = p.parent().unwrap_or_else(|| Path::new("."));
        let src_main = dir.join("src").join("main.rs");
        if src_main.exists() {
            return src_main;
        }
        let flat_main = dir.join("main.rs");
        if flat_main.exists() {
            return flat_main;
        }
    }
    if p.is_dir() {
        let src_main = p.join("src").join("main.rs");
        if src_main.exists() {
            return src_main;
        }
        let src_lib = p.join("src").join("lib.rs");
        if src_lib.exists() {
            return src_lib;
        }
        let flat_main = p.join("main.rs");
        if flat_main.exists() {
            return flat_main;
        }
    }
    p.to_path_buf()
}

fn resolve_rust_submodule(
    base_dir: &Path,
    entry_stem: Option<&str>,
    mod_name: &str,
    path_override: Option<&str>,
) -> Option<PathBuf> {
    super::mod_flatten::resolve_rust_submodule(base_dir, entry_stem, mod_name, path_override)
}

fn parse_and_sema_source(disp: &str, src: &str, cfg_env: Option<&CfgEnv>) -> (AstTable, SemaReport, u64) {
    let src_hash = fnv1a_64(src.as_bytes());
    let parsed = match cfg_env {
        Some(env) => PodParser::parse_module_with_cfg(src, env),
        None => PodParser::parse_module(src),
    };
    let mut table = parsed.unwrap_or_else(|errs| {
        for err in &errs {
            eprint!(
                "{}",
                DiagnosticRenderer::render_syntax(disp, src, &err.message, err.span)
            );
        }
        std::process::exit(1);
    });
    populate_ast_view_masks(&mut table);
    let report = SemaAnalyzer::analyze(&table);
    for d in &report.diagnostics {
        eprint!("{}", DiagnosticRenderer::render_sema(disp, src, d));
    }
    if !report.is_ok() {
        std::process::exit(1);
    }
    (table, report, src_hash)
}

fn parse_and_sema_file(path: &Path, cfg_env: Option<&CfgEnv>) -> (AstTable, SemaReport, u64) {
    let disp = path.display().to_string();
    let src = fs::read_to_string(path).unwrap_or_else(|e| die(&format!("Read `{}`: {}", disp, e)));
    parse_and_sema_source(&disp, &src, cfg_env)
}

pub fn load_project(entry_path: &str) -> LoadedProject {
    load_project_for_target(entry_path, TargetTriple::host())
}

pub fn load_project_for_target(entry_path: &str, target: TargetTriple) -> LoadedProject {
    let cross_cfg = (target != TargetTriple::host()).then(|| CfgEnv::new(target));
    let project_root = resolve_project_root(entry_path);
    let root = resolve_entry_rs_path(entry_path);
    let base_dir = root.parent().unwrap_or_else(|| Path::new("."));
    let entry_stem = root.file_stem().and_then(|s| s.to_str());
    let disp = root.display().to_string();
    let raw_src = fs::read_to_string(&root).unwrap_or_else(|e| die(&format!("Read `{}`: {}", disp, e)));
    let (entry_table, entry_report, entry_source_hash) = if super::mod_flatten::needs_crate_flattening(&raw_src) {
        let host_cfg = CfgEnv::new(target);
        let mut dep_paths = Vec::new();
        let flat_src = super::mod_flatten::flatten_crate_source(&root, &raw_src, &host_cfg, &mut dep_paths);
        parse_and_sema_source(&disp, &flat_src, Some(&host_cfg))
    } else {
        parse_and_sema_source(&disp, &raw_src, cross_cfg.as_ref())
    };
    let entry_rel_path = relative_display_path(&project_root, &root);

    let mut visited = HashSet::new();
    if let Some(stem) = entry_stem {
        visited.insert(stem.to_string());
    }

    let mut queue = Vec::new();
    super::mod_flatten::collect_submod_imports(&entry_table, &visited, &mut queue);

    let mut extra_modules = Vec::new();
    while let Some((mod_name, path_ov)) = queue.pop() {
        if !visited.insert(mod_name.clone()) {
            continue;
        }
        if let Some(candidate) = resolve_rust_submodule(base_dir, entry_stem, &mod_name, path_ov.as_deref()) {
            let (mtable, _, mhash) = parse_and_sema_file(&candidate, cross_cfg.as_ref());
            super::mod_flatten::collect_submod_imports(&mtable, &visited, &mut queue);
            let rel_path = relative_display_path(&project_root, &candidate);
            extra_modules.push(ModuleUnit {
                name: mod_name,
                rel_path,
                source_hash: mhash,
                table: mtable,
            });
        }
    }

    LoadedProject {
        project_root,
        resolved_entry: root,
        entry_rel_path,
        entry_source_hash,
        entry_table,
        entry_report,
        extra_modules,
    }
}

pub fn try_readonly_cache(path: &Path, no_cache: bool) -> Option<RuxCacheFile> {
    if no_cache || !path.exists() {
        return None;
    }
    RuxCacheFile::open_readonly(path).ok()
}
