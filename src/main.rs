//! # Rux — Orthogonal Thin CLI Driver for Native Rust (`.rs`) Compilation
//!
//! Subcommands:
//! - `rux run <file.rs|crate_dir> [--opt] [--no-cache] [--max-cache <size>] [--args <a> <b>]`
//! - `rux build <file.rs|crate_dir> [--opt] [--target <triple>] [--no-cache] [--max-cache <size>] [--args <a> <b>] [--out <path>] [--max-memory <budget>]`
//! - `rux check <file.rs|crate_dir> [--no-cache] [--max-cache <size>]`
//! - `rux test [file.rs|crate_dir] [--opt] [--no-cache] [--max-cache <size>]`
//! - `rux cache [file.rs|crate_dir]`
//! - `rux clean [file.rs|crate_dir]`
//! - `rux bloat <file.rs|crate_dir> [--opt] [--target <triple>]`
//! - `rux inspect <file.rs|crate_dir>`
//! - `rux fuzz [--cases <n>] [--seed <u64>]`
//! - `rux lsp`
//! - `rux bench [--max-memory <budget>]`

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use rux::core::hash::fnv1a_64;
use rux::core::pod_ast::{AstTable, ExprView, FunctionSignature, PodExpr, PodStmt};
use rux::core::slab_arena::{ConcurrentPodArena, CHUNK_SIZE, SLAB_BATCH_SIZE};
use rux::core::{ExprId, OptLevel, Span, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::isa::emit_function_object;
use rux::isa::{ObjectCode, RelocTarget};
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, DiagnosticRenderer, SemaAnalyzer, SemaReport};
use rux::service::{
    clean_target_dir, compute_module_key_hash, dir_byte_size, inspect_cache, parse_memory_budget,
    write_repacked_cache, CacheEntryPayload, IncrementalDatabase, LspServer, RuxCacheFile,
    DEFAULT_MAX_CACHE_BYTES, FLAG_HAS_OBJ,
};
use rux::syntax::PodParser;
use rux::verify::{DifferentialFuzzer, FuzzConfig};

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("inspect");
    let no_cache = args.iter().any(|a| a == "--no-cache");
    let max_cache = flag_val(&args, "--max-cache")
        .map(|s| parse_memory_budget(&s).unwrap_or_else(|e| die(&e)))
        .unwrap_or(DEFAULT_MAX_CACHE_BYTES);

    match cmd {
        "run" => {
            let path = positional_file(&args, "samples/showcase.rs");
            let opt = parse_opt(&args);
            let explicit_ab = parse_explicit_ab(&args);
            cmd_run(path, opt, explicit_ab, no_cache);
        }
        "build" => {
            let path = positional_file(&args, "samples/showcase.rs");
            let opt = parse_opt(&args);
            let target = flag_val(&args, "--target")
                .map(|s| TargetTriple::parse(&s).unwrap_or_else(|e| die(&e)))
                .unwrap_or_else(TargetTriple::host);
            let out = flag_val(&args, "--out");
            let budget = flag_val(&args, "--max-memory")
                .map(|s| parse_memory_budget(&s).unwrap_or_else(|e| die(&e)));
            let explicit_ab = parse_explicit_ab(&args);
            cmd_build(path, opt, target, out, budget, explicit_ab, no_cache, max_cache);
        }
        "check" => {
            let path = positional_file(&args, "samples/showcase.rs");
            cmd_check(path, no_cache);
        }
        "test" => {
            let path = positional_file(&args, ".");
            let opt = parse_opt(&args);
            cmd_test(path, opt, no_cache);
        }
        "cache" => {
            let path = positional_file(&args, ".");
            cmd_cache(path);
        }
        "clean" => {
            let path = positional_file(&args, ".");
            cmd_clean(path);
        }
        "bloat" => {
            let path = positional_file(&args, "samples/showcase.rs");
            let opt = if args.iter().any(|a| a == "-O0" || a == "--O0") {
                OptLevel::O0
            } else {
                OptLevel::O2
            };
            let target = flag_val(&args, "--target")
                .map(|s| TargetTriple::parse(&s).unwrap_or_else(|e| die(&e)))
                .unwrap_or_else(TargetTriple::host);
            cmd_bloat(path, opt, target);
        }
        "inspect" => {
            let path = positional_file(&args, "samples/showcase.rs");
            cmd_inspect(path);
        }
        "fuzz" => {
            let cases = flag_val(&args, "--cases")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let seed = flag_val(&args, "--seed")
                .and_then(|s| {
                    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                        u64::from_str_radix(hex, 16).ok()
                    } else {
                        s.parse::<u64>().ok()
                    }
                })
                .unwrap_or(0x5255_585F_4655_5A5A);
            cmd_fuzz(cases, seed);
        }
        "lsp" => {
            let mut srv = LspServer::new();
            if let Err(e) = srv.run_stdio() {
                die(&format!("LSP server error: {}", e));
            }
        }
        "bench" => {
            let budget = flag_val(&args, "--max-memory")
                .map(|s| parse_memory_budget(&s).unwrap_or_else(|e| die(&e)))
                .unwrap_or(48 * 1024);
            cmd_bench(budget);
        }
        _ => print_help(),
    }
}

fn positional_file<'a>(args: &'a [String], default_path: &'a str) -> &'a str {
    let mut i = 2usize;
    while i < args.len() {
        let a = args[i].as_str();
        if matches!(
            a,
            "--target" | "--out" | "--max-memory" | "--max-cache" | "--cases" | "--seed"
        ) {
            i += 2;
            continue;
        }
        if a == "--args" {
            i += 3;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        return a;
    }
    default_path
}

fn die(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    std::process::exit(1);
}

fn parse_opt(args: &[String]) -> OptLevel {
    if args
        .iter()
        .any(|a| a == "--opt" || a == "--release" || a == "-O2")
    {
        OptLevel::O2
    } else {
        OptLevel::O0
    }
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn parse_explicit_ab(args: &[String]) -> Option<(i32, i32)> {
    args.iter().position(|a| a == "--args").map(|i| {
        let a0 = args
            .get(i + 1)
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let a1 = args
            .get(i + 2)
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        (a0, a1)
    })
}

fn default_entry_ab(table: &AstTable, explicit: Option<(i32, i32)>) -> (i32, i32) {
    if let Some(pair) = explicit {
        return pair;
    }
    let main_has_params = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .or_else(|| table.functions.first())
        .map(|f| !f.params.is_empty())
        .unwrap_or(false);
    if main_has_params {
        (10, 4)
    } else {
        (0, 0)
    }
}

fn print_help() {
    println!("Rux — Zero-Dependency Native Rust (`.rs`) Compiler");
    println!("Commands:");
    println!("  rux run <file.rs|dir> [--opt] [--no-cache] [--max-cache <size>] [--args <a> <b>]");
    println!("  rux build <file.rs|dir> [--opt] [--target <triple>] [--no-cache] [--max-cache <size>] [--args <a> <b>] [--out <path>] [--max-memory <size>]");
    println!("  rux check <file.rs|dir> [--no-cache]");
    println!("  rux test [file.rs|dir] [--opt] [--no-cache]");
    println!("  rux cache [file.rs|dir]");
    println!("  rux clean [file.rs|dir]");
    println!("  rux bloat <file.rs|dir> [--opt] [--target <triple>]");
    println!("  rux inspect <file.rs|dir>");
    println!("  rux fuzz [--cases <n>] [--seed <u64>]");
    println!("  rux lsp");
    println!("  rux bench [--max-memory <budget>]");
}

struct ModuleUnit {
    name: String,
    rel_path: String,
    source_hash: u64,
    table: AstTable,
}

struct LoadedProject {
    project_root: PathBuf,
    resolved_entry: PathBuf,
    entry_rel_path: String,
    entry_source_hash: u64,
    entry_table: AstTable,
    entry_report: SemaReport,
    extra_modules: Vec<ModuleUnit>,
}

impl LoadedProject {
    fn lower_mir(&self, opt: OptLevel) -> MirModule {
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

    fn cache_path(&self) -> PathBuf {
        self.project_root.join("target").join(".ruxcache")
    }
}

fn resolve_project_root(raw: &str) -> PathBuf {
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

fn relative_display_path(root: &Path, file: &Path) -> String {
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

fn resolve_rust_submodule(base_dir: &Path, entry_stem: Option<&str>, mod_name: &str) -> Option<PathBuf> {
    let direct_rs = base_dir.join(format!("{}.rs", mod_name));
    if direct_rs.exists() {
        return Some(direct_rs);
    }
    let nested_mod_rs = base_dir.join(mod_name).join("mod.rs");
    if nested_mod_rs.exists() {
        return Some(nested_mod_rs);
    }
    if let Some(stem) = entry_stem {
        if !matches!(stem, "main" | "lib" | "mod") {
            let sibling_sub = base_dir.join(stem).join(format!("{}.rs", mod_name));
            if sibling_sub.exists() {
                return Some(sibling_sub);
            }
        }
    }
    None
}

fn parse_and_sema_file(path: &Path) -> (AstTable, SemaReport, u64) {
    let disp = path.display().to_string();
    let src = fs::read_to_string(path).unwrap_or_else(|e| die(&format!("Read `{}`: {}", disp, e)));
    let src_hash = fnv1a_64(src.as_bytes());
    let mut table = PodParser::parse_module(&src).unwrap_or_else(|errs| {
        for err in &errs {
            eprint!(
                "{}",
                DiagnosticRenderer::render_syntax(&disp, &src, &err.message, err.span)
            );
        }
        std::process::exit(1);
    });
    populate_ast_view_masks(&mut table);
    let report = SemaAnalyzer::analyze(&table);
    if !report.is_ok() {
        for d in &report.diagnostics {
            eprint!("{}", DiagnosticRenderer::render_sema(&disp, &src, d));
        }
        std::process::exit(1);
    }
    (table, report, src_hash)
}

fn load_project(entry_path: &str) -> LoadedProject {
    let project_root = resolve_project_root(entry_path);
    let root = resolve_entry_rs_path(entry_path);
    let base_dir = root.parent().unwrap_or_else(|| Path::new("."));
    let entry_stem = root.file_stem().and_then(|s| s.to_str());
    let (entry_table, entry_report, entry_source_hash) = parse_and_sema_file(&root);
    let entry_rel_path = relative_display_path(&project_root, &root);

    let mut visited = HashSet::new();
    if let Some(stem) = entry_stem {
        visited.insert(stem.to_string());
    }

    let mut queue: Vec<String> = entry_table
        .imports
        .iter()
        .map(|imp| entry_table.symbols.resolve(imp.module_name).to_string())
        .collect();

    let mut extra_modules = Vec::new();
    while let Some(mod_name) = queue.pop() {
        if !visited.insert(mod_name.clone()) {
            continue;
        }
        if let Some(candidate) = resolve_rust_submodule(base_dir, entry_stem, &mod_name) {
            let (mtable, _, mhash) = parse_and_sema_file(&candidate);
            for imp in &mtable.imports {
                let dep = mtable.symbols.resolve(imp.module_name).to_string();
                if !visited.contains(&dep) {
                    queue.push(dep);
                }
            }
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

fn try_readonly_cache(path: &Path, no_cache: bool) -> Option<RuxCacheFile> {
    if no_cache || !path.exists() {
        return None;
    }
    RuxCacheFile::open_readonly(path).ok()
}

fn cmd_check(path: &str, no_cache: bool) {
    let t0 = Instant::now();
    let proj = load_project(path);
    let cache_note = if let Some(cf) = try_readonly_cache(&proj.cache_path(), no_cache) {
        let key = compute_module_key_hash(&proj.entry_rel_path, TargetTriple::host(), OptLevel::O0, false);
        let hit = cf
            .find_entry(key)
            .filter(|e| e.source_hash == proj.entry_source_hash)
            .and_then(|e| cf.read_ruxast_slice(&e))
            .is_some();
        if hit {
            " [cache hit]"
        } else {
            ""
        }
    } else {
        ""
    };
    let (expr_cnt, stmt_cnt, _) = proj.entry_table.pod.footprint();
    println!(
        "[Rux Check] `{}` (+{} deps) -> {} structs, {} enums, {} fns, {} PodExprs (16B), {} PodStmts (16B), {} split-field loans, {} view-mask borrows in {:?}{}",
        proj.resolved_entry.display(),
        proj.extra_modules.len(),
        proj.entry_table.structs.len(),
        proj.entry_table.enums.len(),
        proj.entry_table.functions.len(),
        expr_cnt,
        stmt_cnt,
        proj.entry_report.split_field_loans,
        proj.entry_report.interproc_view_borrows,
        t0.elapsed(),
        cache_note
    );
}

fn cmd_run(path: &str, opt: OptLevel, explicit_ab: Option<(i32, i32)>, no_cache: bool) {
    let t0 = Instant::now();
    let proj = load_project(path);
    let _ro_cache = try_readonly_cache(&proj.cache_path(), no_cache);
    let (arg0, arg1) = default_entry_ab(&proj.entry_table, explicit_ab);
    let mir_mod = proj.lower_mir(opt);
    let compile_time = t0.elapsed();

    match StaticLinker::link_host_jit(&mir_mod, opt, JitExecutor::host_callbacks())
        .and_then(|img| JitExecutor::execute(&img, arg0, arg1))
    {
        Ok((ret, stdout, exec_time)) => {
            if !stdout.is_empty() {
                print!("{}", stdout);
            }
            println!(
                "[Rux JIT ({:?}, {})] compiled `{}` in {:?}, executed in {:?} => {}",
                opt,
                TargetTriple::host().as_str(),
                proj.resolved_entry.display(),
                compile_time,
                exec_time,
                ret
            );
        }
        Err(_) => {
            let (ret, stdout) = MirVm::execute(&mir_mod, &[arg0, arg1]);
            if !stdout.is_empty() {
                print!("{}", stdout);
            }
            println!("[Rux MirVm ({:?})] => {}", opt, ret);
        }
    }
}

fn compute_deps_iface_hash(ast: &AstTable, iface_map: &HashMap<String, u64>) -> u64 {
    let mut buf = Vec::with_capacity(ast.imports.len() * 16);
    for imp in &ast.imports {
        let dep = ast.symbols.resolve(imp.module_name);
        buf.extend_from_slice(dep.as_bytes());
        buf.push(0);
        let iface = iface_map.get(dep).copied().unwrap_or(0);
        buf.extend_from_slice(&iface.to_le_bytes());
    }
    fnv1a_64(&buf)
}

fn build_with_cache(
    proj: &LoadedProject,
    opt: OptLevel,
    target: TargetTriple,
    no_cache: bool,
    max_cache: usize,
) -> (rux::link::LinkedImage, usize, usize, Option<usize>) {
    let cache_path = proj.cache_path();
    let ro_cache = try_readonly_cache(&cache_path, no_cache);
    let prev_gen = ro_cache.as_ref().map(|c| c.header().generation_seq).unwrap_or(0);
    let next_gen = prev_gen.wrapping_add(1);

    let mut iface_map = HashMap::new();
    iface_map.insert("__entry__".to_string(), proj.entry_table.interface_hash());
    for u in &proj.extra_modules {
        iface_map.insert(u.name.clone(), u.table.interface_hash());
    }

    let total_units = proj.extra_modules.len() + 1;
    let mut all_hits = ro_cache.is_some();
    let mut reachable_keys: HashSet<u64> = HashSet::new();
    let mut unit_meta: Vec<(String, u64, u64, u64, u64, &AstTable)> = Vec::with_capacity(total_units);

    for idx in 0..total_units {
        let is_entry = idx == proj.extra_modules.len();
        let (mod_name, rel_path, src_hash, table) = if is_entry {
            (
                "__entry__".to_string(),
                proj.entry_rel_path.as_str(),
                proj.entry_source_hash,
                &proj.entry_table,
            )
        } else {
            let u = &proj.extra_modules[idx];
            (u.name.clone(), u.rel_path.as_str(), u.source_hash, &u.table)
        };
        let key_hash = compute_module_key_hash(rel_path, target, opt, false);
        reachable_keys.insert(key_hash);
        let iface_hash = table.interface_hash();
        let deps_iface = compute_deps_iface_hash(table, &iface_map);
        let hit = ro_cache
            .as_ref()
            .and_then(|cf| cf.find_entry(key_hash))
            .map(|e| e.source_hash == src_hash && e.deps_interface_hash == deps_iface)
            .unwrap_or(false);
        if !hit {
            all_hits = false;
        }
        unit_meta.push((mod_name, key_hash, src_hash, iface_hash, deps_iface, table));
    }

    let entry_key_hash = unit_meta.last().unwrap().1;
    let cached_program = if all_hits {
        ro_cache.as_ref().and_then(|cf| {
            let entry = cf.find_entry(entry_key_hash)?;
            if (entry.flags & FLAG_HAS_OBJ) != 0 {
                cf.decode_objects(&entry)
            } else {
                None
            }
        })
    } else {
        None
    };

    let (mut image, cache_hits, cache_misses, program_objs, entry_obj_idx) =
        if let Some((entry_off, objs)) = cached_program {
            let img = StaticLinker::link_standalone_objects(&objs, entry_off, target, opt)
                .unwrap_or_else(|e| die(&e));
            (img, total_units, 0usize, objs, entry_off)
        } else {
            let mir_mod = proj.lower_mir(opt);
            let img = StaticLinker::link_standalone(&mir_mod, target, opt)
                .unwrap_or_else(|e| die(&e));
            let objs = if no_cache {
                Vec::new()
            } else {
                StaticLinker::compile_module_objects(&mir_mod, target, opt)
            };
            (img, 0usize, total_units, objs, mir_mod.entry_index)
        };

    let main_has_params = proj
        .entry_table
        .functions
        .iter()
        .find(|f| proj.entry_table.symbols.resolve(f.name) == "main")
        .or_else(|| proj.entry_table.functions.first())
        .map(|f| !f.params.is_empty())
        .unwrap_or(false);
    let has_cli_reloc = program_objs.iter().any(|o| {
        o.relocs
            .iter()
            .any(|r| matches!(r.target, RelocTarget::RuntimeCliArgs))
    });
    if !program_objs.is_empty() {
        image.uses_cli_args = main_has_params || has_cli_reloc;
    }

    let mut payloads: Vec<CacheEntryPayload> = Vec::new();
    if !no_cache {
        for (idx, (mod_name, key_hash, src_hash, iface_hash, deps_iface, table)) in
            unit_meta.into_iter().enumerate()
        {
            let sig = table.signature(&mod_name, None);
            let is_entry = idx + 1 == total_units;
            let (fn_off, objs_slice): (usize, &[ObjectCode]) = if is_entry {
                (entry_obj_idx, &program_objs)
            } else {
                (0, &[])
            };
            payloads.push(CacheEntryPayload::from_module(
                key_hash,
                src_hash,
                iface_hash,
                deps_iface,
                sig,
                &table.pod,
                fn_off,
                objs_slice,
                next_gen,
            ));
        }
    }

    // Release read-only mmap handles before writing the updated `.ruxcache` file on Windows.
    drop(ro_cache);

    let cache_written = if no_cache {
        None
    } else {
        Some(
            write_repacked_cache(&cache_path, payloads, &reachable_keys, max_cache, next_gen)
                .unwrap_or_else(|e| die(&e)),
        )
    };
    (image, cache_hits, cache_misses, cache_written)
}

fn cmd_build(
    path: &str,
    opt: OptLevel,
    target: TargetTriple,
    custom_out: Option<String>,
    budget: Option<usize>,
    explicit_ab: Option<(i32, i32)>,
    no_cache: bool,
    max_cache: usize,
) {
    let t0 = Instant::now();
    let mut proj = load_project(path);
    let (arg0, arg1) = default_entry_ab(&proj.entry_table, explicit_ab);
    let (image, hits, misses, cache_written) =
        build_with_cache(&proj, opt, target, no_cache, max_cache);

    let reclaimed = if budget.is_some() {
        proj.entry_table.pod.govern_memory(true).2
    } else {
        0
    };

    let stem = proj
        .resolved_entry
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|&s| s != "main")
        .or_else(|| {
            Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|&s| s != "Cargo" && s != "." && !s.is_empty())
        })
        .unwrap_or("app");
    let out_path = custom_out.unwrap_or_else(|| {
        let ext = match target {
            TargetTriple::X86_64Windows => ".exe",
            TargetTriple::X86_64Linux => ".x64.elf",
            TargetTriple::AArch64Linux => ".arm64.elf",
            TargetTriple::AArch64MacOS => ".arm64.macho",
        };
        proj.project_root
            .join("target")
            .join(format!("{}{}", stem, ext))
            .display()
            .to_string()
    });

    let bin = emit_binary(&image, arg0, arg1).unwrap_or_else(|e| die(&e));
    write_binary_to_file(&bin, &out_path).unwrap_or_else(|e| die(&e));

    println!(
        "[Rux Build ({:?}, target={})] `{}` -> `{}` ({} Bytes, entry=0x{:X}, ICF={}->{}, cache={}/{}, time={:?})",
        opt,
        target.as_str(),
        proj.resolved_entry.display(),
        out_path,
        bin.bytes.len(),
        bin.entry_vaddr,
        image.icf.total_functions,
        image.icf.unique_functions,
        hits,
        hits + misses,
        t0.elapsed()
    );
    if let Some(bytes) = cache_written {
        println!(
            "  [RuxCache] `{}` = {} B / {} B quota",
            proj.cache_path().display(),
            bytes,
            max_cache
        );
    }
    if let Some(b) = budget {
        println!(
            "  [Memory Governance] budget={}B, evicted_pod_ast={}B",
            b, reclaimed
        );
    }
}

fn collect_test_files(raw_path: &str) -> (PathBuf, Vec<PathBuf>) {
    let p = Path::new(raw_path);
    let root = resolve_project_root(raw_path);
    if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("rs") {
        return (root, vec![p.to_path_buf()]);
    }
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    let src_dir = root.join("src");
    for candidate in [
        src_dir.join("main.rs"),
        src_dir.join("lib.rs"),
        root.join("main.rs"),
    ] {
        if candidate.is_file() && seen.insert(candidate.clone()) {
            files.push(candidate);
        }
    }
    let tests_dir = root.join("tests");
    if tests_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&tests_dir) {
            let mut test_rs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("rs"))
                .collect();
            test_rs.sort();
            for tf in test_rs {
                if seen.insert(tf.clone()) {
                    files.push(tf);
                }
            }
        }
    }
    if files.is_empty() {
        die(&format!("No `.rs` source or test files found under `{}`", raw_path));
    }
    (root, files)
}

fn run_single_test_fn(mir_mod: &mut MirModule, fn_idx: usize, opt: OptLevel) -> Result<(), String> {
    mir_mod.entry_index = fn_idx;
    let img = StaticLinker::link_host_jit(mir_mod, opt, JitExecutor::host_callbacks())?;
    let rep = JitExecutor::execute_audited(&img, 0, 0)?;
    if let Some(line) = rep.assertion_failed {
        return Err(format!("assertion failed at line {}", line));
    }
    if rep.live_allocs != 0 {
        return Err(format!("RAII heap leak detected ({} live allocations)", rep.live_allocs));
    }
    if rep.exit_code != 0 {
        return Err(format!("non-zero exit code {}", rep.exit_code));
    }
    Ok(())
}

fn cmd_test(path: &str, opt: OptLevel, no_cache: bool) {
    let t0 = Instant::now();
    let (project_root, test_files) = collect_test_files(path);
    let _ro_cache = try_readonly_cache(&project_root.join("target").join(".ruxcache"), no_cache);

    let mut passed = 0usize;
    let mut failed = 0usize;

    for file in &test_files {
        let proj = load_project(&file.display().to_string());
        let test_names: Vec<String> = (0..proj.entry_table.functions.len())
            .filter(|&i| proj.entry_table.fn_attrs.get(i).is_some_and(|a| a.is_test))
            .map(|i| proj.entry_table.symbols.resolve(proj.entry_table.functions[i].name).to_string())
            .collect();
        if test_names.is_empty() {
            continue;
        }
        let mut mir_mod = proj.lower_mir(opt);
        let unit_label = relative_display_path(&project_root, file);
        for tname in test_names {
            let full_name = format!("{}::{}", unit_label, tname);
            let Some(mir_idx) = mir_mod.functions.iter().position(|f| f.symbol_name == tname) else {
                println!("test {} ... FAILED (test symbol missing in MIR)", full_name);
                failed += 1;
                continue;
            };
            match run_single_test_fn(&mut mir_mod, mir_idx, opt) {
                Ok(()) => {
                    println!("test {} ... ok", full_name);
                    passed += 1;
                }
                Err(reason) => {
                    println!("test {} ... FAILED ({})", full_name, reason);
                    failed += 1;
                }
            }
        }
    }

    let status = if failed == 0 { "ok" } else { "FAILED" };
    println!(
        "\ntest result: {}. {} passed; {} failed; finished in {:?}",
        status,
        passed,
        failed,
        t0.elapsed()
    );
    if failed > 0 {
        std::process::exit(1);
    }
}

fn cmd_cache(path: &str) {
    let root = resolve_project_root(path);
    let cache_path = root.join("target").join(".ruxcache");
    let rep = inspect_cache(&cache_path);
    println!("Rux Cache Status (`{}`):", rep.path);
    if !rep.exists {
        println!("  exists  : false (0 B)");
        println!("  quota   : {} B", rep.max_bytes);
        return;
    }
    if let Some(err) = rep.error {
        println!("  exists  : true (invalid: {})", err);
        println!("  size    : {} B", rep.file_bytes);
        return;
    }
    println!(
        "  size    : {} B / {} B ({:.1}%)",
        rep.file_bytes,
        rep.max_bytes,
        if rep.max_bytes == 0 {
            0.0
        } else {
            (rep.file_bytes as f64 / rep.max_bytes as f64) * 100.0
        }
    );
    println!("  gen_seq : {}", rep.generation_seq);
    println!("  entries : {}", rep.entries.len());
    for (i, e) in rep.entries.iter().enumerate() {
        println!(
            "  [{:02}] key=0x{:016X} ast={}B obj={}B gen={} flags=0x{:X}",
            i, e.module_key_hash, e.ruxast_len, e.obj_len, e.last_gen, e.flags
        );
    }
}

fn cmd_clean(path: &str) {
    let root = resolve_project_root(path);
    let target_dir = root.join("target");
    let (files, bytes) = clean_target_dir(&target_dir).unwrap_or_else(|e| die(&e));
    println!(
        "[Rux Clean] `{}`: removed {} items ({} B reclaimed)",
        target_dir.display(),
        files,
        bytes
    );
}

fn measure_rustc_o_bytes(entry_rs: &Path) -> Option<u64> {
    if !entry_rs.is_file() {
        return None;
    }
    Command::new("rustc").arg("--version").output().ok().filter(|o| o.status.success())?;
    let tmp_dir = env::temp_dir().join(format!("rux_bloat_cmp_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let out_bin = tmp_dir.join(if cfg!(windows) { "cmp.exe" } else { "cmp" });
    let status = Command::new("rustc")
        .arg("-O")
        .arg(entry_rs)
        .arg("-o")
        .arg(&out_bin)
        .output()
        .ok()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let size = if status {
        fs::metadata(&out_bin).ok().map(|m| m.len())
    } else {
        None
    };
    let _ = fs::remove_dir_all(&tmp_dir);
    size
}

fn cmd_bloat(path: &str, opt: OptLevel, target: TargetTriple) {
    let proj = load_project(path);
    let (arg0, arg1) = default_entry_ab(&proj.entry_table, None);
    let mir_mod = proj.lower_mir(opt);
    let image = StaticLinker::link_standalone(&mir_mod, target, opt).unwrap_or_else(|e| die(&e));
    let bin = emit_binary(&image, arg0, arg1).unwrap_or_else(|e| die(&e));

    let total = bin.bytes.len();
    let container_bytes = total.saturating_sub(image.code.len());
    let pct = |n: usize| -> f64 {
        if total == 0 {
            0.0
        } else {
            (n as f64 / total as f64) * 100.0
        }
    };

    println!("================================================================================");
    println!(
        "  Rux Bloat Report — `{}` ({:?}, {})",
        proj.resolved_entry.display(),
        opt,
        target.as_str()
    );
    println!("================================================================================");
    println!("  Total Binary Size        : {:>8} B (100.0%)", total);
    println!(
        "  Container Headers / IAT  : {:>8} B ({:>5.1}%)",
        container_bytes,
        pct(container_bytes)
    );
    println!(
        "  User Functions           : {:>8} B ({:>5.1}%)",
        image.sections.user_code_bytes,
        pct(image.sections.user_code_bytes)
    );
    println!(
        "  Zero-CRT Runtime Stubs   : {:>8} B ({:>5.1}%)",
        image.sections.runtime_stub_bytes,
        pct(image.sections.runtime_stub_bytes)
    );
    println!(
        "  Read-Only Data (.rodata) : {:>8} B ({:>5.1}%)",
        image.sections.rodata_bytes,
        pct(image.sections.rodata_bytes)
    );
    println!("--------------------------------------------------------------------------------");
    println!("  {:<36} | {:>10} | {:>10} | {:>7}", "Function", "Offset", "Bytes", "Share");
    println!("--------------------------------------------------------------------------------");
    for (name, off, len) in &image.sections.function_spans {
        println!(
            "  {:<36} | 0x{:08X} | {:>8} B | {:>5.1}%",
            name,
            off,
            len,
            pct(*len)
        );
    }

    if proj.extra_modules.is_empty() {
        if let Some(rustc_bytes) = measure_rustc_o_bytes(&proj.resolved_entry) {
            let ratio = rustc_bytes as f64 / total.max(1) as f64;
            println!("--------------------------------------------------------------------------------");
            println!(
                "  Comparison vs `rustc -O` : Rux = {} B vs rustc -O = {} B ({:.1}x smaller)",
                total, rustc_bytes, ratio
            );
        }
    }
    let cargo_target = proj.project_root.join("target");
    if proj.project_root.join("Cargo.toml").exists() && cargo_target.is_dir() {
        let target_bytes = dir_byte_size(&cargo_target);
        println!(
            "  Workspace `target/` disk : {} B ({:.2} MiB)",
            target_bytes,
            target_bytes as f64 / (1024.0 * 1024.0)
        );
    }
}

fn cmd_inspect(path: &str) {
    let proj = load_project(path);
    let mir_o0 = proj.lower_mir(OptLevel::O0);
    let mir_o2 = proj.lower_mir(OptLevel::O2);

    println!("==========================================================================================================");
    println!("  Rux Axiomatic Inspector — `{}`", proj.resolved_entry.display());
    println!("==========================================================================================================");
    println!(
        "POD Density : PodExpr={}B | PodStmt={}B | FunctionSignature={}B | Enums={} | SplitLoans={} | ViewBorrows={}",
        std::mem::size_of::<PodExpr>(),
        std::mem::size_of::<PodStmt>(),
        std::mem::size_of::<FunctionSignature>(),
        proj.entry_table.enums.len(),
        proj.entry_report.split_field_loans,
        proj.entry_report.interproc_view_borrows
    );
    println!("{}", "-".repeat(118));
    println!(
        "{:<20} | {:>10} | {:>12} | {:>14} | {:>15} | {:>15}",
        "Function", "MIR O0->O2", "Inline/CTFE", "PhysRegs(x64/a64)", "Win64 O0 -> O2", "ARM64 O0 -> O2"
    );
    println!("{}", "-".repeat(118));

    for (f0, f2) in mir_o0.functions.iter().zip(mir_o2.functions.iter()) {
        let x64_o0 = emit_function_object(f0, TargetTriple::X86_64Windows, OptLevel::O0);
        let x64_o2 = emit_function_object(f2, TargetTriple::X86_64Windows, OptLevel::O2);
        let a64_o0 = emit_function_object(f0, TargetTriple::AArch64Linux, OptLevel::O0);
        let a64_o2 = emit_function_object(f2, TargetTriple::AArch64Linux, OptLevel::O2);
        println!(
            "{:<20} | {:>4} -> {:<3} | {:>5} / {:<4} | {:>6} / {:<6} | {:>5}B -> {:<5}B | {:>5}B -> {:<5}B",
            f2.symbol_name,
            f2.opt_stats.raw_inst_count,
            f2.opt_stats.opt_inst_count,
            f2.opt_stats.inlined_calls,
            f2.opt_stats.const_eval_calls,
            x64_o2.regalloc.phys_assigned_count,
            a64_o2.regalloc.phys_assigned_count,
            x64_o0.code.len(),
            x64_o2.code.len(),
            a64_o0.code.len(),
            a64_o2.code.len(),
        );
    }

    println!("{}", "-".repeat(106));
    for target in TargetTriple::ALL {
        let img = StaticLinker::link_standalone(&mir_o2, target, OptLevel::O2).unwrap();
        let bin = emit_binary(&img, 10, 4).unwrap();
        let verify_note = if target == TargetTriple::AArch64Linux && !img.has_sys_io {
            format!(
                " (ARM64 Verifier f(10,4)={:?})",
                Arm64VerifierVm::execute_at(&img.code, img.entry_offset, 10, 4).ok()
            )
        } else {
            String::new()
        };
        println!(
            "Target {:<16} => Standalone Binary: {:>5} Bytes | Linked Code+Data: {:>4} Bytes{}",
            target.as_str(),
            bin.bytes.len(),
            img.code.len(),
            verify_note
        );
    }
}

fn cmd_fuzz(cases: usize, seed: u64) {
    let t0 = Instant::now();
    let cfg = FuzzConfig { cases, seed };
    match DifferentialFuzzer::run_suite(cfg) {
        Ok(rep) => {
            println!(
                "[Rux 4-Way Differential Fuzzer] PASS: {} cases (seed=0x{:016X}) in {:?}",
                rep.cases_run,
                seed,
                t0.elapsed()
            );
            println!(
                "  - MIR instructions: O0={} -> O2={} | Native code: x86_64={}B, AArch64={}B | Spill torture cases={}",
                rep.total_mir_insts_o0,
                rep.total_mir_insts_o2,
                rep.total_x86_bytes,
                rep.total_arm64_bytes,
                rep.spill_functions_exercised
            );
        }
        Err(err) => die(&err),
    }
}

fn cmd_bench(budget_bytes: usize) {
    println!("[1/2] 8-Thread Lock-Free ConcurrentPodArena Slab Benchmark");
    let threads = 8usize;
    let per_thread = 25_600usize;
    let total = threads * per_thread;
    let chunks = total.div_ceil(CHUNK_SIZE);

    let arena = Arc::new(ConcurrentPodArena::with_prewarmed_chunks(chunks));
    let bar = Arc::new(Barrier::new(threads + 1));
    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let a = Arc::clone(&arena);
        let b = Arc::clone(&bar);
        handles.push(thread::spawn(move || {
            let mut slab = a.thread_slab();
            b.wait();
            for i in 0..per_thread {
                slab.alloc_expr(ExprView::IntLit((t * per_thread + i) as i32), Span::new(0, 4));
            }
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    for h in handles {
        h.join().unwrap();
    }
    arena.seal_for_reading();
    let elapsed = t0.elapsed();
    println!(
        "  - Allocated {} 16B PodExprs across {} threads (batch={}) in {:?} ({:.2} ns/node)",
        total,
        threads,
        SLAB_BATCH_SIZE,
        elapsed,
        elapsed.as_nanos() as f64 / total as f64
    );

    println!("[2/2] Incremental Watermark Governance & Zero-Serde OS `mmap` Benchmark");
    let t_db = Instant::now();
    let mut db = IncrementalDatabase::with_memory_budget(budget_bytes);
    for i in 0..120 {
        let name = format!("kernel_{}", i);
        let src = format!(
            "fn {}(a: i32, b: i32) -> i32 {{ let mut v: i32 = a * {} + b; if v > 50 {{ return v - 5; }} else {{ return v + 5; }} }}",
            name,
            (i % 13) + 1
        );
        db.set_module_source(&name, &src).unwrap();
        let _ = db
            .query_linked_image(&name, TargetTriple::host(), OptLevel::O2)
            .unwrap();
    }
    let snap = "target/cold_kernel_0.ruxast";
    let mapped = db.offload_to_mmap("kernel_0", snap).unwrap();
    let node0 = db.read_cold_expr("kernel_0", ExprId(0));
    let rep = db.memory_report();
    println!(
        "  - Compiled 120 modules under {}B budget in {:?} -> resident={}B (signatures={}B, active_asts={}, images={})",
        budget_bytes,
        t_db.elapsed(),
        rep.total_resident_bytes,
        rep.signature_bytes,
        rep.hot_ast_modules,
        rep.cached_images
    );
    println!(
        "  - Zero-serde OS mmap `{}` ({}B) -> O(1) read ExprId(0) = {:?}",
        snap, mapped, node0
    );
}
