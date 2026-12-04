//! Core CLI subcommand handlers: `check`, `run`, `build`, `test`, `cache`, and `clean`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::debug_opts::{
    attach_source_table_if_debug, emit_binary_with_debug_sidecars, DebugOptions,
};
use super::project::{
    die, load_project, load_project_for_target, relative_display_path, resolve_project_root,
    try_readonly_cache, LoadedProject,
};
use rux::core::hash::fnv1a_64;
use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::JitExecutor;
use rux::isa::{ObjectCode, RelocTarget};
use rux::link::ext::ExtLinkOptions;
use rux::link::{LinkedImage, StaticLinker};
use rux::mir::{MirModule, MirVm};
use rux::service::{
    clean_target_dir, compute_module_key_hash, inspect_cache, write_repacked_cache,
    CacheEntryPayload, FLAG_HAS_OBJ,
};

pub fn cmd_check(path: &str, no_cache: bool) {
    let t0 = Instant::now();
    let proj = load_project(path);
    let cache_note = if let Some(cf) = try_readonly_cache(&proj.cache_path(), no_cache) {
        let key =
            compute_module_key_hash(&proj.entry_rel_path, TargetTriple::host(), OptLevel::O0, false);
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

fn collect_project_source_paths(proj: &LoadedProject) -> Vec<PathBuf> {
    let mut paths = Vec::with_capacity(1 + proj.extra_modules.len());
    paths.push(proj.resolved_entry.clone());
    for unit in &proj.extra_modules {
        paths.push(proj.project_root.join(&unit.rel_path));
    }
    paths
}

pub fn cmd_run(path: &str, opt: OptLevel, explicit_ab: Option<(i32, i32)>, no_cache: bool) {
    let debug_opts = DebugOptions::from_env_subcommand("run", TargetTriple::host())
        .unwrap_or_else(|e| die(&e));
    cmd_run_with_debug(path, opt, explicit_ab, no_cache, debug_opts);
}

pub fn cmd_run_with_debug(
    path: &str,
    opt: OptLevel,
    explicit_ab: Option<(i32, i32)>,
    no_cache: bool,
    debug_opts: DebugOptions,
) {
    let t0 = Instant::now();
    let proj = load_project(path);
    let _ro_cache = try_readonly_cache(&proj.cache_path(), no_cache);
    let (arg0, arg1) = proj.default_entry_ab(explicit_ab);
    let mut mir_mod = proj.lower_mir(opt);
    if debug_opts.is_enabled() {
        let paths = collect_project_source_paths(&proj);
        attach_source_table_if_debug(&mut mir_mod, debug_opts.level, &paths);
    }
    let ext_opts = proj.ext_link_options();
    let compile_time = t0.elapsed();

    match StaticLinker::link_host_jit_with_ext(
        &mir_mod,
        opt,
        JitExecutor::host_callbacks(),
        &ext_opts,
    )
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
    debug_opts: DebugOptions,
) -> (LinkedImage, usize, usize, Option<usize>) {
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
    let cached_program = if all_hits && !proj.has_ext_metadata() && !debug_opts.is_enabled() {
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

    let ext_opts = proj.ext_link_options();
    let (mut image, cache_hits, cache_misses, program_objs, entry_obj_idx) =
        if let Some((entry_off, objs)) = cached_program {
            let img = StaticLinker::link_standalone_objects(&objs, entry_off, target, opt)
                .unwrap_or_else(|e| die(&e));
            (img, total_units, 0usize, objs, entry_off)
        } else {
            let mut mir_mod = proj.lower_mir(opt);
            if debug_opts.is_enabled() {
                let paths = collect_project_source_paths(proj);
                attach_source_table_if_debug(&mut mir_mod, debug_opts.level, &paths);
            }
            let img = StaticLinker::link_standalone_with_ext(&mir_mod, target, opt, &ext_opts)
                .unwrap_or_else(|e| die(&e));
            let objs = if no_cache || debug_opts.is_enabled() {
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
    if !no_cache && !debug_opts.is_enabled() {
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

    let cache_written = if no_cache || debug_opts.is_enabled() {
        None
    } else {
        Some(
            write_repacked_cache(&cache_path, payloads, &reachable_keys, max_cache, next_gen)
                .unwrap_or_else(|e| die(&e)),
        )
    };
    (image, cache_hits, cache_misses, cache_written)
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_build(
    path: &str,
    opt: OptLevel,
    target: TargetTriple,
    custom_out: Option<String>,
    budget: Option<usize>,
    explicit_ab: Option<(i32, i32)>,
    no_cache: bool,
    max_cache: usize,
) {
    let debug_opts =
        DebugOptions::from_env_subcommand("build", target).unwrap_or_else(|e| die(&e));
    cmd_build_with_debug(
        path,
        opt,
        target,
        custom_out,
        budget,
        explicit_ab,
        no_cache,
        max_cache,
        debug_opts,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_build_with_debug(
    path: &str,
    opt: OptLevel,
    target: TargetTriple,
    custom_out: Option<String>,
    budget: Option<usize>,
    explicit_ab: Option<(i32, i32)>,
    no_cache: bool,
    max_cache: usize,
    debug_opts: DebugOptions,
) {
    let t0 = Instant::now();
    let mut proj = load_project_for_target(path, target);
    let (arg0, arg1) = proj.default_entry_ab(explicit_ab);
    let (image, hits, misses, cache_written) =
        build_with_cache(&proj, opt, target, no_cache, max_cache, debug_opts);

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

    let (bin, sidecar_path) = emit_binary_with_debug_sidecars(
        &image,
        arg0,
        arg1,
        Path::new(&out_path),
        debug_opts,
        stem,
    )
    .unwrap_or_else(|e| die(&e));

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
    if let Some(sidecar) = sidecar_path {
        println!(
            "  [DebugInfo ({:?})] `{}`",
            debug_opts.level,
            sidecar.display()
        );
    }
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
        die(&format!(
            "No `.rs` source or test files found under `{}`",
            raw_path
        ));
    }
    (root, files)
}

fn run_single_test_fn(
    mir_mod: &mut MirModule,
    fn_idx: usize,
    opt: OptLevel,
    ext_opts: &ExtLinkOptions,
) -> Result<(), String> {
    mir_mod.entry_index = fn_idx;
    let img =
        StaticLinker::link_host_jit_with_ext(mir_mod, opt, JitExecutor::host_callbacks(), ext_opts)?;
    let rep = JitExecutor::execute_audited(&img, 0, 0)?;
    if let Some(line) = rep.assertion_failed {
        return Err(format!("assertion failed at line {}", line));
    }
    if rep.live_allocs != 0 {
        return Err(format!(
            "RAII heap leak detected ({} live allocations)",
            rep.live_allocs
        ));
    }
    if rep.exit_code != 0 {
        return Err(format!("non-zero exit code {}", rep.exit_code));
    }
    Ok(())
}

pub fn cmd_test(path: &str, opt: OptLevel, no_cache: bool) {
    let t0 = Instant::now();
    let (project_root, test_files) = collect_test_files(path);
    let _ro_cache = try_readonly_cache(&project_root.join("target").join(".ruxcache"), no_cache);

    let mut passed = 0usize;
    let mut failed = 0usize;

    for file in &test_files {
        let proj = load_project(&file.display().to_string());
        let test_names: Vec<String> = (0..proj.entry_table.functions.len())
            .filter(|&i| proj.entry_table.fn_attrs.get(i).is_some_and(|a| a.is_test))
            .map(|i| {
                proj.entry_table
                    .symbols
                    .resolve(proj.entry_table.functions[i].name)
                    .to_string()
            })
            .collect();
        if test_names.is_empty() {
            continue;
        }
        let ext_opts = proj.ext_link_options();
        let mut mir_mod = proj.lower_mir(opt);
        let unit_label = relative_display_path(&project_root, file);
        for tname in test_names {
            let full_name = format!("{}::{}", unit_label, tname);
            let Some(mir_idx) = mir_mod.functions.iter().position(|f| f.symbol_name == tname) else {
                println!("test {} ... FAILED (test symbol missing in MIR)", full_name);
                failed += 1;
                continue;
            };
            match run_single_test_fn(&mut mir_mod, mir_idx, opt, &ext_opts) {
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

pub fn cmd_cache(path: &str) {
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

pub fn cmd_clean(path: &str) {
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
