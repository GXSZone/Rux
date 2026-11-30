//! # Rux — Orthogonal Thin CLI Driver for Native Rust (`.rs`) Compilation
//!
//! Subcommands:
//! - `rux run <file.rs|crate_dir> [--opt] [--args <a> <b>]`
//! - `rux build <file.rs|crate_dir> [--opt] [--target <triple>] [--args <a> <b>] [--out <path>] [--max-memory <budget>]`
//! - `rux check <file.rs|crate_dir>`
//! - `rux inspect <file.rs|crate_dir>`
//! - `rux fuzz [--cases <n>] [--seed <u64>]`
//! - `rux lsp`
//! - `rux bench [--max-memory <budget>]`

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use rux::core::pod_ast::{AstTable, ExprView, FunctionSignature, PodExpr, PodStmt};
use rux::core::slab_arena::{ConcurrentPodArena, CHUNK_SIZE, SLAB_BATCH_SIZE};
use rux::core::{ExprId, OptLevel, Span, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::isa::emit_function_object;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, DiagnosticRenderer, SemaAnalyzer, SemaReport};
use rux::service::{parse_memory_budget, IncrementalDatabase, LspServer};
use rux::syntax::PodParser;
use rux::verify::{DifferentialFuzzer, FuzzConfig};

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("inspect");

    match cmd {
        "run" => {
            let path = positional_file(&args, "samples/showcase.rs");
            let opt = parse_opt(&args);
            let explicit_ab = parse_explicit_ab(&args);
            cmd_run(path, opt, explicit_ab);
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
            cmd_build(path, opt, target, out, budget, explicit_ab);
        }
        "check" => {
            let path = positional_file(&args, "samples/showcase.rs");
            cmd_check(path);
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
    args.get(2)
        .filter(|s| !s.starts_with("--"))
        .map(|s| s.as_str())
        .unwrap_or(default_path)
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
    println!("  rux run <file.rs|dir> [--opt] [--args <a> <b>]      Compile, link & execute `.rs` on host CPU W^X JIT");
    println!("  rux build <file.rs|dir> [--opt] [--target <triple>] [--args <a> <b>] [--out <path>] [--max-memory <size>]");
    println!("  rux check <file.rs|dir>                             Rust syntax, match exhaustiveness & View-Mask Polonius check");
    println!("  rux inspect <file.rs|dir>                           Inspect POD density, MIR opt, RegAlloc, ICF & 4-OS binaries");
    println!("  rux fuzz [--cases <n>] [--seed <u64>]               Run 4-way differential fuzzing on standard `.rs` kernels");
    println!("  rux lsp                                             Start zero-dependency JSON-RPC 2.0 Rust LSP server (stdio)");
    println!("  rux bench [--max-memory <size>]                     Benchmark lock-free POD Slab & zero-serde OS mmap");
}

struct LoadedProject {
    resolved_entry: PathBuf,
    entry_table: AstTable,
    entry_report: SemaReport,
    extra_modules: Vec<(String, AstTable)>,
}

impl LoadedProject {
    fn lower_mir(&self, opt: OptLevel) -> MirModule {
        if self.extra_modules.is_empty() {
            MirLowerer::lower_module(&self.entry_table, opt)
        } else {
            let mut mods: Vec<(String, AstTable)> =
                Vec::with_capacity(1 + self.extra_modules.len());
            mods.push(("__entry__".to_string(), self.entry_table.clone()));
            mods.extend(self.extra_modules.iter().cloned());
            MirLowerer::lower_program("__entry__", &mods, opt)
        }
    }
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

fn parse_and_sema_file(path: &Path) -> (AstTable, SemaReport) {
    let disp = path.display().to_string();
    let src = fs::read_to_string(path).unwrap_or_else(|e| die(&format!("Read `{}`: {}", disp, e)));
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
    (table, report)
}

fn load_project(entry_path: &str) -> LoadedProject {
    let root = resolve_entry_rs_path(entry_path);
    let base_dir = root.parent().unwrap_or_else(|| Path::new("."));
    let entry_stem = root.file_stem().and_then(|s| s.to_str());
    let (entry_table, entry_report) = parse_and_sema_file(&root);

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
            let (mtable, _) = parse_and_sema_file(&candidate);
            for imp in &mtable.imports {
                let dep = mtable.symbols.resolve(imp.module_name).to_string();
                if !visited.contains(&dep) {
                    queue.push(dep);
                }
            }
            extra_modules.push((mod_name, mtable));
        }
    }

    LoadedProject {
        resolved_entry: root,
        entry_table,
        entry_report,
        extra_modules,
    }
}

fn cmd_check(path: &str) {
    let t0 = Instant::now();
    let proj = load_project(path);
    let (expr_cnt, stmt_cnt, _) = proj.entry_table.pod.footprint();
    println!(
        "[Rux Check] `{}` (+{} deps) -> {} structs, {} enums, {} fns, {} PodExprs (16B), {} PodStmts (16B), {} split-field loans, {} view-mask borrows in {:?}",
        proj.resolved_entry.display(),
        proj.extra_modules.len(),
        proj.entry_table.structs.len(),
        proj.entry_table.enums.len(),
        proj.entry_table.functions.len(),
        expr_cnt,
        stmt_cnt,
        proj.entry_report.split_field_loans,
        proj.entry_report.interproc_view_borrows,
        t0.elapsed()
    );
}

fn cmd_run(path: &str, opt: OptLevel, explicit_ab: Option<(i32, i32)>) {
    let t0 = Instant::now();
    let proj = load_project(path);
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

fn cmd_build(
    path: &str,
    opt: OptLevel,
    target: TargetTriple,
    custom_out: Option<String>,
    budget: Option<usize>,
    explicit_ab: Option<(i32, i32)>,
) {
    let t0 = Instant::now();
    let mut proj = load_project(path);
    let (arg0, arg1) = default_entry_ab(&proj.entry_table, explicit_ab);
    let mir_mod = proj.lower_mir(opt);
    let image =
        StaticLinker::link_standalone(&mir_mod, target, opt).unwrap_or_else(|e| die(&e));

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
    let out_path = custom_out.unwrap_or_else(|| format!("target/{}{}", stem, target.default_ext()));

    let bin = emit_binary(&image, arg0, arg1).unwrap_or_else(|e| die(&e));
    write_binary_to_file(&bin, &out_path).unwrap_or_else(|e| die(&e));

    println!(
        "[Rux Build ({:?}, target={})] `{}` -> `{}` ({} Bytes, entry=0x{:X}, ICF={}->{}, time={:?})",
        opt,
        target.as_str(),
        proj.resolved_entry.display(),
        out_path,
        bin.bytes.len(),
        bin.entry_vaddr,
        image.icf.total_functions,
        image.icf.unique_functions,
        t0.elapsed()
    );
    if let Some(b) = budget {
        println!(
            "  [Memory Governance] budget={}B, evicted_pod_ast={}B",
            b, reclaimed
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
