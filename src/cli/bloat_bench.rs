//! Diagnostic, profiling, fuzzing, and benchmark CLI handlers: `bloat`, `inspect`, `fuzz`, and `bench`.

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use super::project::{die, load_project};
use rux::core::pod_ast::{ExprView, FunctionSignature, PodExpr, PodStmt};
use rux::core::slab_arena::{ConcurrentPodArena, CHUNK_SIZE, SLAB_BATCH_SIZE};
use rux::core::{ExprId, OptLevel, Span, TargetTriple};
use rux::emit::emit_binary;
use rux::isa::aarch64::Arm64VerifierVm;
use rux::isa::emit_function_object;
use rux::link::StaticLinker;
use rux::service::{dir_byte_size, IncrementalDatabase};
use rux::verify::{DifferentialFuzzer, FuzzConfig};

fn measure_rustc_o_bytes(entry_rs: &Path) -> Option<u64> {
    if !entry_rs.is_file() {
        return None;
    }
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())?;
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

pub fn cmd_bloat(path: &str, opt: OptLevel, target: TargetTriple) {
    let proj = load_project(path);
    let (arg0, arg1) = proj.default_entry_ab(None);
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
    println!(
        "  {:<36} | {:>10} | {:>10} | {:>7}",
        "Function", "Offset", "Bytes", "Share"
    );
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

pub fn cmd_inspect(path: &str) {
    let proj = load_project(path);
    let mir_o0 = proj.lower_mir(OptLevel::O0);
    let mir_o2 = proj.lower_mir(OptLevel::O2);

    println!("==========================================================================================================");
    println!(
        "  Rux Axiomatic Inspector — `{}`",
        proj.resolved_entry.display()
    );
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
        "Function",
        "MIR O0->O2",
        "Inline/CTFE",
        "PhysRegs(x64/a64)",
        "Win64 O0 -> O2",
        "ARM64 O0 -> O2"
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

pub fn cmd_fuzz(cases: usize, seed: u64) {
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

pub fn cmd_bench(budget_bytes: usize) {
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
                slab.alloc_expr(
                    ExprView::IntLit((t * per_thread + i) as i32),
                    Span::new(0, 4),
                );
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
