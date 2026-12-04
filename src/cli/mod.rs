//! Orthogonal CLI argument parsing, usage help, and subcommand dispatch.

mod bloat_bench;
mod commands;
mod project;
mod rustc_args;

use bloat_bench::{cmd_bench, cmd_bloat, cmd_fuzz, cmd_inspect};
use commands::{cmd_build, cmd_cache, cmd_check, cmd_clean, cmd_run, cmd_test};
use project::die;
use rux::core::{OptLevel, TargetTriple};
use rux::service::{parse_memory_budget, LspServer, DEFAULT_MAX_CACHE_BYTES};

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

fn parse_u64_seed(args: &[String], default_seed: u64) -> u64 {
    flag_val(args, "--seed")
        .and_then(|s| {
            if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).ok()
            } else {
                s.parse::<u64>().ok()
            }
        })
        .unwrap_or(default_seed)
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

/// Dispatches CLI arguments across all Rux compilation, inspection, and benchmark subcommands.
pub fn run(args: &[String]) {
    if rustc_args::should_dispatch_rustc(args) {
        let inv = rustc_args::RustcInvocation::parse(args).unwrap_or_else(|e| die(&e));
        if inv.version_only {
            println!("rustc 1.84.0-rux");
            if inv.verbose {
                println!("binary: rux");
                println!("host: {}", TargetTriple::host().rustc_triple());
                println!("release: 1.84.0-rux");
            }
            return;
        }
        if !inv.prints.is_empty() {
            for p in &inv.prints {
                match p {
                    rustc_args::PrintKind::CrateName => {
                        println!("{}", inv.crate_name.as_deref().unwrap_or("main"));
                    }
                    _ => println!("{:?}", p),
                }
            }
            return;
        }
        die("rustc driver compilation pipeline pending Wave C4 W1");
    }
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("inspect");
    let no_cache = args.iter().any(|a| a == "--no-cache");
    let max_cache = flag_val(args, "--max-cache")
        .map(|s| parse_memory_budget(&s).unwrap_or_else(|e| die(&e)))
        .unwrap_or(DEFAULT_MAX_CACHE_BYTES);

    match cmd {
        "run" => {
            let path = positional_file(args, "samples/showcase.rs");
            cmd_run(path, parse_opt(args), parse_explicit_ab(args), no_cache);
        }
        "build" => {
            let path = positional_file(args, "samples/showcase.rs");
            let target = flag_val(args, "--target")
                .map(|s| TargetTriple::parse(&s).unwrap_or_else(|e| die(&e)))
                .unwrap_or_else(TargetTriple::host);
            let out = flag_val(args, "--out");
            let budget = flag_val(args, "--max-memory")
                .map(|s| parse_memory_budget(&s).unwrap_or_else(|e| die(&e)));
            cmd_build(
                path,
                parse_opt(args),
                target,
                out,
                budget,
                parse_explicit_ab(args),
                no_cache,
                max_cache,
            );
        }
        "check" => {
            cmd_check(positional_file(args, "samples/showcase.rs"), no_cache);
        }
        "test" => {
            cmd_test(positional_file(args, "."), parse_opt(args), no_cache);
        }
        "cache" => {
            cmd_cache(positional_file(args, "."));
        }
        "clean" => {
            cmd_clean(positional_file(args, "."));
        }
        "bloat" => {
            let path = positional_file(args, "samples/showcase.rs");
            let opt = if args.iter().any(|a| a == "-O0" || a == "--O0") {
                OptLevel::O0
            } else {
                OptLevel::O2
            };
            let target = flag_val(args, "--target")
                .map(|s| TargetTriple::parse(&s).unwrap_or_else(|e| die(&e)))
                .unwrap_or_else(TargetTriple::host);
            cmd_bloat(path, opt, target);
        }
        "inspect" => {
            cmd_inspect(positional_file(args, "samples/showcase.rs"));
        }
        "fuzz" => {
            let cases = flag_val(args, "--cases")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let seed = parse_u64_seed(args, 0x5255_585F_4655_5A5A);
            cmd_fuzz(cases, seed);
        }
        "lsp" => {
            let mut srv = LspServer::new();
            if let Err(e) = srv.run_stdio() {
                die(&format!("LSP server error: {}", e));
            }
        }
        "bench" => {
            let budget = flag_val(args, "--max-memory")
                .map(|s| parse_memory_budget(&s).unwrap_or_else(|e| die(&e)))
                .unwrap_or(48 * 1024);
            cmd_bench(budget);
        }
        _ => print_help(),
    }
}
