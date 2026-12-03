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

mod cli;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    cli::run(&args);
}
