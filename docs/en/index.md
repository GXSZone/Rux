# Rux Compiler Documentation

**Rux** (`rux` v0.1.0) is a zero-dependency native Rust compiler built on MIT Axiomatic Design principles. It ships with zero external crates in [Cargo.toml](../../Cargo.toml), compiles pure-Rust source files and Cargo workspaces into standalone native executables (`x86_64-windows` PE, `x86_64-linux` ELF, `aarch64-linux` ELF, `aarch64-macos` Mach-O) or executes them via an in-process Host JIT and deterministic MIR/ARM64 verifier VMs.

## Phase D Status (Waves D1–D5 Complete)

- **Self-Hosting Bootstrap (`SH-1` & `SH-2`)**: Stage-0 `target/release/rux.exe` (`--opt --no-cache`) compiles `rux_stage1_core` cleanly and produces 100% bit-exact 17-field JSON hashes across `samples/showcase.rs` and `samples/self_lexer.rs` (`test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact`), while `test_sh2_full_rux_crate_cargo_bootstrap_probe` records the exact Cargo-mode full-crate bootstrap frontier.
- **Zero-Bloat Native Output (Observed Release `--opt --no-cache`)**:
  - `samples/showcase.rs` -> `2048` Bytes on `x86_64-windows` (`825 B` on `x86_64-linux`, `897 B` on `aarch64-linux`, `16640 B` on `aarch64-macos`)
  - `samples/telemetry_engine/src/main.rs` -> `4096` Bytes on `x86_64-windows` (budget `<= 4608 B`)
  - `samples/rpn_calc/src/main.rs` -> `8192` Bytes on `x86_64-windows` (budget `<= 8704 B`)
- **Pure-Rust Real-World Parity**: Multi-file and multi-crate workspace parity validated against host `rustc -O` (`mini_json`, `text_audit_cli`, `proc_workspace_pro`), Cargo `test` / `libtest` JSON protocol, `-g` / split debuginfo (`PDB` / `DWARF`), and `rux lsp`.

## Documentation Map

- [Architecture Overview](architecture.md) — Axiomatic design, POD/cold AST layout, multi-target linker, and zero-dependency crate structure.
- [Compiler Pipeline](compiler-pipeline.md) — Front-end parsing, view masks, SSA/CFG MIR optimization, register allocation, and machine emission.
- [Language Support](language-support.md) — Supported Rust syntax, types, traits, `async`/atomics/FFI, collections, and macro/proc-macro capabilities.
- [CLI & Tooling](cli-and-tooling.md) — Subcommands (`run`, `build`, `check`, `test`, `bloat`, `inspect`, `fuzz`, `lsp`, `bench`), `RUSTC` shim mode, and debuginfo flags.
- [Verification & Benchmarks](verification-and-benchmarks.md) — Axiom guard invariants, 6-way differential fuzzing, Phase D test suites, and benchmark results.
