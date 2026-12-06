# CLI & Tooling

## `rux` Subcommands

Observed directly from `rux --help`:

```text
rux run <file.rs|dir> [--opt] [--no-cache] [--max-cache <size>] [--args <a> <b>]
rux build <file.rs|dir> [--opt] [--target <triple>] [--no-cache] [--max-cache <size>] [--args <a> <b>] [--out <path>] [--max-memory <size>]
rux check <file.rs|dir> [--no-cache]
rux test [file.rs|dir] [--opt] [--no-cache] [-- <libtest_args>]
rux cache [file.rs|dir]
rux clean [file.rs|dir]
rux bloat <file.rs|dir> [--opt] [--target <triple>]
rux inspect <file.rs|dir>
rux fuzz [--cases <n>] [--seed <u64>]
rux lsp
rux bench [--max-memory <budget>]
```

## Key Tooling Capabilities (Phase D)

- **Host JIT & Native Cross-Build**:
  - `rux run` executes directly via the in-process Host JIT (`O0` default or `--opt` `O2`).
  - `rux build --opt --no-cache` emits standalone binaries for `x86_64-windows` (PE), `x86_64-linux` (ELF), `aarch64-linux` (ELF), and `aarch64-macos` (Mach-O) with ICF and zero-CRT emission.
- **Test Runner & `libtest` Compatibility (`rux test`)**:
  - Discovers unit `#[test]` functions (including `#[cfg(test)] mod tests`) and `tests/*.rs` integration tests.
  - Supports `--list`, `--exact`, `--ignored`, `--include-ignored`, `--nocapture`, `--test-threads`, `--format json` (`-- --format ...`), `#[should_panic(expected = "...")]`, and `#[ignore]`.
- **Debuginfo & Split Debuginfo**:
  - Supports `-g`, `--debuginfo`, `-C debuginfo=...`, and `-C split-debuginfo=packed|unpacked|off` for multi-file line/column tables (`DWARF` on ELF/Mach-O, `CodeView`/`.pdb` sidecar on Windows PE) while maintaining byte-identical zero-bloat non-debug output.
- **Cargo Drop-In `RUSTC` Shim**:
  - Set `RUSTC=/path/to/rux` to build and test multi-crate Cargo workspaces offline (`cargo build`, `cargo test`), including `build.rs` scripts, `.rlib`/`.rmeta` artifacts, `proc-macro` dylib loading, response files (`@file`), `-vV`/`--print` probes, `--error-format=json`, and lint flags (`-W`, `-D`, `-A`, `-F`, `--cap-lints`).
- **Diagnostics, Inspection & LSP**:
  - `rux inspect <file.rs|dir>` displays POD density, MIR `O0 -> O2` instruction counts, register usage, and cross-target binary sizes.
  - `rux bloat <file.rs|dir> --opt` breaks down container headers, user code, runtime stubs, and `.rodata` against `rustc -O`.
  - `rux lsp` provides IDE diagnostics, hover/type inspection (`lsp_type.rs`), and incremental project updates.
