# CLI, Incremental Database & LSP Tooling

[English](cli-and-tooling.md) | [简体中文](../zh-CN/cli-and-tooling.md)

Rux ships both as a standalone CLI binary (`rux`, `src/main.rs`) and as a zero-dependency Rust library crate (`rux`, `src/lib.rs`).

---

## 1. CLI Command Reference

Invoking `rux` with no arguments defaults to `rux inspect samples/showcase.rs`.

| Subcommand | Syntax | Purpose |
| :--- | :--- | :--- |
| `run` | `rux run <file.rs\|dir> [--opt] [--args <a> <b>]` | Compile, link, and execute natively via host W^X JIT (falls back to `MirVm` if host JIT is unavailable) |
| `build` | `rux build <file.rs\|dir> [--opt] [--target <triple>] [--args <a> <b>] [--out <path>] [--max-memory <size>]` | Compile, link, and emit a standalone zero-CRT executable |
| `check` | `rux check <file.rs\|dir>` | Run syntax parsing, View-Mask inference, `match` exhaustiveness, and Polonius NLL borrow checking |
| `inspect` | `rux inspect <file.rs\|dir>` | Display POD node sizes, View-Mask / split-loan counts, MIR `O0 → O2` stats, inlining/CTFE hits, physical register counts, and standalone sizes for all 4 OS targets |
| `fuzz` | `rux fuzz [--cases <n>] [--seed <u64\|0x...>]` | Run deterministic 4-way differential fuzzing (`--cases` defaults to `100`, `--seed` defaults to `0x5255585F46555A5A`) |
| `lsp` | `rux lsp` | Start the zero-dependency JSON-RPC 2.0 Rust LSP server over `stdio` |
| `bench` | `rux bench [--max-memory <size>]` | Run the 8-thread lock-free `ConcurrentPodArena` slab benchmark and 120-module incremental watermark + OS `mmap` benchmark (default budget `48K`) |

### 1.1 Common Flags & Conventions

- **Optimization flags**: `--opt`, `--release`, and `-O2` are aliases enabling `OptLevel::O2` (default is `OptLevel::O0`).
- **Target triples (`--target`)**:
  - `x86_64-windows` (aliases: `win64`, `windows`) → default extension `.exe`
  - `x86_64-linux` (alias: `linux-x64`) → default extension `.x64.elf`
  - `aarch64-linux` (aliases: `arm64-linux`, `aarch64`, `arm64`) → default extension `.arm64.elf`
  - `aarch64-macos` (aliases: `arm64-macos`, `macos`) → default extension `.arm64.macho`
  - Omitting `--target` uses `TargetTriple::host()`.
- **Entry arguments (`--args <a> <b>`)**:
  - Sets default `(arg0, arg1)` signed 32-bit integers passed to parameterized `fn main(a: i32, b: i32)` (or embedded as fallback defaults in standalone executables when invoked without runtime CLI arguments).
  - If omitted and `main` declares parameters, Rux defaults to `(10, 4)`; parameterless `fn main()` defaults to `(0, 0)`.
- **Memory budget (`--max-memory <size>`)**:
  - Parsed by `parse_memory_budget`: case-insensitive suffixes `B`, `K`/`KB`, `M`/`MB`, `G`/`GB` (binary powers of 1024; bare integers mean bytes).

### 1.2 Single-File & Cargo Project Loading Rules

`load_project` (`src/main.rs`) accepts a `.rs` file, a `Cargo.toml` path, or a project directory:

1. If given a directory or `Cargo.toml`, Rux checks `<dir>/src/main.rs` first, then `<dir>/main.rs`.
2. After parsing and checking the entry module, Rux recursively discovers submodules referenced by `mod` / `use` declarations in this order:
   - `<base_dir>/<mod_name>.rs`
   - `<base_dir>/<mod_name>/mod.rs`
   - `<base_dir>/<entry_stem>/<mod_name>.rs` (when `entry_stem` is not `main`, `lib`, or `mod`)
3. Default output path for `rux build` (when `--out` is omitted): `target/<stem><target.default_ext()>`.

---

## 2. Incremental Database & Memory Watermark Governance (`src/service/db.rs`)

`IncrementalDatabase` orchestrates multi-module compilation under a strict optional memory budget:

- **Parallel DAG Parsing**: `set_module_sources_parallel` parses batches of modules concurrently with `std::thread::scope` (`DbMetrics::parallel_parses`).
- **Always-Resident 64 B Summaries**: Even when hot AST bodies are evicted under memory pressure, each module retains its 64-byte single-cache-line `FunctionSignature`, 64-bit `interface_hash`, and dependency edge list.
- **Intra-Module & Cross-Module Salsa Early Cutoff**:
  - **Intra-module (`early_cutoffs`)**: Updating a module source whose `semantic_hash` is unchanged (e.g., whitespace or comment edits) skips downstream invalidation.
  - **Cross-module (`cross_module_cutoffs`)**: Per-module compiled `Vec<ObjectCode>` caches are keyed by `(module_semantic_hash, deps_interface_hash)`. Editing an upstream function body without changing its signature, struct/enum layout, or `(self_read_mask, self_write_mask)` preserves downstream object caches and triggers only a fast static relink.
- **LRU Watermark Eviction & Zero-Serde `mmap` Offload**:
  - When `total_resident_bytes` exceeds the configured budget, `IncrementalDatabase` evicts least-recently-used hot AST pools and cached images (`ast_evictions`, `image_evictions`).
  - `offload_to_mmap(module_name, snapshot_path)` writes the module's `PodPool` to a `.ruxast` file, maps it read-only via `MmapAstView`, and reclaims heap AST memory while preserving $O(1)$ cold reads via `read_cold_expr` / `read_cold_stmt`.
  - `memory_report()` returns a `GovernanceReport` detailing residency across signatures, hot ASTs, linked images, and `mmap` regions.

---

## 3. Zero-Dependency JSON-RPC 2.0 LSP Server (`src/service/lsp.rs`)

Start the server with `rux lsp` (communicates over `stdin`/`stdout` using standard `Content-Length: <N>\r\n\r\n` framing and the built-in `service::json::JsonVal` parser/serializer).

### Supported LSP Methods

| Method | Direction | Capability |
| :--- | :--- | :--- |
| `initialize` / `initialized` | Request / Notification | Advertises full document sync, hover, definition, and code actions (`rux-lsp` `0.1.0`) |
| `shutdown` / `exit` | Request / Notification | Graceful session teardown |
| `textDocument/didOpen` | Notification | Loads document into `IncrementalDatabase`, computes View-Masks, publishes diagnostics |
| `textDocument/didChange` | Notification | Re-analyzes updated buffer and publishes updated diagnostics |
| `textDocument/didClose` | Notification | Closes document state |
| `textDocument/publishDiagnostics` | Server → Client | Real-time syntax (`E0001`), Polonius NLL borrow (`E0382`–`E0596`), and `match` (`E0004`/`E0599`) diagnostics |
| `textDocument/hover` | Request | Shows struct/enum layouts, 64 B `FunctionSignature`, decoded `(self_read_mask, self_write_mask)` View-Mask field names, MIR & RegAlloc metrics, and cross-module symbol info |
| `textDocument/definition` | Request | Jumps to local bindings, parameters, structs, enums, functions, and cross-document targets across `mod` / `use` edges |
| `textDocument/codeAction` | Request | Exposes machine-applicable `CodeFix` QuickFixes (missing `match` arms, wildcard insertion, typo replacements for fields/variants/identifiers) |

### Generic Editor Configuration Example

Configure any LSP client (Neovim `nvim-lspconfig`, Helix, VS Code generic LSP client, Zed) to launch:

```json
{
  "command": "rux",
  "args": ["lsp"],
  "filetypes": ["rust"]
}
```

Ensure the `rux` binary (e.g., `target/release/rux` or `rux.exe`) is available on `PATH` or specify its absolute path.

---

## 4. Rust Library API Entry Points (`src/lib.rs`)

The `rux` crate exposes all nine physical domains publicly for programmatic embedding:

```rust
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, JitExecutor};
use rux::link::StaticLinker;
use rux::mir::MirLowerer;
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

let src = "fn main() { println!(\"hello {}\", 42); }";
let mut ast = PodParser::parse_module(src).expect("parse failed");
populate_ast_view_masks(&mut ast);
let report = SemaAnalyzer::analyze(&ast);
assert!(report.is_ok());

let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
let image = StaticLinker::link_standalone(&mir, TargetTriple::host(), OptLevel::O2).unwrap();
let binary = emit_binary(&image, 0, 0).unwrap();

// Or execute directly via host W^X JIT:
let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
let (exit_code, stdout, _elapsed) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
assert_eq!(exit_code, 0);
assert_eq!(stdout, "hello 42\n");
```
