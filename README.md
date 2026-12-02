<div align="center">

<h1 align="center">Rux</h1>

<p align="center">
  <strong>Rux</strong> (<code>rux</code>) is a zero-dependency native compiler for a systems-focused subset of standard Rust (<code>.rs</code>), built from first principles around <strong>MIT Axiomatic Design</strong> and <strong>Deep Modules</strong>—compiling directly to standalone zero-CRT executables for <strong>Windows x86_64 (PE32+)</strong>, <strong>Linux x86_64 / AArch64 (ELF64)</strong>, <strong>macOS Apple Silicon (Mach-O 64)</strong>, and host <strong>W^X in-memory JIT</strong> without LLVM or external linkers.
</p>

<div align="center" style="display: flex; justify-content: center; align-items: center; gap: 6px; flex-wrap: wrap;">
  <a href="https://github.com/GXSZone/Rux/blob/main/CHANGELOG.md" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Version-0.1.0-3B82F6?style=flat-square" width="90" height="20" style="width: 90px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://github.com/GXSZone/Rux/blob/main/LICENSE-MIT" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-22C55E?style=flat-square" width="158" height="20" style="width: 158px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://www.rust-lang.org/" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Rust-2021%20Edition%20%C2%B7%20Zero--Dep-F59E0B?style=flat-square" width="178" height="20" style="width: 178px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://github.com/GXSZone/Rux" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Platform-Win%20%7C%20Linux%20%7C%20macOS-A78BFA?style=flat-square" width="182" height="20" style="width: 182px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://linux.do/" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Community-LINUX%20DO-06B6D4?style=flat-square" width="138" height="20" style="width: 138px; height: 20px; display: block; margin: 0;" /></a>
</div>

<br />

<p align="center">
  <img src="assets/rux-banner-dark.png" alt="Rux — Zero-Dependency Native Rust Compiler" width="100%" />
</p>

<br />

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="docs/en/index.md">Documentation</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a> &nbsp;·&nbsp;
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<br />

</div>

---

## Key Characteristics

- **Zero External Dependencies**: `Cargo.toml` depends solely on the Rust standard library (`std`)—no LLVM, no system linker, no third-party crates.
- **Standard `.rs` Input & Verified `rustc` Parity**: Compiles standard Rust syntax (`struct`, `impl`, user generics `struct`/`enum`/`impl<T>` with `::<T>` turbofish, closures with local scalar capture, static `trait` / `impl Trait for Struct`, tagged `enum`, exhaustive `match`, built-in `Option<T>` / `Result<T, E>` with zero-unwinding `?`, `if let` / `while let`, zero-CRT OS-paged `Vec<T>`, `String`, and open-addressed `HashMap<K, V>`, scope-accurate RAII `Drop` page reclamation via `VirtualFree`/`munmap`, zero-overhead `&bs[a..b]` byte sub-slices, loops, and `println!`) and verifies bit-exact output against official `rustc -O` on supported programs.
- **Inter-Procedural View-Mask Field Borrowing**: Embeds 16-bit fixed-point `(self_read_mask, self_write_mask)` bitmasks (tracking up to 16 fields independently) into each 64-byte single-cache-line `FunctionSignature`, allowing callers holding `&mut obj.field_a` to invoke `&self` or `&mut self` methods that only touch disjoint fields—patterns that `rustc` rejects with `E0499`/`E0502`—while still catching real overlapping field mutations.
- **Enforced Axiomatic Architecture**: Nine physical domains form a strictly lower-triangular dependency matrix with orthogonal diagonal submatrices for ISA backends (`x86_64` | `aarch64`) and binary emitters (`pe` | `elf` | `macho` | `jit`), mechanically verified on every `cargo test` run.
- **Cache-Dense 16-Byte POD IR & Memory Governance**: `PodExpr` (16 B), `PodStmt` (16 B), `Span` (8 B), and `FunctionSignature` (64 B) use fixed `#[repr(C)]` layouts isomorphic to zero-deserialization read-only OS `mmap` snapshots (`.ruxast`), paired with LRU memory-budget eviction and cross-module `interface_hash` early cutoff.
- **Four-Way Differential Verification**: Every compiler change can be cross-checked across `MirVm(O0)`, `MirVm(O2)`, `Arm64VerifierVm(O2)`, and `HostJit(O2)`, plus official `rustc -O` golden parity tests.

## Quick Start

### Prerequisites

- Rust toolchain (Edition 2021; verified with `rustc 1.95.0` / `cargo 1.95.0`)
- Optional: `deslop-please` in `PATH` for structural module-depth linting (automatically invoked when present during `cargo test`)

### Build and Run

```bash
# Build the release compiler binary
cargo build --release

# Compile and run a standard Rust sample or Cargo crate via host W^X JIT (-O2)
cargo run --release -- run samples/showcase.rs --opt
cargo run --release -- run samples/telemetry_engine --opt
cargo run --release -- run samples/rpn_calc --opt
cargo run --release -- run samples/self_lexer.rs --opt
cargo run --release -- run samples/demo.rs --opt

# Demonstrate inter-procedural View-Mask disjoint method borrowing
cargo run --release -- check samples/view_borrow_killer.rs
cargo run --release -- run samples/view_borrow_killer.rs --opt

# Emit a standalone zero-CRT executable (accepts a .rs file, Cargo.toml, or crate directory)
cargo run --release -- build samples/telemetry_engine --opt --target x86_64-windows --out target/telemetry_engine.exe

# Inspect POD density, MIR optimization, register allocation, and 4-OS binary sizes
cargo run --release -- inspect samples/showcase.rs

# Run deterministic 4-way differential fuzzing, memory benchmark, or LSP server
cargo run --release -- fuzz --cases 200
cargo run --release -- bench --max-memory 48K
cargo run --release -- lsp

# Run the full test suite (architectural guards + e2e + rustc golden parity)
cargo test
```

## Measured Reference Snapshot

Measured on **Windows x86_64** with `rustc 1.95.0` and `rux 0.1.0` (`--release`) (see [Verification & Benchmarks](docs/en/verification-and-benchmarks.md) for reproduction commands and caveats):

| Metric | `rustc -O` | `rux --opt` | Notes |
| :--- | :---: | :---: | :--- |
| Single-file [`samples/showcase.rs`](samples/showcase.rs) Win64 `.exe` | `125,440 B` | `2,048 B` | Zero CRT, `-O2` reachable-fn GC, `644 B` Code+Data (`rustc` compile `197.5 ms` vs `rux` `1.02 ms`) |
| Full-stack crate [`samples/telemetry_engine`](samples/telemetry_engine/Cargo.toml) Win64 `.exe` | `128,000 B` | `6,144 B` | **20.8x** smaller (`4,537 B` Code+Data); user generics, closures, `Vec<Struct>`, `String`, `Option`/`Result` + `?`, `trait` & View-Mask |
| Multi-module crate [`samples/rpn_calc`](samples/rpn_calc/Cargo.toml) Win64 `.exe` | `129,024 B` | `12,800 B` | **10.1x** smaller (`11,115 B` Code+Data); RAII-dropped `Vec<i32>`, sub-slices, `Option`/`Result` + `?`, and `trait` |
| In-process build time (`telemetry_engine` / `rpn_calc`) | `237.5 ms` / `432.1 ms` (`rustc -O` wall) | `2.69 ms` / `6.78 ms` | **88.4x** / **63.7x** faster compile throughput; JIT runtime `66.9 µs` / `57.8 µs` |
| Linux x86_64 / AArch64 static ELF64 (`showcase`) | — | `937 B` / `997 B` | Single `PT_LOAD` segment (`telemetry_engine`: `4,856 B` / `4,670 B`; `rpn_calc`: `11,431 B` / `10,310 B`) |
| Standalone macOS ARM64 Mach-O (`showcase` / `telemetry` / `rpn`) | — | `16,640 B` | Page-aligned 16 KB segment + ad-hoc SHA-256 signature |
| [`samples/view_borrow_killer.rs`](samples/view_borrow_killer.rs) | Rejected (`E0502`/`E0499`) | Compiled & executed | 2 inter-procedural View-Mask borrows proven disjoint |

> **Scope note**: Rux (`0.1.0`) targets a well-defined, statically verified subset of Rust (covering `i32`/`i64`/`bool`/`&str`/`&[u8]`, fixed `[i32; N]` arrays, RAII-reclaimed OS-paged `Vec<T>`, `String`, and `HashMap<K, V>`, `&bs[a..b]` sub-slices, user generic `struct`/`enum`/`impl<T>` + turbofish, non-capturing & scalar-capturing closures, `Option<T>`/`Result<T, E>` + `?`, `if let`/`while let`, structs with `impl` and static `trait`s, tagged enums, up to 8-parameter calls, and zero-CRT OS intrinsics) rather than full `rustc` + `std` coverage. See [Language Support & Compatibility](docs/en/language-support.md) for the exact specification and known limitations.

## Architecture Overview

Rux is partitioned into nine physical domains (`src/`), enforced by [`tests/axiom_guard_test.rs`](tests/axiom_guard_test.rs):

| Domain | Path | Responsibility | Allowed Dependencies |
| :--- | :--- | :--- | :--- |
| `core` | `src/core/` | 16 B `PodExpr`/`PodStmt`, 64 B `FunctionSignature`, `AstTable`, lock-free `ConcurrentPodArena`, OS `mmap`, SHA-256 / FNV-1a | None |
| `syntax` | `src/syntax/` | 64-bit SWAR lexer, acyclic DAG `.rs` parser, user generics, closure desugaring, compile-time `println!` lowering | `core` |
| `sema` | `src/sema/` | Polonius NLL `BitSet256` borrow checker, 16-bit View-Mask fixed-point analyzer, match exhaustiveness, causal diagnostics & `CodeFix` | `core` |
| `mir` | `src/mir/` | `u16` three-address MIR (`ir`, `lower`, `vec_str`), leaf inlining, bounded CTFE, `RegBitSet` DCE optimizer, linear-scan regalloc, `MirVm` | `core` |
| `isa` | `src/isa/` | Orthogonal `x86_64` (Win64/SysV64) and `aarch64` (AAPCS64 + `Arm64VerifierVm`) encoders with branch fusion | `core`, `mir` |
| `link` | `src/link/` | Static relocation linker, exact ICF, read-only slice pool, zero-CRT runtime synthesis for 4 OSes + JIT | `core`, `mir`, `isa` |
| `emit` | `src/emit/` | Orthogonal `pe`, `elf`, `macho`, and host W^X `jit` backends | `core`, `link` |
| `service` | `src/service/` | Parallel DAG parsing, `IncrementalDatabase` with `interface_hash` early cutoff & LRU watermark, JSON-RPC 2.0 `LspServer` | `core`..`link` |
| `verify` | `src/verify/` | Deterministic SplitMix64 4-way differential fuzzer & standalone Rust test synthesizer | `core`..`emit` |

## Documentation

### Technical Documentation

- [Documentation Index (EN)](docs/en/index.md) | [文档总览 (中文)](docs/zh-CN/index.md)
- [Architecture & MIT Axiomatic Design](docs/en/architecture.md) | [架构设计与 MIT 公理化设计](docs/zh-CN/architecture.md)
- [Language Support, View-Mask Borrowing & Diagnostics](docs/en/language-support.md) | [语言支持、View-Mask 借用与诊断](docs/zh-CN/language-support.md)
- [Compiler Pipeline Deep Dive](docs/en/compiler-pipeline.md) | [编译管线深度指南](docs/zh-CN/compiler-pipeline.md)
- [CLI, Incremental Database & LSP Tooling](docs/en/cli-and-tooling.md) | [CLI、增量数据库与 LSP 工具链](docs/zh-CN/cli-and-tooling.md)
- [Verification & Reproducible Benchmarks](docs/en/verification-and-benchmarks.md) | [验证体系与可复现基准测试](docs/zh-CN/verification-and-benchmarks.md)

### Community & Project Standards

- [Contributing Guide](CONTRIBUTING.md) ([中文版](docs/zh-CN/CONTRIBUTING.md))
- [Code of Conduct](CODE_OF_CONDUCT.md) ([中文版](docs/zh-CN/CODE_OF_CONDUCT.md))
- [Security Policy](SECURITY.md) ([中文版](docs/zh-CN/SECURITY.md))
- [Changelog](CHANGELOG.md) ([中文版](docs/zh-CN/CHANGELOG.md))
- Licenses: [MIT](LICENSE-MIT) | [Apache-2.0](LICENSE-APACHE) ([中文说明](docs/zh-CN/LICENSE.md))

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option. Unless explicitly stated otherwise, any contribution intentionally submitted for inclusion in Rux by you, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.
