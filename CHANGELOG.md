# Changelog

[English](CHANGELOG.md) | [简体中文](docs/zh-CN/CHANGELOG.md)

All notable changes to **Rux** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). During the `0.x` initial development phase, public library APIs and CLI output formats may evolve between minor releases.

## [0.1.0] - 2026-11-30

### Added

- **MIT Axiomatic Architecture & Guard Suite (`tests/axiom_guard_test.rs`)**:
  - Nine strictly layered physical domains (`core`, `syntax`, `sema`, `mir`, `isa`, `link`, `emit`, `service`, `verify`) enforcing a lower-triangular dependency matrix and orthogonal diagonal submatrices for ISA backends (`x86_64` | `aarch64`) and emitters (`pe` | `elf` | `macho` | `jit`).
  - Compile-time and test-time POD density assertions (`PodExpr == 16 B`, `PodStmt == 16 B`, `Span == 8 B`, `FunctionSignature <= 64 B` — exactly one 64 B cache line), `sha256` single-source-of-truth enforcement, optional `deslop-please` deep-module gating, and English-only source comment checks.
- **Core POD & Memory Primitives (`src/core/`)**:
  - `#[repr(C)]` `PodExpr` / `PodStmt` SoA pool (`PodPool`), `AstTable` with 64-bit `interface_hash`, lock-free `ConcurrentPodArena` with thread-local batching (`SLAB_BATCH_SIZE = 64`), zero-deserialization read-only OS `mmap` snapshots (`MmapAstView`, magic `RUXAST01`), FNV-1a 64-bit hashing, and NIST-verified SHA-256.
- **Standard Rust Frontend (`src/syntax/`)**:
  - 64-bit SWAR zero-copy lexer and acyclic 5-layer DAG parser (`items -> parser -> types -> state -> {generics, sugar, macros, lexer}`) accepting standard `.rs` files and Cargo directory layouts (`Cargo.toml`, `src/main.rs`, `foo.rs`, `foo/mod.rs`, `use crate::mod::{...}`).
  - Support for `mod`, `use`, `pub`, `const`, `#[derive(Copy, Clone)]`, `struct` + `impl` (`Self`, `&self`, `&mut self`) with nested struct field access (`a.b.c`), user generic `struct`/`enum`/`impl<T>` monomorphization with turbofish `::<T>` and nested `>>` splitting, zero-overhead closures (non-capturing and local scalar capture via `__ClosureEnv_N`), lightweight static `trait` + `impl Trait for Struct` (`E0046` completeness checks + View-Mask inheritance), tagged `enum` + `match` (including multi-slot aggregate match results), built-in `Option<T>` / `Result<T, E>` (combinators, `?` early returns, `if let`/`while let`), generic zero-CRT OS-paged `Vec<T>` (`Vec<i32>`, `Vec<Struct>`, `Vec<Enum>`, `vec!`, `.push`/`.pop`/`.len`/`.clear`/`v[i]`/`for x in &v`), zero-CRT OS-paged `String` (`String::new`/`from`, `push_str`, `push`, `len`, `is_empty`, `clear`, `as_bytes()[i]`, `println!("{}", s)`), `[i32; N]` arrays, `&[u8]` byte slices with zero-overhead `&bs[a..b]` sub-slices, `for`/`while`/`loop`/`break`/`continue`, `as` casts, short-circuit logic, compound assignments, and zero-vtable compile-time `print!` / `println!` format lowering.
- **Semantic Analysis & Inter-Procedural View-Mask Borrowing (`src/sema/`)**:
  - `BitSet256`-backed Polonius NLL ownership and split-field borrow checking, including 3-point causal `E0502` interception for `Vec::push`/`clear` reallocation while element refs are live and statement-end release of anonymous temporary loans.
  - 16-bit fixed-point `(self_read_mask: u16, self_write_mask: u16)` inter-procedural method field summaries stored inside 64-byte `FunctionSignature`, enabling safe disjoint-field method calls across the first 16 struct fields alongside active `&mut obj.field` loans.
  - Exhaustive `match` checking (`E0004`), Damerau-Levenshtein typo suggestions, 3-point causal diagnostic rendering, and machine-applicable `CodeFix` patches.
- **MIR Lowering, Super-Optimizer & Register Allocation (`src/mir/`)**:
  - Modularized cross-module `MirFunction` (`ir.rs`, `lower.rs`, `vec_str.rs`, `agg_help.rs`) using `u16` virtual register & stack slot indices (up to 8 arguments via register + ABI stack slots), `MirVecOp` (`PushSlots`/`GetSlots`/`SetSlots`, `PushByte`/`GetByte`/`PrintDynStr`), dual-watermark inline reclamation, statement-level temp register recycling, aggregate `&mut` reborrowing, and `?` lowering; five-stage optimization pipeline (leaf inlining, bounded pure-function CTFE, constant/copy/algebraic folding with power-of-two strength reduction, jump threading, and dynamic `RegBitSet` backward-liveness DCE), Poletto-Sarkar linear-scan register allocation with loop back-edge extension, and reference `MirVm`.
- **Native Backends, Linker & Zero-CRT Emitters (`src/isa/`, `src/link/`, `src/emit/`)**:
  - Dual-ABI `x86_64` (Win64 / SysV64) and `aarch64` (AAPCS64) encoders with 5..8 parameter stack ABI support, `disp8` stack slot compaction, single-use compare-and-branch peephole fusion, and multi-page heap-capable in-memory `Arm64VerifierVm`.
  - `-O2` reachable-function call-graph GC, unified static relocation linker, exact Identical Code Folding (ICF), packed 32-bit byte-slice pool, and zero-CRT native runtime synthesis (`print_str`, `print_i32`, `fs_write`, `fs_size`, `fs_read_byte`, `os_alloc_page`, `vec_grow`).
  - Standalone executable emitters for Windows PE32+, Linux ELF64 (`x86_64` / `aarch64`), macOS ARM64 Mach-O 64 (with `LC_MAIN` and ad-hoc SHA-256 signing), and host W^X in-memory `JitExecutor`.
- **Incremental Compilation & LSP Tooling (`src/service/`, `src/main.rs`)**:
  - Multi-threaded DAG parsing, cross-module `interface_hash` Salsa early cutoff, LRU memory-budget watermark governance, and zero-dependency JSON-RPC 2.0 `LspServer` (`publishDiagnostics`, `hover` with decoded View-Mask field names, `definition`, `codeAction`).
  - Seven orthogonal CLI subcommands: `run`, `build`, `check`, `inspect`, `fuzz`, `lsp`, and `bench`.
- **Differential Verification, Benchmarks & CI (`src/verify/`, `tests/`, `samples/`, `.github/workflows/ci.yml`)**:
  - Deterministic SplitMix64 4-way differential fuzzer (`MirVm(O0) == MirVm(O2) == Arm64VerifierVm(O2) == HostJit(O2)`), official `rustc -O` standalone executable golden parity tests (21 automated tests including `samples/telemetry_engine`), and 4-platform GitHub Actions CI.
- **Open-Source & Bilingual Technical Documentation**:
  - Complete English and Simplified Chinese open-source governance documents, GitHub templates, and structured technical guides under `docs/en/` and `docs/zh-CN/`.
