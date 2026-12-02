# Changelog

[English](CHANGELOG.md) | [简体中文](docs/zh-CN/CHANGELOG.md)

All notable changes to **Rux** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). During the `0.x` initial development phase, public library APIs and CLI output formats may evolve between minor releases.

## [Unreleased]

### Added

- **Zero-Garbage Pipeline & Quota-Controlled `.ruxcache` (`src/service/`, `src/main.rs`)**:
  - Enforced strict zero-disk-write boundary for `rux check`, `rux run`, and `rux test` (zero `.o`, `.rmeta`, `.pdb`, `.lib`, `.exp`, or temporary test binaries; read-only `mmap` cache lookup only when `--no-cache` is omitted). `rux build` outputs only the single target executable plus atomic `target/.ruxcache` updates (unless `--no-cache` is passed).
  - Implemented `RUXCACH1` single-file aligned binary cache (`RuxCacheHeader` 64 B + `CacheTocEntry` 112 B + 8-byte aligned `.ruxast` + compact LE `ObjectCode`), featuring a **4 MiB** default quota, `--max-cache <size>`, `--no-cache`, automatic orphan GC, and oldest-generation eviction.
  - Added new toolchain subcommands: `rux test` (in-memory W^X JIT runner for `#[test]` and `#[cfg(test)] mod tests` with `assert!`/`assert_eq!`/`assert_ne!` and RAII zero-leak auditing), `rux cache`, `rux clean`, and `rux bloat <path>` (byte-exact breakdown of functions, zero-CRT runtime stubs, string pool, and headers vs. `rustc -O` and `cargo target/`).
- **Zero-Bloat Language Capabilities (`src/core/`, `src/syntax/`, `src/sema/`, `src/mir/`)**:
  - **Single-layer fused iterators**: `.iter()`, `.copied()`, `.enumerate()`, `.map(...)`, `.filter(...)`, `.fold(...)`, `.sum()`, `.count()`, `.collect::<Vec<_>>()`, and `for (k, v) in &map` lower directly to compact native loops without adapter structs.
  - **2-Tuples `(A, B)`**: Tuple literals, destructuring `let (a, b) = ...;`, `.0`/`.1` field access, and multi-return values.
  - **Zero-vtable `format!(...)` & String/Slice Ops**: Compile-time `format!` concatenation, `trim()`, `starts_with()`, `parse::<i32>()`, and unified 4-slot `[ptr_lo, ptr_hi, len, cap]` `&str`/`&[u8]`/`String` layout with `cap == 0` static `.rodata` views (`InitStaticStr`).
  - **Unsigned Integers & `as` Casts**: Added `u8`, `u16`, `u32`, `u64`, `usize`, `isize` (`BinaryOp::{UDiv, URem, ULt, ULe, UGt, UGe, UShr}`) with `0x`/`0b`/`0o` literals and truncating/sign-extending `as` casts.
  - **User `impl Drop for Struct` RAII**: Integrated custom destructors into `DropScopeTracker` alongside recursive struct/enum/array field cleanup.
  - **POD & ABI Expansions**: Added `ExprView::Block` (`PodExpr` tag 22, still `16 B`), `StmtView::PathFieldAssign` (`PodStmt` tag 14, still `16 B`), up to **8** bindings per `MatchArm`, user generic `fn<T>` monomorphization, typed `[T; N]` arrays, **16-argument** `MirInst::Call` ABI (`E0401` guard), and generalized non-inline aggregate `sret` ABI (`src/mir/lower/sret.rs`).
- **4-OS Zero-CRT `std::fs` & CLI Arguments (`src/mir/`, `src/isa/`, `src/link/`, `src/emit/`)**:
  - Added `SysIntrinsic::{FsReadAll, CliArgCount, CliArgAt, AssertFail}` across Win64, Linux x86_64, Linux AArch64, macOS AArch64, Host JIT, `Arm64VerifierVm`, and `MirVm`, enabling `std::fs::read_to_string`, `std::fs::read`, and runtime CLI arguments without CRT.
  - Added `MirVm::execute_audited` and `JitExecutor::execute_audited` heap/page leak auditing and `Arm64VerifierVm::execute_with_report`.

### Changed

- **Binary Size Reductions & Linker/Optimizer Improvements (`src/mir/opt.rs`, `src/link/`, `src/emit/pe.rs`)**:
  - Dynamic Win64 PE IAT trimming emits only `KERNEL32.dll` import slots and Hint/Name strings actually referenced by `LinkedImage`.
  - Descending constant-pool suffix merging in `StaticLinker::append_string_pool` and relocation/string-aware Identical Code Folding (ICF).
  - Redundant `StackLoad` elimination, local block CSE, and canonical vreg/label renumbering in `MirOptimizer`.
  - Measured Win64 `.exe` sizes improved to: `showcase.rs = 2,048 B`, `telemetry_engine = 5,120 B` (down from `6,144 B`, **25.0x** smaller than `rustc -O`), and `rpn_calc = 11,264 B` (down from `12,800 B`, **11.5x** smaller than `rustc -O`).

## [0.1.0] - 2026-11-30

### Added

- **MIT Axiomatic Architecture & Guard Suite (`tests/axiom_guard_test.rs`)**:
  - Nine strictly layered physical domains (`core`, `syntax`, `sema`, `mir`, `isa`, `link`, `emit`, `service`, `verify`) enforcing a lower-triangular dependency matrix and orthogonal diagonal submatrices for ISA backends (`x86_64` | `aarch64`) and emitters (`pe` | `elf` | `macho` | `jit`).
  - Compile-time and test-time POD density assertions (`PodExpr == 16 B`, `PodStmt == 16 B`, `Span == 8 B`, `FunctionSignature <= 64 B` — exactly one 64 B cache line), `sha256` single-source-of-truth enforcement, optional `deslop-please` deep-module gating, and English-only source comment checks.
- **Core POD & Memory Primitives (`src/core/`)**:
  - `#[repr(C)]` `PodExpr` / `PodStmt` SoA pool (`PodPool`), `AstTable` with 64-bit `interface_hash`, lock-free `ConcurrentPodArena` with thread-local batching (`SLAB_BATCH_SIZE = 64`), zero-deserialization read-only OS `mmap` snapshots (`MmapAstView`, magic `RUXAST01`), FNV-1a 64-bit hashing, and NIST-verified SHA-256.
- **Standard Rust Frontend (`src/syntax/`)**:
  - 64-bit SWAR zero-copy lexer and acyclic 5-layer DAG parser (`items -> parser -> types -> state -> {generics, sugar, macros, lexer}`) accepting standard `.rs` files and Cargo directory layouts (`Cargo.toml`, `src/main.rs`, `foo.rs`, `foo/mod.rs`, `use crate::mod::{...}`).
  - Support for `mod`, `use`, `pub`, `const`, `#[derive(Copy, Clone)]`, `struct` + `impl` (`Self`, `&self`, `&mut self`) with nested struct field access (`a.b.c`), user generic `struct`/`enum`/`impl<T>` monomorphization with turbofish `::<T>` and nested `>>` splitting, zero-overhead closures (non-capturing and local scalar capture via `__ClosureEnv_N`), lightweight static `trait` + `impl Trait for Struct` (`E0046` completeness checks + View-Mask inheritance), tagged `enum` + `match` (including multi-slot aggregate `if let`/match results), built-in `Option<T>` / `Result<T, E>` (combinators `.copied()`/`.cloned()`/`.unwrap_or()`, `?` early returns, `if let`/`while let` in both statements and expressions), generic zero-CRT OS-paged `Vec<T>` (`Vec<i32>`, `Vec<Struct>`, `Vec<Enum>`, `vec!`, `.push`/`.pop`/`.len`/`.clear`/`v[i]`/`for x in &v`), zero-CRT OS-paged `String` (`String::new`/`from`, `push_str`, `push`, `len`, `is_empty`, `clear`, `as_bytes()[i]`, `println!("{}", s)`), zero-CRT open-addressed `HashMap<K, V>` (`use std::collections::HashMap;`, `new`/`with_capacity`, `insert`, `get`/`get(&k).copied()`, `Some(&v)`, `contains_key`, tombstone-aware `remove`, `len`, `is_empty`, `clear`, `map[&k]` across scalar/`String`/`&str` keys and scalar/struct/`String` values with automatic cross-page rehash), `[i32; N]` arrays, `&[u8]` byte slices with zero-overhead `&bs[a..b]` sub-slices, `{ ... }` block scopes, `for`/`while`/`loop`/`break`/`continue`, `as` casts, short-circuit logic, compound assignments, and zero-vtable compile-time `print!` / `println!` format lowering.
- **Semantic Analysis & Inter-Procedural View-Mask Borrowing (`src/sema/`)**:
  - `BitSet256`-backed Polonius NLL ownership and split-field borrow checking, including 3-point causal `E0502` interception for `Vec::push`/`clear` and `HashMap::insert`/`remove`/`clear` mutations while shared borrows (`HashMap::get`, element refs) are live, plus statement-end release of anonymous temporary loans and `.copied()`/`.cloned()` loan detachment.
  - 16-bit fixed-point `(self_read_mask: u16, self_write_mask: u16)` inter-procedural method field summaries stored inside 64-byte `FunctionSignature`, enabling safe disjoint-field method calls across the first 16 struct fields alongside active `&mut obj.field` loans.
  - Exhaustive `match` checking (`E0004`), Damerau-Levenshtein typo suggestions, 3-point causal diagnostic rendering, and machine-applicable `CodeFix` patches.
- **MIR Lowering, Super-Optimizer & Register Allocation (`src/mir/`)**:
  - Modularized cross-module `MirFunction` (`mod.rs`, `ir.rs`, `fn_ctx.rs`, `lower.rs`, `vec_str.rs`, `hashmap.rs`, `agg_help.rs`) using `u16` virtual register & stack slot indices (up to 8 arguments via register + ABI stack slots), `MirVecOp` (`AllocZero`/`Free`/`PushSlots`/`GetSlots`/`SetSlots`/`PushByte`/`GetByte`/`PrintDynStr`), zero-CRT `HashMapBuilder` (Split-FNV hashing, tombstone linear probing, doubling rehash), `DropScopeTracker` for deterministic LIFO RAII page reclamation (`VirtualFree`/`munmap` on block exit, `break`, `continue`, `return`, `?` early exit, overwrite, and shared single-point inline exit cleanup), dual-watermark inline reclamation, statement-level temp register recycling, aggregate `&mut` reborrowing, and `?` lowering; five-stage optimization pipeline (leaf inlining, bounded pure-function CTFE, constant/copy/algebraic folding with power-of-two strength reduction, jump threading, and dynamic `RegBitSet` backward-liveness DCE), Poletto-Sarkar linear-scan register allocation with loop back-edge extension, and reference `MirVm`.
- **Native Backends, Linker & Zero-CRT Emitters (`src/isa/`, `src/link/`, `src/emit/`)**:
  - Dual-ABI `x86_64` (Win64 / SysV64) and `aarch64` (AAPCS64) encoders with 5..8 parameter stack ABI support, `disp8` stack slot compaction, `push imm8; pop` constant tightening, 2-pass short-branch `rel8` relaxation, shared epilogue tail merging, single-use compare-and-branch peephole fusion, and page-recycling in-memory `Arm64VerifierVm` (`mmap`/`munmap` free-block reuse).
  - `-O2` reachable-function call-graph GC, unified static relocation linker, exact Identical Code Folding (ICF), packed 32-bit byte-slice pool, and zero-CRT native runtime synthesis (`print_str`, `print_i32`, `fs_write`, `fs_size`, `fs_read_byte`, `os_alloc_page`, `vec_grow`, `vec_free` across `VirtualFree`/`munmap`/Host JIT).
  - Standalone executable emitters for Windows PE32+, Linux ELF64 (`x86_64` / `aarch64`), macOS ARM64 Mach-O 64 (with `LC_MAIN` and ad-hoc SHA-256 signing), and host W^X in-memory `JitExecutor` with zero-leak tracking (`host_jit_live_alloc_count`).
- **Incremental Compilation & LSP Tooling (`src/service/`, `src/main.rs`)**:
  - Multi-threaded DAG parsing, cross-module `interface_hash` Salsa early cutoff, LRU memory-budget watermark governance, and zero-dependency JSON-RPC 2.0 `LspServer` (`publishDiagnostics`, `hover` with decoded View-Mask field names, `definition`, `codeAction`).
  - Seven orthogonal CLI subcommands: `run`, `build`, `check`, `inspect`, `fuzz`, `lsp`, and `bench`.
- **Differential Verification, Benchmarks & CI/Release (`src/verify/`, `tests/`, `samples/`, `.github/workflows/`)**:
  - Deterministic SplitMix64 4-way differential fuzzer (`MirVm(O0) == MirVm(O2) == Arm64VerifierVm(O2) == HostJit(O2)`), official `rustc -O` standalone executable golden parity tests (23 automated tests including `samples/telemetry_engine`, `test_12` zero-leak RAII stress, and `test_13` `HashMap` + `E0502` parity), 4-platform CI (`.github/workflows/ci.yml` including `samples/telemetry_engine`), and tagged release workflow (`.github/workflows/release.yml`).
- **Open-Source & Bilingual Technical Documentation**:
  - Complete English and Simplified Chinese open-source governance documents, GitHub templates, and structured technical guides under `docs/en/` and `docs/zh-CN/`.
