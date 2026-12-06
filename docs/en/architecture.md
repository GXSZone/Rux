# Architecture Overview

Rux is organized around strict Axiomatic Design boundaries with zero external dependencies in [Cargo.toml](../../Cargo.toml), enforcing structural constraints (`<= 15` entries per non-target directory, `<= 1,100` lines per `.rs` file, and invariant guards verified by `axiom_guard_test`).

## Top-Level Source Layout (`src/`)

| Module | Responsibility |
| --- | --- |
| `src/core/` | POD AST arenas (`PodExpr`, `PodStmt`, `AstTable`), `AstColdMeta` sparse storage, `SlabArena`, zero-serde `mmap` `.ruxast` / `.rmeta` codecs, C ABI classification (`c_abi.rs`), and source/debuginfo maps (`debug_info/`). |
| `src/syntax/` | Zero-copy lexer, recursive-descent parser, macro expansion & hygiene (`macro_exp/`), dynamic proc-macro bridge (`proc_bridge.rs`, `proc_dylib.rs`), `.rlib` extern crate loader (`extern_crate/`), closure/`async`/trait/monomorphization lowering (`ty/`). |
| `src/sema/` | Type checking, NLL borrow checking & split-field `view_mask` analysis, trait solver / coherence / GAT / HRTB (`trait_sys/`), `#[repr]` / `unsafe` / atomic checks, JSON diagnostics & lint policy (`diag/`). |
| `src/mir/` | Aggregate/borrow/lvalue MIR lowering (`lower/`), SSA construction, GVN, SCCP, LICM, IVSR, BCE, loop unroll/vectorization, CTFE/inlining (`opt/`), live-range register allocation (`regalloc/`), zero-CRT runtime stubs (`rt/`), and deterministic scalar/float/SIMD MIR VM (`vm/`). |
| `src/isa/` | Native instruction encoders, ABI calling conventions (`Win64`, `SysV64`, `AAPCS64`), floating-point, SIMD, atomics, inline assembly, and deterministic ISA verifiers (`x86_64/`, `aarch64/`). |
| `src/emit/` | Standalone container emitters without an external linker: Win64 PE + CodeView/PDB (`pe/`), ELF + DWARF (`elf/`), Mach-O + dSYM DWARF (`macho/`), and live Host JIT executor (`jit/`). |
| `src/link/` | Static linker, Identical Code Folding (ICF), dead-function/section GC, and zero-bloat container layout. |
| `src/service/` | Incremental salsa-style query database, watermark memory governance, cache management, `JSON` parser/serializer, `.rmeta` / `.rlib` persistence, and Language Server (`lsp.rs`, `lsp_type.rs`). |
| `src/cli/` | User CLI (`commands.rs`, `project.rs`, `bloat_bench.rs`), Cargo `RUSTC` shim (`rustc_compat.rs`, `rustc_args.rs`), `rux test` / Cargo test runner (`rustc_test_runner.rs`), and proc-macro runner (`proc_macro_support.rs`). |
| `src/verify/` | Deterministic 6-way differential fuzzing engine (`DifferentialFuzzer`) and cross-lane oracle verification. |

## Core Memory & Zero-Bloat Principles

1. **Compact Hot PODs + Lazy Cold Metadata**: `PodExpr` (`16 B`), `PodStmt` (`16 B`), `Span` (`8 B`), and `FunctionSignature` (`64 B`) keep the hot AST cache-dense, while optional attributes (`#[test]`, `#[ignore]`, `#[should_panic]`, match pattern extensions, tuple metadata) live sparsely in `AstColdMeta` so non-test and non-debug builds incur zero bloat.
2. **Pay-Only-For-What-You-Use Emission**: Container headers, zero-CRT runtime stubs, and `std` capability shards (e.g. collections, `fs`/`io`, threading/sync, networking) are linked only when referenced, keeping `samples/showcase.rs` at `2048 B` (`Win64 PE`) / `825 B` (`Linux x86_64 ELF`) / `897 B` (`Linux AArch64 ELF`).
3. **Zero-Serde `.ruxast` / `.rmeta` Persistence**: Compilation artifacts map directly via OS `mmap` for O(1) incremental reuse and sub-millisecond watermark eviction.
