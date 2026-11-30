# Rux Technical Documentation

[English](index.md) | [简体中文](../zh-CN/index.md)

Welcome to the technical documentation for **Rux**, a zero-dependency native compiler for a systems-focused subset of standard Rust (`.rs`). Every section in this guide reflects the verified implementation in `src/`, `tests/`, and `samples/`.

## Technical Guides

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [Architecture & MIT Axiomatic Design](architecture.md) | Compiler contributors, systems architects | Nine-domain dependency matrix `[A]`, orthogonal ISA/emitter submatrices, 16 B POD / 64 B cache-line `FunctionSignature` layouts, lock-free slab arena, `.ruxast` OS `mmap` format, and automated architectural guards |
| [Language Support, View-Mask Borrowing & Diagnostics](language-support.md) | Rust developers evaluating or using Rux | Exact supported Rust syntax and type subset (RAII-dropped `Vec<T>`, `String`, open-addressed `HashMap<K, V>`, user generics, closures, sub-slices, `Option`/`Result` + `?`, static `trait`s), 16-bit inter-procedural View-Mask field borrowing algorithm, all 16 diagnostic error codes (`E0001`–`E0609`), and explicit non-goals vs. official `rustc` |
| [Compiler Pipeline Deep Dive](compiler-pipeline.md) | Compiler engineers | End-to-end compilation stages: 64-bit SWAR lexer, acyclic DAG parser, generics & closures, Polonius `BitSet256` NLL, `u16` MIR (`MirVecOp`, `HashMapBuilder`, `DropScopeTracker`) + 5-stage optimizer (`RegBitSet` DCE), Poletto-Sarkar regalloc, 8-param ABI, x86_64/AArch64 branch relaxation & fusion, reachable-fn GC/ICF/zero-CRT runtimes, and PE/ELF/Mach-O/JIT emission |
| [CLI, Incremental Database & LSP Tooling](cli-and-tooling.md) | Users, IDE integrators, library consumers | Complete CLI reference (`run`, `build`, `check`, `inspect`, `fuzz`, `lsp`, `bench`), Cargo project resolution rules, `IncrementalDatabase` cross-module early cutoff and LRU watermark governance, JSON-RPC 2.0 LSP methods (with decoded View-Mask field hover), and Rust crate API entry points |
| [Verification & Reproducible Benchmarks](verification-and-benchmarks.md) | Maintainers, QA engineers | Automated test matrix (23 tests including RAII zero-leak & `HashMap` parity), SplitMix64 4-way differential fuzzing, `Arm64VerifierVm`, 5th-way official `rustc -O` golden parity, and `samples/telemetry_engine` & `samples/rpn_calc` multi-module benchmark results |

## Open-Source & Community Documents

- [Project Overview (README)](../../README.md)
- [Contributing Guide](../../CONTRIBUTING.md)
- [Code of Conduct](../../CODE_OF_CONDUCT.md)
- [Security Policy](../../SECURITY.md)
- [Changelog](../../CHANGELOG.md)
- Licenses: [MIT](../../LICENSE-MIT) | [Apache-2.0](../../LICENSE-APACHE)

## Recommended Reading Paths

- **New user**: Start with [README](../../README.md) → [Language Support](language-support.md) → [CLI & Tooling](cli-and-tooling.md).
- **Compiler contributor**: Start with [Architecture](architecture.md) → [Compiler Pipeline](compiler-pipeline.md) → [Verification & Benchmarks](verification-and-benchmarks.md) → [Contributing Guide](../../CONTRIBUTING.md).
- **IDE / tooling integrator**: Read [CLI & Tooling](cli-and-tooling.md) and the diagnostic model in [Language Support](language-support.md).
