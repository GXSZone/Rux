# Rux Technical Documentation

[English](index.md) | [简体中文](../zh-CN/index.md)

Welcome to the technical documentation for **Rux**, a zero-dependency native compiler for a systems-focused subset of standard Rust (`.rs`). Every section in this guide reflects the verified implementation in `src/`, `tests/`, and `samples/`.

## Technical Guides

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [Architecture & MIT Axiomatic Design](architecture.md) | Compiler contributors, systems architects | Nine-domain dependency matrix `[A]`, orthogonal ISA/emitter submatrices, 16 B POD / 64 B cache-line `FunctionSignature` layouts, lock-free slab arena, `.ruxast` OS `mmap` format, and automated architectural guards |
| [Language Support, View-Mask Borrowing & Diagnostics](language-support.md) | Rust developers evaluating or using Rux | Exact supported Rust syntax and type subset (signed/unsigned scalars, 2-tuples, single-layer fused iterators, RAII-dropped `Vec<T>`/`String`/`HashMap<K, V>` & `impl Drop`, user generics `struct`/`enum`/`impl<T>`/`fn<T>`, closures, `format!`, `trim`/`starts_with`/`parse::<i32>()`, `Option`/`Result` + `?`, static `trait`s, `#[test]` + `assert*!`, 4-OS `std::fs::read*` & CLI args), 16-bit inter-procedural View-Mask field borrowing algorithm, diagnostic error codes (`E0001`–`E0609`), and explicit non-goals vs. official `rustc` |
| [Compiler Pipeline Deep Dive](compiler-pipeline.md) | Compiler engineers | End-to-end compilation stages: 64-bit SWAR lexer, acyclic DAG parser, generics/iterators/closures, Polonius `BitSet256` NLL, `u16` MIR (`MirVecOp`, `HashMapBuilder`, `DropScopeTracker`, `SysIntrinsic`) + optimization pipeline (`StackLoad` elim, local CSE, canonical renumber, `RegBitSet` DCE), Poletto-Sarkar regalloc, 16-param & `sret` ABI, x86_64/AArch64 branch fusion, reachable-fn GC/ICF/suffix-merged rodata/4-OS zero-CRT runtimes, and dynamic IAT PE/ELF/Mach-O/JIT emission |
| [CLI, Incremental Database & LSP Tooling](cli-and-tooling.md) | Users, IDE integrators, library consumers | Complete CLI reference (`run`, `build`, `check`, `test`, `cache`, `clean`, `bloat`, `inspect`, `fuzz`, `lsp`, `bench`), zero-garbage disk boundary, `target/.ruxcache` (`RUXCACH1` 4 MiB quota + `--max-cache` / `--no-cache` + orphan GC), Cargo project resolution rules, `IncrementalDatabase`, JSON-RPC 2.0 LSP methods, and Rust crate API entry points |
| [Verification & Reproducible Benchmarks](verification-and-benchmarks.md) | Maintainers, QA engineers | Automated test matrix (architectural guards, RAII zero-leak, `HashMap`, M2-B unsigned/`fs`/`assert`, and M3 zero-disk/cache/toolchain E2E), SplitMix64 4-way differential fuzzing, `Arm64VerifierVm`, 5th-way official `rustc -O` golden parity, and `showcase` (`2,048 B`), `telemetry_engine` (`5,120 B`), & `rpn_calc` (`11,264 B`) benchmark results |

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
