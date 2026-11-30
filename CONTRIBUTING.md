# Contributing to Rux

[English](CONTRIBUTING.md) | [简体中文](docs/zh-CN/CONTRIBUTING.md)

Thank you for your interest in contributing to **Rux**. Because Rux enforces strict architectural invariants in its automated test suite, please read this guide before submitting changes.

## Architectural & Quality Invariants

All code changes under `src/`, `tests/`, and `samples/` are mechanically checked by [`tests/axiom_guard_test.rs`](tests/axiom_guard_test.rs):

1. **Zero Third-Party Dependencies**: `Cargo.toml` must remain free of external crates. All data structures, JSON-RPC framing, hashing, linking, and container emission are implemented in pure Rust `std`.
2. **Independence Axiom (Lower-Triangular Design Matrix)**:
   - Never introduce upward or cyclic `crate::*` imports across the nine physical domains (`core`, `syntax`, `sema`, `mir`, `isa`, `link`, `emit`, `service`, `verify`).
   - Keep `src/isa/x86_64.rs` and `src/isa/aarch64/**` strictly isolated from each other.
   - Keep `src/emit/{pe,elf,macho,jit}.rs` strictly isolated from each other.
   - See [Architecture & MIT Axiomatic Design](docs/en/architecture.md) for the exact dependency matrix.
3. **Information Axiom (POD Density & Single Source of Truth)**:
   - Preserve exact struct sizes: `PodExpr == 16 B`, `PodStmt == 16 B`, `Span == 8 B`, and `FunctionSignature <= 64 B` (currently 64 B, one cache line).
   - Maintain `src/core/hash.rs` as the sole `pub fn sha256` implementation.
   - Avoid dual-representation glue types or dead compatibility layers.
4. **Deep Modules (`deslop-please`)**:
   - Do not add suppression allow-list files matching `*deslop*` at the repository root.
   - If `deslop-please` is installed locally, `cargo test` runs it automatically and requires zero warnings.
5. **English-Only Code Comments & Diagnostics**:
   - All comments, identifiers, and compiler diagnostics inside `src/`, `tests/`, and `samples/` must be written strictly in English (verified by `test_axiom_4_english_only_code_comments`).

## Development Workflow

### 1. Set Up Your Environment

- Install a current Rust stable toolchain (Edition 2021; tested with `rustc 1.95.0`).
- Optionally install `deslop-please` to verify deep-module constraints locally.
- Optionally uncomment the host linker template in `.cargo/config.toml` (e.g., `rust-lld.exe` on Windows or `mold` on Linux) for faster incremental linking.

### 2. Run Verification Before Opening a Pull Request

```bash
# Run all unit, architectural guard, e2e, and rustc parity tests
cargo test

# Run deterministic 4-way differential fuzzing
cargo run --release -- fuzz --cases 200

# Check formatting and clippy warnings if installed
cargo fmt --check
cargo clippy --all-targets
```

### 3. Documentation Synchronization

Rux maintains bilingual documentation in **English** and **Simplified Chinese**:

- Root English standard documents (`README.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`) pair with `README.zh-CN.md` and `docs/zh-CN/`.
- Technical guides under `docs/en/` must stay synchronized with their counterparts under `docs/zh-CN/` whenever CLI flags, supported syntax, diagnostic codes, or architectural boundaries change.

## Pull Request Guidelines

- Keep each PR focused on a single cohesive change (e.g., one optimization pass, one diagnostic improvement, or one documentation update).
- Reference related GitHub Issues when applicable.
- Include deterministic regression tests in `tests/` (or fuzz profile coverage in `src/verify/`) for any bug fix or compiler feature.
- Confirm that `cargo test` passes without modifying or weakening any test in `tests/axiom_guard_test.rs`.

## Reporting Bugs & Requesting Features

- For compiler bugs, wrong-code miscompilations, or crashes, open a GitHub Issue using the **Bug Report** template with a minimal `.rs` reproducer and `rux inspect` / `rux fuzz --seed` details when relevant.
- For security vulnerabilities (such as JIT W^X violations, memory safety bugs in `unsafe` code, or malformed binary generation), follow [SECURITY.md](SECURITY.md) instead of filing a public issue.

## Licensing of Contributions

By submitting a contribution to Rux, you agree that your contribution will be dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) and **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), without any additional terms or conditions, as stated in Section 5 of the Apache License 2.0.
