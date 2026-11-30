# Verification & Reproducible Benchmarks

[English](verification-and-benchmarks.md) | [简体中文](../zh-CN/verification-and-benchmarks.md)

Rux treats correctness and architectural discipline as executable test contracts rather than manual review checklists.

---

## 1. Automated Test Suite Matrix

Running `cargo test` executes **23 automated tests** across four targets:

### 1.1 Unit Tests (`src/lib.rs` — `verify::tests`, 2 tests)

- `generator_is_deterministic_and_passes_frontend_verification`: Verifies SplitMix64 program generation is bit-reproducible for a given `(seed, case_idx)` and passes syntax + Polonius NLL checking.
- `four_way_differential_suite_converges_across_all_profiles`: Executes multi-profile differential fuzzing across all 4 internal substrates.

### 1.2 Architectural Guard Suite (`tests/axiom_guard_test.rs`, 4 tests)

- `test_axiom_1_independence_lower_triangular_and_diagonal_matrix`: Enforces the 9-domain lower-triangular matrix and orthogonal `isa` / `emit` diagonal submatrices.
- `test_axiom_2_minimal_information_pod_density_and_ssot`: Asserts `PodExpr == 16 B`, `PodStmt == 16 B`, `Span == 8 B`, `FunctionSignature <= 64 B`, single `pub fn sha256`, and absence of legacy glue types.
- `test_axiom_3_deep_modules_and_deslop_please_zero_warnings`: Forbids root `*deslop*` suppression files and runs `deslop-please` when present.
- `test_axiom_4_english_only_code_comments`: Verifies strictly English comments and diagnostics in `src/`, `tests/`, and `samples/`.

### 1.3 Core & Pipeline Integration Tests (`tests/e2e_v1_test.rs`, 4 tests)

- `test_pod_ast_zero_serde_os_mmap_and_lock_free_slab`
- `test_polonius_nll_split_field_borrows_and_violation_detection`
- `test_icf_folding_and_nist_sha256_vector`
- `test_full_pipeline_4_targets_native_exe_stdout_jit_arm64_and_lsp`

### 1.4 Systems & Golden Parity Integration Tests (`tests/e2e_v2_systems_test.rs`, 13 tests)

- `test_1_four_way_differential_fuzzing_engine`
- `test_2_algebraic_enums_exhaustive_match_and_self_hosting_lexer`
- `test_3_multi_module_dag_parallel_parse_cross_module_cutoff_and_lsp`
- `test_4_zero_libc_native_os_syscalls_and_dynamic_cli_args`
- `test_5_causal_diagnostics_lsp_quickfix_and_super_optimizer`
- `test_6_rustc_drop_in_compatibility_and_view_borrow_superiority`: Compiles standard `.rs` samples and synthesized programs with both `rustc -O` and `rux --opt`, asserts byte-for-byte identical stdout, verifies major binary size reduction, and confirms `samples/view_borrow_killer.rs` fails under `rustc` (`E0502`/`E0499`) while succeeding under `rux`.
- `test_7_vec_heap_option_result_try_traits_and_cargo_rpn_showcase`: Verifies 5-way equivalence and `rustc -O` parity on a 2,500-element `Vec<i32>` crossing 3 OS anonymous-page doublings (256 -> 512 -> 1024 -> 2048 -> 4096), validates Polonius `E0502` on `Vec::push` invalidation and `E0046` on incomplete `trait` impls, and cross-checks the multi-module Cargo crate `samples/rpn_calc` (`Vec<i32>` + sub-slices + `Option`/`Result` + `?` + `trait`) bit-for-bit against `rustc -O` (`12,800 B` vs `129,024 B`).
- `test_8_high_vreg_u16_and_8_param_abi_parity`: Verifies `u16` virtual register scaling beyond 256 vregs and 8-parameter stack/register calling conventions across `MirVm`, `HostJit`, `Arm64VerifierVm`, and `rustc -O`.
- `test_9_generic_vec_struct_and_zero_crt_string_parity`: Verifies multi-slot `Vec<Struct>` / `Vec<Enum>` storage (including `PushSlots`/`GetSlots`/`SetSlots` and generic `pop()`) and zero-CRT OS-paged `String` (`String::from`, `push_str`, `push`, `as_bytes`, `println!("{}", s)`) bit-for-bit against `rustc -O`.
- `test_10_user_generics_monomorphization_and_closures_parity`: Verifies user generic `struct`/`enum`/`impl<T>` monomorphization (`Box<T>`, `Pair<A, B>`, `Outcome<T>`), turbofish `::<T>`, nested struct fields (`p.second.x`), and zero-overhead local-scalar-capturing closures against `rustc -O`.
- `test_11_telemetry_engine_full_stack_golden_parity`: Exercises the full-stack multi-module Cargo crate [`samples/telemetry_engine`](../../samples/telemetry_engine/Cargo.toml) (`crate::codec::{...}`, generics, closures, `Vec<PacketRecord>`, zero-CRT `String`, `Option`/`Result` + `?`, static `trait`, 16-bit View-Mask disjoint borrows) across 6 execution targets including `rux build --opt` (`6,144 B`) and official `rustc -O` (`128,000 B`).
- `test_12_raii_drop_loop_reclamation_and_zero_leak`: Runs a 1,000-iteration loop creating over 6,000 local anonymous-page `Vec<i32>`, `String`, and `HashMap` allocations across nested `{ ... }` blocks, `continue`, `break`, early `?` returns, ownership-transfer `return`, and variable overwrites; asserts `MirVecOp::Free` generation, `host_jit_live_alloc_count() < 32` (zero page leak), `Arm64VerifierVm` page-recycling stability, and byte-exact `rustc -O` output parity.
- `test_13_zero_crt_hashmap_all_types_and_borrow_checks`: Verifies Polonius `E0502` on mutating `HashMap` while a `get(&k)` borrow is active, then cross-checks `with_capacity`, `insert` old-value returns, `get(&k).copied()`, `Some(&v)`, `contains_key`, tombstone `remove`, >600-entry cross-page rehash, `HashMap<i32, Struct>` (`items[&1].score` + `if let Some(it) = ...`), `HashMap<String, i32>`, and `clear()` bit-for-bit against `rustc -O`.

---

## 2. Five-Way Equivalence Model

Rux cross-validates semantics across **four internal execution substrates** (`src/verify/mod.rs`) plus a **fifth external oracle** (`tests/e2e_v2_systems_test.rs`):

$$\text{MirVm}(O0) \equiv \text{MirVm}(O2) \equiv \text{HostJit}(O2) \equiv \text{Arm64VerifierVm}(O2) \equiv \text{rustc -O}$$

Every differential fuzzing case checks both **return value** and **captured stdout** across all four internal substrates, exercising four rotating synthesizer profiles (`case_idx % 4`) including register-spill torture functions, control-flow loops, structs/enums, byte slices, and disjoint borrows.

Reproduce a 200-case deterministic fuzzing campaign with:

```bash
cargo run --release -- fuzz --cases 200 --seed 0x5255585F46555A5A
```

---

## 3. Reproducible Benchmark Results

### 3.1 Measurement Environment

- **Host OS / Arch**: Windows x86_64
- **Toolchain**: `rustc 1.95.0 (59807616e 2026-04-14)` / `cargo 1.95.0 (f2d3ce0bd 2026-03-21)`
- **Rux Build**: `rux 0.1.0` compiled with `cargo build --release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `panic = "abort"`)

### 3.2 Standalone Executable Size & Compile Time Comparison

| Project / Compiler & Mode | Win64 `.exe` Size | In-Process Build / Compile Time | Speedup / Size Ratio |
| :--- | :---: | :---: | :---: |
| `rustc -O samples/showcase.rs` | `125,440 B` | `197.5 ms` | baseline |
| `rux build samples/showcase.rs --opt` | `2,048 B` | `1.02 ms` | **61.3x** smaller / **193.4x** faster |
| `rustc -O samples/telemetry_engine/src/main.rs` (full-stack crate) | `128,000 B` | `237.5 ms` | baseline |
| `rux build samples/telemetry_engine --opt` (full-stack crate) | `6,144 B` | `2.69 ms` | **20.8x** smaller / **88.4x** faster |
| `rustc -O samples/rpn_calc/src/main.rs` (multi-module Cargo crate) | `129,024 B` | `432.1 ms` | baseline |
| `rux build samples/rpn_calc --opt` (multi-module Cargo crate) | `12,800 B` | `6.78 ms` | **10.1x** smaller / **63.7x** faster |

Additional sample standalone Win64 `.exe` sizes and Host JIT timings (`rux run --opt`):

| Sample | Win64 `.exe` Size | Host JIT (`rux run --opt`) Compile / Exec |
| :--- | :---: | :---: |
| `samples/demo.rs` | `2,048 B` | `627.6 µs` / `3.3 µs` |
| `samples/showcase.rs` | `2,048 B` | `1.16 ms` / `4.6 µs` |
| `samples/self_lexer.rs` | `4,096 B` | `2.82 ms` / `14.0 µs` |
| `samples/telemetry_engine` (full-stack Cargo crate) | `6,144 B` | `5.08 ms` / `66.9 µs` |
| `samples/rpn_calc` (multi-module Cargo crate) | `12,800 B` | `15.31 ms` / `57.8 µs` |
| `samples/view_borrow_killer.rs` | `2,048 B` | `823.9 µs` / `10.2 µs` |

### 3.3 Cross-Target Binary Sizes (`rux inspect`)

| Target Triple | `samples/showcase.rs` (Size / Code+Data) | `samples/telemetry_engine` (Size / Code+Data) | `samples/rpn_calc` (Size / Code+Data) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `x86_64-windows` | `2,048 B` / `644 B` | `6,144 B` / `4,537 B` | `12,800 B` / `11,115 B` | PE32+ `.text` + `.idata` (`-O2` reachable-fn GC) |
| `x86_64-linux` | `937 B` / `623 B` | `4,856 B` / `4,542 B` | `11,431 B` / `11,117 B` | Static ELF64 |
| `aarch64-linux` | `997 B` / `649 B` | `4,670 B` / `4,322 B` | `10,310 B` / `9,962 B` | Static ELF64 (verified on `Arm64VerifierVm`) |
| `aarch64-macos` | `16,640 B` / `649 B` | `16,640 B` / `4,322 B` | `16,640 B` / `9,962 B` | 16 KiB Apple Silicon page alignment + SHA-256 ad-hoc signature |

### 3.4 Fuzzing, Lock-Free Slab & Incremental Watermark Benchmarks

| Workload | Command | Measured Result |
| :--- | :--- | :--- |
| 200-case 4-way differential fuzzing (`Vec<T>`, sub-slices, `Result` `?`, `trait`) | `rux fuzz --cases 200` | `PASS` in `361.38 ms` (`MIR O0=135,165 → O2=120,163`, `x86_64=904,023 B`, `AArch64=779,226 B`, `250` spill torture cases) |
| 8-thread lock-free `ConcurrentPodArena` | `rux bench --max-memory 48K` | `204,800` 16 B `PodExpr` nodes in `326 µs` (`1.59 ns/node`, `SLAB_BATCH_SIZE=64`) |
| 120-module incremental DB under `48 KiB` budget | `rux bench --max-memory 48K` | Compiled 120 modules in `3.15 ms`; resident `46,700 B / 49,152 B` (`signatures=7,680 B` (`120 × 64 B`), `active_asts=1`, `images=120`); `.ruxast` `mmap` `448 B` |

### 3.5 Important Comparison Caveats

When interpreting the `rustc -O` vs. `rux --opt` table:
- `rustc -O` links the full Rust standard library (`std`), panic/unwinding infrastructure, `core::fmt`, and Windows CRT glue, and invokes LLVM + an external linker to support the complete Rust language.
- `rux --opt` compiles only the Rux Rust subset directly to machine code with zero CRT, zero unwinding, and compile-time `println!` lowering. The comparison illustrates the architectural trade-off of a specialized zero-dependency compiler rather than claiming full `rustc` feature parity.

### 3.6 Reproduction Commands

```powershell
cargo test
cargo build --release

.\target\release\rux.exe inspect samples/showcase.rs
.\target\release\rux.exe inspect samples/view_borrow_killer.rs
.\target\release\rux.exe run samples/showcase.rs --opt
.\target\release\rux.exe build samples/showcase.rs --opt --target x86_64-windows --out target/showcase_rux.exe
rustc -O samples/showcase.rs -o target/showcase_rustc.exe
.\target\release\rux.exe fuzz --cases 200
.\target\release\rux.exe bench --max-memory 48K
```
