# Verification & Benchmarks

Rux validates correctness, memory safety, and zero-bloat size guarantees across layered integration suites and multi-lane differential fuzzing.

## Structural & Axiom Guards

- **Test Suite**: `cargo test --test axiom_guard_test -- --test-threads=1`
- **Enforced Invariants**:
  - Zero external crate dependencies in [Cargo.toml](../../Cargo.toml).
  - Directory cleanliness (`<= 15` entries per non-target directory) and modular file size cap (`<= 1,100` lines per `.rs` file).
  - Zero CJK characters in `.rs` source files and clean `deslop-please --json` (`count == 0`).

## Six-Way Differential Parity & Fuzzing (`tests/phase_d/phase_d_signoff_test.rs`)

`test_phase_d_final_signoff` executes **200 deterministic programs** across six independent execution lanes and asserts bit-exact `stdout`, non-leaking heap behavior, and identical exit codes:

1. MIR VM (`O0`)
2. MIR VM (`O2`)
3. ARM64 Verifier VM (`O2`)
4. In-process Host JIT (`O2`)
5. Native `x86_64` PE executable (`O2`)
6. Host `rustc -O` golden reference

## Observed Binary Sizes & Microbenchmarks

Measured directly with the Release `target/release/rux.exe` binary (`--opt --no-cache`, `x86_64-windows`):

| Sample | Rux Release Size | Phase D Budget | `rux bloat` Comparison (`showcase.rs`) |
| --- | --- | --- | --- |
| `samples/showcase.rs` | `2048 B` | `<= 2048 B` | `2048 B` vs `rustc -O` `125440 B` (`61.2x` smaller) |
| `samples/telemetry_engine/src/main.rs` | `4096 B` | `<= 4608 B` | — |
| `samples/rpn_calc/src/main.rs` | `8192 B` | `<= 8704 B` | — |

Cross-target sizes reported by `rux inspect samples/showcase.rs`:
- `x86_64-windows`: `2048` Bytes (linked code+data `532` Bytes)
- `x86_64-linux`: `825` Bytes (linked code+data `511` Bytes)
- `aarch64-linux`: `897` Bytes (linked code+data `549` Bytes)
- `aarch64-macos`: `16640` Bytes (linked code+data `549` Bytes)

Observed `rux bench` run:
- `8-Thread Lock-Free ConcurrentPodArena`: allocated `204800` 16B `PodExpr` nodes across 8 threads in `460.1µs` (`2.25 ns/node`).
- `Incremental Watermark Governance`: compiled `120` modules under a `49152B` budget in `11.2795ms` (`resident=48903B`, `active_asts=0`), with zero-serde OS `mmap` O(1) expression lookup.

## Phase D & Regression Test Matrix

- **Self-Hosting (`tests/phase_d/self_hosting_bootstrap_test.rs`)**:
  - `test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact`: Stage-0 Release Rux compiles `rux_stage1_core` (`--opt --no-cache`) and matches host `rustc` bit-for-bit across all 17 JSON verification fields on both `samples/showcase.rs` and `samples/self_lexer.rs`.
  - `test_sh2_full_rux_crate_cargo_bootstrap_probe`: Runs Cargo-mode bootstrap against the full `rux` crate with Stage-0 `rux.exe` and records exact frontier diagnostics.
- **Real-World Pure-Rust Workspaces (`tests/phase_d/real_world_crates_test.rs`)**: `test_d4_e2e_1_mini_json_parity`, `test_d4_e2e_2_text_audit_cli_parity`, `test_d4_e2e_3_proc_workspace_pro_parity`, `test_d4_zero_bloat_release_pe_sizes`.
- **Debuginfo & Test Protocol**: `tests/phase_d/debuginfo_test.rs`, `tests/phase_d/cargo_test_protocol_test.rs`.
- **Core, Parity & UI**: `tests/parity/*` (`float_parity_test`, `dyn_trait_vtable_test`, `async_await_parity_test`, `macro_rules_parity_test`, `bench_parity_test`, `bench_suite_d_test`, `core_subset_parity_test`, `phase_b_parity_test`), `tests/phase_c/*`, `tests/legacy_suites/*`, `tests/ui/ui_parity_runner.rs`, and `tests/view_mask_soundness_test.rs`.
