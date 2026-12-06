# 验证与基准测试

Rux 通过分层集成测试与多通道差分模糊测试，持续验证语义正确性、内存安全与零膨胀目标。

## 结构与公理守卫不变量

- **检查套件**：`cargo test --test axiom_guard_test -- --test-threads=1`
- **强制不变量**：
  - [Cargo.toml](../../Cargo.toml) 保持零外部 crate 依赖。
  - 目录收敛（每个非 `target/` 目录 `<= 15` 项）与单文件行数上限（`.rs <= 1,100` 行）。
  - `.rs` 源码文件零 CJK 字符，且 `deslop-please --json` 报告 `count == 0`。

## 六路差分验证与模糊测试（`tests/phase_d/phase_d_signoff_test.rs`）

`test_phase_d_final_signoff` 在以下六条独立执行路径上运行 **200 组确定性程序**，强制校验标准输出按位一致、无堆泄漏与退出码一致：

1. MIR 虚拟机（`O0`）
2. MIR 虚拟机（`O2`）
3. ARM64 验证虚拟机（`O2`）
4. 进程内 Host JIT（`O2`）
5. 原生 `x86_64` PE 可执行文件（`O2`）
6. 宿主机 `rustc -O` 黄金基线

## 实测二进制体积与微基准数据

使用本次构建的 Release 版 `target/release/rux.exe`（`--opt --no-cache`，`x86_64-windows`）实测：

| 样本 | Rux Release 实测体积 | Phase D 预算上限 | `rux bloat` 对比（`showcase.rs`） |
| --- | --- | --- | --- |
| `samples/showcase.rs` | `2048 B` | `<= 2048 B` | `2048 B` vs `rustc -O` `125440 B`（缩小 `61.2x`） |
| `samples/telemetry_engine/src/main.rs` | `4096 B` | `<= 4608 B` | — |
| `samples/rpn_calc/src/main.rs` | `8192 B` | `<= 8704 B` | — |

`rux inspect samples/showcase.rs` 实测跨平台产物尺寸：
- `x86_64-windows`：`2048` 字节（链接代码+数据 `532` 字节）
- `x86_64-linux`：`825` 字节（链接代码+数据 `511` 字节）
- `aarch64-linux`：`897` 字节（链接代码+数据 `549` 字节）
- `aarch64-macos`：`16640` 字节（链接代码+数据 `549` 字节）

`rux bench` 实测微基准输出：
- **8 线程无锁 `ConcurrentPodArena`**：在 `460.1µs` 内并发分配 `204800` 个 16B `PodExpr` 节点（`2.25 ns/node`）。
- **增量内存水位治理**：在 `49152B` 预算下用 `11.2795ms` 编译 `120` 个模块（`resident=48903B`，`active_asts=0`），并支持零反序列化 OS `mmap` O(1) 读取。

## Phase D 与回归测试矩阵

- **自举门禁（`tests/phase_d/self_hosting_bootstrap_test.rs`）**：
  - `test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact`：Stage-0 Release Rux 以 `--opt --no-cache` 编译 `rux_stage1_core`，并在 `samples/showcase.rs` 与 `samples/self_lexer.rs` 的全部 17 个 JSON 校验字段上与宿主机 `rustc` 100% 按位一致。
  - `test_sh2_full_rux_crate_cargo_bootstrap_probe`：驱动 Stage-0 `rux.exe` 在 Cargo 模式下对完整 `rux` crate 进行自举探测并验证精确边界。
- **真实纯 Rust 工作区对等（`tests/phase_d/real_world_crates_test.rs`）**：`test_d4_e2e_1_mini_json_parity`、`test_d4_e2e_2_text_audit_cli_parity`、`test_d4_e2e_3_proc_workspace_pro_parity`、`test_d4_zero_bloat_release_pe_sizes`。
- **调试信息与测试协议**：`tests/phase_d/debuginfo_test.rs`、`tests/phase_d/cargo_test_protocol_test.rs`。
- **核心与回归矩阵**：`tests/parity/*`（`float_parity_test`、`dyn_trait_vtable_test`、`async_await_parity_test`、`macro_rules_parity_test`、`bench_parity_test`、`bench_suite_d_test`、`core_subset_parity_test`、`phase_b_parity_test`）、`tests/phase_c/*`、`tests/legacy_suites/*`、`tests/ui/ui_parity_runner.rs` 与 `tests/view_mask_soundness_test.rs`。
