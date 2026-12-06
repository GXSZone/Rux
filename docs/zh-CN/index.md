# Rux 编译器文档

**Rux**（`rux` v0.1.0）是一个基于 MIT 公理化设计（Axiomatic Design）构建的零外部依赖原生 Rust 编译器。[Cargo.toml](../../Cargo.toml) 不引入任何第三方 crate，可直接将纯 Rust 源码或 Cargo 工作区编译为独立原生可执行文件（`x86_64-windows` PE、`x86_64-linux` ELF、`aarch64-linux` ELF、`aarch64-macos` Mach-O），或通过进程内 Host JIT 与确定性 MIR/ARM64 验证虚拟机直接执行。

## Phase D 阶段状态（Waves D1–D5 已完成）

- **自举验证（`SH-1` 与 `SH-2`）**：Stage-0 `target/release/rux.exe`（`--opt --no-cache`）可完整编译 `rux_stage1_core`，并在 `samples/showcase.rs` 与 `samples/self_lexer.rs` 两个基准样本上输出与宿主机 `rustc` 100% 按位一致的 17 项 JSON 校验哈希（`test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact`）；同时 `test_sh2_full_rux_crate_cargo_bootstrap_probe` 记录了 Stage-0 通过 Cargo 模式编译完整 `rux` crate 的真实边界与结果。
- **零膨胀原生产物实测（Release `--opt --no-cache`）**：
  - `samples/showcase.rs` -> `x86_64-windows` `2048` 字节（`x86_64-linux` `825 B`、`aarch64-linux` `897 B`、`aarch64-macos` `16640 B`）
  - `samples/telemetry_engine/src/main.rs` -> `x86_64-windows` `4096` 字节（预算 `<= 4608 B`）
  - `samples/rpn_calc/src/main.rs` -> `x86_64-windows` `8192` 字节（预算 `<= 8704 B`）
- **真实纯 Rust 工程对等与工具链**：完成 `mini_json`、`text_audit_cli` 与 `proc_workspace_pro` 多文件/多 crate 工作区与宿主机 `rustc -O` 字节级对等验证；完整支持 `rux test` / Cargo `libtest` 协议、`-g` 与拆分调试信息（`PDB` / `DWARF`）以及 `rux lsp`。

## 文档导航

- [架构概览](architecture.md) — 公理化设计分层、POD/冷元数据存储、零膨胀多目标链接与源码布局。
- [编译流水线](compiler-pipeline.md) — 前端解析、`view_mask` 借用分析、SSA/CFG MIR 优化、寄存器分配与机器码发射。
- [语言支持](language-support.md) — 已支持的 Rust 语法、类型系统、Trait、`async`/原子操作/FFI、标准集合及宏/过程宏能力。
- [CLI 与工具链](cli-and-tooling.md) — `run` / `build` / `check` / `test` / `bloat` / `inspect` / `fuzz` / `lsp` / `bench` 命令、`RUSTC` 兼容层与调试信息参数。
- [验证与基准测试](verification-and-benchmarks.md) — 公理守卫不变量、6 路差分模糊测试、Phase D 全套测试与实测基准数据。
