<div align="center">

<h1 align="center">Rux</h1>

<p align="center">
  <strong>Rux</strong>（<code>rux</code>）是一个零第三方依赖、面向系统级标准 Rust（<code>.rs</code>）子集的自研原生编译器与超轻量构建工具链，围绕 <strong>MIT 公理化设计</strong>与<strong>深模块</strong>工程准则从第一性原理构建——无需 LLVM、外部链接器与 <code>libc</code>/CRT，直出 <strong>Windows x86_64（PE32+）</strong>、<strong>Linux x86_64 / AArch64（ELF64）</strong>、<strong>macOS Apple Silicon（Mach-O 64）</strong> 唯一独立可执行文件与宿主机 <strong>W^X 内存 JIT</strong>，彻底告别臃肿的 <code>target/</code> 缓存与构建垃圾。
</p>

<div align="center" style="display: flex; justify-content: center; align-items: center; gap: 6px; flex-wrap: wrap;">
  <a href="https://github.com/GXSZone/Rux/blob/main/docs/zh-CN/CHANGELOG.md" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Version-0.1.0-3B82F6?style=flat-square" width="90" height="20" style="width: 90px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://github.com/GXSZone/Rux/blob/main/LICENSE-MIT" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-22C55E?style=flat-square" width="158" height="20" style="width: 158px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://www.rust-lang.org/" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Rust-2021%20Edition%20%C2%B7%20Zero--Dep-F59E0B?style=flat-square" width="178" height="20" style="width: 178px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://github.com/GXSZone/Rux" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Platform-Win%20%7C%20Linux%20%7C%20macOS-A78BFA?style=flat-square" width="182" height="20" style="width: 182px; height: 20px; display: block; margin: 0;" /></a>
  <a href="https://linux.do/" style="display: inline-flex; align-items: center;"><img src="https://img.shields.io/badge/Community-LINUX%20DO-06B6D4?style=flat-square" width="138" height="20" style="width: 138px; height: 20px; display: block; margin: 0;" /></a>
</div>

<br />

<p align="center">
  <img src="assets/rux-banner-dark.png" alt="Rux — 零依赖原生 Rust 编译器" width="100%" />
</p>

<br />

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="docs/zh-CN/index.md">技术文档</a> &nbsp;·&nbsp;
  <a href="docs/zh-CN/CHANGELOG.md">变更日志</a> &nbsp;·&nbsp;
  <a href="docs/zh-CN/CONTRIBUTING.md">贡献指南</a>
</p>

<br />

</div>

---

## 核心特性

- **零外部依赖**：`Cargo.toml` 仅依赖 Rust 标准库（`std`），不引入任何第三方 crate、LLVM 或系统链接器。
- **零垃圾构建管线与自清洁定额缓存（`target/.ruxcache`）**：
  - `rux check`、`rux run`、`rux test` 全程在内存与宿主机 W^X JIT 中完成，**严格 0 字节写盘**——绝不生成 `.o`、`.rmeta`、`.pdb`、`.lib`、`.exp` 或临时测试可执行文件（未指定 `--no-cache` 时仅允许对已存在的 `target/.ruxcache` 做只读 `mmap` 查找）。
  - `rux build` **仅输出唯一的独立可执行文件**（0 伴生文件），并通过原子内存缓冲更新 `target/.ruxcache`（`RUXCACH1` 单文件对齐容器，默认上限 **4 MiB**，支持 `--max-cache <size>`、`--no-cache`、自动孤儿条目 GC 与最旧代淘汰）。
  - 完整工具链子命令：`check`、`run`、`build`、`test`（原生识别 `#[test]` 与 `#[cfg(test)] mod tests`，支持 `assert!`/`assert_eq!`/`assert_ne!`，纯内存 W^X JIT 运行并校验 RAII 零泄漏）、`cache`、`clean`、`bloat`（按字节解剖函数、零 CRT 运行时桩、字符串池与容器头，并对比 `rustc -O` 与 `cargo target/`）、`inspect`、`fuzz`、`lsp` 与 `bench`。
- **零膨胀标准 `.rs` 语言能力与零 CRT `std` 原语**：
  - 直接编译 `struct`、`impl`、用户泛型 `struct`/`enum`/`impl<T>`/`fn<T>` 与 `::<T>`、闭包、静态 `trait`、带载荷 `enum`、穷尽性 `match`（最多 8 绑定）、`Option<T>`/`Result<T, E>` + `?`、`if let`/`while let`、**二元组 `(A, B)`**、**单层循环融合迭代器**（`.iter()`、`.copied()`、`.enumerate()`、`.map()`、`.filter()`、`.fold()`、`.sum()`、`.count()`、`.collect::<Vec<_>>()` 与 `for (k, v) in &map`）、编译期零虚表 `format!(...)`、`trim`/`starts_with`/`parse::<i32>()`、**无符号整数**（`u8`/`u16`/`u32`/`u64`/`usize`/`isize`）与 `as` 强转、用户 **`impl Drop for Struct`** RAII、原生匿名页 `Vec<T>`/`String`/开放寻址 `HashMap<K, V>`，以及四平台零 CRT `std::fs::read_to_string` / `std::fs::read` 与 CLI 参数支持。
- **跨方法 View-Mask 字段级借用**：在 64 字节单缓存行常驻 `FunctionSignature` 中嵌入 16 位不动点传递闭包推导的 `(self_read_mask, self_write_mask)` 位掩码，允许在持有 `&mut obj.field_a` 期间安全调用仅访问无交集字段的 `&self` / `&mut self` 方法（官方 `rustc` 对此类模式会报 `E0499`/`E0502`），同时对真正重叠的字段写入仍精准拦截。
- **机器强制的公理化架构**：9 个物理域构成严格下三角依赖矩阵，且指令集后端（`x86_64` | `aarch64`）与二进制容器发射器（`pe` | `elf` | `macho` | `jit`）呈对角正交隔离，每次 `cargo test` 均由架构守卫静态扫描验证（`PodExpr == 16 B`、`PodStmt == 16 B`、`Span == 8 B`、`FunctionSignature == 64 B`）。
- **五路等价差分验证**：通过 `MirVm(O0)`、`MirVm(O2)`、`HostJit(O2)`、`Arm64VerifierVm(O2)` 与官方 `rustc -O` 独立二进制五路逐字节对拍，持续保障端到端语义正确性。

## 快速开始

### 环境要求

- Rust 工具链（Edition 2021；已在 `rustc 1.95.0` / `cargo 1.95.0` 上验证通过）
- 可选：在 `PATH` 中安装 `deslop-please`，运行 `cargo test` 时将自动触发深模块结构门禁审计

### 构建与运行

```bash
# 构建发布版编译器可执行文件
cargo build --release

# 0 字节写盘检查、宿主机 W^X JIT (-O2) 运行与内存 #[test] 测试
cargo run --release -- check samples/view_borrow_killer.rs
cargo run --release -- run samples/showcase.rs --opt
cargo run --release -- run samples/telemetry_engine --opt
cargo run --release -- run samples/rpn_calc --opt
cargo run --release -- test samples/showcase.rs --no-cache

# 直接生成唯一零 CRT 独立原生可执行文件（支持传入 .rs 文件、Cargo.toml 或工程目录）
cargo run --release -- build samples/telemetry_engine --opt --target x86_64-windows --out target/telemetry_engine.exe

# 查看 target/.ruxcache 定额缓存状态、清理产物或进行字节级体积解剖
cargo run --release -- cache
cargo run --release -- bloat samples/telemetry_engine
cargo run --release -- clean

# 透视 POD 密度、MIR 优化、寄存器分配及四大平台二进制体积
cargo run --release -- inspect samples/showcase.rs

# 运行确定性四路差分模糊测试、内存水位线基准或启动 LSP 服务器
cargo run --release -- fuzz --cases 200
cargo run --release -- bench --max-memory 48K
cargo run --release -- lsp

# 运行完整测试套件（公理架构守卫 + 端到端测试 + 五路 rustc 黄金对拍）
cargo test
```

## 实测参考数据

以下数据在 **Windows x86_64** 环境下使用 `rustc 1.95.0` 与 `rux 0.1.0`（`--release`）实测采集（完整复现步骤与边界说明见 [验证体系与可复现基准测试](docs/zh-CN/verification-and-benchmarks.md)）：

| 指标维度 | `rustc -O` | `rux --opt` | 说明 |
| :--- | :---: | :---: | :--- |
| 单文件 [`samples/showcase.rs`](samples/showcase.rs) Win64 `.exe` | `125,440 B` | `2,048 B` | 体积缩小 **61.3 倍**；零 CRT、动态 Win64 IAT 裁剪、代码+数据 `640 B` |
| 全栈工程 [`samples/telemetry_engine`](samples/telemetry_engine/Cargo.toml) Win64 `.exe` | `128,000 B` | `5,120 B` | 体积缩小 **25.0 倍**（代码+数据 `3,565 B`）；含泛型、闭包、`Vec<Struct>`、`String`、`Option`/`Result` + `?`、`trait` 与 View-Mask |
| 多模块 Cargo 工程 [`samples/rpn_calc`](samples/rpn_calc/Cargo.toml) Win64 `.exe` | `129,024 B` | `11,264 B` | 体积缩小 **11.5 倍**（代码+数据 `9,989 B`）；含带 RAII `Drop` 回收的 `Vec<i32>`、子切片、`Option`/`Result` + `?` 与 `trait` |
| Linux x86_64 / AArch64 静态 ELF64（`showcase.rs`） | — | `933 B` / `989 B` | 静态单 `PT_LOAD` 段（`telemetry_engine`：`3,871 B` / `3,906 B`；`rpn_calc`：`10,343 B` / `9,398 B`） |
| 独立 macOS ARM64 Mach-O（`showcase` / `telemetry` / `rpn`） | — | `16,640 B` | 16 KB 页对齐段布局 + SHA-256 ad-hoc 代码签名 |
| [`samples/view_borrow_killer.rs`](samples/view_borrow_killer.rs) | 报错拒绝（`E0502`/`E0499`） | 编译并运行通过 | 自动证明 2 处跨方法 View-Mask 字段无交集借用 |

> **支持范围说明**：Rux（`0.1.0`）面向一个边界清晰、可静态验证的标准 Rust 系统级子集（涵盖有符号/无符号整数 `i8`–`i64` / `u8`–`u64` / `isize` / `usize` / `bool` / `&str` / `&[u8]`、定长 `[T; N]` 数组、二元组 `(A, B)`、单层循环融合迭代器、支持作用域 RAII `Drop` 回收的原生匿名页 `Vec<T>`/`String`/`HashMap<K, V>`、用户 `impl Drop`、子切片 `&bs[a..b]`、用户泛型 `struct`/`enum`/`impl<T>`/`fn<T>` 与 `::<T>`、无捕获及局部标量捕获闭包、`Option<T>`/`Result<T, E>` + `?`、`if let`/`while let`、`format!`、`trim`/`starts_with`/`parse::<i32>()`、静态 `trait`、最多 16 参数调用与四平台零 CRT `std::fs::read*` 及 CLI 参数），并非对完整 `rustc` 及全部 `std` 的替代。完整语法能力与已知限制请参见 [语言支持、View-Mask 借用与诊断](docs/zh-CN/language-support.md)。

## 架构概览

Rux 在 `src/` 下划分为 9 个物理域，所有依赖边界均由 [`tests/axiom_guard_test.rs`](tests/axiom_guard_test.rs) 在测试期静态强制执行：

| 物理域 | 路径 | 职责边界 | 允许依赖 |
| :--- | :--- | :--- | :--- |
| `core` | `src/core/` | 16 B `PodExpr`/`PodStmt`、64 B 单缓存行 `FunctionSignature`、`AstTable`、无锁 `ConcurrentPodArena`、OS `mmap`、SHA-256 / FNV-1a | 无 |
| `syntax` | `src/syntax/` | 64-bit SWAR 词法、无环 DAG `.rs` 解析器、用户泛型单态化、单层迭代器融合、闭包与 `format!`/`println!` 拆解 | `core` |
| `sema` | `src/sema/` | Polonius NLL `BitSet256` 借用检查、16 位 View-Mask 不动点推导、`match` 穷尽性、因果诊断与 `CodeFix` | `core` |
| `mir` | `src/mir/` | `u16` 三地址 MIR（`ir`、`lower`、`opt`、`regalloc`、`vm`）、`StackLoad`/局部 CSE 消除、`DropScopeTracker`（含 `impl Drop`）、`SysIntrinsic`、`MirVm::execute_audited` | `core` |
| `isa` | `src/isa/` | 对角隔离的 `x86_64`（Win64/SysV64）与 `aarch64`（AAPCS64 + `Arm64VerifierVm`）编码器、16 参数 ABI 与分支窥孔融合 | `core`, `mir` |
| `link` | `src/link/` | 静态重定位链接、扩展 ICF 折叠、后缀合并只读字符串池、`ImageLayoutStats`、四大平台及 JIT 零 CRT 原生运行时合成 | `core`, `mir`, `isa` |
| `emit` | `src/emit/` | 对角隔离的 `pe`（动态 IAT 裁剪）、`elf`、`macho` 容器发射器与宿主机 W^X `jit`（`execute_audited`）执行器 | `core`, `link` |
| `service` | `src/service/` | 并发 DAG 解析、基于 `interface_hash` 的增量数据库、`target/.ruxcache`（`RUXCACH1` 4 MiB 配额与孤儿 GC）、JSON-RPC 2.0 `LspServer` | `core`..`link` |
| `verify` | `src/verify/` | 基于 SplitMix64 的确定性四路差分模糊测试与独立标准 Rust 用例生成器 | `core`..`emit` |

## 文档导航

### 项目技术文档

- [文档总览 (中文)](docs/zh-CN/index.md) | [Documentation Index (EN)](docs/en/index.md)
- [架构设计与 MIT 公理化设计](docs/zh-CN/architecture.md) | [Architecture & MIT Axiomatic Design](docs/en/architecture.md)
- [语言支持、View-Mask 借用与诊断](docs/zh-CN/language-support.md) | [Language Support, View-Mask Borrowing & Diagnostics](docs/en/language-support.md)
- [编译管线深度指南](docs/zh-CN/compiler-pipeline.md) | [Compiler Pipeline Deep Dive](docs/en/compiler-pipeline.md)
- [CLI、增量数据库与 LSP 工具链](docs/zh-CN/cli-and-tooling.md) | [CLI, Incremental Database & LSP Tooling](docs/en/cli-and-tooling.md)
- [验证体系与可复现基准测试](docs/zh-CN/verification-and-benchmarks.md) | [Verification & Reproducible Benchmarks](docs/en/verification-and-benchmarks.md)

### 开源社区与标准文档

- [贡献指南](docs/zh-CN/CONTRIBUTING.md)（[English](CONTRIBUTING.md)）
- [行为准则](docs/zh-CN/CODE_OF_CONDUCT.md)（[English](CODE_OF_CONDUCT.md)）
- [安全政策](docs/zh-CN/SECURITY.md)（[English](SECURITY.md)）
- [变更日志](docs/zh-CN/CHANGELOG.md)（[English](CHANGELOG.md)）
- 开源许可证：[MIT 原文](LICENSE-MIT) | [Apache-2.0 原文](LICENSE-APACHE)（[中文说明](docs/zh-CN/LICENSE.md)）

## 开源许可

本项目采用双许可协议，您可按需任选其一：

- **MIT License**（[LICENSE-MIT](LICENSE-MIT)）
- **Apache License, Version 2.0**（[LICENSE-APACHE](LICENSE-APACHE)）

除非另有明确声明，您向 Rux 主动提交的任何贡献（按 Apache-2.0 协议定义）均默认采用上述双许可发布，不附加任何额外条款或条件。
