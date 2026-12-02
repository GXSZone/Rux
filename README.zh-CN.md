<div align="center">

<h1 align="center">Rux</h1>

<p align="center">
  <strong>Rux</strong>（<code>rux</code>）是一个零第三方依赖、面向系统级标准 Rust（<code>.rs</code>）子集的自研原生编译器，围绕 <strong>MIT 公理化设计</strong>与<strong>深模块</strong>工程准则从第一性原理构建——无需 LLVM、外部链接器与 <code>libc</code>/CRT，直出 <strong>Windows x86_64（PE32+）</strong>、<strong>Linux x86_64 / AArch64（ELF64）</strong>、<strong>macOS Apple Silicon（Mach-O 64）</strong> 独立原生可执行文件与宿主机 <strong>W^X 内存 JIT</strong>。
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
- **标准 `.rs` 输入与 `rustc` 真机对拍**：直接解析标准 Rust 语法（`struct`、`impl`、用户泛型 `struct`/`enum`/`impl<T>` 与 `::<T>`、零开销局部标量捕获闭包、静态 `trait` / `impl Trait for Struct`、带载荷 `enum`、穷尽性 `match`、`Option<T>` / `Result<T, E>` 与零栈展开 `?`、`if let`/`while let`、零 CRT 原生匿名页倍增 `Vec<T>`、`String` 与开放寻址 `HashMap<K, V>`、作用域确定性 RAII `Drop` 页回收 `VirtualFree`/`munmap`、零开销字节子切片 `&bs[a..b]`、循环与 `println!`），并在支持子集内与官方 `rustc -O` 做逐字节输出一致性验证。
- **跨方法 View-Mask 字段级借用**：在 64 字节单缓存行常驻 `FunctionSignature` 中嵌入 16 位不动点传递闭包推导的 `(self_read_mask: u16, self_write_mask: u16)` 位掩码（独立追踪前 16 个字段），允许在持有 `&mut obj.field_a` 期间安全调用仅访问无交集字段的 `&self` / `&mut self` 方法（官方 `rustc` 对此类模式会报 `E0499`/`E0502`），同时对真正重叠的字段写入仍精准拦截。
- **机器强制的公理化架构**：9 个物理域构成严格下三角依赖矩阵，且指令集后端（`x86_64` | `aarch64`）与二进制容器发射器（`pe` | `elf` | `macho` | `jit`）呈对角正交隔离，每次 `cargo test` 均由架构守卫静态扫描验证。
- **高密度 16B POD 中间表示与内存治理**：`PodExpr`（16 B）、`PodStmt`（16 B）、`Span`（8 B）与 `FunctionSignature`（64 B）均采用固定 `#[repr(C)]` 布局，与零反序列化只读 OS `mmap` 快照（`.ruxast`）位级同构，配合 LRU 内存水位线淘汰与跨模块 `interface_hash` 提前截断（Early Cutoff）。
- **四路差分验证 + 第五路黄金对拍**：通过 `MirVm(O0)`、`MirVm(O2)`、`Arm64VerifierVm(O2)` 与宿主机 `HostJit(O2)` 四路确定性差分验证，外加官方 `rustc -O` 独立二进制对拍，持续保障端到端语义正确性。

## 快速开始

### 环境要求

- Rust 工具链（Edition 2021；已在 `rustc 1.95.0` / `cargo 1.95.0` 上验证通过）
- 可选：在 `PATH` 中安装 `deslop-please`，运行 `cargo test` 时将自动触发深模块结构门禁审计

### 构建与运行

```bash
# 构建发布版编译器可执行文件
cargo build --release

# 使用宿主机 W^X JIT（-O2）编译并运行标准 Rust 示例（支持单文件或 Cargo 工程目录）
cargo run --release -- run samples/showcase.rs --opt
cargo run --release -- run samples/telemetry_engine --opt
cargo run --release -- run samples/rpn_calc --opt
cargo run --release -- run samples/self_lexer.rs --opt
cargo run --release -- run samples/demo.rs --opt

# 验证跨方法 View-Mask 字段分离借用示例
cargo run --release -- check samples/view_borrow_killer.rs
cargo run --release -- run samples/view_borrow_killer.rs --opt

# 直接生成零 CRT 独立原生可执行文件（支持传入 .rs 文件、Cargo.toml 或工程目录）
cargo run --release -- build samples/telemetry_engine --opt --target x86_64-windows --out target/telemetry_engine.exe

# 透视 POD 密度、MIR 优化、寄存器分配及四大平台二进制体积
cargo run --release -- inspect samples/showcase.rs

# 运行确定性四路差分模糊测试、内存水位线基准或启动 LSP 服务器
cargo run --release -- fuzz --cases 200
cargo run --release -- bench --max-memory 48K
cargo run --release -- lsp

# 运行完整测试套件（公理架构守卫 + 端到端测试 + rustc 黄金对拍）
cargo test
```

## 实测参考数据

以下数据在 **Windows x86_64** 环境下使用 `rustc 1.95.0` 与 `rux 0.1.0`（`--release`）实测采集（完整复现步骤与边界说明见 [验证体系与可复现基准测试](docs/zh-CN/verification-and-benchmarks.md)）：

| 指标维度 | `rustc -O` | `rux --opt` | 说明 |
| :--- | :---: | :---: | :--- |
| 单文件 [`samples/showcase.rs`](samples/showcase.rs) Win64 `.exe` | `125,440 B` | `2,048 B` | 零 CRT、`-O2` 可达函数裁剪、`644 B` 代码+数据（编译 `1.02 ms` 对比 `197.5 ms`） |
| 全栈工程 [`samples/telemetry_engine`](samples/telemetry_engine/Cargo.toml) Win64 `.exe` | `128,000 B` | `6,144 B` | 体积缩小 **20.8 倍**（代码+数据 `4,537 B`）；含泛型、闭包、`Vec<Struct>`、`String`、`Option`/`Result` + `?`、`trait` 与 View-Mask |
| 多模块 Cargo 工程 [`samples/rpn_calc`](samples/rpn_calc/Cargo.toml) Win64 `.exe` | `129,024 B` | `12,800 B` | 体积缩小 **10.1 倍**（代码+数据 `11,115 B`）；含带 RAII `Drop` 回收的 `Vec<i32>`、子切片、`Option`/`Result` + `?` 与 `trait` |
| 进程内构建 / 运行耗时（`telemetry_engine` / `rpn_calc`） | `237.5 ms` / `432.1 ms`（`rustc -O`） | `2.69 ms` / `6.78 ms` | 编译速度提升 **88.4 倍** / **63.7 倍**；JIT 运行耗时 `66.9 µs` / `57.8 µs` |
| Linux x86_64 / AArch64 静态 ELF64（`showcase.rs`） | — | `937 B` / `997 B` | 静态单 `PT_LOAD` 段（`telemetry_engine`：`4,856 B` / `4,670 B`；`rpn_calc`：`11,431 B` / `10,310 B`） |
| 独立 macOS ARM64 Mach-O（`showcase` / `telemetry` / `rpn`） | — | `16,640 B` | 16 KB 页对齐段布局 + SHA-256 ad-hoc 代码签名 |
| [`samples/view_borrow_killer.rs`](samples/view_borrow_killer.rs) | 报错拒绝（`E0502`/`E0499`） | 编译并运行通过 | 自动证明 2 处跨方法 View-Mask 字段无交集借用 |

> **支持范围说明**：Rux（`0.1.0`）面向一个边界清晰、可静态验证的标准 Rust 系统级子集（涵盖 `i32`/`i64`/`bool`/`&str`/`&[u8]`、定长 `[i32; N]` 数组、支持作用域 RAII `Drop` 回收的原生匿名页 `Vec<T>`/`String`/`HashMap<K, V>`、子切片 `&bs[a..b]`、用户泛型 `struct`/`enum`/`impl<T>` 与 `::<T>`、无捕获及局部标量捕获闭包、`Option<T>`/`Result<T, E>` + `?`、`if let`/`while let`、`struct`/`impl`/静态 `trait`、带载荷 `enum`、最多 8 参数调用与零 CRT 系统原语），并非对完整 `rustc` 及全部 `std` 的替代。完整语法能力与已知限制请参见 [语言支持、View-Mask 借用与诊断](docs/zh-CN/language-support.md)。

## 架构概览

Rux 在 `src/` 下划分为 9 个物理域，所有依赖边界均由 [`tests/axiom_guard_test.rs`](tests/axiom_guard_test.rs) 在测试期静态强制执行：

| 物理域 | 路径 | 职责边界 | 允许依赖 |
| :--- | :--- | :--- | :--- |
| `core` | `src/core/` | 16 B `PodExpr`/`PodStmt`、64 B 单缓存行 `FunctionSignature`、`AstTable`、无锁 `ConcurrentPodArena`、OS `mmap`、SHA-256 / FNV-1a | 无 |
| `syntax` | `src/syntax/` | 64-bit SWAR 词法、无环 5 层 DAG `.rs` 解析器、用户泛型单态化、闭包脱糖、编译期 `println!` 拆解 | `core` |
| `sema` | `src/sema/` | Polonius NLL `BitSet256` 借用检查、16 位 View-Mask 不动点推导、`match` 穷尽性、三点因果诊断与 `CodeFix` | `core` |
| `mir` | `src/mir/` | `u16` 三地址 MIR（`ir`、`lower`、`vec_str`）、叶函数内联、有界 CTFE、`RegBitSet` 动态 DCE、线性扫描分配、`MirVm` | `core` |
| `isa` | `src/isa/` | 对角隔离的 `x86_64`（Win64/SysV64）与 `aarch64`（AAPCS64 + `Arm64VerifierVm`）编码器与分支窥孔融合 | `core`, `mir` |
| `link` | `src/link/` | 静态重定位链接、精确 ICF 折叠、只读切片池、四大平台及 JIT 零 CRT 原生运行时合成 | `core`, `mir`, `isa` |
| `emit` | `src/emit/` | 对角隔离的 `pe`、`elf`、`macho` 容器发射器与宿主机 W^X `jit` 执行器 | `core`, `link` |
| `service` | `src/service/` | 并发 DAG 解析、基于 `interface_hash` 的增量数据库与 LRU 内存水位线治理、JSON-RPC 2.0 `LspServer` | `core`..`link` |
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
