# Rux 项目技术文档总览

[English](../en/index.md) | [简体中文](index.md)

欢迎阅读 **Rux** 技术文档。Rux 是一个零第三方依赖、面向系统级标准 Rust（`.rs`）子集的自研原生编译器。本套文档的所有设计说明、接口清单与限制边界均严格对照 `src/`、`tests/` 与 `samples/` 源码核实编写。

## 技术专题目录

| 文档 | 目标读者 | 核心内容 |
| :--- | :--- | :--- |
| [架构设计与 MIT 公理化设计](architecture.md) | 编译器贡献者、系统架构师 | 九大物理域设计矩阵 `[A]`、ISA 与发射器对角隔离、16 B POD / 64 B 单缓存行 `FunctionSignature` 布局、无锁 Slab Arena、`.ruxast` OS `mmap` 格式与自动化架构守卫 |
| [语言支持、View-Mask 借用与诊断](language-support.md) | 评估或使用 Rux 的 Rust 开发者 | 精确支持的 Rust 语法与类型子集（有符号/无符号标量、二元组、单层循环融合迭代器、支持 RAII 回收的 `Vec<T>`/`String`/`HashMap<K, V>` 与用户 `impl Drop`、用户泛型 `struct`/`enum`/`impl<T>`/`fn<T>`、闭包、`format!`、`trim`/`starts_with`/`parse::<i32>()`、`Option`/`Result` + `?`、静态 `trait`、`#[test]` + `assert*!`、四平台 `std::fs::read*` 与 CLI 参数）、16 位跨方法 View-Mask 字段借用算法、诊断错误码（`E0001`–`E0609`）及与官方 `rustc` 的差异 |
| [编译管线深度指南](compiler-pipeline.md) | 编译器工程师 | 全链路编译阶段：64-bit SWAR 词法、无环 DAG 前端与泛型/迭代器/闭包、Polonius `BitSet256` NLL、`u16` MIR（`MirVecOp`、`HashMapBuilder`、`DropScopeTracker`、`SysIntrinsic`）与优化管线（`StackLoad` 消除、局部 CSE、规范化重编号、`RegBitSet` DCE）、16 参数与 `sret` ABI、线性扫描分配、x86_64/AArch64 分支融合、可达函数 GC/ICF/后缀合并只读池/四大平台零 CRT 运行时与动态 IAT PE/ELF/Mach-O/JIT 发射 |
| [CLI、增量数据库与 LSP 工具链](cli-and-tooling.md) | 终端用户、编辑器集成者、库调用方 | 完整 CLI 子命令参考（`run`、`build`、`check`、`test`、`cache`、`clean`、`bloat`、`inspect`、`fuzz`、`lsp`、`bench`）、零垃圾写盘边界、`target/.ruxcache`（`RUXCACH1` 4 MiB 配额 + `--max-cache` / `--no-cache` + 孤儿 GC）、Cargo 工程入口解析规则、`IncrementalDatabase`、JSON-RPC 2.0 LSP 协议方法与库 API 入口 |
| [验证体系与可复现基准测试](verification-and-benchmarks.md) | 维护者、质量工程师 | 自动化测试矩阵（架构守卫、RAII 零泄漏、`HashMap`、M2-B 无符号/`fs`/`assert` 与 M3 零写盘/缓存/工具链 E2E）、SplitMix64 四路差分模糊测试、`Arm64VerifierVm`、第五路官方 `rustc -O` 黄金对拍以及 `showcase`（`2,048 B`）、`telemetry_engine`（`5,120 B`）与 `rpn_calc`（`11,264 B`）实测基准数据 |

## 开源治理与社区标准文档

- [项目总览（README）](../../README.zh-CN.md)
- [贡献指南](CONTRIBUTING.md)
- [行为准则](CODE_OF_CONDUCT.md)
- [安全政策](SECURITY.md)
- [变更日志](CHANGELOG.md)
- [开源许可说明（MIT OR Apache-2.0）](LICENSE.md)

## 推荐阅读路径

- **首次使用**：[README](../../README.zh-CN.md) → [语言支持](language-support.md) → [CLI 与工具链](cli-and-tooling.md)。
- **参与开发与贡献**：[架构设计](architecture.md) → [编译管线](compiler-pipeline.md) → [验证体系与基准](verification-and-benchmarks.md) → [贡献指南](CONTRIBUTING.md)。
- **编辑器 / 工具链集成**：重点阅读 [CLI 与工具链](cli-and-tooling.md) 以及 [语言支持与诊断](language-support.md) 中的诊断与 `CodeFix` 模型。
