# 架构概览

Rux 遵循严格的 MIT 公理化设计（Axiomatic Design）边界，在 [Cargo.toml](../../Cargo.toml) 中保持零外部依赖，并强制约束目录条目（每个非 `target/` 目录 `<= 15` 项）与模块体积（每个 `.rs` 文件 `<= 1,100` 行），相关不变量由 `axiom_guard_test` 持续校验。

## 源码顶层模块（`src/`）

| 模块 | 核心职责 |
| --- | --- |
| `src/core/` | POD AST 内存池（`PodExpr`、`PodStmt`、`AstTable`）、`AstColdMeta` 稀疏冷元数据、`SlabArena`、零反序列化 `mmap` `.ruxast` / `.rmeta` 编解码、C ABI 分类（`c_abi.rs`）及源码/调试行号表（`debug_info/`）。 |
| `src/syntax/` | 零拷贝词法器、递归下降解析器、卫生宏展开（`macro_exp/`）、动态 `proc-macro` 桥接（`proc_bridge.rs`、`proc_dylib.rs`）、外部 `.rlib` 加载（`extern_crate/`），以及闭包/`async`/Trait/单态化降级（`ty/`）。 |
| `src/sema/` | 类型检查、NLL 借用检查与字段级拆分借用 `view_mask` 分析、Trait 求解与一致性/GAT/HRTB（`trait_sys/`）、`#[repr]`/`unsafe`/原子操作检查、JSON 诊断与 lint 策略（`diag/`）。 |
| `src/mir/` | 聚合/借用/左值 MIR 降级（`lower/`）、SSA 构建与 GVN/SCCP/LICM/IVSR/BCE/循环向量化/CTFE/内联（`opt/`）、活跃区间寄存器分配（`regalloc/`）、零 CRT 运行时桩（`rt/`），以及标量/浮点/SIMD 确定性 MIR 虚拟机（`vm/`）。 |
| `src/isa/` | 原生指令编码器、调用约定（`Win64`、`SysV64`、`AAPCS64`）、浮点、SIMD、原子操作、内联汇编及确定性 ISA 指令验证器（`x86_64/`、`aarch64/`）。 |
| `src/emit/` | 无需外部链接器的独立可执行容器发射器：Win64 PE + CodeView/PDB（`pe/`）、ELF + DWARF（`elf/`）、Mach-O + dSYM DWARF（`macho/`），以及进程内 Host JIT（`jit/`）。 |
| `src/link/` | 静态链接器、同代码折叠（ICF）、死函数/段消除（GC）与零膨胀容器布局。 |
| `src/service/` | 增量查询数据库、内存水位治理、缓存管理、内建 JSON 解析/序列化、`.rmeta`/`.rlib` 持久化及 LSP 语言服务（`lsp.rs`、`lsp_type.rs`）。 |
| `src/cli/` | 用户 CLI（`commands.rs`、`project.rs`、`bloat_bench.rs`）、Cargo `RUSTC` 兼容层（`rustc_compat.rs`、`rustc_args.rs`）、`rux test` 与 Cargo 测试驱动（`rustc_test_runner.rs`）及过程宏支持（`proc_macro_support.rs`）。 |
| `src/verify/` | 确定性 6 路差分模糊测试引擎（`DifferentialFuzzer`）与多后端 Oracle 一致性校验。 |

## 核心设计与零膨胀原则

1. **热 POD 紧凑 + 冷元数据惰性存储**：`PodExpr`（`16 B`）、`PodStmt`（`16 B`）、`Span`（`8 B`）与 `FunctionSignature`（`64 B`）保证热路径缓存局部性；`#[test]`、`#[ignore]`、`#[should_panic]`、扩展模式匹配及元组元数据稀疏存放于 `AstColdMeta`，确保非测试与非调试构建零额外开销。
2. **按需链接（Pay-Only-For-What-You-Use）**：容器头、零 CRT 运行时桩和 `std` 能力分片（集合、`fs`/`io`、线程同步、网络等）仅在实际引用时链接，使 `samples/showcase.rs` 仅占 `2048 B`（Win64 PE）/ `825 B`（Linux x86_64 ELF）/ `897 B`（Linux AArch64 ELF）。
3. **零反序列化 `.ruxast` / `.rmeta` 持久化**：编译产物通过 OS `mmap` 直接映射实现 O(1) 增量查询与亚毫秒级水位淘汰。
