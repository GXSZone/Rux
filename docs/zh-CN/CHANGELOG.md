# 变更日志

[English](../../CHANGELOG.md) | [简体中文](CHANGELOG.md)

本文档记录 **Rux** 的所有重要变更。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本（Semantic Versioning）](https://semver.org/lang/zh-CN/)。在 `0.x` 早期演进阶段，公开库 API 与 CLI 输出格式可能随次版本调整。

## [0.1.0] - 2026-11-30

### 新增

- **MIT 公理化设计架构与自动化守卫套件（`tests/axiom_guard_test.rs`）**：
  - 建立九大严格分层物理域（`core`、`syntax`、`sema`、`mir`、`isa`、`link`、`emit`、`service`、`verify`），强制下三角依赖矩阵以及 ISA 后端（`x86_64` | `aarch64`）与容器发射器（`pe` | `elf` | `macho` | `jit`）对角正交隔离。
  - 静态断言 POD 密度（`PodExpr == 16 B`、`PodStmt == 16 B`、`Span == 8 B`、`FunctionSignature == 56 B`）、`sha256` 唯一事实源、可选 `deslop-please` 深模块审计与纯英文源码注释规范。
- **核心 POD 与内存基座（`src/core/`）**：
  - 实现 `#[repr(C)]` 16B `PodExpr` / `PodStmt` 封装池（`PodPool`）、带 64 位 `interface_hash` 的 `AstTable`、支持线程本地批处理（`SLAB_BATCH_SIZE = 64`）的无锁 `ConcurrentPodArena`、零反序列化只读 OS `mmap` 快照（`MmapAstView`，魔数 `RUXAST01`）、FNV-1a 64 位哈希与通过 NIST 标准向量校验的 SHA-256。
- **标准 Rust 前端（`src/syntax/`）**：
  - 实现 64-bit SWAR 零拷贝词法扫描器与递归下降 / Pratt 解析器，直接接收标准 `.rs` 文件与 Cargo 工程目录（`Cargo.toml`、`src/main.rs`、`foo.rs`、`foo/mod.rs`）。
  - 支持 `mod`、`use`、`pub`、`const`、`#[derive(Copy, Clone)]`、`struct` + `impl`（`Self`、`&self`、`&mut self`）、轻量级静态 `trait` + `impl Trait for Struct`（含缺失方法检查 `E0046` 与 View-Mask 继承）、带载荷 `enum` + `match`、内置 `Option<T>` / `Result<T, E>`（组合子、`?` 早退、`if let`/`while let`）、零 CRT 匿名页倍增 `Vec<i32>`（`vec!`、`.push`/`.pop`/`.len`/`.clear`/`v[i]`/`for x in &v`）、`[i32; N]` 数组、`&[u8]` 字节切片与零开销子切片 `&bs[a..b]`、`for`/`while`/`loop`/`break`/`continue`、`as` 类型转换、短路逻辑、复合赋值与编译期零虚表 `print!` / `println!` 拆解。
- **语义分析与跨方法 View-Mask 借用检查（`src/sema/`）**：
  - 基于 `BitSet256` 的 Polonius NLL 所有权与字段级分离借用检查器，覆盖 `Vec::push`/`clear` 扩容与活跃元素引用的三点因果链 `E0502` 悬垂引用拦截与语句级匿名临时借用释放。
  - 通过不动点传播计算每个 `impl` 方法的 `(self_read_mask, self_write_mask)` 并嵌入 56B `FunctionSignature`，允许持有 `&mut obj.field` 期间安全调用字段无交集的 `&self` / `&mut self` 方法。
  - 实现 `match` 穷尽性检查（`E0004`）、Damerau-Levenshtein 拼写纠错建议、三点因果链源码诊断渲染器与机器可应用 `CodeFix` 补丁。
- **MIR 降级、五级优化器与寄存器分配（`src/mir/`）**：
  - 实现跨模块自包含 `MirFunction`（18 条核心指令，含 `MirVecOp`、内联调用栈双水位回退、语句级死临时寄存器回收、跨函数聚合重借与 `?` 早退降级）、五级优化管线（叶函数内联、纯函数有界 CTFE、常量/拷贝/代数折叠与 2 的幂左移强度折减、跳转穿透、256 寄存器逆向活跃性 DCE）、支持循环回边延伸的 Poletto-Sarkar 线性扫描寄存器分配与参考解释器 `MirVm`。
- **双架构后端、静态链接器与零 CRT 容器发射（`src/isa/`、`src/link/`、`src/emit/`）**：
  - 实现双 ABI `x86_64`（Win64 / SysV64）与 `aarch64`（AAPCS64）编码器及单次使用比较分支窥孔融合，附带支持多页匿名堆增长的内存级 `Arm64VerifierVm`。
  - 实现`-O2` 调用图可达函数消除、统一静态重定位链接器、精确同构代码折叠（ICF）、紧凑 32 位字节切片池以及四大平台 + JIT 零 CRT 原生运行时合成（`print_str`、`print_i32`、`fs_write`、`fs_size`、`fs_read_byte`、`os_alloc_page`、`vec_grow`）。
  - 支持直接输出 Windows PE32+、Linux ELF64（`x86_64` / `aarch64`）、macOS ARM64 Mach-O 64（含 `LC_MAIN` 与 SHA-256 ad-hoc 签名）及宿主机 W^X 内存 JIT 执行器。
- **增量编译数据库与 LSP 工具链（`src/service/`、`src/main.rs`）**：
  - 实现多线程 DAG 并发解析、基于 `interface_hash` 的跨模块 Salsa Early Cutoff、LRU 内存预算水位线治理以及零依赖 JSON-RPC 2.0 `LspServer`（支持 `publishDiagnostics`、`hover`、`definition`、`codeAction`）。
  - 提供七大正交 CLI 子命令：`run`、`build`、`check`、`inspect`、`fuzz`、`lsp` 与 `bench`。
- **差分验证体系（`src/verify/`、`tests/`）**：
  - 实现基于 SplitMix64 的确定性四路差分模糊测试（`MirVm(O0) == MirVm(O2) == Arm64VerifierVm(O2) == HostJit(O2)`）以及官方 `rustc -O` 独立 `.exe` 真机黄金对拍测试。
- **标准开源与中英文双语技术文档**：
  - 建立完整的中英文开源治理文档、GitHub 社区协作模板，以及 `docs/en/` 与 `docs/zh-CN/` 下的成套技术文档体系。
