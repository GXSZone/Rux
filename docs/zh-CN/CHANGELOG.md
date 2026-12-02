# 变更日志

[English](../../CHANGELOG.md) | [简体中文](CHANGELOG.md)

本文档记录 **Rux** 的所有重要变更。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本（Semantic Versioning）](https://semver.org/lang/zh-CN/)。在 `0.x` 早期演进阶段，公开库 API 与 CLI 输出格式可能随次版本调整。

## [未发布]

### 新增

- **零垃圾构建管线与定额自清洁缓存（`src/service/`、`src/main.rs`）**：
  - 严格落实零写盘边界：`rux check`、`rux run`、`rux test` 全程在内存与宿主机 W^X JIT 中完成，绝不生成 `.o`、`.rmeta`、`.pdb`、`.lib`、`.exp` 或临时测试可执行文件（未传 `--no-cache` 时仅允许只读 `mmap` 查找已存在的 `target/.ruxcache`）；`rux build` 仅输出唯一目标可执行文件，并在未传 `--no-cache` 时原子更新 `target/.ruxcache`。
  - 实现 `RUXCACH1` 单文件对齐缓存容器（64 B `RuxCacheHeader` + 112 B `CacheTocEntry` + 8 B 对齐 `.ruxast` + 紧凑小端 `ObjectCode`），默认总上限 **4 MiB**，支持 `--max-cache <size>`、`--no-cache`、自动孤儿条目 GC 与最旧代淘汰。
  - 新增工具链子命令：`rux test`（原生识别 `#[test]` 与 `#[cfg(test)] mod tests`，支持 `assert!`/`assert_eq!`/`assert_ne!`，纯内存 W^X JIT 执行并校验 RAII 零泄漏）、`rux cache`、`rux clean` 与 `rux bloat <path>`（按字节剖析函数、零 CRT 运行时桩、字符串池、容器头部占比，并对比 `rustc -O` 与 `cargo target/`）。
- **零膨胀语言能力扩展（`src/core/`、`src/syntax/`、`src/sema/`、`src/mir/`）**：
  - **单层循环融合迭代器**：支持 `.iter()`、`.copied()`、`.enumerate()`、`.map(...)`、`.filter(...)`、`.fold(...)`、`.sum()`、`.count()`、`.collect::<Vec<_>>()` 及 `for (k, v) in &map`，直接在前端/MIR 融合为紧凑原生循环，零适配器膨胀。
  - **二元组 `(A, B)`**：支持元组字面量、解构 `let (a, b) = ...;`、`.0`/`.1` 访问与多返回值。
  - **编译期零虚表 `format!(...)` 与字符串操作**：支持 `format!` 零虚表拼接、`trim()`、`starts_with()`、`parse::<i32>()`，以及统一 4 槽 `[ptr_lo, ptr_hi, len, cap]` `&str`/`&[u8]`/`String` 布局与 `cap == 0` 只读 `.rodata` 视图（`InitStaticStr`）。
  - **无符号整数与 `as` 强转**：新增 `u8`、`u16`、`u32`、`u64`、`usize`、`isize`（`BinaryOp::{UDiv, URem, ULt, ULe, UGt, UGe, UShr}`）、`0x`/`0b`/`0o` 字面量及截断/扩展 `as` 转换。
  - **用户结构体 `impl Drop for Struct` RAII**：将自定义析构接入 `DropScopeTracker`，支持与结构体/枚举/定长数组字段的递归确定性回收。
  - **POD 与 ABI 扩展**：新增 `ExprView::Block`（`PodExpr` tag 22，保持 `16 B`）与 `StmtView::PathFieldAssign`（`PodStmt` tag 14，保持 `16 B`），`MatchArm` 绑定上限提升至 **8** 个，支持泛型 `fn<T>` 单态化、通用定长数组 `[T; N]`、**16 参数** `MirInst::Call` ABI（超限触发 `E0401`）及通用非内联聚合 `sret` ABI（`src/mir/lower/sret.rs`）。
- **四平台零 CRT `std::fs` 与 CLI 参数支持（`src/mir/`、`src/isa/`、`src/link/`、`src/emit/`）**：
  - 在 Win64、Linux x86_64、Linux AArch64、macOS AArch64、Host JIT、`Arm64VerifierVm` 与 `MirVm` 全链路贯通 `SysIntrinsic::{FsReadAll, CliArgCount, CliArgAt, AssertFail}`，提供零 CRT `std::fs::read_to_string`、`std::fs::read` 与运行时命令行参数。
  - 新增 `MirVm::execute_audited`、`JitExecutor::execute_audited` 与 `Arm64VerifierVm::execute_with_report` 实时内存零泄漏审计。

### 变更

- **二进制体积压缩与优化器/链接器增强（`src/mir/opt.rs`、`src/link/`、`src/emit/pe.rs`）**：
  - Win64 PE 动态 IAT 裁剪：仅发射 `LinkedImage` 实际引用到的 `KERNEL32.dll` 导入函数槽位与名称字符串。
  - `StaticLinker::append_string_pool` 实现只读常量池降序后缀合并，并扩展支持重定位/字符串感知的同构代码折叠（ICF）。
  - `MirOptimizer` 新增冗余 `StackLoad` 消除、局部块 CSE 与规范化 vreg/label 重编号。
  - 三大样本 Win64 `.exe` 实测体积进一步压缩：`showcase.rs = 2,048 B`、`telemetry_engine = 5,120 B`（较 `6,144 B` 再降，比 `rustc -O` 小 **25.0 倍**）、`rpn_calc = 11,264 B`（较 `12,800 B` 再降，比 `rustc -O` 小 **11.5 倍**）。

## [0.1.0] - 2026-11-30

### 新增

- **MIT 公理化设计架构与自动化守卫套件（`tests/axiom_guard_test.rs`）**：
  - 建立九大严格分层物理域（`core`、`syntax`、`sema`、`mir`、`isa`、`link`、`emit`、`service`、`verify`），强制下三角依赖矩阵以及 ISA 后端（`x86_64` | `aarch64`）与容器发射器（`pe` | `elf` | `macho` | `jit`）对角正交隔离。
  - 静态断言 POD 密度（`PodExpr == 16 B`、`PodStmt == 16 B`、`Span == 8 B`、`FunctionSignature <= 64 B`，恰占一条 64 B 缓存行）、`sha256` 唯一事实源、可选 `deslop-please` 深模块审计与纯英文源码注释规范。
- **核心 POD 与内存基座（`src/core/`）**：
  - 实现 `#[repr(C)]` 16B `PodExpr` / `PodStmt` 封装池（`PodPool`）、带 64 位 `interface_hash` 的 `AstTable`、支持线程本地批处理（`SLAB_BATCH_SIZE = 64`）的无锁 `ConcurrentPodArena`、零反序列化只读 OS `mmap` 快照（`MmapAstView`，魔数 `RUXAST01`）、FNV-1a 64 位哈希与通过 NIST 标准向量校验的 SHA-256。
- **标准 Rust 前端（`src/syntax/`）**：
  - 实现 64-bit SWAR 零拷贝词法扫描器与无环 5 层 DAG 解析器（`items -> parser -> types -> state -> {generics, sugar, macros, lexer}`），直接接收标准 `.rs` 文件与 Cargo 工程目录（`Cargo.toml`、`src/main.rs`、`foo.rs`、`foo/mod.rs`、`use crate::mod::{...}`）。
  - 支持 `mod`、`use`、`pub`、`const`、`#[derive(Copy, Clone)]`、`struct` + `impl`（`Self`、`&self`、`&mut self`）及嵌套结构体字段读写（`p.second.x`）、用户泛型 `struct`/`enum`/`impl<T>` 单态化（含 `::<T>` turbofish 与嵌套 `>>` 分裂）、零开销闭包（无捕获与局部标量捕获 `__ClosureEnv_N` 脱糖）、轻量级静态 `trait` + `impl Trait for Struct`（含缺失方法检查 `E0046` 与 View-Mask 继承）、带载荷 `enum` + `match`（含多槽聚合表达式/语句 `if let` 与 `match` 返回值）、内置 `Option<T>` / `Result<T, E>`（`.copied()`/`.cloned()`/`.unwrap_or()`、`?` 早退、`if let`/`while let`）、泛型零 CRT 匿名页倍增 `Vec<T>`（`Vec<i32>`、`Vec<Struct>`、`Vec<Enum>`、`vec!`、`.push`/`.pop`/`.len`/`.clear`/`v[i]`/`for x in &v`）、零 CRT 匿名页倍增 `String`（`String::new`/`from`、`push_str`、`push`、`len`、`is_empty`、`clear`、`as_bytes()[i]`、`println!("{}", s)`）、零 CRT 开放寻址 `HashMap<K, V>`（`use std::collections::HashMap;`、`new`/`with_capacity`、`insert`、`get`、`.get(&k).copied()`、`Some(&v)`、`contains_key`、支持墓碑的 `remove`、`len`、`is_empty`、`clear`、`map[&k]` 及 `map[&k].field`，覆盖标量/`String`/`&str` 键与标量/结构体/`String` 值及跨页倍增 rehash）、`[i32; N]` 数组、`&[u8]` 字节切片与零开销子切片 `&bs[a..b]`、独立 `{ ... }` 块作用域、`for`/`while`/`loop`/`break`/`continue`、`as` 类型转换、短路逻辑、复合赋值与编译期零虚表 `print!` / `println!` 拆解。
- **语义分析与跨方法 View-Mask 借用检查（`src/sema/`）**：
  - 基于 `BitSet256` 的 Polonius NLL 所有权与字段级分离借用检查器，覆盖 `Vec::push`/`clear` 与 `HashMap::insert`/`remove`/`clear` 变更扩容期间持有活跃借用（元素引用/`HashMap::get`）的三点因果链 `E0502` 悬垂引用拦截、语句级匿名临时借用释放与 `.copied()`/`.cloned()` 值拷贝解耦。
  - 通过不动点传播计算每个 `impl` 方法的 16 位 `(self_read_mask: u16, self_write_mask: u16)` 并嵌入 64B `FunctionSignature`，支持在结构体前 16 个字段上精细判定无交集 `&self` / `&mut self` 并发借用。
  - 实现 `match` 穷尽性检查（`E0004`）、Damerau-Levenshtein 拼写纠错建议、三点因果链源码诊断渲染器与机器可应用 `CodeFix` 补丁。
- **MIR 降级、五级优化器与寄存器分配（`src/mir/`）**：
  - 模块化实现跨模块自包含 `MirFunction`（`mod.rs`、`ir.rs`、`fn_ctx.rs`、`lower.rs`、`vec_str.rs`、`hashmap.rs`、`agg_help.rs`），采用 **`u16`** 虚拟寄存器与栈槽索引（支持最多 8 参数跨寄存器/栈 ABI 传递）、多槽与动态资源 `MirVecOp`（`AllocZero`/`Free`/`PushSlots`/`GetSlots`/`SetSlots`、`PushByte`/`GetByte`/`PrintDynStr`）、零 CRT `HashMapBuilder`（Split-FNV 哈希、墓碑线性探查、倍增 rehash）、基于 `DropScopeTracker` 的确定性逆序 RAII 匿名页回收（覆盖作用域出口、`break`/`continue`/`return`/`?` 早退、同名覆写与内联共享单点出口清理）、内联调用栈双水位回退、语句级死临时寄存器回收、跨函数聚合重借与 `?` 早退降级；配合五级优化管线（叶函数内联、纯函数有界 CTFE、常量/拷贝/代数折叠与 2 的幂左移强度折减、跳转穿透、基于 `RegBitSet` 的动态 `u16` 逆向活跃性 DCE）、支持循环回边延伸的 Poletto-Sarkar 线性扫描寄存器分配与参考解释器 `MirVm`。
- **双架构后端、静态链接器与零 CRT 容器发射（`src/isa/`、`src/link/`、`src/emit/`）**：
  - 实现双 ABI `x86_64`（Win64 / SysV64）与 `aarch64`（AAPCS64）编码器，支持 5..8 参数原生栈传递、`disp8` 栈槽编码压缩、`push imm8; pop` 小常量紧缩、两遍短分支 `rel8` 收缩、共享函数尾合并及单次使用比较分支窥孔融合，附带支持 `mmap`/`munmap` 匿名页释放复用的内存级 `Arm64VerifierVm`。
  - 实现`-O2` 调用图可达函数消除、统一静态重定位链接器、精确同构代码折叠（ICF）、紧凑 32 位字节切片池以及四大平台 + JIT 零 CRT 原生运行时合成（`print_str`、`print_i32`、`fs_write`、`fs_size`、`fs_read_byte`、`os_alloc_page`、`vec_grow`、`vec_free` 对接 `VirtualFree`/`munmap`/Host JIT）。
  - 支持直接输出 Windows PE32+、Linux ELF64（`x86_64` / `aarch64`）、macOS ARM64 Mach-O 64（含 `LC_MAIN` 与 SHA-256 ad-hoc 签名）及支持实时页计数验证（`host_jit_live_alloc_count`）的宿主机 W^X 内存 JIT 执行器。
- **增量编译数据库与 LSP 工具链（`src/service/`、`src/main.rs`）**：
  - 实现多线程 DAG 并发解析、基于 `interface_hash` 的跨模块 Salsa Early Cutoff、LRU 内存预算水位线治理以及零依赖 JSON-RPC 2.0 `LspServer`（支持 `publishDiagnostics`、含字段名解码的 View-Mask `hover`、`definition`、`codeAction`）。
  - 提供七大正交 CLI 子命令：`run`、`build`、`check`、`inspect`、`fuzz`、`lsp` 与 `bench`。
- **差分验证体系、标杆工程与四平台 CI / Release（`src/verify/`、`tests/`、`samples/`、`.github/workflows/`）**：
  - 实现基于 SplitMix64 的确定性四路差分模糊测试（`MirVm(O0) == MirVm(O2) == Arm64VerifierVm(O2) == HostJit(O2)`）、官方 `rustc -O` 独立 `.exe` 真机黄金对拍测试（23 项自动化测试，含旗舰工程 `samples/telemetry_engine`、循环 RAII 零泄漏压测 `test_12` 与 `HashMap` 全功能对拍 `test_13`）、四平台 CI（`.github/workflows/ci.yml` 含 `telemetry_engine`）与 `v*` 标签自动化发布流水线（`.github/workflows/release.yml`）。
- **标准开源与中英文双语技术文档**：
  - 建立完整的中英文开源治理文档、GitHub 社区协作模板，以及 `docs/en/` 与 `docs/zh-CN/` 下的成套技术文档体系。
