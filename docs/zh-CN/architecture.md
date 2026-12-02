# 架构设计与 MIT 公理化设计

[English](../en/architecture.md) | [简体中文](architecture.md)

Rux 的整体代码组织建立在两套可量化、可静态验证的软件工程原则之上，并由 `cargo test` 在每次测试时自动执行机器守卫：

1. **MIT 公理化设计（Axiomatic Design，Nam P. Suh）**：
   - **公理一（独立公理 Independence Axiom）**：维持功能需求（$FR$）之间的独立性，使设计矩阵 $[A]$ 严格呈下三角（解耦单向管线），并在多后端分支上形成严格对角子矩阵（完全无耦合正交组件）。
   - **公理二（信息公理 Information Axiom）**：最小化总信息量 $I = \sum \log_2(1/p_i)$，消除重复数据表示、序列化翻译胶水、冗余急切计算与外部依赖膨胀。
2. **深模块原则（Deep Modules，John Ousterhout）**：
   - 每个物理域暴露极窄、内聚的语义契约，将底层数组布局、操作系统句柄、位级指令编码与有状态算法完全隐藏在模块边界之内；当本机安装 `deslop-please` 时由测试自动审计并要求零警告。

---

## 1. 功能需求与九大物理域映射

Rux 在 `src/` 目录下划分为 9 个物理域：

| 编号 | 功能需求（$FR_i$） | 物理域模块（$DP_i$） | 允许依赖的下层域 | 严禁依赖 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | 16 B `#[repr(C)]` `PodExpr`/`PodStmt`、64 B 单缓存行 `FunctionSignature`、`AstTable::interface_hash()`、无锁 `ConcurrentPodArena`、只读 OS `mmap`、SHA-256 与 FNV-1a | `crate::core` | 无（纯叶子基座） | 所有上层域 |
| **2** | 64-bit SWAR 零拷贝词法扫描与标准 `.rs` 无环 DAG 解析（含泛型单态化、单层融合迭代器、闭包与 `format!`/`println!` 拆解） | `crate::syntax` | `core` | `sema`、`mir`、`isa`、`link`、`emit`、`service`、`verify` |
| **3** | Polonius NLL `BitSet256` 字段级分离借用检查、16 位跨方法 View-Mask 推导、`match` 穷尽性、三点因果诊断与 `CodeFix` | `crate::sema` | `core` | `syntax`、`mir`、`isa`、`link`、`emit`、`service`、`verify` |
| **4** | 跨模块 `u16` 三地址 MIR 降级（`ir`、`lower`、`opt`、`regalloc`、`vm`）、`StackLoad`/局部 CSE 消除、`DropScopeTracker`（含 `impl Drop`）、`SysIntrinsic`、`MirVm::execute_audited` | `crate::mir` | `core` | `syntax`、`sema`、`isa`、`link`、`emit`、`service`、`verify` |
| **5** | 纯函数指令集编码器（`x86_64` \| `aarch64` 对角隔离、16 参数 ABI）与内存级 `Arm64VerifierVm` | `crate::isa` | `core`、`mir` | `syntax`、`sema`、`link`、`emit`、`service`、`verify`（且双架构严禁互引） |
| **6** | 统一静态重定位、多模块增量对象链接、扩展 ICF 折叠、后缀合并只读字符串池、`ImageLayoutStats` 与四平台零 CRT 原生运行时合成 | `crate::link` | `core`、`mir`、`isa` | `syntax`、`sema`、`emit`、`service`、`verify` |
| **7a** | 动态 Win64 IAT 裁剪、独立可执行文件容器封装（`pe` \| `elf` \| `macho`）与宿主机 W^X `jit`（`execute_audited`）（四子模块对角隔离） | `crate::emit` | `core`、`link` | `syntax`、`sema`、`mir`、`isa`、`service`、`verify`（且四发射器严禁互引） |
| **7b** | 多线程 DAG 并发解析、基于 `interface_hash` 的跨模块 Early Cutoff 增量数据库、`target/.ruxcache`（`RUXCACH1` 4 MiB 配额与孤儿 GC）、LRU 水位线治理与 JSON-RPC 2.0 `LspServer` | `crate::service` | `core`、`syntax`、`sema`、`mir`、`isa`、`link` | `emit`、`verify` |
| **8** | 基于 SplitMix64 的确定性四路差分模糊测试引擎（`DifferentialFuzzer`） | `crate::verify` | `core`、`syntax`、`sema`、`mir`、`isa`、`link`、`emit` | `service` |

---

## 2. 设计矩阵 $[A]$

$$
\begin{Bmatrix} FR_1 \\ FR_2 \\ FR_3 \\ FR_4 \\ FR_5 \\ FR_6 \\ FR_{7a} \\ FR_{7b} \\ FR_8 \end{Bmatrix}
=
\begin{bmatrix}
X & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
X & X & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
X & 0 & X & 0 & 0 & 0 & 0 & 0 & 0 \\
X & 0 & 0 & X & 0 & 0 & 0 & 0 & 0 \\
X & 0 & 0 & X & \mathbf{D_{isa}} & 0 & 0 & 0 & 0 \\
X & 0 & 0 & X & X & X & 0 & 0 & 0 \\
X & 0 & 0 & 0 & 0 & X & \mathbf{D_{emit}} & 0 & 0 \\
X & X & X & X & X & X & 0 & X & 0 \\
X & X & X & X & X & X & X & 0 & X
\end{bmatrix}
\begin{Bmatrix} DP_1\ \text{core} \\ DP_2\ \text{syntax} \\ DP_3\ \text{sema} \\ DP_4\ \text{mir} \\ DP_5\ \text{isa} \\ DP_6\ \text{link} \\ DP_{7a}\ \text{emit} \\ DP_{7b}\ \text{service} \\ DP_8\ \text{verify} \end{Bmatrix}
$$

其中：
- $\mathbf{D_{isa}} = \text{diag}(\text{x86\_64}, \text{aarch64})$：新增或修改任一指令集后端均不会波及同级 ISA 编码器。
- $\mathbf{D_{emit}} = \text{diag}(\text{pe}, \text{elf}, \text{macho}, \text{jit})$：每个容器发射器仅消费 `link` 产出的已完成重定位的 `LinkedImage`，对 AST、MIR、ISA 编码及其他发射器完全无感知。
- `syntax`、`sema` 与 `mir` 彼此正交，仅通过 `core::pod_ast::AstTable` 契约交互。

```mermaid
flowchart TD
    core["DP1: core\n(16B POD、64B 签名、Arena、mmap、Hash)"]
    syntax["DP2: syntax\n(SWAR 词法、.rs 解析器)"]
    sema["DP3: sema\n(Polonius NLL、View-Mask、诊断渲染)"]
    mir["DP4: mir\n(降级、CTFE/内联、优化、寄存器分配、MirVm)"]
    isa["DP5: isa\ndiag(x86_64 | aarch64)"]
    link["DP6: link\n(静态重定位、ICF、零 CRT 运行时)"]
    emit["DP7a: emit\ndiag(pe | elf | macho | jit)"]
    service["DP7b: service\n(增量数据库、内存水位线、LSP)"]
    verify["DP8: verify\n(四路差分模糊测试)"]

    core --> syntax
    core --> sema
    core --> mir
    core --> isa
    mir --> isa
    core --> link
    mir --> link
    isa --> link
    core --> emit
    link --> emit
    syntax --> service
    sema --> service
    link --> service
    syntax --> verify
    sema --> verify
    emit --> verify
```

---

## 3. 核心内存布局与零反序列化同构

### 3.1 固定尺寸 `#[repr(C)]` POD 节点（`src/core/pod_ast.rs`）

所有 AST 表达式与语句节点均以连续的 SoA（Structure-of-Arrays）向量封装在 `PodPool` 内部，外部仅通过无损逻辑视图（`ExprView`、`StmtView`）访问：

| 数据类型 | 精确尺寸 | 内存表示 | 职责 |
| :--- | :---: | :--- | :--- |
| `Span` | `8 B` | `{ start: u32, end: u32 }` | 并行数组存储的源码字节区间 |
| `PodExpr` | `16 B` | `{ tag: u8, sub: u8, aux: u16, a: u32, b: u32, c: u32 }` | 零填充编码全部 `ExprView` 变体（含 `SubSlice`、`Try` 与 tag 22 `Block`） |
| `PodStmt` | `16 B` | `{ tag: u8, flags: u8, aux: u16, a: u32, b: u32, c: u32 }` | 编码全部 `StmtView` 变体（含 tag 14 `PathFieldAssign`；`if`/`else` 分支语句连续存放） |
| `FunctionSignature` | `64 B` | `#[repr(C)]` 摘要（恰占 1 条 64 B CPU 缓存行） | 常驻模块摘要，内嵌 `name_hash`、`semantic_hash`、`return_ty`、`param_types: [u32; 4]`、节点计数、源码区间、`extra_param_digest: u32`、`self_read_mask: u16`、`self_write_mask: u16`、`param_count: u8`、`is_generic: u8`、`_reserved: u16` |

`AstTable` 承载模块级声明契约（`imports`、`consts`、`structs`、`enums`、`traits`、`trait_impls`、`functions`、`symbols` 与 `pod: PodPool`），并提供：
- **`AstTable::interface_hash()`**：对导出函数签名、结构体/枚举布局以及方法的 `(self_read_mask, self_write_mask)` 计算 64 位 FNV-1a 摘要，刻意排除函数体实现；当上游仅修改函数体而不改契约时，下游模块零重编直接复用既有目标代码并重新链接。

### 3.2 零反序列化只读 OS `mmap` 快照格式（`.ruxast`）

`PodPool` 导出的二进制快照以 48 字节对齐的 `PodAstHeader` 开头（魔数 `RUXAST01`），其后直接顺序排布 `PodExpr`、`PodStmt` 与 `Span` 原始字节数组。`MmapAstView`（`src/core/mmap.rs`）在 Windows 上通过 `CreateFileMappingW`/`MapViewOfFile`、在 Unix 上通过 `mmap(PROT_READ, MAP_PRIVATE)` 将文件只读映射进地址空间，实现零拷贝、零解析的 $O(1)$ 随机节点读取。

### 3.3 无锁并发 POD Arena（`src/core/slab_arena.rs`）

`ConcurrentPodArena` 用于高并发无锁 AST 节点分配：
- 固定分片几何结构：每个 64 字节对齐的 `PodChunk` 容纳 `CHUNK_SIZE = 4096` 个节点，最大 `MAX_CHUNKS = 1024`（总容量 4,194,304 节点）。
- 64 字节缓存行对齐的原子游标 `CacheAlignedAtomicU32` 通过 `ThreadLocalSlab` 以 `SLAB_BATCH_SIZE = 64` 批量申领，显著降低多核原子争用。
- 严格单向阶段隔离：`ArenaPhase::WritePhase` → `seal_for_reading()` → `ArenaPhase::ReadPhase`。

### 3.4 单寄存器 32 位紧凑字节切片句柄（`&[u8]`）

只读字节切片在 MIR 与机器码层编码为单个 32 位整型句柄：

$$\text{handle} = (\text{rodata\_offset\_u16} \ll 16)\ |\ (\text{byte\_len} \ \&\ \text{0xFFFF})$$

- 避免在 32 位虚拟寄存器与溢出栈槽中扩张胖指针。
- `SliceLen` 退化为单条掩码指令（x86_64 上为 `and eax, 0xFFFF`，AArch64 上为 `uxth`）。
- `SliceLoadByte` 仅需一次无符号比较（`cmp idx, len`）即可同时拦截负数与上界越界，在 `MirVm`、宿主机 `HostJit` 与 `Arm64VerifierVm` 上保持 100% 位级同构。

---

## 4. 自动化架构守卫门禁

[`tests/axiom_guard_test.rs`](../../tests/axiom_guard_test.rs) 在每次运行 `cargo test` 时强制验证四条结构不变量：

1. **`test_axiom_1_independence_lower_triangular_and_diagonal_matrix`**：静态扫描全库 `src/**/*.rs`（剥离 `//` 注释），解析所有 `crate::<domain>` 依赖边，拦截任何越层、循环导入以及 `isa`/`emit` 同级后端之间的相互引用。
2. **`test_axiom_2_minimal_information_pod_density_and_ssot`**：静态断言 `PodExpr == 16 B`、`PodStmt == 16 B`、`Span == 8 B`、`FunctionSignature <= 64 B`，断言 `pub fn sha256(` 仅存在于 `src/core/hash.rs` 一处，并禁止遗留双轨符号（`FlatExprRecord`、`emit_llvm_ir`）。
3. **`test_axiom_3_deep_modules_and_deslop_please_zero_warnings`**：禁止仓库根目录存在任何 `*deslop*` 豁免文件；若本机已安装 `deslop-please`，则自动执行并强制要求退出码为 `0`。
4. **`test_axiom_4_english_only_code_comments`**：扫描 `src/`、`tests/`、`samples/` 下全部 `.rs` 源码以确保注释与诊断信息 100% 为纯英文。
