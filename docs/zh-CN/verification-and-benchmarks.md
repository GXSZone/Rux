# 验证体系与可复现基准测试

[English](../en/verification-and-benchmarks.md) | [简体中文](verification-and-benchmarks.md)

Rux 将语义正确性与架构公理约束落实为可执行测试契约，而非依赖人工审查约定。

---

## 1. 自动化测试矩阵

运行 `cargo test` 将在四个测试目标中执行 **23 项自动化测试**：

### 1.1 单元测试（`src/lib.rs` — `verify::tests`，2 项）

- `generator_is_deterministic_and_passes_frontend_verification`：验证给定 `(seed, case_idx)` 下 SplitMix64 生成的程序完全确定且通过前端词法、解析与 Polonius NLL 检查。
- `four_way_differential_suite_converges_across_all_profiles`：跨全部 4 类模糊测试画像执行四路差分收敛验证。

### 1.2 架构公理守卫套件（`tests/axiom_guard_test.rs`，4 项）

- `test_axiom_1_independence_lower_triangular_and_diagonal_matrix`：静态强制九大域下三角矩阵以及 `isa`/`emit` 对角正交隔离。
- `test_axiom_2_minimal_information_pod_density_and_ssot`：断言 `PodExpr == 16 B`、`PodStmt == 16 B`、`Span == 8 B`、`FunctionSignature <= 64 B`、`pub fn sha256` 唯一事实源，并禁止遗留双轨符号。
- `test_axiom_3_deep_modules_and_deslop_please_zero_warnings`：禁止仓库根目录出现 `*deslop*` 豁免文件，并在安装 `deslop-please` 时强制零警告通过。
- `test_axiom_4_english_only_code_comments`：校验 `src/`、`tests/`、`samples/` 全部源码注释与诊断为纯英文。

### 1.3 核心与管线集成测试（`tests/e2e_v1_test.rs`，4 项）

- `test_pod_ast_zero_serde_os_mmap_and_lock_free_slab`
- `test_polonius_nll_split_field_borrows_and_violation_detection`
- `test_icf_folding_and_nist_sha256_vector`
- `test_full_pipeline_4_targets_native_exe_stdout_jit_arm64_and_lsp`

### 1.4 系统级与 `rustc` 黄金对拍测试（`tests/e2e_v2_systems_test.rs`，13 项）

- `test_1_four_way_differential_fuzzing_engine`
- `test_2_algebraic_enums_exhaustive_match_and_self_hosting_lexer`
- `test_3_multi_module_dag_parallel_parse_cross_module_cutoff_and_lsp`
- `test_4_zero_libc_native_os_syscalls_and_dynamic_cli_args`
- `test_5_causal_diagnostics_lsp_quickfix_and_super_optimizer`
- `test_6_rustc_drop_in_compatibility_and_view_borrow_superiority`：同时调用本机官方 `rustc -O` 与 `rux --opt` 编译标准 `.rs` 示例与随机生成程序，断言标准输出逐字节一致、体积大幅缩小，并验证 `samples/view_borrow_killer.rs` 在 `rustc` 下报 `E0502`/`E0499` 而在 `rux` 下安全编译执行通过。
- `test_7_vec_heap_option_result_try_traits_and_cargo_rpn_showcase`：验证 2,500 元素跨 3 次操作系统匿名页倍增（256 -> 512 -> 1024 -> 2048 -> 4096）动态 `Vec<i32>` 堆的五路等价与 `rustc -O` 真机对拍，验证 `Vec::push` 扩容失效 Polonius `E0502`、缺失 `trait` 方法 `E0046`，以及多模块 Cargo 工程 `samples/rpn_calc`（`Vec<i32>` + 子切片 + `Option`/`Result` + `?` + `trait`）在 `rux --opt`（`12,800 B`）与官方 `rustc -O`（`129,024 B`）下的逐字节黄金输出对拍。
- `test_8_high_vreg_u16_and_8_param_abi_parity`：验证超出 256 虚拟寄存器上限的 `u16` 大规模 MIR 与 8 参数寄存器/栈联合调用约定在 `MirVm`、`HostJit`、`Arm64VerifierVm` 及官方 `rustc -O` 下的一致性。
- `test_9_generic_vec_struct_and_zero_crt_string_parity`：验证多槽 `Vec<Struct>` / `Vec<Enum>` 存储（`PushSlots`/`GetSlots`/`SetSlots` 与泛型 `pop()`）及零 CRT 匿名页倍增 `String`（`String::from`、`push_str`、`push`、`as_bytes`、`println!("{}", s)`）与 `rustc -O` 逐字节对拍。
- `test_10_user_generics_monomorphization_and_closures_parity`：验证用户泛型 `struct`/`enum`/`impl<T>` 单态化（`Box<T>`、`Pair<A, B>`、`Outcome<T>`）、`::<T>` turbofish、多层嵌套字段（`p.second.x`）与零开销局部标量捕获闭包与 `rustc -O` 黄金对拍。
- `test_11_telemetry_engine_full_stack_golden_parity`：对全栈多模块 Cargo 工程 [`samples/telemetry_engine`](../../samples/telemetry_engine/Cargo.toml)（`crate::codec::{...}`、泛型、闭包、`Vec<PacketRecord>`、零 CRT `String`、`Option`/`Result` + `?`、静态 `trait` 与 16 位 View-Mask 分离借用）执行六路全链路验证，包括 `rux build --opt`（`6,144 B`）与 `rustc -O`（`128,000 B`）真机对拍。
- `test_12_raii_drop_loop_reclamation_and_zero_leak`：执行 1,000 次循环创建 6,000+ 次匿名页局部 `Vec<i32>`、`String` 与 `HashMap`，覆盖独立 `{ ... }` 块作用域、`continue`、`break`、`?` 早退、`return` 所有权移出及同名覆写；断言产生 `MirVecOp::Free`、JIT 执行后活跃匿名分配 `host_jit_live_alloc_count() < 32`（零页泄漏）、`Arm64VerifierVm` 页复用稳定且与 `rustc -O` 逐字节一致。
- `test_13_zero_crt_hashmap_all_types_and_borrow_checks`：验证活跃 `HashMap::get(&k)` 借用期间调用 `insert` 触发 Polonius `E0502`，并完整对拍 `with_capacity`、`insert` 返回旧值、`get(&k).copied()`、`Some(&v)`、`contains_key`、`remove` 墓碑不断链、600+ 条目跨页 rehash、`HashMap<i32, Struct>`（含 `items[&1].score` 与 `if let Some(it) = ...`）、`HashMap<String, i32>` 与 `clear()` 的六方 `rustc -O` 逐字节等价。

---

## 2. 五路等价验证模型

Rux 通过 **4 套内置执行基座**（`src/verify/mod.rs`）与 **第 5 路外部官方编译器真机预言机**（`tests/e2e_v2_systems_test.rs`）交叉验证语义一致性：

$$\text{MirVm}(O0) \equiv \text{MirVm}(O2) \equiv \text{HostJit}(O2) \equiv \text{Arm64VerifierVm}(O2) \equiv \text{rustc -O}$$

每条差分模糊测试用例同时比对 **返回值** 与 **捕获的标准输出**，覆盖 4 类轮转画像（`case_idx % 4`），涵盖高寄存器压力溢出测试函数、控制流循环、结构体与枚举、字节切片与分离借用模式。

复现 200 组确定性模糊测试：

```bash
cargo run --release -- fuzz --cases 200 --seed 0x5255585F46555A5A
```

---

## 3. 可复现基准实测结果

### 3.1 实测环境

- **宿主机环境**：Windows x86_64
- **Rust 工具链**：`rustc 1.95.0 (59807616e 2026-04-14)` / `cargo 1.95.0 (f2d3ce0bd 2026-03-21)`
- **Rux 构建配置**：`rux 0.1.0`，通过 `cargo build --release` 构建（`opt-level = 3`、`lto = "thin"`、`codegen-units = 1`、`panic = "abort"`）

### 3.2 独立可执行文件体积与编译耗时对比

| 工程 / 编译器与模式 | Win64 `.exe` 体积 | 进程内构建 / 编译耗时 | 对比优势 |
| :--- | :---: | :---: | :---: |
| `rustc -O samples/showcase.rs` | `125,440 B` | `197.5 ms` | 基准 |
| `rux build samples/showcase.rs --opt` | `2,048 B` | `1.02 ms` | 体积缩小 **61.3 倍** / 编译快 **193.4 倍** |
| `rustc -O samples/telemetry_engine/src/main.rs`（全栈 Cargo 工程） | `128,000 B` | `237.5 ms` | 基准 |
| `rux build samples/telemetry_engine --opt`（全栈 Cargo 工程） | `6,144 B` | `2.69 ms` | 体积缩小 **20.8 倍** / 编译快 **88.4 倍** |
| `rustc -O samples/rpn_calc/src/main.rs`（多模块 Cargo 工程） | `129,024 B` | `432.1 ms` | 基准 |
| `rux build samples/rpn_calc --opt`（多模块 Cargo 工程） | `12,800 B` | `6.78 ms` | 体积缩小 **10.1 倍** / 编译快 **63.7 倍** |

其他内置示例的独立 Win64 `.exe` 体积与 JIT 实测耗时（`--opt`）：

| 示例 | Win64 `.exe` 体积 | 宿主机 JIT（`rux run --opt`）编译 / 执行 |
| :--- | :---: | :---: |
| `samples/demo.rs` | `2,048 B` | `627.6 µs` / `3.3 µs` |
| `samples/showcase.rs` | `2,048 B` | `1.16 ms` / `4.6 µs` |
| `samples/self_lexer.rs` | `4,096 B` | `2.82 ms` / `14.0 µs` |
| `samples/telemetry_engine`（全栈 Cargo 工程） | `6,144 B` | `5.08 ms` / `66.9 µs` |
| `samples/rpn_calc`（多模块 Cargo 工程） | `12,800 B` | `15.31 ms` / `57.8 µs` |
| `samples/view_borrow_killer.rs` | `2,048 B` | `823.9 µs` / `10.2 µs` |

### 3.3 四大目标平台产物体积（`rux inspect`）

| 目标三元组 | `samples/showcase.rs`（体积 / 代码+数据） | `samples/telemetry_engine`（体积 / 代码+数据） | `samples/rpn_calc`（体积 / 代码+数据） | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `x86_64-windows` | `2,048 B` / `644 B` | `6,144 B` / `4,537 B` | `12,800 B` / `11,115 B` | PE32+ `.text` + `.idata`（`-O2` 可达函数裁剪） |
| `x86_64-linux` | `937 B` / `623 B` | `4,856 B` / `4,542 B` | `11,431 B` / `11,117 B` | 静态 ELF64 |
| `aarch64-linux` | `997 B` / `649 B` | `4,670 B` / `4,322 B` | `10,310 B` / `9,962 B` | 静态 ELF64（经 `Arm64VerifierVm` 验证） |
| `aarch64-macos` | `16,640 B` / `649 B` | `16,640 B` / `4,322 B` | `16,640 B` / `9,962 B` | Apple Silicon 16 KiB 页对齐 + SHA-256 ad-hoc 签名 |

### 3.4 模糊测试、无锁 Slab 与增量水位线压测

| 测试负载 | 命令 | 实测结果 |
| :--- | :--- | :--- |
| 200 组四路差分模糊测试（含 `Vec<T>`、子切片、`Result` `?`、`trait`） | `rux fuzz --cases 200` | `361.38 ms` 全部通过（`MIR O0=135,165 → O2=120,163`，`x86_64=904,023 B`，`AArch64=779,226 B`，触发 `250` 个寄存器溢出压力用例） |
| 8 线程无锁 `ConcurrentPodArena` | `rux bench --max-memory 48K` | `326 µs` 分配 `204,800` 个 16 B `PodExpr` 节点（`1.59 ns/node`，`SLAB_BATCH_SIZE=64`） |
| `48 KiB` 预算下 120 模块增量编译 | `rux bench --max-memory 48K` | `3.15 ms` 编译 120 个模块；常驻 `46,700 B / 49,152 B`（`signatures=7,680 B`（`120 × 64 B`）、`active_asts=1`、`images=120`）；`.ruxast` `mmap` 映射 `448 B` |

### 3.5 对比前提与客观说明

解读上述 `rustc -O` 与 `rux --opt` 对比数据时请注意前提差异：
- `rustc -O` 面向完整 Rust 语言与 `std` 标准库，链接运行时、panic 栈展开基础设施、`core::fmt` 与 Windows CRT，并通过 LLVM 与外部链接器完成通用优化与链接。
- `rux --opt` 仅面向 Rux 定义的 Rust 子集，省略 CRT、栈展开与运行时格式化框架，并在编译期直接展平 `println!`。上述对比旨在展示专用零依赖架构在目标子集上的工程收益，而非宣称对完整 `rustc` 的全功能替代。

### 3.6 完整复现命令

```powershell
cargo test
cargo build --release

.\target\release\rux.exe inspect samples/showcase.rs
.\target\release\rux.exe inspect samples/view_borrow_killer.rs
.\target\release\rux.exe run samples/showcase.rs --opt
.\target\release\rux.exe build samples/showcase.rs --opt --target x86_64-windows --out target/showcase_rux.exe
rustc -O samples/showcase.rs -o target/showcase_rustc.exe
.\target\release\rux.exe fuzz --cases 200
.\target\release\rux.exe bench --max-memory 48K
```
