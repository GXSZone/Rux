# 编译管线深度指南

[English](../en/compiler-pipeline.md) | [简体中文](compiler-pipeline.md)

本文档按编译执行顺序，完整梳理一份标准 `.rs` 源码（或多模块 Cargo 工程）在 Rux 中从 UTF-8 字节流转化为原生机器码与独立可执行文件的全过程。

```mermaid
flowchart LR
    Src[".rs / Cargo 目录"] --> Lex["syntax::SwarLexer\n(64-bit SWAR)"]
    Lex --> Parse["syntax::PodParser\n(无环 DAG + 泛型 + 闭包)"]
    Parse --> Sema["sema\n(16b View-Mask + Polonius BitSet256)"]
    Sema --> Mir["mir::{ir, lower, opt}\n(u16 三地址 MIR + sret + impl Drop)"]
    Mir --> Opt["mir::{ctfe_inline, opt}\n(内联 -> CTFE -> 折叠 -> CSE/LoadElim -> RegBitSet DCE)"]
    Opt --> Reg["mir::LinearScanRegAlloc\n(Poletto-Sarkar u16)"]
    Reg --> Isa["isa::{x86_64, aarch64}\n(16 参数 ABI + 分支融合)"]
    Isa --> Link["link::StaticLinker\n(重定位 + ICF + 后缀合并池 + 零 CRT 运行时)"]
    Link --> Emit["emit::{pe, elf, macho, jit}\n(动态 IAT PE / ELF / Mach-O / W^X JIT)"]
```

---

## 阶段 1：前端 — 64-bit SWAR 词法与 16B POD 解析（`src/syntax/`）

- **64-bit SWAR 零拷贝词法扫描器（`src/syntax/lexer.rs`）**：
  - `SwarLexer::tokenize` 单遍扫描源码字节，每个 `Token` 仅存 `(TokenKind, Span)` 偏移，不按词元堆分配字符串。
  - 空白跳过优先通过单次 `u64` 字比较（`0x2020_2020_2020_2020u64`）一次跨过 8 个连续空格，再回落到单字节空白与 `//` 行注释跳过。
  - 优先识别 `b"..."` 字节串字面量与 `b'c'` 单字节整数字面量。
- **无环 5 层 DAG 解析、泛型单态化与闭包脱糖（`items.rs` → `parser.rs` → `types.rs` → `state.rs` → `{generics, sugar, macros, lexer}.rs`）**：
  - 将标准 Rust 顶层项（`mod`、`use`、`use crate::mod::{...}`、`const`、`struct`、`enum`、`trait`、`impl`、`fn`）及运算符优先级直接解析入 `AstTable` 与 `PodPool`。
  - `generics.rs` 对用户泛型 `struct`/`enum`/`impl<T>`/`fn<T>` 执行急切单态化（支持 `::<T>` 与嵌套 `>>` 分裂），并通过 `state.rs` 的无环函数指针钩子（`parse_mono_items`）在严格消除模块循环依赖的同时完成递归实例化解析。
  - `iter.rs` 将单层迭代器链（`.iter()`、`.copied()`、`.enumerate()`、`.map()`、`.filter()`、`.fold()`、`.sum()`、`.count()`、`.collect::<Vec<_>>()`）与 `for (k, v) in &map` 直接融合为紧凑 `StmtView::While` 循环，零适配器结构体膨胀。
  - 短路逻辑 `&&` / `||`、逻辑非 `!`、`for i in a..b` / `a..=b`、`for x in &vec`、`if let`、`while let`、`vec![...]`、二元组 `(A, B)`、`loop`、复合赋值（`+=`、`-=`、`*=`）以及闭包（`|x| ...`、`move |x| ...` 脱糖为 `#[derive(Copy)] __ClosureEnv_N` + `&self` 方法调用）在解析期直接降至既有 16 B `PodExpr` / `PodStmt` 节点，零节点体积膨胀。
- **编译期零虚表 `print!` / `println!` / `format!` 拆解（`src/syntax/macros.rs`）**：
  - `split_format_string` 将格式化串拆分为字面量片段与 `{}` / `{:?}` 占位符（正确处理 `{{` / `}}` 转义），展平为连续 `StmtView::Print` 语句序列，或将 `format!(...)` 降级为 `String::new()` + `push_str` / `__rux_push_int` 拼接，彻底消除 `core::fmt::Formatter` 虚表。

---

## 阶段 2：语义分析 — View-Mask 与 Polonius NLL（`src/sema/`）

1. **`populate_ast_view_masks`（`src/sema/view_mask.rs`）**：通过不动点传递闭包计算全部 `impl` 方法的 16 位 `(self_read_mask, self_write_mask)`（`u16`），并回写到 `FunctionDef` 与 64 B 单缓存行 `FunctionSignature`。
2. **`SemaAnalyzer::analyze`（`src/sema/mod.rs`）**：
   - 预计算每个变量的末次使用语句索引 `last_use_stmt`（并将循环体内的使用延展至外层循环锚点），使 Polonius 非词法生命周期（NLL）在引用持有者末次使用后即刻释放借用。
   - 使用 256 位 `BitSet256`（`words: [u64; 4]`）分别跟踪可变性、共享借用、可变借用与移动状态——低 128 位（`sym.0 & 127`）表示变量，高 128 位（`128..255`）按需分配给 `(base, field)` 字段对（并在语句末尾自动释放匿名临时实参借用 `stmt_temp_loans`）。
   - 通过硬件尾随零指令 `trailing_zeros`（`first_intersecting_bit`）在 $O(1)$ 内定位冲突借用位，并组装三点因果链（`[1]` 借用起点 → `[2]` 冲突点 → `[3]` NLL 末次使用释放点），同时针对 `Vec::push`/`clear` 扩容重分配与活跃元素引用的交叉场景精准触发 `E0502` 悬垂引用拦截。
   - 同时检查 `trait` 实现完整性（`E0046`）、`match` 穷尽性（`E0004`）、结构体字段存在性（`E0609`）、枚举变体合法性（`E0599`）与标识符作用域（`E0425`），附带 Damerau-Levenshtein 拼写纠错和 `CodeFix` 补丁。

---

## 阶段 3：MIR 降级与五级优化流水线（`src/mir/`）

### 3.1 三地址 MIR（`src/mir/ir.rs`、`lower.rs`、`vec_str.rs`、`agg_help.rs`）

`MirLowerer` 将单模块（`lower_module`）或多模块程序（`lower_program`）降级为自包含的 `MirFunction`，每个函数自带符号化的 `callees: Vec<String>` 与 `strings: Vec<String>` 表，采用 **`u16`** 虚拟寄存器与栈槽索引，并配合内联调用栈双水位回退（`reg_watermark` / `agg_watermark`）与语句级死临时寄存器回收控住栈帧规模。

核心 `MirInst` / `MirVecOp` 指令：
- 值与寄存器：`LoadImm`、`LoadParam`、`MoveReg`、`BinOp`
- 紧凑字节切片：`LoadByteSlice`、`SliceLen`、`SliceLoadByte`（子切片 `&bs[a..b]` 通过纯 ALU 位打包降级，无分支无堆分配）
- 原生页倍增动态向量、零 CRT 字符串、开放寻址哈希表与 RAII 回收（`MirVecOp`、`HashMapBuilder`、`DropScopeTracker`）：
  - `Vec<i32>`：`Init`、`Push`、`PopOption`、`Get`、`Set`、`Free`
  - 通用多槽 `Vec<Struct>` / `Vec<Enum>`：`PushSlots`、`GetSlots`、`SetSlots`
  - 零 CRT `String`、`&str`、`&[u8]` 与 `HashMap<K, V>`：统一 4 槽 `[ptr_lo, ptr_hi, len, cap]` 描述符（静态 `.rodata` 视图通过 `InitStaticStr` 置 `cap == 0`）、`PushByte`、`GetByte`、`PrintDynStr`、`AllocZero`（Split-FNV 开放寻址桶、墓碑探测与 `String` 键级联销毁）
  - 作用域确定性逆序 `DropScopeTracker`：在块退出、`break`/`continue`/`return`/`?` 早退、变量覆写及内联函数共享单点出口时自动释放局部匿名页并调用用户 `impl Drop`（`DropResource::{UserDrop, StructFields, EnumVariants, ArrayElems}`）。
- 聚合栈槽与指针 ABI：`StackLoad`、`StackStore` 与 `MirPtrOp::{LoadParamPtr, CopyFromPtr, CopyToPtr}`，支持嵌套结构体字段偏移、动态数组索引、多槽聚合 `match` 返回值、`Option`/`Result` + `?` 早退、跨函数 `&mut` 重借传递与通用非内联聚合 `sret`（`src/mir/lower/sret.rs`）。
- 调用与系统 I/O：`Call`（最多 **16** 个实参，含 `ptr_arg_mask: u16`）、`SysCall(SysIntrinsic)`（`FsReadAll`、`CliArgCount`、`CliArgAt`、`AssertFail` 及底层 `fs_*` / `os_alloc_page`）、`PrintInt`、`PrintStr`。
- 控制流：`Label`、`Jump`、`JumpIfZero`、`Ret`。

### 3.2 优化流水线（`OptLevel::O2`）

启用 `--opt` / `--release` / `-O2` 时依次执行：

1. **叶函数内联（`src/mir/ctfe_inline.rs`）**：
   - 将满足条件的非递归叶函数（指令数 `<= 36`、`agg_slots == 0`、无字符串/调用/系统调用/栈槽读写）跨 `u16` 虚拟寄存器直接内联，并立即重跑过程内优化。
2. **有界编译期纯函数求值 CTFE（`src/mir/ctfe_inline.rs`）**：
   - 通过不动点分析发现纯函数（无 `Print*`、`SysCall` 或字节切片读取，且所有被调函数均为纯函数）。
   - 在确定性上限（`CTFE_STEP_BUDGET = 20_000`、`CTFE_MAX_DEPTH = 64`）内通过 `MirVm` 对全常量实参调用（包括 `fib_rec(10)` 等纯递归函数）直接求值，折叠为单条 `LoadImm`。
3. **常量/拷贝/代数折叠与强度折减（`src/mir/opt.rs`）**：
   - 过程内不动点循环，完成常量传播、拷贝链穿透、`MirVm::eval_binop` 常量折叠、代数化简以及 2 的幂乘法强度折减（`x * 2^k` → `x << k`）。
4. **冗余 `StackLoad` 消除与局部块 CSE（`src/mir/opt.rs`）**：
   - 跨聚合栈槽执行 store-to-load 与 load-to-load 转发消除（在 `Call`、`CopyFromPtr` 与 `MirVecOp` 边界安全失效），配合基本块局部公共子表达式消除（CSE）。
5. **跳转穿透、不可达块裁剪、`RegBitSet` DCE 与规范化重编号（`src/mir/opt.rs`）**：
   - 穿透短路布尔合流块、移除不可达块、通过动态 `u16` `RegBitSet` 执行逆向活跃性死代码消除，并运行 `pass_canonical_renumber`（稠密 `0..N` 虚拟寄存器与 `0..M` 标签重编号）以最大化下游 ICF 命中率。

*（第 6 项后端窥孔优化——单次使用比较与条件跳转融合——在下方 ISA 编码阶段执行。）*

### 3.3 线性扫描寄存器分配（`src/mir/regalloc.rs`）

`LinearScanRegAlloc::allocate` 实现带循环回边活跃区间延展的 Poletto-Sarkar 线性扫描分配器：

| 目标架构 | 叶函数寄存器池 | 非叶函数（含调用）寄存器池 | 溢出策略 |
| :--- | :--- | :--- | :--- |
| `x86_64` | 7 个（`r10d`、`r11d`、`ebx`、`r12d`–`r15d`） | 5 个被调用者保存（`ebx`、`r12d`–`r15d`） | 最晚结束区间溢出至 32 位栈槽 |
| `AArch64` | 10 个（`w12`–`w15`、`w19`–`w24`） | 6 个被调用者保存（`w19`–`w24`） | 最晚结束区间溢出至 32 位栈槽 |

---

## 阶段 4：对角隔离的双架构 ISA 编码（`src/isa/`）

双架构编码器彼此完全独立，均输出自包含的 `ObjectCode`（机器码字节、`Vec<CodeReloc>`、局部字符串表与 `RegAllocPlan`）：

- **`src/isa/x86_64/mod.rs`**：同时支持 **Win64**（`rcx, rdx, r8, r9` + 32 B shadow space + 栈传递第 4..15 参数）与 **SysV AMD64**（`rdi, rsi, rdx, rcx, r8, r9` + 栈传递第 6..15 参数）双 ABI；支持无符号除法/比较/逻辑右移（`div`、`jb`/`ja`、`shr`）、紧凑 `disp8` `[rbp+disp]` 编码、`push imm8; pop` 小常量紧缩、两遍短分支 `rel8` 收缩、共享结尾尾合并，以及 `-O2` 下单次使用比较 `BinOp` + `JumpIfZero` 窥孔融合。
- **`src/isa/aarch64/mod.rs`**：按 **AAPCS64**（`w0`–`w7` / `x0`–`x7` 传递第 0..7 参数 + 栈传递第 8..15 参数）编码 ARMv8-A A64 机器码，支持无符号 `udiv`/`lsr`/`b.lo`/`b.hi` 与 `-O2` `cmp` + `b.cond` 条件分支融合。
- **`src/isa/aarch64/verifier.rs`（`Arm64VerifierVm`）**：可在任意宿主机（包括 Windows/Linux x86_64）上直接解码执行已链接的 AArch64 机器码，内置 64 KiB 隔离栈、支持 `munmap` 空闲页块复用与清零防野指针的匿名内存映射区（64 KiB → 16 MiB）、`svc #0` Linux/Darwin 文件与标准输出系统调用仿真（`openat`/`open`、`read`、`pread`、`lseek`、`close`、`write`）、CLI 参数、`execute_with_report`（`live_mmap_allocs`）以及 5,000,000 步上限保护。

---

## 阶段 5：静态链接、ICF 与零 CRT 运行时合成（`src/link/`）

`StaticLinker`（`src/link/linker.rs`）在二进制容器封装前统一完成全部链接工作：

1. **调用图可达函数裁剪（`-O2` 链接期 GC）**：在 `OptLevel::O2` 下自入口点遍历直接 `UserFn` 调用图（`compute_reachable_objects`），剔除已被 AST 内联展开或未被引用的死函数。
2. **扩展同构代码折叠（ICF）**：对每个保留函数的机器码、规范化重定位表与字符串表计算 64 位 FNV-1a 指纹，将完全同构的函数折叠复用同一份代码体并登记符号别名（产出 `IcfReport`）。
3. **后缀合并只读数据池**：`append_string_pool` 按长度降序排序并通过 `ends_with` 后缀匹配共享 NUL 结尾字符串偏移，统一回填 `ByteSliceHandle` 立即数与 `RodataAddr` / `ImageBaseAddr` PC 相对 `lea`/`adr` 指令。
4. **按需零 CRT 原生运行时合成（`src/link/runtime/`）**：
   - 仅合成程序实际用到的运行时子程序（`print_str`、`print_i32`、`fs_write`、`fs_size`、`fs_read_byte`、`fs_read_all`、`cli_args`、`assert_fail`、`os_alloc_page`、`vec_grow`、`vec_free`）并填充 `ImageLayoutStats`（`user_code_bytes`、`runtime_stub_bytes`、`rodata_bytes`、`function_spans`），所有临时缓冲区均分配在栈帧（`rsp`/`sp`）上以维持 `.text` 严格只读可执行（`RX`）：
     - **Windows x86_64**：仅调用 `win64_iat_patches` 实际引用的 `KERNEL32.dll` IAT 槽位（如 `VirtualAlloc`/`VirtualFree`、`CreateFileA`/`ReadFile`/`WriteFile`、`GetCommandLineA`、`ExitProcess`）。
     - **Linux x86_64 / Linux AArch64 / macOS AArch64**：分别直接发射 `syscall`、`svc #0` 与 Darwin `svc #0x80`（含 `mmap`/`munmap` 原生页扩容与回收）。
     - **宿主机 JIT**：合成跳转至 `HostRuntimeCallbacks` Rust 函数指针及带实时活跃页计数与 `test_fail_fn` 的 `JIT_VEC_ARENA` 托管池跳板。
5. **重定位统一回填**：单遍修正全部 `UserFn`、运行时桩与数据重定位，产出完整自包含的 `LinkedImage`。

---

## 阶段 6：四大平台二进制封装与宿主机 W^X JIT（`src/emit/`）

四个正交发射器仅消费 `&LinkedImage` 与默认命令行参数 `(arg0, arg1)`：

| 模块 | 目标平台 | 容器格式与启动桩特征 |
| :--- | :--- | :--- |
| `src/emit/pe.rs`（`PeEmitter`） | `x86_64-windows` | 基址 `0x140000000` 的极简 PE32+（仅 `.text` + 动态按需裁剪 `.idata`，只发射活跃 `KERNEL32.dll` IAT 槽位与名称字符串），内置 `GetCommandLineA` 参数解析器并通过 `ExitProcess` 退出。 |
| `src/emit/elf.rs`（`ElfEmitter`） | `x86_64-linux`、`aarch64-linux` | 基址 `0x00400000` 的紧凑静态 ELF64（单 `PT_LOAD` 段），`_start` 直接从 Linux 初始栈解析 `argc`/`argv` 并通过 `exit` 系统调用退出。 |
| `src/emit/macho.rs`（`MachOEmitter`） | `aarch64-macos` | 16 KiB 页对齐 Apple Silicon Mach-O 64，含 `LC_MAIN` 动态 `argc`/`argv` 解析与内置 `LC_CODE_SIGNATURE` ad-hoc SHA-256 代码签名（复用唯一事实源 `core::hash::sha256`）。 |
| `src/emit/jit.rs`（`JitExecutor`） | 宿主机 CPU | 申请可写虚拟页、写入 `LinkedImage::code` 后切换为 `RX`（严格 W^X），直接在宿主机物理 CPU 上执行入口函数并通过线程局部缓冲捕获标准输出，同时通过 `execute_audited` 审计 `live_allocs` 与 `assertion_failed`。 |
