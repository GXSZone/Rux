# 语言支持、View-Mask 借用与诊断

[English](../en/language-support.md) | [简体中文](language-support.md)

Rux 编译一个边界明确、可静态验证的标准 Rust（`.rs`）系统级子集。在此子集内编写的程序在 `rux` 与官方 `rustc` 下拥有一致的语义与输出；此外，Rux 引入了一项向后兼容的静态语义增强——**跨方法 View-Mask 字段借用**，能够在零运行时开销下安全放行官方 `rustc` 因粗粒度锁死 `&mut self` 而误报拒绝的合法代码。

---

## 1. 支持的标准 Rust 语言子集

### 1.1 顶层项与模块系统

- **模块与导入**：支持 `mod foo;`、`use foo::bar;`、`use foo::{a, b};`、`use crate::foo::{a, b};`、`use foo::*;`、`crate::` / `self::` 路径前缀，以及 `pub` / `pub(...)` 可见性修饰符。
  - 子模块按标准 Rust 目录约定依次查找：`<dir>/<name>.rs`、`<dir>/<name>/mod.rs`、`<dir>/<entry_stem>/<name>.rs`。
  - 解析器直接识别并映射的标准库路径别名：`std::fs::write` → `fs_write`、`std::process::exit` → `process_exit`。
- **属性注解**：解析外部 `#[...]` 与内部 `#![...]` 属性；其中 `#[derive(... Copy ...)]` 会将结构体标记为 `is_copy = true` 供所有权检查使用。
- **常量声明**：支持顶层 `const NAME: i32 = <const_expr>;`，在解析期使用回绕算术、位运算与移位求值。
- **结构体、静态 `trait` 与 `impl` 块**：
  - 具名字段 `struct` 定义（`StructDef`）、结构体字面量初始化、多层嵌套字段读取（`p.second.x`）与嵌套字段赋值（`p.second.x = ...`）。
  - `impl Type { ... }` 块支持关联构造函数（`Self::new(...)`）、`Self` 返回类型/字面量、共享接收者（`&self`）与可变接收者（`&mut self`）。
  - 支持用户自定义泛型结构体（如 `struct Box<T>`、`struct Pair<A, B>`）、泛型枚举（`enum Outcome<T>`）与 `impl<T>` 块，在前端按调用点与类型实参急切单态化（支持 `::<T>` turbofish 与嵌套 `>>` 分裂）。
  - 轻量级静态 `trait TraitName { fn method(&self, ...); }` 声明与 `impl TraitName for StructName { ... }` $O(1)$ 静态分发（无虚表指针），自动纳入跨方法 View-Mask 字段借用传播并执行缺失特质方法检查（`E0046`）。
- **内置代数库（`Option<T>` / `Result<T, E>`）与枚举模式匹配**：
  - 支持标准 `enum` 定义及无载荷/元组载荷变体（每个 `MatchArm` 支持最多 2 个模式绑定：`bindings: [SymbolId; 2]`）。
  - 编译期直接内置零依赖 `Option<T>`（`Some(x)` / `None`）与 `Result<T, E>`（`Ok(v)` / `Err(e)`），支持组合子 `.is_some()`、`.is_none()`、`.is_ok()`、`.is_err()`、`.unwrap()`、`.unwrap_or(fallback)`。
  - 支持零栈展开表 `?` 早退运算符、`if let` / `while let` 模式解构语法糖，以及枚举与标量 `i32` 的穷尽性 `match` 表达式（支持多槽聚合变体返回值 `match`，标量或未覆盖全部变体的枚举必须提供 `_ => ...` 通配分支）。
- **函数、泛型与零开销闭包**：
  - 顶层 `fn` 函数定义，原生调用约定支持最多 **8 个参数**（`MirInst::Call` 中 `args: [u16; 8]`；`FunctionSignature` 对前 4 参数存 `param_types: [u32; 4]` 并以 `extra_param_digest: u32` 覆盖第 5..8 参数类型；Win64/SysV64/AAPCS64 支持标准栈传参 ABI）。
  - 支持多类型参数泛型函数（`fn swap<A, B>(...)`）与零开销闭包（`|x, y| ...`、`|| ...`、`move |x| ...`、`{ ... }` 语句块闭包与立即调用 `(|z| ...)(val)`），无捕获或捕获局部标量的闭包自动脱糖为 `#[derive(Copy)] __ClosureEnv_N` + `&self` 方法调用。

### 1.2 类型系统

定义见 `src/core/mod.rs`（`TypeId`）：

| 分类 | 支持类型 | 表示说明 |
| :--- | :--- | :--- |
| 标量类型 | `i32`、`i64`、`bool`、`()` | 核心算术与 `u16` 索引的 MIR 虚拟寄存器基于 32 位有符号整数（`i32`）；支持 `as usize` / `as i32` 转型用于数组索引与字节计算 |
| 引用类型 | `&i32`、`&mut i32`、`&self`、`&mut self` | 由 `sema` Polonius NLL 借用检查器静态跟踪，支持解引用读取（`*r`）与写入（`*r = v`） |
| 字符串与字节切片 | `&str`、`String`、`&[u8]` | 字节串字面量（`b"..."`）编码为单 32 位句柄 `(rodata_offset_u16 << 16) \| len_u16`，支持 `.len()`、`[idx]` 与 `&bs[a..b]` 子切片；零 CRT 原生页倍增 **`String`**（`[ptr_lo, ptr_hi, len, cap]`）支持 `String::new()`、`String::from("...")`、`.push_str(...)`、`.push('c')`、`.len()`、`.is_empty()`、`.clear()`、`.as_bytes()[i]` 与 `println!("{}", s)` |
| 动态堆向量 | `Vec<T>`（`Vec<i32>`、`Vec<Struct>`、`Vec<Enum>`） | 基于操作系统原生匿名页倍增（`VirtualAlloc`/`VirtualFree`、`mmap`/`munmap`）的零 CRT 堆向量与作用域确定性逆序 RAII `Drop` 自动回收，以 `[ptr_lo, ptr_hi, len, cap]` 布局支持 `Vec::new()`、`Vec::with_capacity(n)`、`vec![...]`、多槽元素 `.push(x)`、`.pop() -> Option<T>`、`.len()`、`.is_empty()`、`.clear()`、`v[i]`、`v[i] = x`、`&v[i]` 与 `for x in &v` |
| 开放寻址哈希表 | `HashMap<K, V>`（`i32`/`i64`/`bool`/`String` 键；标量/`Struct`/`Enum`/`String` 值） | 零 CRT 原生页开放寻址哈希表（`use std::collections::HashMap;`），采用 Split-FNV 无右移哈希、墓碑线性探查与倍增跨页 rehash；支持 `new()`、`with_capacity(n)`、`insert(k, v) -> Option<V>`、`get(&k) -> Option<V>`（含 `.copied()`、`.cloned()`、`Some(&v)`）、`contains_key(&k)`、`remove(&k) -> Option<V>`、`len()`、`is_empty()`、`clear()`、`map[&k]`（含 `map[&k].field`）、`String` 键级联释放及活跃借用期间变更新增的 Polonius `E0502` 拦截 |
| 聚合类型 | `struct`、`enum`、`[i32; N]`、`Option<T>`、`Result<T, E>` | 降级为 `u16` 索引的函数局部聚合栈槽（`agg_slots`） |
| 泛型占位 | `T`、`A`、`B`... | 按具体类型实参跨 `struct`/`enum`/`impl<T>`/`fn` 急切单态化 |

### 1.3 表达式、语句与内置原语

- **控制流**：`if` / `else if` / `else`（同时支持语句形式与表达式形式）、`if let`、`while let`、`while`、`loop`、`for i in a..b`、`for i in a..=b`、`for x in &vec`、`break`、`continue`、`return` 以及块尾隐式返回表达式。
- **运算符**：
  - 算术与位运算：`+`、`-`、`*`、`/`、`%`、`&`、`|`、`^`、`<<`、`>>`
  - 比较运算：`==`、`!=`、`<`、`<=`、`>`、`>=`
  - 短路逻辑与逻辑非：`&&`、`||`、`!`（在解析期零膨胀降糖，不扩大 16 B POD 节点）
  - 错误传播：`expr?`（对 `Result<T, E>` 与 `Option<T>` 在 MIR 降级期展开为单分支早退，零栈展开开销）
  - 复合赋值：`+=`、`-=`、`*=`
  - 类型转换：`as`
  - 显式所有权转移 `move`、非 `Copy` 值的自动移动与聚合可变引用重借（`&mut Vec<i32>` / `&mut Struct`）传递语义
- **字面量**：整数字面量、`true` / `false`、字符串字面量（`"..."`）、字节串字面量（`b"..."`）与单字节字符字面量（`b'0'`，支持 `\n`、`\r`、`\t`、`\0`、`\\`、`\'`、`\"` 转义）。
- **编译期零虚表格式化输出（`print!` / `println!`）**：
  - 支持 `{}` / `{:?}` 占位符与 `{{` / `}}` 转义；在解析期（`src/syntax/macros.rs`）直接拆解为扁平 `StmtView::Print` 节点序列，彻底绕过 `core::fmt::Formatter` 虚表与格式化分发开销。
- **零 CRT 操作系统原语**（`src/mir/mod.rs` — `SysIntrinsic`）：
  - `fs_write(path, content) -> i32`（亦可通过 `use std::fs::write;` 调用）
  - `fs_size(path) -> i32`
  - `fs_read_byte(path, index) -> i32`
  - `os_alloc_page(bytes) -> i32`

---

## 2. 跨方法 View-Mask 字段级借用

### 2.1 官方 `rustc` 的整结构体锁死问题

在标准 `rustc` 中，方法签名不携带方法体实际访问的字段集合。一旦调用方持有了某个字段的可变借用，整个结构体在方法边界即被粗粒度锁死：

```rust
let cache_slot: &mut i32 = &mut engine.cache;
let allowed: i32 = engine.max_allowed(); // 仅读取 self.limit -> rustc 报 E0502
engine.record_hit(3);                    // 仅写入 self.telemetry_hits -> rustc 报 E0499
*cache_slot += allowed;
```

完整可运行示例见 [`samples/view_borrow_killer.rs`](../../samples/view_borrow_killer.rs)。

### 2.2 不动点位掩码推导（`src/sema/view_mask.rs`）

Rux 在编译期静态完成零开销证明：

1. **单方法字段扫描**：`compute_method_view_masks` 遍历每个带 `self` 接收者的 `impl` 方法体，将直接读取的字段位记入 `read_mask: u16`，将写入或 `&mut self.field` 借用的字段位记入 `write_mask: u16`。
   - 若方法读取了整个 `self`，保守将 `read_mask` 置为 `0xFFFF`；若对整个 `self` 赋值、可变借用或移动，保守将 `write_mask` 置为 `0xFFFF`，确保健全性。
2. **传递闭包不动点传播**：记录 `self.other_method(...)` 调用边并迭代传播直至不动点收敛：
   $$\text{read}(f) \leftarrow \text{read}(f) \cup \text{read}(g), \quad \text{write}(f) \leftarrow \text{write}(f) \cup \text{write}(g)$$
3. **零膨胀写入签名**：`populate_ast_view_masks` 将 `(self_read_mask, self_write_mask)` 写入 64 字节单缓存行常驻 `FunctionSignature`（同时纳入 `AstTable::interface_hash()`，确保被调方法字段访问面改变时正确失效下游增量缓存）。
4. **调用点 $O(1)$ 冲突判定**：当 `obj` 存在活跃字段借用期间调用 `obj.method(...)` 时，`BorrowChecker::check_method_view_call` 逐位比对访问掩码：
   - `writes && mutable_loan(field)` → 报 `E0499`
   - `writes && shared_loan(field)` → 报 `E0502`
   - `reads && mutable_loan(field)` → 报 `E0502`
   - 字段完全无交集 → 安全放行并计入 `SemaReport::interproc_view_borrows`。

### 2.3 位掩码粒度与已知边界

- 掩码采用 16 位 `u16`：结构体第 `0..15` 个字段各自对应独立比特位 `1 << 0` 至 `1 << 15`；第 16 个及之后的字段保守归并到 bit 15（`pos.min(15)`）。该设计在恰占一条 64 字节缓存行 `FunctionSignature` 的同时保证绝对健全（绝不漏报冲突，仅在第 16 个以上字段上退化为保守合并）。

---

## 3. 诊断错误码与三点因果渲染

`DiagnosticRenderer`（`src/sema/diagnostic.rs`）负责渲染单点与多点因果链诊断（`--> path:line:col`），把 Polonius NLL 借用生命周期串联为 `[1]` 借用起点、`[2]` 冲突点与 `[3]` NLL 末次使用释放点，并结合 Damerau-Levenshtein 编辑距离建议（`suggest_closest`）生成机器可应用的 `CodeFix` 补丁。

| 错误码 | 所属域 | 触发条件 | 因果标注 / 自动修复 |
| :--- | :--- | :--- | :--- |
| `E0001` | `syntax` | 语法解析错误（`ParseError`） | 主错误位置源码下划线 |
| `E0004` | `sema` | `match` 不穷尽（空分支、缺少枚举变体或标量缺少 `_`） | 枚举定义标注 + 补全缺失分支或 `_ => 0,` 的 `CodeFix` |
| `E0046` | `sema` | `impl Trait for Struct` 缺少 `trait` 声明中要求的必需方法 | 标注缺失的方法签名名称 |
| `E0268` | `sema` | 循环体外使用 `break` 或 `continue` | 主错误位置 |
| `E0382` | `sema` | 使用、读取、借用或调用已移动的值 | 两点因果链（`[1]` 移动点 → `[2]` 移动后使用） |
| `E0384` | `sema` | 向不可变绑定、不可变结构体字段或不可变数组元素赋值 | 两点因果提示（`[1]` 不可变声明 → `[2]` 写入点）+ `let mut` 建议 |
| `E0425` | `sema` | 作用域内未找到变量或函数 | Damerau-Levenshtein 拼写纠错 + `CodeFix` |
| `E0499` | `sema` | 同一变量/字段并发多次 `&mut` 借用，或 View-Mask 方法写入已可变借用字段 | 三点 Polonius NLL 因果链 |
| `E0502` | `sema` | 同一目标同时存在 `&` 与 `&mut` 借用（含整结构体、View-Mask 冲突及 `Vec::push`/`clear` 扩容悬垂引用冲突） | 三点 Polonius NLL 因果链 |
| `E0503` | `sema` | 读取处于可变借用期间的变量、字段或数组元素 | 三点 Polonius NLL 因果链 |
| `E0505` | `sema` | 移出正处于借用状态的值 | 三点 Polonius NLL 因果链 |
| `E0506` | `sema` | 向正处于借用状态的变量、字段或数组元素赋值 | 三点 Polonius NLL 因果链 |
| `E0594` | `sema` | 尝试通过共享引用 `&` 解引用赋值（`*r = ...`） | 因果提示 |
| `E0596` | `sema` | 对不可变绑定、字段或接收者发起 `&mut` / `&mut self` 借用 | 两点因果提示 + `let mut` 建议 |
| `E0599` | `sema` | `match` 分支引用了枚举中不存在的变体 | Damerau-Levenshtein 变体纠错 + `CodeFix` |
| `E0609` | `sema` | 访问或赋值结构体上不存在的字段 | Damerau-Levenshtein 字段纠错 + `CodeFix` |

---

## 4. 明确的已知限制与非目标（对比 `rustc`）

为保持项目能力边界透明清晰，`0.1.0` 版本明确包含以下已知限制：

- **不包含完整 `std`/`alloc`、动态特质对象（`dyn Trait`）、堆逃逸可变引用闭包、异步（`async`/`await`）或过程宏**：支持轻量级静态 `trait` 分发、内置支持 RAII 自动回收的 `Vec<T>` / `String` / `HashMap<K, V>` / `Option<T>` / `Result<T, E>`、用户泛型与无捕获或局部标量捕获闭包，其余运行时功能依托零 CRT 原语（`print!`、`println!`、`fs_*`、`os_alloc_page`）与文档列出的 `std::fs::write` / `std::process::exit` / `std::collections::HashMap` 映射。
- **暂不支持浮点类型（`f32`/`f64`）、任意泛型 `Hash + Eq` 约束与 `HashMap` 桶迭代器（`for (k, v) in &map`）**：数值运算以整数与布尔（`i32`/`i64`/`bool`）为核心，配合支持 RAII 页回收的 `Vec<T>`、`String`、`HashMap<K, V>`、定长 `[i32; N]` 数组与只读 `&[u8]` 字节子切片。
- **参数与位宽容量约束**：
  - 函数参数最多 8 个（`[u16; 8]`，第 0..3 参数走寄存器、第 4..7 参数走 Win64/SysV64/AAPCS64 原生栈传递）。
  - 单函数 MIR 虚拟寄存器与聚合栈槽索引已全面升级为 **`u16`**（解除原 256 上限）；`BorrowChecker` 使用 `BitSet256`（128 个变量位 + 128 个动态字段借用位）。
  - 紧凑 `&[u8]` 句柄单个镜像最多寻址 64 KiB 只读数据区（`u16` 偏移 + `u16` 长度）。
  - 结构体 View-Mask（`u16`）精确区分前 16 个字段，第 16 个及之后字段保守共享 bit 15。
- **不生成 DWARF/PDB 调试信息与栈展开表**：生成的可执行文件刻意省略 CRT 启动代码、panic unwinding 与调试符号表以保持极小体积。
