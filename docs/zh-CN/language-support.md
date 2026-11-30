# 语言支持、View-Mask 借用与诊断

[English](../en/language-support.md) | [简体中文](language-support.md)

Rux 编译一个边界明确、可静态验证的标准 Rust（`.rs`）系统级子集。在此子集内编写的程序在 `rux` 与官方 `rustc` 下拥有一致的语义与输出；此外，Rux 引入了一项向后兼容的静态语义增强——**跨方法 View-Mask 字段借用**，能够在零运行时开销下安全放行官方 `rustc` 因粗粒度锁死 `&mut self` 而误报拒绝的合法代码。

---

## 1. 支持的标准 Rust 语言子集

### 1.1 顶层项与模块系统

- **模块与导入**：支持 `mod foo;`、`use foo::bar;`、`use foo::{a, b};`、`use foo::*;`、`crate::` / `self::` 路径前缀，以及 `pub` / `pub(...)` 可见性修饰符。
  - 子模块按标准 Rust 目录约定依次查找：`<dir>/<name>.rs`、`<dir>/<name>/mod.rs`、`<dir>/<entry_stem>/<name>.rs`。
  - 解析器直接识别并映射的标准库路径别名：`std::fs::write` → `fs_write`、`std::process::exit` → `process_exit`。
- **属性注解**：解析外部 `#[...]` 与内部 `#![...]` 属性；其中 `#[derive(... Copy ...)]` 会将结构体标记为 `is_copy = true` 供所有权检查使用。
- **常量声明**：支持顶层 `const NAME: i32 = <const_expr>;`，在解析期使用回绕算术、位运算与移位求值。
- **结构体与 `impl` 块**：
  - 具名字段 `struct` 定义（`StructDef`）、结构体字面量初始化、字段读取（`v.x`）与字段赋值（`v.x = ...`）。
  - `impl Type { ... }` 块支持关联构造函数（`Self::new(...)`）、`Self` 返回类型/字面量、共享接收者（`&self`）与可变接收者（`&mut self`）。
- **代数枚举与 `match` 模式匹配**：
  - 支持无载荷单元变体与元组载荷变体（每个 `MatchArm` 支持最多 2 个模式绑定：`bindings: [SymbolId; 2]`）。
  - 支持枚举与标量 `i32` 的穷尽性 `match` 表达式（标量或未覆盖全部变体的枚举必须提供 `_ => ...` 通配分支）。
- **函数与单态化泛型**：
  - 顶层 `fn` 函数定义，原生调用约定支持最多 4 个参数（`MirInst::Call` 中 `args: [u8; 4]`，`FunctionSignature` 中 `param_types: [u32; 4]`）。
  - 支持单类型参数泛型函数（如 `fn identity<T>(x: T) -> T`），在 MIR 降级期按调用点单态化为 `$mono_<ty>`。

### 1.2 类型系统

定义见 `src/core/mod.rs`（`TypeId`）：

| 分类 | 支持类型 | 表示说明 |
| :--- | :--- | :--- |
| 标量类型 | `i32`、`i64`、`bool`、`()` | 核心算术与 MIR 虚拟寄存器基于 32 位有符号整数（`i32`）；支持 `as usize` / `as i32` 转型用于数组索引与字节计算 |
| 引用类型 | `&i32`、`&mut i32`、`&self`、`&mut self` | 由 `sema` Polonius NLL 借用检查器静态跟踪，支持解引用读取（`*r`）与写入（`*r = v`） |
| 字符串与字节切片 | `&str`、`&[u8]` | 字节串字面量（`b"..."`）编码为单 32 位句柄 `(rodata_offset_u16 << 16) \| len_u16`，支持 `.len()` 与带边界检查的 `[idx]` |
| 聚合类型 | `struct`、`enum`、`[i32; N]` | 降级为函数局部聚合栈槽（`agg_slots`） |
| 泛型占位 | `T` | 按具体实参类型单态化 |

### 1.3 表达式、语句与内置原语

- **控制流**：`if` / `else if` / `else`（同时支持语句形式与表达式形式）、`while`、`loop`、`for i in a..b`、`for i in a..=b`、`break`、`continue`、`return` 以及块尾隐式返回表达式。
- **运算符**：
  - 算术与位运算：`+`、`-`、`*`、`/`、`%`、`&`、`|`、`^`、`<<`、`>>`
  - 比较运算：`==`、`!=`、`<`、`<=`、`>`、`>=`
  - 短路逻辑与逻辑非：`&&`、`||`、`!`（在解析期零膨胀降糖，不扩大 16 B POD 节点）
  - 复合赋值：`+=`、`-=`、`*=`
  - 类型转换：`as`
  - 显式所有权转移 `move` 以及非 `Copy` 值的自动移动语义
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

1. **单方法字段扫描**：`compute_method_view_masks` 遍历每个带 `self` 接收者的 `impl` 方法体，将直接读取的字段位记入 `read_mask: u8`，将写入或 `&mut self.field` 借用的字段位记入 `write_mask: u8`。
   - 若方法读取了整个 `self`，保守将 `read_mask` 置为 `0xFF`；若对整个 `self` 赋值、可变借用或移动，保守将 `write_mask` 置为 `0xFF`，确保健全性。
2. **传递闭包不动点传播**：记录 `self.other_method(...)` 调用边并迭代传播直至不动点收敛：
   $$\text{read}(f) \leftarrow \text{read}(f) \cup \text{read}(g), \quad \text{write}(f) \leftarrow \text{write}(f) \cup \text{write}(g)$$
3. **零膨胀写入签名**：`populate_ast_view_masks` 将 `(self_read_mask, self_write_mask)` 写入 56 字节常驻 `FunctionSignature`（同时纳入 `AstTable::interface_hash()`，确保被调方法字段访问面改变时正确失效下游增量缓存）。
4. **调用点 $O(1)$ 冲突判定**：当 `obj` 存在活跃字段借用期间调用 `obj.method(...)` 时，`BorrowChecker::check_method_view_call` 逐位比对访问掩码：
   - `writes && mutable_loan(field)` → 报 `E0499`
   - `writes && shared_loan(field)` → 报 `E0502`
   - `reads && mutable_loan(field)` → 报 `E0502`
   - 字段完全无交集 → 安全放行并计入 `SemaReport::interproc_view_borrows`。

### 2.3 位掩码粒度与已知边界

- 掩码采用 8 位 `u8`：结构体第 `0..7` 个字段各自对应独立比特位 `1 << 0` 至 `1 << 7`；第 8 个及之后的字段保守归并到 bit 7（`pos.min(7)`）。该设计在维持 `FunctionSignature` 严格 56 字节的同时保证绝对健全（绝不漏报冲突，仅在第 8 个以上字段上退化为保守合并）。

---

## 3. 诊断错误码与三点因果渲染

`DiagnosticRenderer`（`src/sema/diagnostic.rs`）负责渲染单点与多点因果链诊断（`--> path:line:col`），把 Polonius NLL 借用生命周期串联为 `[1]` 借用起点、`[2]` 冲突点与 `[3]` NLL 末次使用释放点，并结合 Damerau-Levenshtein 编辑距离建议（`suggest_closest`）生成机器可应用的 `CodeFix` 补丁。

| 错误码 | 所属域 | 触发条件 | 因果标注 / 自动修复 |
| :--- | :--- | :--- | :--- |
| `E0001` | `syntax` | 语法解析错误（`ParseError`） | 主错误位置源码下划线 |
| `E0004` | `sema` | `match` 不穷尽（空分支、缺少枚举变体或标量缺少 `_`） | 枚举定义标注 + 补全缺失分支或 `_ => 0,` 的 `CodeFix` |
| `E0268` | `sema` | 循环体外使用 `break` 或 `continue` | 主错误位置 |
| `E0382` | `sema` | 使用、读取、借用或调用已移动的值 | 两点因果链（`[1]` 移动点 → `[2]` 移动后使用） |
| `E0384` | `sema` | 向不可变绑定、不可变结构体字段或不可变数组元素赋值 | 两点因果提示（`[1]` 不可变声明 → `[2]` 写入点）+ `let mut` 建议 |
| `E0425` | `sema` | 作用域内未找到变量或函数 | Damerau-Levenshtein 拼写纠错 + `CodeFix` |
| `E0499` | `sema` | 同一变量/字段并发多次 `&mut` 借用，或 View-Mask 方法写入已可变借用字段 | 三点 Polonius NLL 因果链 |
| `E0502` | `sema` | 同一目标同时存在 `&` 与 `&mut` 借用（含整结构体或 View-Mask 方法读写冲突） | 三点 Polonius NLL 因果链 |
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

- **不包含完整 `std`/`alloc`、Trait、闭包、异步（`async`/`await`）或过程宏**：仅内置零 CRT 原语（`print!`、`println!`、`fs_*`、`os_alloc_page`）以及文档列出的 `std::fs::write` / `std::process::exit` 映射。
- **不支持浮点类型（`f32`/`f64`）与堆分配容器（`Vec`、`String`、`HashMap`）**：数值运算以 32 位有符号整数（`i32`）为核心，配合定长 `[i32; N]` 数组与只读 `&[u8]` 字节切片。
- **参数与位宽容量约束**：
  - 函数参数最多 4 个（`[u8; 4]`）。
  - 单函数 MIR 虚拟寄存器索引为 `u8`（上限 256）；`BorrowChecker` 使用 `BitSet256`（128 个变量位 + 128 个动态字段借用位）。
  - 紧凑 `&[u8]` 句柄单个镜像最多寻址 64 KiB 只读数据区（`u16` 偏移 + `u16` 长度）。
  - 结构体 View-Mask 精确区分前 8 个字段，第 8 个之后字段保守共享 bit 7。
- **不生成 DWARF/PDB 调试信息与栈展开表**：生成的可执行文件刻意省略 CRT 启动代码、panic unwinding 与调试符号表以保持极小体积。
