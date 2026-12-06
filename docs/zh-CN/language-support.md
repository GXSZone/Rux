# 语言支持

Rux 支持面向系统编程、多 crate Cargo 工作区与编译器自举前端核心代码的纯 Rust 实用子集。

## 核心语言特性

- **基础类型与字面量**：有符号/无符号整型（`i8`..`i128`、`u8`..`u128`、`isize`、`usize`）、IEEE-754 `f32`/`f64`、`bool`、`char`、`&str`、`&[T]`/`&mut [T]`、字节字面量（`b'x'`）、字节串字面量（`b"..."`，含针对 `&[u8]` 的模式匹配）、定长数组、元组、裸指针（`*const T`、`*mut T`）与零大小单元类型 `()`。
- **复合类型与内存布局**：`struct`、元组结构体、单元结构体、带载荷与显式判别值的 `enum`、`union`、`#[repr(C)]`、`#[repr(transparent)]`、`#[repr(packed)]`、`#[repr(align(N))]`、`#[repr(u8..u64)]`、`size_of`、`align_of` 与 `transmute`。
- **Trait、泛型与多态**：参数化泛型、`impl Trait`、`dyn Trait` 胖指针虚表（含 `dyn Fn` / `dyn FnMut` / `dyn FnOnce` 与 `Drop` 槽位）、关联类型、Trait 约束、GAT、HRTB（`for<'a>`）、一致性检查以及常见 `#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ...)]`。
- **控制流与模式匹配**：支持结构体/元组/枚举/或模式/范围模式/守卫/`ref` 绑定的 `match`、`if let`、`while let`、`let ... else`、带标签循环、`Option`/`Result` 上的 `?` 传播运算符、闭包借用与移动捕获分析，以及 `{ if ... { ... } else { ... } }` 表达式块。
- **所有权与借用模型**：非词法生命周期（NLL）、部分字段移动（partial move）、RAII `Drop` 作用域追踪、字段级拆分可变借用（`view_mask`）、`ManuallyDrop` 以及标准智能指针（`Box`、`Rc`、`Arc`、`Cell`、`RefCell`）。

## 系统能力、并发与标准库

- **底层系统编程、FFI 与内联汇编**：`unsafe` 块/函数、`extern "C"` 函数与声明（支持可变参数及 Win64/SysV64/AAPCS64 结构体 sret/eightbyte 传递规则）、`#[no_mangle]`、`asm!` 内联汇编（`x86_64` 与 `aarch64`），以及 32/64 位 `std::sync::atomic` 原子操作（`AtomicBool`、`AtomicI32/64`、`AtomicU32/64`、`AtomicUsize`、CAS 与 `fence`）。
- **零分配 `async / await`**：状态机降级（`async fn`、`.await`、`Poll`、`Context`、`Waker`、`Send` 自动 Trait 检查、槽位复用与状态感知中途 `Drop`）。
- **集合与标准运行时**：`Vec`、`VecDeque`、`String`、`HashMap`、`HashSet`、`BTreeMap`、`BTreeSet`、`Option`/`Result` 组合子（`map`、`and_then`、`copied`、`unwrap_or_default` 等）、迭代器融合（`iter`、`bytes`、`chars`、`windows`、`chunks`、`filter`、`map`、`enumerate`、`fold`、`collect`）、`OnceLock`、`Mutex`、`RwLock`、`Condvar`、`mpsc`、`thread::spawn`、`panic::catch_unwind`、`std::fs`、`std::io`、`std::path`、`std::env`、`std::process::Command` 及 `std::net`（`TcpListener`/`TcpStream`/`UdpSocket`）。
- **宏系统与模块体系**：卫生 `macro_rules!`（支持 TT muncher 与 `#[macro_export]`）、`format!` / `println!` / `eprintln!` / `write!` / `include_str!` / `cfg!`、嵌套内联与文件模块 `mod`、`#[path = "..."]`、`#[cfg(...)]`、`extern crate` 及原生 `proc-macro` 动态库调用。
