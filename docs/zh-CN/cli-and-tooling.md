# CLI、增量数据库与 LSP 工具链

[English](../en/cli-and-tooling.md) | [简体中文](cli-and-tooling.md)

Rux 同时提供独立命令行工具（`rux`，`src/main.rs`）与零依赖 Rust 库 crate（`rux`，`src/lib.rs`）。

---

## 1. CLI 子命令完整参考

不带参数直接运行 `rux` 时，默认执行 `rux inspect samples/showcase.rs`。

| 子命令 | 语法 | 用途 |
| :--- | :--- | :--- |
| `run` | `rux run <file.rs\|dir> [--opt] [--args <a> <b>] [--max-cache <size>] [--no-cache]` | 编译、链接并在宿主机 W^X JIT 上直接运行，**0 字节写盘**（未传 `--no-cache` 时只读查找 `target/.ruxcache`） |
| `build` | `rux build <file.rs\|dir> [--opt] [--target <triple>] [--args <a> <b>] [--out <path>] [--max-memory <size>] [--max-cache <size>] [--no-cache]` | 编译、链接并**仅输出**唯一零 CRT 独立可执行文件（未传 `--no-cache` 时原子更新 `target/.ruxcache`） |
| `check` | `rux check <file.rs\|dir> [--max-cache <size>] [--no-cache]` | 执行语法解析、View-Mask 推导、`match` 穷尽性与 Polonius NLL 借用检查，**0 字节写盘** |
| `test` | `rux test [<file.rs\|dir>] [--max-cache <size>] [--no-cache]` | 识别单文件或 `src/` + `tests/` 中的 `#[test]` 与 `#[cfg(test)] mod tests`，纯内存 W^X JIT 执行（`assert*!` + RAII 零泄漏审计），**0 字节写盘** |
| `cache` | `rux cache` | 展示 `target/.ruxcache` 状态（存在性、占用字节与配额、TOC 条目数、代数序列） |
| `clean` | `rux clean` | 清理 `target/.ruxcache` 与 `target/` 下的构建产物 |
| `bloat` | `rux bloat <file.rs\|dir>` | 按字节精确解剖二进制布局（函数、`runtime_stub_bytes`、`rodata_bytes`、容器头/IAT），并对比 `rustc -O` 与 `cargo target/` 磁盘占用 |
| `inspect` | `rux inspect <file.rs\|dir>` | 输出 POD 节点体积、View-Mask / 分离借用计数、MIR `O0 → O2` 统计、内联/CTFE 命中、物理寄存器数以及四大平台独立二进制体积 |
| `fuzz` | `rux fuzz [--cases <n>] [--seed <u64\|0x...>]` | 运行确定性四路差分模糊测试（`--cases` 默认 `100`，`--seed` 默认 `0x5255585F46555A5A`） |
| `lsp` | `rux lsp` | 启动基于 `stdio` 的零依赖 JSON-RPC 2.0 Rust LSP 服务器 |
| `bench` | `rux bench [--max-memory <size>]` | 运行 8 线程无锁 `ConcurrentPodArena` 基准与 120 模块增量水位线 + OS `mmap` 基准（默认预算 `48K`） |

### 1.1 通用参数与零垃圾写盘边界

- **零垃圾写盘边界**：
  - `rux check`、`rux run`、`rux test` **绝不写盘**（不生成 `.o`、`.rmeta`、`.pdb`、`.lib`、`.exp`、临时测试可执行文件或写入 `target/.ruxcache`）。未指定 `--no-cache` 且存在合法 `target/.ruxcache` 时允许只读 `mmap` 查找；指定 `--no-cache` 时连只读缓存也不访问。
  - `rux build` **仅输出**唯一目标可执行文件（0 伴生文件），未传 `--no-cache` 时通过内存缓冲单文件原子写入并 GC `target/.ruxcache`。
- **缓存配额参数（`--max-cache <size>`、`--no-cache`）**：
  - `--max-cache` 设置 `target/.ruxcache` 容量上限（默认 **4 MiB** / `4 * 1024 * 1024` 字节；支持 `B`、`K`/`KB`、`M`/`MB`、`G`/`GB`）。
  - `--no-cache` 完全绕过 `.ruxcache` 读写。
- **优化级别选项**：`--opt`、`--release` 与 `-O2` 等价，均启用 `OptLevel::O2`（默认 `OptLevel::O0`）。
- **目标平台三元组（`--target`）**：
  - `x86_64-windows`（别名：`win64`、`windows`）→ 默认扩展名 `.exe`
  - `x86_64-linux`（别名：`linux-x64`）→ 默认扩展名 `.x64.elf`
  - `aarch64-linux`（别名：`arm64-linux`、`aarch64`、`arm64`）→ 默认扩展名 `.arm64.elf`
  - `aarch64-macos`（别名：`arm64-macos`、`macos`）→ 默认扩展名 `.arm64.macho`
  - 未指定 `--target` 时默认采用 `TargetTriple::host()`。
- **入口参数（`--args <a> <b>`）**：
  - 为带参 `fn main(a: i32, b: i32)` 指定默认 32 位有符号整数 `(arg0, arg1)`（同时写入独立可执行文件作为运行时未传 CLI 参数时的回退默认值）。
  - 若未传 `--args`：当 `main` 声明了形参时默认传入 `(10, 4)`；无参 `fn main()` 默认 `(0, 0)`。
- **内存预算（`--max-memory <size>`）**：
  - 由 `parse_memory_budget` 解析，不区分大小写支持后缀 `B`、`K`/`KB`、`M`/`MB`、`G`/`GB`（按 1024 进制换算；无后缀数字表示字节数）。

### 1.2 单文件与 Cargo 工程加载规则

`load_project`（`src/main.rs`）支持传入 `.rs` 文件、`Cargo.toml` 路径或工程目录：

1. 传入目录或 `Cargo.toml` 时，优先查找 `<dir>/src/main.rs`，其次查找 `<dir>/main.rs`。
2. 解析并检查入口模块后，沿 `mod` / `use` 声明按以下顺序递归解析子模块：
   - `<base_dir>/<mod_name>.rs`
   - `<base_dir>/<mod_name>/mod.rs`
   - `<base_dir>/<entry_stem>/<mod_name>.rs`（当 `entry_stem` 非 `main`、`lib`、`mod` 时）
3. 对项目目录执行 `rux test` 时，还会同步扫描 `tests/*.rs` 与 `src/` 模块中的 `#[test]` 函数。
4. `rux build` 未指定 `--out` 时，默认输出至 `target/<stem><target.default_ext()>`。

---

## 2. 增量编译数据库、`target/.ruxcache`（`RUXCACH1`）与内存治理（`src/service/`）

`IncrementalDatabase`（`src/service/db.rs`）负责在可选严格内存预算下编排多模块增量编译，并与持久化单文件容器 `target/.ruxcache` 协同：

- **对齐单文件 `RUXCACH1` 二进制格式**：
  - `RuxCacheHeader`（**64 B**，`#[repr(C)]`）：`magic = *b"RUXCACH1"`、`version = 1`、`toc_count`、`max_bytes`（默认 `4 MiB`）、`toc_offset`、`generation_seq`、`header_checksum`（FNV-1a）。
  - `CacheTocEntry`（**112 B**，`#[repr(C)]`）：`module_key_hash`、`source_hash`、`interface_hash`、`deps_interface_hash`、内联 64 B `FunctionSignature`、8 字节对齐 `ruxast_offset`/`ruxast_len`、`obj_offset`/`obj_len`、`last_gen`、`flags`。
  - 载荷区直接存放 8 字节对齐 `.ruxast`（`RUXAST01` + 可选 `AstAux`）与紧凑小端 `ObjectCode`，零 `serde` 开销。
  - **孤儿 GC 与定额淘汰**：每次 `rux build` 在内存重打包时自动丢弃当前可达 DAG 未引用的孤儿条目与过期哈希；若超过 `max_bytes` 则按最旧 `last_gen` 淘汰（或优先剥离重 `obj` 载荷）直至总大小 `<= max_bytes`。

- **多线程 DAG 并发解析**：`set_module_sources_parallel` 利用 `std::thread::scope` 并发解析多模块源码（记入 `DbMetrics::parallel_parses`）。
- **常驻 64 B 单缓存行摘要**：即便在内存紧张触发热 AST 淘汰时，每个模块仍仅需保留 64 字节 `FunctionSignature`、64 位 `interface_hash` 与依赖边列表。
- **模块内与跨模块 Salsa Early Cutoff**：
  - **模块内截断（`early_cutoffs`）**：源码改动但 `semantic_hash` 不变（如注释或空白调整）时跳过下游失效。
  - **跨模块截断（`cross_module_cutoffs`）**：各模块编译产物 `Vec<ObjectCode>` 以 `(module_semantic_hash, deps_interface_hash)` 为键缓存。当上游仅修改函数体而不改变签名、结构体/枚举布局及 `(self_read_mask, self_write_mask)` 时，下游模块零重编直接复用对象代码并执行快速静态重链。
- **LRU 水位线淘汰与零反序列化 `mmap` 卸载**：
  - 当 `total_resident_bytes` 超过预算时，按最近最少使用顺序自动淘汰热 AST 池与已缓存镜像（`ast_evictions`、`image_evictions`）。
  - `offload_to_mmap(module_name, snapshot_path)` 将模块 `PodPool` 持久化为 `.ruxast` 快照并以 `MmapAstView` 只读映射，释放堆上 AST 内存的同时通过 `read_cold_expr` / `read_cold_stmt` 保留 $O(1)$ 冷读取能力。
  - `memory_report()` 返回 `GovernanceReport`，精确审计签名区、热 AST、链接镜像与 `mmap` 映射区驻留字节数。

---

## 3. 零依赖 JSON-RPC 2.0 LSP 服务器（`src/service/lsp.rs`）

通过 `rux lsp` 启动（基于 `stdin`/`stdout` 标准 `Content-Length: <N>\r\n\r\n` 帧协议及内置 `service::json::JsonVal` 编解码器）。

### 支持的 LSP 协议方法

| 方法名 | 方向 | 能力说明 |
| :--- | :--- | :--- |
| `initialize` / `initialized` | 请求 / 通知 | 声明全量文档同步、悬停、跳转定义与代码修复能力（`rux-lsp` `0.1.0`） |
| `shutdown` / `exit` | 请求 / 通知 | 平滑关闭会话 |
| `textDocument/didOpen` | 通知 | 将文档载入 `IncrementalDatabase`、计算 View-Mask 并推送实时诊断 |
| `textDocument/didChange` | 通知 | 重分析更新后的缓冲区并刷新诊断 |
| `textDocument/didClose` | 通知 | 关闭并清理打开文档状态 |
| `textDocument/publishDiagnostics` | 服务端 → 客户端 | 实时推送语法（`E0001`）、Polonius NLL 借用（`E0382`–`E0596`）与 `match`（`E0004`/`E0599`）诊断 |
| `textDocument/hover` | 请求 | 展示结构体/枚举布局、64 B `FunctionSignature`、解码为字段名的 `(self_read_mask, self_write_mask)` View-Mask 摘要、MIR 与寄存器分配指标以及跨模块符号信息 |
| `textDocument/definition` | 请求 | 支持局部变量、形参、结构体、枚举、函数以及跨 `mod`/`use` 边的跨文件定义跳转 |
| `textDocument/codeAction` | 请求 | 提供机器可应用 `CodeFix` 一键修复（补全缺失 `match` 分支、添加 `_` 通配、字段/变体/标识符拼写替换） |

### 编辑器集成配置示例

任意标准 LSP 客户端（Neovim `nvim-lspconfig`、Helix、VS Code 通用 LSP 客户端、Zed 等）均可按如下方式启动：

```json
{
  "command": "rux",
  "args": ["lsp"],
  "filetypes": ["rust"]
}
```

请确保 `rux` 可执行文件（如 `target/release/rux` 或 `rux.exe`）位于 `PATH` 中，或在配置中填写其绝对路径。

---

## 4. Rust 库 API 嵌入示例（`src/lib.rs`）

`rux` crate 对外公开九大物理域，支持以零依赖方式直接嵌入自定义工具或构建系统：

```rust
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, JitExecutor};
use rux::link::StaticLinker;
use rux::mir::MirLowerer;
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

let src = "fn main() { println!(\"hello {}\", 42); }";
let mut ast = PodParser::parse_module(src).expect("parse failed");
populate_ast_view_masks(&mut ast);
let report = SemaAnalyzer::analyze(&ast);
assert!(report.is_ok());

let mir = MirLowerer::lower_module(&ast, OptLevel::O2);
let image = StaticLinker::link_standalone(&mir, TargetTriple::host(), OptLevel::O2).unwrap();
let binary = emit_binary(&image, 0, 0).unwrap();

// 或直接通过宿主机 W^X JIT 执行：
let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks()).unwrap();
let (exit_code, stdout, _elapsed) = JitExecutor::execute(&jit_img, 0, 0).unwrap();
assert_eq!(exit_code, 0);
assert_eq!(stdout, "hello 42\n");
```
