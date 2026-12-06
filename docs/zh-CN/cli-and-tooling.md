# CLI 与工具链

## `rux` 命令参考

来自 `rux --help` 的实际命令签名：

```text
rux run <file.rs|dir> [--opt] [--no-cache] [--max-cache <size>] [--args <a> <b>]
rux build <file.rs|dir> [--opt] [--target <triple>] [--no-cache] [--max-cache <size>] [--args <a> <b>] [--out <path>] [--max-memory <size>]
rux check <file.rs|dir> [--no-cache]
rux test [file.rs|dir] [--opt] [--no-cache] [-- <libtest_args>]
rux cache [file.rs|dir]
rux clean [file.rs|dir]
rux bloat <file.rs|dir> [--opt] [--target <triple>]
rux inspect <file.rs|dir>
rux fuzz [--cases <n>] [--seed <u64>]
rux lsp
rux bench [--max-memory <budget>]
```

## Phase D 工具链能力

- **进程内 Host JIT 与跨平台原生构建**：
  - `rux run` 通过进程内 Host JIT 即时编译执行（默认 `O0`，`--opt` 开启 `O2`）。
  - `rux build --opt --no-cache` 支持直接产出 `x86_64-windows`（PE）、`x86_64-linux`（ELF）、`aarch64-linux`（ELF）与 `aarch64-macos`（Mach-O）独立二进制文件，支持 ICF 与零 CRT 链接。
- **测试运行器与 `libtest` 协议（`rux test`）**：
  - 自动发现单元 `#[test]`（含 `#[cfg(test)] mod tests`）与 `tests/*.rs` 集成测试。
  - 支持 `--list`、`--exact`、`--ignored`、`--include-ignored`、`--nocapture`、`--test-threads`、`--format json`、`#[should_panic(expected = "...")]` 与 `#[ignore]`。
- **调试信息与拆分调试文件（Debuginfo）**：
  - 支持 `-g`、`--debuginfo`、`-C debuginfo=...` 与 `-C split-debuginfo=packed|unpacked|off`，为多文件项目生成精确文件/行/列映射（ELF/Mach-O 生成 `DWARF`，Windows PE 生成 `CodeView`/`.pdb` 旁路文件）；未启用调试参数时产物与非调试基线按字节完全一致。
- **Cargo `RUSTC` 无缝替代层**：
  - 设置 `RUSTC=/path/to/rux` 可离线执行多 crate 工作区的 `cargo build` 与 `cargo test`，支持 `build.rs` 构建脚本、`.rlib`/`.rmeta` 产物、`proc-macro` 动态库加载、响应文件（`@file`）、`-vV`/`--print` 探测、`--error-format=json` 以及 `-W`/`-D`/`-A`/`-F`/`--cap-lints` 等 lint 控制选项。
- **工程剖析、二进制审计与 LSP**：
  - `rux inspect <file.rs|dir>` 输出 POD 密度、MIR `O0 -> O2` 指令数、寄存器使用与跨平台体积报告。
  - `rux bloat <file.rs|dir> --opt` 展示容器头、用户代码、运行时桩与 `.rodata` 占比及与 `rustc -O` 的体积对比。
  - `rux lsp` 提供诊断推送、悬停类型解析（`lsp_type.rs`）与增量工程同步。
