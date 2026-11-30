# Rux 贡献指南

[English](../../CONTRIBUTING.md) | [简体中文](CONTRIBUTING.md)

感谢您关注并愿意为 **Rux** 贡献代码、测试或文档。由于 Rux 在自动化测试中机器强制执行多项架构不变量，提交变更前请先阅读本指南。

## 架构与代码质量不变量

`src/`、`tests/` 与 `samples/` 目录下的所有代码改动都会受到 [`tests/axiom_guard_test.rs`](../../tests/axiom_guard_test.rs) 的静态与动态门禁约束：

1. **零第三方依赖**：`Cargo.toml` 不得引入任何外部 crate；所有数据结构、JSON-RPC 解析、哈希算法、静态链接与二进制容器生成均仅基于 Rust 标准库 `std` 实现。
2. **独立公理（下三角设计矩阵）**：
   - 九大物理域（`core`、`syntax`、`sema`、`mir`、`isa`、`link`、`emit`、`service`、`verify`）之间禁止任何反向或循环 `crate::*` 依赖。
   - `src/isa/x86_64.rs` 与 `src/isa/aarch64/**` 必须保持严格正交，严禁互相引用。
   - `src/emit/{pe,elf,macho,jit}.rs` 四个后端模块之间必须严格正交，严禁互相引用。
   - 完整依赖矩阵见 [架构设计与 MIT 公理化设计](architecture.md)。
3. **信息公理（POD 内存密度与唯一事实源）**：
   - 严格保持数据结构字节大小：`PodExpr == 16 B`、`PodStmt == 16 B`、`Span == 8 B`、`FunctionSignature <= 64 B`（当前为 64 B，单缓存行）。
   - `pub fn sha256` 在全库仅允许存在于 `src/core/hash.rs` 一处。
   - 禁止引入双轨表示胶水类型或遗留伪代码生成路径。
4. **深模块审计（`deslop-please`）**：
   - 严禁在仓库根目录放置任何包含 `deslop` 字样的豁免配置或抑制名单文件。
   - 当本机已安装 `deslop-please` 时，`cargo test` 会自动运行并要求零警告通过。
5. **纯英文源码注释与诊断规范**：
   - `src/`、`tests/` 与 `samples/` 下所有 `.rs` 文件中的注释、标识符与编译器诊断信息必须为纯英文（由 `test_axiom_4_english_only_code_comments` 强制校验）。

## 开发与提交流程

### 1. 环境准备

- 安装当前 Rust 稳定版工具链（Edition 2021；已在 `rustc 1.95.0` 上验证）。
- 可选安装 `deslop-please`，以便在本地执行深模块结构审计。
- 可按需取消 `.cargo/config.toml` 中对应宿主机的现代链接器注释（如 Windows `rust-lld.exe` 或 Linux `mold`）以加速增量链接。

### 2. 提交 Pull Request 前的验证命令

```bash
# 运行全部单元测试、公理守卫测试、端到端测试与 rustc 黄金对拍测试
cargo test

# 运行确定性四路差分模糊测试
cargo run --release -- fuzz --cases 200

# 如已安装 rustfmt / clippy，建议一并检查
cargo fmt --check
cargo clippy --all-targets
```

### 3. 中英文双语文档同步

Rux 维护 **英文** 与 **简体中文** 两套完整文档：

- 根目录英文开源标准文档（`README.md`、`CONTRIBUTING.md`、`CODE_OF_CONDUCT.md`、`SECURITY.md`、`CHANGELOG.md`）分别对应 `README.zh-CN.md` 与 `docs/zh-CN/` 下的中文版。
- 当 CLI 参数、支持的 Rust 语法子集、诊断错误码或模块边界发生变化时，请同步更新 `docs/en/` 与 `docs/zh-CN/` 下的对应技术文档。

## Pull Request 规范

- 每个 PR 聚焦一个内聚的变更主题（例如单个优化 pass、一项诊断改进或一组文档更新）。
- 如有对应 Issue，请在 PR 描述中关联引用。
- 修复编译缺陷或新增编译特性时，请补充可复现的确定性回归测试（在 `tests/` 中，或在 `src/verify/` 扩展差分模糊测试覆盖）。
- 禁止通过删减或放宽 `tests/axiom_guard_test.rs` 来绕过架构检查。

## 缺陷报告与功能建议

- 编译器缺陷、错误代码生成或崩溃问题，请通过 GitHub Issue 的 **缺陷报告（Bug Report）** 模板提交，并尽量附带最小标准 `.rs` 复现用例、`rux inspect` 输出或 `rux fuzz --seed` 种子。
- 涉及安全漏洞（如 JIT W^X 破坏、`unsafe` 内存安全缺陷或畸形二进制处理漏洞）的问题，请遵循 [安全政策](SECURITY.md) 私密上报，切勿公开提交 Issue。

## 贡献代码的许可条款

向 Rux 主动提交任何贡献即表示您同意：依据 Apache License 2.0 第 5 条规定，您的贡献将采用 **MIT**（[LICENSE-MIT](../../LICENSE-MIT)）与 **Apache-2.0**（[LICENSE-APACHE](../../LICENSE-APACHE)）双许可协议发布，不附加任何其他条款或条件。
