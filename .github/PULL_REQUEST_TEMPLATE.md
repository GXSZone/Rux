## Summary / 变更概述

<!-- Describe what this PR changes and why. / 简述本次 PR 的改动内容与动机。 -->

- Related Issue(s): <!-- e.g., Closes #123 -->

## Change Type / 变更类型

- [ ] Bug fix / 缺陷修复
- [ ] Compiler feature or optimization / 编译器特性或优化
- [ ] Tooling, CLI, or LSP / 工具链、CLI 或 LSP
- [ ] Documentation (EN & zh-CN) / 文档更新（中英文）
- [ ] Refactoring (no functional change) / 架构重构（无行为变更）

## Verification Checklist / 提交前核验清单

- [ ] `cargo test` passes completely (including all tests in `tests/axiom_guard_test.rs`). / `cargo test` 全部通过（含全部架构公理守卫测试）。
- [ ] `Cargo.toml` introduces **zero** third-party crate dependencies. / `Cargo.toml` 维持零第三方依赖。
- [ ] Lower-triangular 9-domain dependency matrix and orthogonal `isa` / `emit` diagonal boundaries are preserved. / 保持九大域下三角依赖与 `isa`/`emit` 对角正交隔离。
- [ ] POD sizes remain invariant (`PodExpr == 16 B`, `PodStmt == 16 B`, `Span == 8 B`, `FunctionSignature <= 64 B`). / 保持 POD 节点与签名固定字节布局。
- [ ] All comments, identifiers, and diagnostics in `src/`, `tests/`, and `samples/` are strictly in English. / 源码、测试与示例注释和诊断均为纯英文。
- [ ] Deterministic fuzzing (`cargo run --release -- fuzz --cases 200`) passes when compiler logic is modified. / 若涉及编译管线改动，已通过四路差分模糊测试。
- [ ] English (`README.md`, `docs/en/`) and Simplified Chinese (`README.zh-CN.md`, `docs/zh-CN/`) docs are updated in sync when user-facing behavior changes. / 如涉及对外行为或架构变更，已同步更新中英文文档。
