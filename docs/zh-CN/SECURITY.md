# 安全政策

[English](../../SECURITY.md) | [简体中文](SECURITY.md)

## 受支持的版本

Rux 当前处于 `0.x` 早期开发演进阶段，安全修复优先提供给最新 `0.1.x` 发布系列：

| 版本 | 是否提供安全支持 |
| :--- | :--- |
| `0.1.x` | 是 |
| `< 0.1.0` | 否 |

## 报告安全漏洞

**请勿通过公开的 GitHub Issue、Pull Request 或讨论区披露安全漏洞。**

如发现疑似安全问题，请通过仓库内置的 **GitHub Security Advisories**（仓库页面 **Security → Advisories → Report a vulnerability**）进行私密上报。

提交漏洞报告时，请尽量提供以下信息：

- 受影响的 Rux 版本、宿主机操作系统与目标三元组（`x86_64-windows`、`x86_64-linux`、`aarch64-linux`、`aarch64-macos` 或 `jit`）
- 可触发问题的最小标准 `.rs` 源码、二进制快照或 LSP 输入样本
- 完整的 CLI 执行命令（如 `rux run`、`rux build`、`rux lsp`）及观察到的异常现象
- 潜在安全影响评估（如越界内存读写、W^X 破坏、边界检查绕过或借用检查健全性缺陷）

### 响应说明

- 维护团队将尽快确认收到私密报告、评估漏洞影响范围与严重等级，并在公开披露前协同准备修复补丁。
- 修复发布后，我们将同步发布安全通告与版本说明，并在征得同意的前提下向报告人致谢（亦可按要求保持匿名）。

## 安全模型与信任边界

Rux 是原生系统级编译器，内部包含若干底层 `unsafe` 边界，使用时应重点注意以下信任前提：

1. **宿主机 W^X 内存 JIT（`src/emit/jit.rs`）**：
   - 通过操作系统虚拟内存接口（Windows `VirtualAlloc`、Unix `mmap`/`mprotect`）申请内存页，在不可执行状态下写入机器码，跳转执行前切换为只读可执行（`RX`），随后在当前进程上下文中以与 `rux` 相同的系统权限原生执行。
   - **重要提示**：`rux run` 不会对被执行程序提供操作系统级沙箱隔离。请勿直接对不可信的 `.rs` 源码执行 `rux run`，除非将其置于外部容器或操作系统沙箱中。
2. **只读 OS `mmap` 快照（`src/core/mmap.rs`）**：
   - `.ruxast` 二进制 AST 快照在读取前会校验文件头魔数（`RUXAST01`）、节点计数与段偏移。如果外部进程并发截断或篡改正在映射的快照文件，可能触发操作系统 `SIGBUS` / SEH 异常；请仅映射受信任工作区或本地构建缓存生成的快照。
3. **无锁分片并发 Arena（`src/core/slab_arena.rs`）**：
   - 依赖原子分片初始化与严格的 `WritePhase` → `ReadPhase`（`seal_for_reading`）单向阶段切换来保证无锁场景下的内存安全。
4. **零 CRT 原生可执行文件（`src/link/runtime.rs`、`src/emit/{pe,elf,macho}.rs`）**：
   - 生成的独立二进制文件保持 `.text` 段只读可执行（`RX`），所有运行时临时缓冲区与 I/O 状态均分配在线程栈帧（`rsp`/`sp`）上。
   - 只读字节切片（`&[u8]`）索引通过无符号比较（`cmp idx, len`）同时拦截负数与越界访问。
5. **LSP 服务器（`src/service/lsp.rs`）**：
   - 设计用于本地编辑器通过标准输入输出（`Content-Length` 帧头的 JSON-RPC 2.0）通信，不应直接暴露于不可信网络端口。
