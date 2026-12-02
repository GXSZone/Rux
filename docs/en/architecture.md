# Architecture & MIT Axiomatic Design

[English](architecture.md) | [简体中文](../zh-CN/architecture.md)

Rux's codebase structure is governed by two formal software engineering principles, both verified automatically during `cargo test`:

1. **MIT Axiomatic Design (Nam P. Suh)**:
   - **Axiom 1 (Independence Axiom)**: Maintain independence of functional requirements ($FR$) by keeping the design matrix $[A]$ strictly lower-triangular (decoupled pipeline) with block-diagonal orthogonal submatrices (uncoupled backends).
   - **Axiom 2 (Information Axiom)**: Minimize total information content $I = \sum \log_2(1/p_i)$ by eliminating duplicate data representations, serialization glue, eager redundant computation, and external dependencies.
2. **Deep Modules (John Ousterhout)**:
   - Expose narrow, cohesive domain interfaces while hiding storage layout, OS handles, bit-level encodings, and stateful algorithms inside deep module boundaries—audited automatically via `deslop-please` when installed.

---

## 1. Functional-to-Physical Domain Decomposition

Rux is partitioned into nine physical domains under `src/`:

| ID | Functional Requirement ($FR_i$) | Physical Domain ($DP_i$) | Allowed `crate::` Dependencies | Forbidden Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **1** | 16 B `#[repr(C)]` `PodExpr`/`PodStmt`, 64 B `FunctionSignature`, `AstTable::interface_hash()`, lock-free `ConcurrentPodArena`, read-only OS `mmap`, SHA-256 & FNV-1a | `crate::core` | None (pure leaf) | All upper domains |
| **2** | 64-bit SWAR zero-copy lexing and standard `.rs` acyclic DAG parser (`generics`, single-layer fused iterators, closures, `format!`/`println!` lowering) | `crate::syntax` | `core` | `sema`, `mir`, `isa`, `link`, `emit`, `service`, `verify` |
| **3** | Polonius NLL `BitSet256` split-field borrow checking, 16-bit inter-procedural View-Mask summary engine, exhaustive `match`, causal diagnostics & `CodeFix` | `crate::sema` | `core` | `syntax`, `mir`, `isa`, `link`, `emit`, `service`, `verify` |
| **4** | Cross-module `u16` three-address MIR lowering (`ir`, `lower`, `opt`, `regalloc`, `vm`), `StackLoad`/CSE elim, `DropScopeTracker` (`impl Drop`), `SysIntrinsic`, `MirVm::execute_audited` | `crate::mir` | `core` | `syntax`, `sema`, `isa`, `link`, `emit`, `service`, `verify` |
| **5** | Pure-function ISA encoders (`x86_64` \| `aarch64` diagonally isolated, 16-arg ABI) and in-memory `Arm64VerifierVm` | `crate::isa` | `core`, `mir` | `syntax`, `sema`, `link`, `emit`, `service`, `verify` (and zero cross-ISA imports) |
| **6** | Unified static relocation, multi-module object linking, expanded ICF, suffix-merged rodata string pool, `ImageLayoutStats`, and 4-OS zero-CRT runtime synthesis | `crate::link` | `core`, `mir`, `isa` | `syntax`, `sema`, `emit`, `service`, `verify` |
| **7a** | Dynamic Win64 IAT trimming, executable container packaging (`pe` \| `elf` \| `macho`), and host W^X `jit` (`execute_audited`) (all four diagonally isolated) | `crate::emit` | `core`, `link` | `syntax`, `sema`, `mir`, `isa`, `service`, `verify` (and zero sibling emitter imports) |
| **7b** | Multi-threaded DAG parsing, cross-module `interface_hash` early cutoff, `target/.ruxcache` (`RUXCACH1` 4 MiB quota + orphan GC), LRU watermark governance, and JSON-RPC 2.0 `LspServer` | `crate::service` | `core`, `syntax`, `sema`, `mir`, `isa`, `link` | `emit`, `verify` |
| **8** | Deterministic SplitMix64 4-way differential fuzzing engine (`DifferentialFuzzer`) | `crate::verify` | `core`, `syntax`, `sema`, `mir`, `isa`, `link`, `emit` | `service` |

---

## 2. Design Matrix $[A]$

$$
\begin{Bmatrix} FR_1 \\ FR_2 \\ FR_3 \\ FR_4 \\ FR_5 \\ FR_6 \\ FR_{7a} \\ FR_{7b} \\ FR_8 \end{Bmatrix}
=
\begin{bmatrix}
X & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
X & X & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
X & 0 & X & 0 & 0 & 0 & 0 & 0 & 0 \\
X & 0 & 0 & X & 0 & 0 & 0 & 0 & 0 \\
X & 0 & 0 & X & \mathbf{D_{isa}} & 0 & 0 & 0 & 0 \\
X & 0 & 0 & X & X & X & 0 & 0 & 0 \\
X & 0 & 0 & 0 & 0 & X & \mathbf{D_{emit}} & 0 & 0 \\
X & X & X & X & X & X & 0 & X & 0 \\
X & X & X & X & X & X & X & 0 & X
\end{bmatrix}
\begin{Bmatrix} DP_1\ \text{core} \\ DP_2\ \text{syntax} \\ DP_3\ \text{sema} \\ DP_4\ \text{mir} \\ DP_5\ \text{isa} \\ DP_6\ \text{link} \\ DP_{7a}\ \text{emit} \\ DP_{7b}\ \text{service} \\ DP_8\ \text{verify} \end{Bmatrix}
$$

Where:
- $\mathbf{D_{isa}} = \text{diag}(\text{x86\_64}, \text{aarch64})$: Adding or modifying an instruction-set backend cannot touch sibling ISA encoders.
- $\mathbf{D_{emit}} = \text{diag}(\text{pe}, \text{elf}, \text{macho}, \text{jit})$: Every container emitter consumes only a relocated `LinkedImage` from `link` and remains blind to AST, MIR, ISA encoding, and sibling emitters.
- `syntax`, `sema`, and `mir` are mutually orthogonal siblings communicating solely through `core::pod_ast::AstTable`.

```mermaid
flowchart TD
    core["DP1: core\n(16B POD, 64B Signature, Arena, mmap, Hash)"]
    syntax["DP2: syntax\n(SWAR Lexer, .rs Parser)"]
    sema["DP3: sema\n(Polonius NLL, View-Mask, Diagnostics)"]
    mir["DP4: mir\n(Lowering, CTFE/Inline, Opt, RegAlloc, MirVm)"]
    isa["DP5: isa\ndiag(x86_64 | aarch64)"]
    link["DP6: link\n(Relocs, ICF, Zero-CRT Runtime)"]
    emit["DP7a: emit\ndiag(pe | elf | macho | jit)"]
    service["DP7b: service\n(Incremental DB, Watermark, LSP)"]
    verify["DP8: verify\n(4-Way Differential Fuzzer)"]

    core --> syntax
    core --> sema
    core --> mir
    core --> isa
    mir --> isa
    core --> link
    mir --> link
    isa --> link
    core --> emit
    link --> emit
    syntax --> service
    sema --> service
    link --> service
    syntax --> verify
    sema --> verify
    emit --> verify
```

---

## 3. Core Memory Layouts & Zero-Deserialization Isomorphism

### 3.1 Fixed-Size `#[repr(C)]` POD Nodes (`src/core/pod_ast.rs`)

All AST expressions and statements are stored in contiguous Structure-of-Arrays (SoA) vectors encapsulated inside `PodPool`, exposed only through lossless logical views (`ExprView`, `StmtView`):

| Type | Exact Size | Representation | Role |
| :--- | :---: | :--- | :--- |
| `Span` | `8 B` | `{ start: u32, end: u32 }` | Byte-offset source range stored in parallel arrays |
| `PodExpr` | `16 B` | `{ tag: u8, sub: u8, aux: u16, a: u32, b: u32, c: u32 }` | Encodes all `ExprView` variants (including `SubSlice`, `Try`, and `Block` at tag 22) with zero padding |
| `PodStmt` | `16 B` | `{ tag: u8, flags: u8, aux: u16, a: u32, b: u32, c: u32 }` | Encodes all `StmtView` variants (including `PathFieldAssign` at tag 14; `if`/`else` blocks stored contiguously) |
| `FunctionSignature` | `64 B` | `#[repr(C)]` digest (exact 64 B CPU cache line) | Always-resident module summary embedding `name_hash`, `semantic_hash`, `return_ty`, `param_types: [u32; 4]`, counts, span, `extra_param_digest: u32`, `self_read_mask: u16`, `self_write_mask: u16`, `param_count: u8`, `is_generic: u8`, `_reserved: u16` |

`AstTable` holds the module-level declaration contract (`imports`, `consts`, `structs`, `enums`, `traits`, `trait_impls`, `functions`, `symbols`, and `pod: PodPool`) and computes:
- **`AstTable::interface_hash()`**: 64-bit FNV-1a digest over exported signatures, struct/enum layouts, and method `(self_read_mask, self_write_mask)`—deliberately excluding function bodies so downstream modules skip recompilation when an upstream body changes without changing its interface.

### 3.2 Zero-Deserialization OS `mmap` Format (`.ruxast`)

`PodPool` writes binary snapshots with a 48-byte aligned `PodAstHeader` (`magic = *b"RUXAST01"`), followed directly by raw `PodExpr`, `PodStmt`, and `Span` arrays. `MmapAstView` (`src/core/mmap.rs`) maps these files read-only via `CreateFileMappingW`/`MapViewOfFile` on Windows and `mmap(PROT_READ, MAP_PRIVATE)` on Unix, providing $O(1)$ indexed node reads without copying or parsing.

### 3.3 Lock-Free Concurrent POD Arena (`src/core/slab_arena.rs`)

`ConcurrentPodArena` supports lock-free parallel AST allocation:
- Fixed chunk geometry: `CHUNK_SIZE = 4096` nodes per 64-byte-aligned `PodChunk`, up to `MAX_CHUNKS = 1024` (capacity 4,194,304 nodes).
- Cache-line-padded atomic counter (`CacheAlignedAtomicU32`) claimed in thread-local batches of `SLAB_BATCH_SIZE = 64` via `ThreadLocalSlab`, minimizing inter-core atomic contention.
- Strict one-way phase isolation: `ArenaPhase::WritePhase` → `seal_for_reading()` → `ArenaPhase::ReadPhase`.

### 3.4 Single-Register Packed 32-Bit Byte-Slice Handle (`&[u8]`)

Read-only byte slices are encoded in a single 32-bit value:

$$\text{handle} = (\text{rodata\_offset\_u16} \ll 16)\ |\ (\text{byte\_len} \ \&\ \text{0xFFFF})$$

- Eliminates fat-pointer doubling in the 32-bit virtual register file and spill slots.
- `SliceLen` lowers to a single mask instruction (`and eax, 0xFFFF` on x86_64; `uxth` on AArch64).
- `SliceLoadByte` performs one unsigned comparison (`cmp idx, len`) that catches both negative and out-of-bounds indices identically across `MirVm`, `HostJit`, and `Arm64VerifierVm`.

---

## 4. Machine-Enforced Architectural Guards

[`tests/axiom_guard_test.rs`](../../tests/axiom_guard_test.rs) runs on every `cargo test` invocation and enforces four structural invariants:

1. **`test_axiom_1_independence_lower_triangular_and_diagonal_matrix`**: Scans every `src/**/*.rs` file (stripping `//` comments), extracts all `crate::<domain>` references, and fails if any domain imports an unpermitted layer or if sibling ISA/emit modules reference each other.
2. **`test_axiom_2_minimal_information_pod_density_and_ssot`**: Asserts exact `size_of` invariants (`PodExpr == 16`, `PodStmt == 16`, `Span == 8`, `FunctionSignature <= 64`), asserts `pub fn sha256(` appears in exactly one file (`src/core/hash.rs`), and rejects legacy glue symbols (`FlatExprRecord`, `emit_llvm_ir`).
3. **`test_axiom_3_deep_modules_and_deslop_please_zero_warnings`**: Rejects any root-level `*deslop*` allow-list file and runs `deslop-please` (if present in `PATH`) requiring exit code `0`.
4. **`test_axiom_4_english_only_code_comments`**: Scans all `.rs` files under `src/`, `tests/`, and `samples/` to guarantee strictly English comments and compiler diagnostics.
