# Compiler Pipeline Deep Dive

[English](compiler-pipeline.md) | [简体中文](../zh-CN/compiler-pipeline.md)

This document traces a `.rs` source file (or multi-module Cargo project) from raw UTF-8 bytes to native machine code across Rux's compilation stages.

```mermaid
flowchart LR
    Src[".rs / Cargo dir"] --> Lex["syntax::SwarLexer\n(64-bit SWAR)"]
    Lex --> Parse["syntax::PodParser\n(Acyclic DAG + Generics + Closures)"]
    Parse --> Sema["sema\n(16b View-Mask + Polonius BitSet256)"]
    Sema --> Mir["mir::{ir, lower, opt}\n(u16 3-addr MIR + sret + impl Drop)"]
    Mir --> Opt["mir::{ctfe_inline, opt}\n(Inline -> CTFE -> Fold -> CSE/LoadElim -> RegBitSet DCE)"]
    Opt --> Reg["mir::LinearScanRegAlloc\n(Poletto-Sarkar u16)"]
    Reg --> Isa["isa::{x86_64, aarch64}\n(16-Param ABI + Branch Fusion)"]
    Isa --> Link["link::StaticLinker\n(Relocs + ICF + Suffix Rodata + Zero-CRT Runtime)"]
    Link --> Emit["emit::{pe, elf, macho, jit}\n(Dynamic IAT PE / ELF / Mach-O / W^X JIT)"]
```

---

## Stage 1: Frontend — SWAR Lexing & 16 B POD Parsing (`src/syntax/`)

- **64-Bit SWAR Lexer (`src/syntax/lexer.rs`)**:
  - `SwarLexer::tokenize` scans UTF-8 input in a single pass with zero heap string allocations per token—each `Token` stores `(TokenKind, Span)` referencing byte offsets into the source slice.
  - Whitespace skipping fast-paths 8 consecutive ASCII spaces (`0x2020_2020_2020_2020u64`) using a single `u64` word compare before falling back to per-byte whitespace and `//` line-comment skipping.
  - Recognizes `b"..."` byte-string literals and `b'c'` single-byte integer literals ahead of identifiers.
- **Acyclic 5-Layer DAG Parser, Generics & Closures (`items.rs` → `parser.rs` → `types.rs` → `state.rs` → `{generics, sugar, macros, lexer}.rs`)**:
  - Parses standard Rust top-level items (`mod`, `use`, `use crate::mod::{...}`, `const`, `struct`, `enum`, `trait`, `impl`, `fn`) and operator precedence directly into `AstTable` and `PodPool`.
  - `generics.rs` eagerly monomorphizes user generic `struct`/`enum`/`impl<T>`/`fn<T>` items (supporting turbofish `::<T>` and nested `>>` splitting), while `state.rs` bridges nested monomorphization via a cycle-free function-pointer hook (`parse_mono_items`) to preserve strict acyclic module layering.
  - `iter.rs` fuses single-layer iterator chains (`.iter()`, `.copied()`, `.enumerate()`, `.map()`, `.filter()`, `.fold()`, `.sum()`, `.count()`, `.collect::<Vec<_>>()`) and `for (k, v) in &map` directly into compact `StmtView::While` loops without adapter structs.
  - Short-circuit `&&` / `||`, unary `!`, `for i in a..b` / `a..=b`, `for x in &vec`, `if let`, `while let`, `vec![...]`, 2-tuples `(A, B)`, `loop`, compound assignments (`+=`, `-=`, `*=`), and closures (`|x| ...`, `move |x| ...` desugared into `#[derive(Copy)] __ClosureEnv_N` + `&self` calls) lower into 16 B `PodExpr` / `PodStmt` variants without expanding POD size.
- **Zero-Vtable `print!` / `println!` / `format!` Lowering (`src/syntax/macros.rs`)**:
  - `split_format_string` partitions format strings into literal runs and `{}` / `{:?}` placeholders (preserving `{{` / `}}` escapes), emitting flat `StmtView::Print` sequences for `print!`/`println!` or `String::new()` + `push_str` / `__rux_push_int` concatenation for `format!(...)`.

---

## Stage 2: Semantic Analysis — View-Mask & Polonius NLL (`src/sema/`)

1. **`populate_ast_view_masks` (`src/sema/view_mask.rs`)**: Computes transitive 16-bit `(self_read_mask, self_write_mask)` bitmasks (`u16`) for every `impl` method and writes them into `FunctionDef` / 64 B `FunctionSignature`.
2. **`SemaAnalyzer::analyze` (`src/sema/mod.rs`)**:
   - Precomputes per-variable `last_use_stmt` (extending lifetimes to enclosing loop anchors) so Polonius Non-Lexical Lifetimes (NLL) release loans immediately after a reference holder's final use.
   - Tracks mutability, shared loans, mutable loans, and moves in 256-bit `BitSet256` masks (`words: [u64; 4]`)—bits `0..127` for variables (`sym.0 & 127`) and bits `128..255` dynamically allocated for `(base, field)` pairs (with statement-end release of anonymous temporary loans via `stmt_temp_loans`).
   - Uses hardware `trailing_zeros` (`first_intersecting_bit`) to pinpoint conflicting loan bits in $O(1)$ and construct 3-point causal diagnostic chains (`[1]` loan origin → `[2]` conflict → `[3]` NLL last use), including `Vec::push`/`clear` reallocation dangling-reference interception (`E0502`).
   - Verifies trait completeness (`E0046`), `match` exhaustiveness (`E0004`), struct field existence (`E0609`), enum variant validity (`E0599`), and identifier scopes (`E0425`), synthesizing Damerau-Levenshtein `CodeFix` patches.

---

## Stage 3: MIR Lowering & Five-Stage Optimization (`src/mir/`)

### 3.1 Three-Address MIR (`src/mir/ir.rs`, `lower.rs`, `vec_str.rs`, `agg_help.rs`)

`MirLowerer` lowers single modules (`lower_module`) or multi-module programs (`lower_program`) into self-contained `MirFunction` units carrying their own `callees: Vec<String>` and `strings: Vec<String>` tables, using **`u16`** virtual register and stack slot indices, inline call-stack dual-watermark reclamation (`reg_watermark` / `agg_watermark`), and statement-boundary dead temporary register recycling.

Core `MirInst` / `MirVecOp` operations:
- Values & registers: `LoadImm`, `LoadParam`, `MoveReg`, `BinOp`
- Packed byte slices: `LoadByteSlice`, `SliceLen`, `SliceLoadByte` (sub-slices `&bs[a..b]` lower via pure ALU bit-packing with zero branches or heap allocation)
- OS-paged dynamic vectors, zero-CRT strings, open-addressed hash maps & RAII reclamation (`MirVecOp`, `HashMapBuilder`, `DropScopeTracker`):
  - `Vec<i32>`: `Init`, `Push`, `PopOption`, `Get`, `Set`, `Free`
  - Generic multi-slot `Vec<Struct>` / `Vec<Enum>`: `PushSlots`, `GetSlots`, `SetSlots`
  - Zero-CRT `String`, `&str`, `&[u8]` & `HashMap<K, V>`: unified 4-slot `[ptr_lo, ptr_hi, len, cap]` string/slice descriptors (`InitStaticStr` with `cap == 0` for static `.rodata` views), `PushByte`, `GetByte`, `PrintDynStr`, `AllocZero` (open-addressed Split-FNV buckets with tombstones and cascading key reclamation)
  - Scope-accurate LIFO RAII `DropScopeTracker`: emits `MirVecOp::Free` and user `impl Drop` calls (`DropResource::{UserDrop, StructFields, EnumVariants, ArrayElems}`) on block exit, `break`/`continue`/`return`/`?` early exit, variable overwrite, and shared single-point inline exit cleanup.
- Aggregate stack slots & pointer ABI: `StackLoad`, `StackStore`, and `MirPtrOp::{LoadParamPtr, CopyFromPtr, CopyToPtr}` supporting nested struct field offsets, dynamic array indexing, multi-slot aggregate `match` arms, `Option`/`Result` + `?` early returns, cross-function `&mut` reborrowing, and generalized non-inline aggregate `sret` (`src/mir/lower/sret.rs`).
- Calls & I/O: `Call` (up to **16** arguments with `ptr_arg_mask: u16`), `SysCall(SysIntrinsic)` (`FsReadAll`, `CliArgCount`, `CliArgAt`, `AssertFail`, plus low-level `fs_*` / `os_alloc_page`), `PrintInt`, `PrintStr`.
- Control flow: `Label`, `Jump`, `JumpIfZero`, `Ret`.

### 3.2 Optimization Pipeline (`OptLevel::O2`)

When `--opt` / `--release` / `-O2` is enabled:

1. **Leaf-Function Inlining (`src/mir/ctfe_inline.rs`)**:
   - Inlines eligible non-recursive leaf functions (`<= 36` instructions, `agg_slots == 0`, no strings/calls/syscalls/stack accesses) across `u16` virtual registers, then re-runs intraprocedural optimization.
2. **Bounded Compile-Time Function Evaluation — CTFE (`src/mir/ctfe_inline.rs`)**:
   - Discovers pure functions via fixed-point analysis (no `Print*`, `SysCall`, or byte-slice memory reads, and all callees pure).
   - Evaluates constant-argument call sites (including recursive pure functions such as `fib_rec(10)`) using `MirVm` under deterministic limits (`CTFE_STEP_BUDGET = 20_000`, `CTFE_MAX_DEPTH = 64`), replacing the call with a single `LoadImm`.
3. **Constant, Copy & Algebraic Folding + Strength Reduction (`src/mir/opt.rs`)**:
   - Intraprocedural fixed-point loop performing constant propagation, copy resolution, constant `BinOp` folding via `MirVm::eval_binop`, algebraic identities, and power-of-two multiplication strength reduction (`x * 2^k` → `x << k`).
4. **Redundant `StackLoad` Elimination & Local Block CSE (`src/mir/opt.rs`)**:
   - Performs store-to-load and load-to-load forwarding across aggregate stack slots (invalidated safely at `Call`, `CopyFromPtr`, and `MirVecOp` boundaries) plus local block Common Subexpression Elimination.
5. **Jump Threading, Unreachable Pruning, `RegBitSet` DCE & Canonical Renumbering (`src/mir/opt.rs`)**:
   - Collapses short-circuit boolean join blocks, removes unreachable blocks, runs dynamic `u16` backward-liveness DCE via `RegBitSet`, and executes `pass_canonical_renumber` (dense `0..N` vreg & `0..M` label renumbering) to maximize downstream ICF hits.

*(A 6th backend peephole stage—single-use compare-and-branch fusion—runs during ISA code generation below.)*

### 3.3 Linear-Scan Register Allocation (`src/mir/regalloc.rs`)

`LinearScanRegAlloc::allocate` implements Poletto-Sarkar linear scan with loop back-edge live-range extension:

| Architecture | Leaf Function Pool | Non-Leaf (Caller) Pool | Spill Handling |
| :--- | :--- | :--- | :--- |
| `x86_64` | 7 registers (`r10d`, `r11d`, `ebx`, `r12d`–`r15d`) | 5 callee-saved (`ebx`, `r12d`–`r15d`) | Longest-live-end spill to 32-bit stack slots |
| `AArch64` | 10 registers (`w12`–`w15`, `w19`–`w24`) | 6 callee-saved (`w19`–`w24`) | Longest-live-end spill to 32-bit stack slots |

---

## Stage 4: Orthogonal ISA Code Generation (`src/isa/`)

Both backends implement `emit_function_object` independently and produce a self-contained `ObjectCode` containing machine bytes, `Vec<CodeReloc>`, local strings, and the `RegAllocPlan`:

- **`src/isa/x86_64/mod.rs`**: Supports both **Win64** (`rcx, rdx, r8, r9` + 32 B shadow space + stack slots for params 4..15) and **SysV AMD64** (`rdi, rsi, rdx, rcx, r8, r9` + stack slots for params 6..15) calling conventions, unsigned division/comparison/logical-shift (`div`, `jb`/`ja`, `shr`), compact `disp8` `[rbp+disp]` encoding, `push imm8; pop` constant tightening, 2-pass `rel8` short-branch relaxation, shared epilogue tail merging, and `-O2` single-use `cmp` + `jcc` branch fusion.
- **`src/isa/aarch64/mod.rs`**: Emits ARMv8-A A64 encodings under **AAPCS64** (`w0`–`w7` / `x0`–`x7` register arguments for params 0..7 + stack slots for params 8..15), unsigned `udiv`/`lsr`/`b.lo`/`b.hi`, and single-use `cmp` + `b.cond` branch fusion at `-O2`.
- **`src/isa/aarch64/verifier.rs` (`Arm64VerifierVm`)**: Decodes and executes linked AArch64 machine code directly on any host (e.g., Windows/Linux x86_64) with a 64 KiB isolated stack, page-recycling anonymous mmap arena (64 KiB → 16 MiB with `munmap` free-block reuse), `svc #0` Linux/Darwin file & stdout syscall emulation (`openat`/`open`, `read`, `pread`, `lseek`, `close`, `write`), CLI args, `execute_with_report` (`live_mmap_allocs`), and a 5,000,000-instruction step budget.

---

## Stage 5: Static Linking, ICF & Zero-CRT Runtime Synthesis (`src/link/`)

`StaticLinker` (`src/link/linker.rs`) unifies all linking concerns before container emission:

1. **Reachable-Function Call-Graph GC (`-O2` Link-Time GC)**: At `OptLevel::O2`, traverses direct `UserFn` call edges from the entry point (`compute_reachable_objects`) to strip inlined-away or unreferenced function bodies.
2. **Expanded Identical Code Folding (ICF)**: Computes a 64-bit FNV-1a fingerprint over each retained function's machine bytes, canonicalized relocations, and referenced strings; identical functions share a single code body and alias their symbol offsets (`IcfReport`).
3. **Suffix-Merged Read-Only Data Pool**: `append_string_pool` sorts strings by descending length and shares offsets via `ends_with` suffix matching with NUL termination, patching `ByteSliceHandle` immediates and `RodataAddr` / `ImageBaseAddr` PC-relative `lea`/`adr` instructions.
4. **On-Demand Zero-CRT Runtime Synthesis (`src/link/runtime/`)**:
   - Synthesizes only the runtime helpers actually referenced (`print_str`, `print_i32`, `fs_write`, `fs_size`, `fs_read_byte`, `fs_read_all`, `cli_args`, `assert_fail`, `os_alloc_page`, `vec_grow`, `vec_free`) in pure machine code and populates `ImageLayoutStats` (`user_code_bytes`, `runtime_stub_bytes`, `rodata_bytes`, `function_spans`), keeping `.text` strictly read-execute (`RX`):
     - **Windows x86_64**: Calls only `KERNEL32.dll` IAT slots referenced by `win64_iat_patches` (e.g., `VirtualAlloc`/`VirtualFree`, `CreateFileA`/`ReadFile`/`WriteFile`, `GetCommandLineA`, `ExitProcess`).
     - **Linux x86_64 / Linux AArch64 / macOS AArch64**: Emits direct `syscall`, `svc #0`, and Darwin `svc #0x80` instructions respectively (with native `mmap`/`munmap` growth and reclamation).
     - **Host JIT**: In-memory trampolines targeting `HostRuntimeCallbacks` Rust function pointers and the `JIT_VEC_ARENA` with live-allocation zero-leak tracking and `test_fail_fn`.
5. **Relocation Patching**: Resolves all `UserFn`, runtime helper, and data relocations in one pass, producing a self-contained `LinkedImage`.

---

## Stage 6: Executable Containers & Host W^X JIT (`src/emit/`)

Each backend consumes only `&LinkedImage` and `(arg0, arg1)` default CLI arguments:

| Module | Target(s) | Format & Startup Details |
| :--- | :--- | :--- |
| `src/emit/pe.rs` (`PeEmitter`) | `x86_64-windows` | PE32+ executable at image base `0x140000000` with minimal `.text` + dynamically trimmed `.idata` (emitting only active `KERNEL32.dll` IAT slots and Hint/Name strings), `GetCommandLineA` CLI parser, and `ExitProcess` return. |
| `src/emit/elf.rs` (`ElfEmitter`) | `x86_64-linux`, `aarch64-linux` | Compact static ELF64 at `0x00400000` with single `PT_LOAD` segment, `_start` parsing `argc`/`argv` from the Linux initial stack, and direct `exit` syscall. |
| `src/emit/macho.rs` (`MachOEmitter`) | `aarch64-macos` | Apple Silicon Mach-O 64 with 16 KiB segment alignment, `LC_MAIN` dynamic `argc`/`argv` parser, and embedded `LC_CODE_SIGNATURE` ad-hoc SHA-256 signature (reusing SSOT `core::hash::sha256`). |
| `src/emit/jit.rs` (`JitExecutor`) | Host CPU | Allocates writable virtual memory, copies `LinkedImage::code`, switches page protection to `RX` (enforcing W^X), invokes the compiled entry point natively, captures stdout via thread-local buffers, and audits `live_allocs` + `assertion_failed` via `execute_audited`. |
