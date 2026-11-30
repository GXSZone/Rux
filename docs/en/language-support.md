# Language Support, View-Mask Borrowing & Diagnostics

[English](language-support.md) | [简体中文](../zh-CN/language-support.md)

Rux compiles a clearly defined, statically verified subset of standard Rust (`.rs`). Programs written within this subset compile identically under both `rux` and official `rustc`—with one deliberate semantic extension: **inter-procedural View-Mask field borrowing**, which accepts provably disjoint field/method borrows that `rustc` rejects.

---

## 1. Supported Rust Language Subset

### 1.1 Items & Module System

- **Modules & imports**: `mod foo;`, `use foo::bar;`, `use foo::{a, b};`, `use foo::*;`, `crate::` / `self::` prefixes, `pub` and `pub(...)` visibility modifiers.
  - Submodules are resolved in standard Rust order: `<dir>/<name>.rs`, `<dir>/<name>/mod.rs`, or `<dir>/<entry_stem>/<name>.rs`.
  - Standard library path aliases recognized directly by the parser: `std::fs::write` → `fs_write`, `std::process::exit` → `process_exit`.
- **Attributes**: Outer `#[...]` and inner `#![...]` attributes are parsed; `#[derive(... Copy ...)]` marks structs with `is_copy = true` for ownership semantics.
- **Constants**: Top-level `const NAME: i32 = <const_expr>;` evaluated at parse time with wrapping arithmetic, bitwise, and shift operators.
- **Structs, Static `trait`s & `impl` blocks**:
  - Named-field `struct` definitions (`StructDef`), struct literals, field access (`v.x`), and field assignment (`v.x = ...`).
  - `impl Type { ... }` blocks supporting associated constructors (`Self::new(...)`), `Self` return/init syntax, shared receiver (`&self`), and mutable receiver (`&mut self`).
  - Lightweight static `trait TraitName { fn method(&self, ...); }` declarations and `impl TraitName for StructName { ... }` $O(1)$ static dispatch (zero vtable pointers), inheriting inter-procedural View-Mask field summaries and enforcing missing-method checks (`E0046`).
- **Built-in Algebraic Types (`Option<T>` / `Result<T, E>`) & `match`**:
  - Unit variants and tuple-payload variants (up to 2 pattern bindings per `MatchArm`: `bindings: [SymbolId; 2]`).
  - Built-in zero-dependency `Option<T>` (`Some(x)` / `None`) and `Result<T, E>` (`Ok(v)` / `Err(e)`) with combinators (`.is_some()`, `.is_none()`, `.is_ok()`, `.is_err()`, `.unwrap()`, `.unwrap_or(fallback)`).
  - Zero-unwinding `?` early-return operator, `if let` / `while let` destructuring sugar, and exhaustive `match` expressions over enums and scalar `i32` values (requiring a wildcard `_ => ...` arm for scalars or non-exhaustive enums).
- **Functions & Generics**:
  - Top-level `fn` definitions, up to 4 parameters in the native ABI (`args: [u8; 4]` in `MirInst::Call` / `param_types: [u32; 4]` in `FunctionSignature`).
  - Single-parameter generic functions (`fn identity<T>(x: T) -> T`) monomorphized at lowering time (`$mono_<ty>`).

### 1.2 Types

Defined in `src/core/mod.rs` (`TypeId`):

| Category | Supported Types | Representation Notes |
| :--- | :--- | :--- |
| Scalars | `i32`, `i64`, `bool`, `()` | Core arithmetic and MIR virtual registers operate on 32-bit signed values (`i32`); `usize` casts (`as usize` / `as i32`) are lowered for indexing and byte arithmetic |
| References | `&i32`, `&mut i32`, `&self`, `&mut self` | Tracked by `sema` Polonius NLL borrow checker; dereference read (`*r`) and write (`*r = v`) supported |
| Strings & Byte Slices | `&str`, `&[u8]` | `&[u8]` literals (`b"..."`) pack into a single 32-bit `(rodata_offset_u16 << 16) \| len_u16` handle supporting `.len()`, bounds-checked `[idx]`, and zero-overhead sub-slices `&bs[a..b]` / `&bs[a..]` / `&bs[..b]` |
| Dynamic Heap Vector | `Vec<i32>` | Zero-CRT OS anonymous-page doubling heap vector (`VirtualAlloc`/`VirtualFree`, `mmap`/`munmap`) stored as `[ptr_lo, ptr_hi, len, cap]`, supporting `Vec::new()`, `Vec::with_capacity(n)`, `vec![...]`, `.push(x)`, `.pop() -> Option<i32>`, `.len()`, `.is_empty()`, `.clear()`, `v[i]`, `v[i] = x`, `&v[i]`, and `for x in &v` |
| Aggregates | `struct`, `enum`, `[i32; N]`, `Option<T>`, `Result<T, E>` | Lowered to per-function aggregate stack slots (`agg_slots`) |
| Generic placeholder | `T` | Monomorphized per call site |

### 1.3 Expressions, Statements & Macros

- **Control flow**: `if` / `else if` / `else` (both statement and expression forms), `if let`, `while let`, `while`, `loop`, `for i in a..b`, `for i in a..=b`, `for x in &vec`, `break`, `continue`, `return`, and implicit tail expressions.
- **Operators**:
  - Arithmetic & bitwise: `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`
  - Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=`
  - Short-circuit boolean & logical not: `&&`, `||`, `!` (desugared at parse time without expanding 16 B POD nodes)
  - Error propagation: `expr?` (lowers `Result<T, E>` and `Option<T>` into zero-unwinding single-branch early returns)
  - Compound assignment: `+=`, `-=`, `*=`
  - Type cast: `as`
  - Explicit ownership transfer: `move`, automatic non-`Copy` moves, and aggregate mutable reborrowing (`&mut Vec<i32>` / `&mut Struct`) across calls
- **Literals**: Integer literals, `true` / `false`, string literals (`"..."`), byte-string literals (`b"..."`), and byte character literals (`b'0'`, including `\n`, `\r`, `\t`, `\0`, `\\`, `\'`, `\"`).
- **Compile-time formatted output (`print!` / `println!`)**:
  - Format strings supporting `{}` / `{:?}` placeholders and `{{` / `}}` escapes are split at parse time (`src/syntax/macros.rs`) into flat `StmtView::Print` sequences—eliminating `core::fmt::Formatter` vtables and formatting machinery.
- **Zero-CRT OS Intrinsics** (`src/mir/mod.rs` — `SysIntrinsic`):
  - `fs_write(path, content) -> i32` (also reachable via `use std::fs::write;`)
  - `fs_size(path) -> i32`
  - `fs_read_byte(path, index) -> i32`
  - `os_alloc_page(bytes) -> i32`

---

## 2. Inter-Procedural View-Mask Field Borrowing

### 2.1 The `rustc` Whole-Receiver Lockout Problem

In standard `rustc`, method signatures do not expose which fields of `self` a method accesses. Consequently, holding a mutable borrow to a single field locks the entire struct across method boundaries:

```rust
let cache_slot: &mut i32 = &mut engine.cache;
let allowed: i32 = engine.max_allowed(); // reads only `self.limit` -> rustc E0502
engine.record_hit(3);                    // writes only `self.telemetry_hits` -> rustc E0499
*cache_slot += allowed;
```

See [`samples/view_borrow_killer.rs`](../../samples/view_borrow_killer.rs) for the complete runnable example.

### 2.2 Fixed-Point Bitmask Inference (`src/sema/view_mask.rs`)

Rux resolves this statically with zero runtime cost:

1. **Per-method field scan**: For every `impl` method with a `self` receiver, `compute_method_view_masks` walks its statements and expressions, marking each direct field read in `read_mask: u8` and each field write (or `&mut self.field` borrow) in `write_mask: u8`.
   - Any whole-`self` read sets `read_mask = 0xFF`; any whole-`self` write, `&mut self` reborrow, or move sets `write_mask = 0xFF` (conservative soundness fallback).
2. **Transitive fixed-point closure**: Self-calls (`self.other_method(...)`) are recorded as edges and propagated iteratively until convergence:
   $$\text{read}(f) \leftarrow \text{read}(f) \cup \text{read}(g), \quad \text{write}(f) \leftarrow \text{write}(f) \cup \text{write}(g)$$
3. **Zero-bloat signature embedding**: `populate_ast_view_masks` writes `(self_read_mask, self_write_mask)` directly into the 56-byte `FunctionSignature` (and into `AstTable::interface_hash()` so incremental builds invalidate callers whenever a callee's field footprint changes).
4. **Call-site conflict check**: When `obj.method(...)` is invoked while field loans on `obj` are live, `BorrowChecker::check_method_view_call` checks each touched field bit in $O(1)$:
   - `writes && mutable_loan(field)` → `E0499`
   - `writes && shared_loan(field)` → `E0502`
   - `reads && mutable_loan(field)` → `E0502`
   - Strictly disjoint active loans → allowed and counted in `SemaReport::interproc_view_borrows`.

### 2.3 View-Mask Granularity & Bounds

- Masks are 8-bit (`u8`): fields at ordinals `0..7` map to individual bits `1 << 0` through `1 << 7`; any field at ordinal `>= 7` conservatively shares bit 7 (`pos.min(7)`). This preserves soundness (never misses a conflict) while keeping `FunctionSignature` at exactly 56 bytes.

---

## 3. Diagnostic Codes & Causal Rendering

`DiagnosticRenderer` (`src/sema/diagnostic.rs`) formats single-span and multi-span causal diagnostics (`--> path:line:col`), pairing Polonius NLL loan lifetimes with `[1]` loan origin, `[2]` conflict site, and `[3]` NLL last-use release point, plus Damerau-Levenshtein typo suggestions (`suggest_closest`) and machine-applicable `CodeFix` patches.

| Code | Domain | Condition | Auto-Fix / Causal Labels |
| :--- | :--- | :--- | :--- |
| `E0001` | `syntax` | Syntax parse error (`ParseError`) | Primary span caret underline |
| `E0004` | `sema` | Non-exhaustive `match` (empty arms, missing enum variants, or missing `_` on scalar match) | Enum definition label + `CodeFix` inserting missing arms or `_ => 0,` |
| `E0046` | `sema` | Missing required method in `impl Trait for Struct` | Identifies missing trait method name |
| `E0268` | `sema` | `break` or `continue` outside a loop | Primary span |
| `E0382` | `sema` | Use, read, borrow, or method call on a moved value | 2-point causal chain (`[1]` move origin → `[2]` use after move) |
| `E0384` | `sema` | Assigning to an immutable binding, struct field, or array element | 2-point causal hint (`[1]` immutable declaration → `[2]` mutation) + `let mut` help |
| `E0425` | `sema` | Undefined variable or function in scope | Damerau-Levenshtein suggestion + `CodeFix` |
| `E0499` | `sema` | Second simultaneous `&mut` borrow (variable, field, or conflicting View-Mask method write) | 3-point Polonius NLL causal chain |
| `E0502` | `sema` | Simultaneous `&` and `&mut` borrow (variable, field, whole-struct, View-Mask conflict, or `Vec::push`/`clear` reallocation while element ref live) | 3-point Polonius NLL causal chain |
| `E0503` | `sema` | Reading variable, field, or array element while mutably borrowed | 3-point Polonius NLL causal chain |
| `E0505` | `sema` | Moving out of a currently borrowed value | 3-point Polonius NLL causal chain |
| `E0506` | `sema` | Assigning to a variable, field, or array element while borrowed | 3-point Polonius NLL causal chain |
| `E0594` | `sema` | Assigning through a shared reference (`*r = ...` behind `&`) | Causal hint |
| `E0596` | `sema` | Mutably borrowing an immutable binding, field, or `&mut self` receiver | 2-point causal hint + `let mut` help |
| `E0599` | `sema` | Unknown variant in `match` arm for an enum | Damerau-Levenshtein variant suggestion + `CodeFix` |
| `E0609` | `sema` | Unknown field accessed or assigned on a struct | Damerau-Levenshtein field suggestion + `CodeFix` |

---

## 4. Explicit Limitations & Non-Goals (vs. `rustc`)

To keep Rux's scope transparent and predictable, the following limitations apply in `0.1.0`:

- **No full `std`, `alloc`, dynamic trait objects (`dyn Trait`), closures, async/await, or procedural macros**: Lightweight static `trait` dispatch and built-in `Vec<i32>` / `Option<T>` / `Result<T, E>` are supported alongside the built-in zero-CRT intrinsics (`print!`, `println!`, `fs_*`, `os_alloc_page`) and documented `std::fs::write` / `std::process::exit` aliases.
- **No floating-point (`f32`/`f64`) or generic `String`/`HashMap`**: Numeric computation is 32-bit signed integer (`i32`) based, paired with dynamically growing `Vec<i32>`, fixed-size `[i32; N]` arrays, and read-only `&[u8]` byte sub-slices.
- **Parameter & register limits**:
  - Functions take at most 4 register arguments (`[u8; 4]`).
  - Per-function MIR virtual registers are indexed by `u8` (max 256); `BorrowChecker` tracks loans in `BitSet256` (128 variable bits + 128 dynamic field-loan bits).
  - Packed `&[u8]` handles address up to 64 KiB of read-only data per image (`u16` offset and `u16` length).
  - Struct View-Mask bitmasks distinguish the first 8 fields individually; fields beyond index 7 conservatively share bit 7.
- **No DWARF/PDB debug info or stack unwinding**: Emitted binaries intentionally omit CRT startup, panic unwinding tables, and debug symbol tables to minimize binary size.
