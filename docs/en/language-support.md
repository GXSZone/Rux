# Language Support

Rux supports a broad, practical subset of pure Rust used across systems programming, multi-crate Cargo workspaces, and compiler front-end code itself.

## Core Language Features

- **Types & Primitives**: Signed/unsigned integers (`i8`..`i128`, `u8`..`u128`, `isize`, `usize`), IEEE-754 `f32`/`f64`, `bool`, `char`, `&str`, `&[T]`/`&mut [T]`, byte literals (`b'x'`), byte-string literals (`b"..."`) including pattern matching against `&[u8]`, arrays, tuples, raw pointers (`*const T`, `*mut T`), and zero-sized types (`()`).
- **ADTs & Memory Layouts**: `struct`, tuple structs, unit structs, `enum` with payloads and explicit discriminants, `union`, `#[repr(C)]`, `#[repr(transparent)]`, `#[repr(packed)]`, `#[repr(align(N))]`, `#[repr(u8..u64)]`, `size_of`, `align_of`, `transmute`.
- **Traits, Generics & Polymorphism**: Parametric generics, `impl Trait`, `dyn Trait` fat-pointer vtables (including `dyn Fn` / `dyn FnMut` / `dyn FnOnce` and `Drop` slot), associated types, trait bounds, GATs, HRTBs (`for<'a>`), coherence checks, and standard trait derivations (`#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ...)]`).
- **Control Flow & Pattern Matching**: `match` with struct/tuple/enum/or-patterns/range-patterns/guards/`ref` bindings, `if let`, `while let`, `let ... else`, labeled loops, `?` try operator on `Option`/`Result`, closures with borrow/move capture analysis, and `{ if ... { ... } else { ... } }` expression blocks.
- **Ownership & Borrowing**: Non-lexical lifetimes (NLL), partial moves, RAII `Drop` scope tracking, split-field mutable borrowing (`view_mask`), `ManuallyDrop`, and `std` smart pointers (`Box`, `Rc`, `Arc`, `Cell`, `RefCell`).

## Systems, Concurrency & Standard Library

- **Unsafe, FFI & Low-Level Intrinsics**: `unsafe` blocks/functions, `extern "C"` blocks & functions (variadics, struct sret/eightbyte Win64/SysV64/AAPCS64 marshaling), `#[no_mangle]`, `asm!` inline assembly (`x86_64` & `aarch64`), and 32/64-bit `std::sync::atomic` operations (`AtomicBool`, `AtomicI32/64`, `AtomicU32/64`, `AtomicUsize`, CAS, `fence`).
- **Async / Await**: Zero-allocation state-machine lowering (`async fn`, `.await`, `Poll`, `Context`, `Waker`, `Send` auto-trait checks, slot aliasing, and state-aware mid-flight `Drop`).
- **Collections & Std Runtime**: `Vec`, `VecDeque`, `String`, `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`, `Option`/`Result` combinators (`map`, `and_then`, `copied`, `unwrap_or_default`, etc.), `Iterator` combinator fusion (`iter`, `bytes`, `chars`, `windows`, `chunks`, `filter`, `map`, `enumerate`, `fold`, `collect`), `OnceLock`, `Mutex`, `RwLock`, `Condvar`, `mpsc`, `thread::spawn`, `panic::catch_unwind`, `std::fs`, `std::io`, `std::path`, `std::env`, `std::process::Command`, and `std::net` (`TcpListener`/`TcpStream`/`UdpSocket`).
- **Macros & Modules**: Hygienic `macro_rules!` (with TT munchers and `#[macro_export]`), `format!` / `println!` / `eprintln!` / `write!` / `include_str!` / `cfg!`, nested inline/external `mod`, `#[path = "..."]`, `#[cfg(...)]`, `extern crate`, and dynamic native `proc-macro` dylib execution.
