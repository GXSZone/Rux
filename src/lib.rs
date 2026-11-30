//! # Rux — Orthogonal Zero-Dependency Native Rust Compiler Built on MIT Axiomatic Design
//!
//! Enforces a strictly lower-triangular and block-diagonal design matrix `[A]`:
//! - `core -> syntax -> sema`
//! - `core -> mir -> isa -> link -> emit`
//! - `service -> {core, syntax, sema, mir, isa, link}`
//! - `verify -> {core, syntax, sema, mir, isa, link, emit}`

pub mod core;
pub mod emit;
pub mod isa;
pub mod link;
pub mod mir;
pub mod sema;
pub mod service;
pub mod syntax;
pub mod verify;
