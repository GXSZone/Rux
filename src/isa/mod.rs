//! # DP5 `isa` — Orthogonal Instruction Set Encoding Domain ($\mathbf{D_{isa}} = \text{diag}(\text{x86\_64}, \text{aarch64})$)
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::mir`.
//! `x86_64` and `aarch64` remain mutually isolated and emit self-contained `ObjectCode` units.

pub mod aarch64;
pub mod x86_64;

use crate::core::{IsaKind, OptLevel, TargetTriple};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::MirFunction;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocTarget {
    UserFn(String),
    /// Patches a PC-relative `lea` / `adr` pointing to the first byte of user function `fn_name`.
    UserFnAddr { fn_name: String },
    RuntimePrintInt,
    RuntimePrintIntLn,
    RuntimePrintStr { str_idx: u16, newline: bool },
    RuntimePrintDynStr,
    /// Patches a packed 32-bit `(rodata_offset_u16 << 16) | len_u16` byte-slice handle immediate.
    ByteSliceHandle { str_idx: u16 },
    /// Patches a PC-relative `lea` / `adr` pointing to `strings[str_idx]` in `.rodata`.
    RodataAddr { str_idx: u16 },
    /// Patches a PC-relative `lea` / `adr` pointing to `vtables[vtable_idx]` in `.rodata`.
    VTableAddr { vtable_idx: u32 },
    /// Patches a PC-relative `lea` / `adr` pointing to `LinkedImage::code[0]` (`offset == 0`).
    ImageBaseAddr,
    RuntimeFsWrite { path_str: u16, content_str: u16 },
    RuntimeFsSize { path_str: u16 },
    RuntimeFsReadByte { path_str: u16 },
    RuntimeOsAllocPage,
    RuntimeVecGrow,
    RuntimeVecFree,
    RuntimeFsReadAll,
    RuntimeCliArgs,
    RuntimeAssertFail,
    FloatConst { bits: u64, is_f64: bool },
    RuntimePrintFloat { is_f64: bool, newline: bool },
    RuntimePrintInt64 { signed: bool, newline: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeReloc {
    /// Byte offset of the primary `call`/`bl` instruction (or immediate/lea/adr for data relocs) within `ObjectCode::code`.
    pub call_offset: usize,
    pub target: RelocTarget,
    /// Optional byte offset of the first PC-relative string address load (`lea [rip+disp32]` or `adr x0, #imm`).
    pub addr_load_offset: Option<usize>,
    /// Optional byte offset of the second PC-relative string address load (used by `RuntimeFsWrite` for `content_str`).
    pub aux_addr_load_offset: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ObjectCode {
    pub symbol_name: String,
    pub code: Vec<u8>,
    pub relocs: Vec<CodeReloc>,
    pub strings: Vec<String>,
    pub regalloc: RegAllocPlan,
}

/// Emits machine code for a single MIR function targeting the requested architecture and optimization tier.
pub fn emit_function_object(
    mf: &MirFunction,
    target: TargetTriple,
    opt: OptLevel,
) -> ObjectCode {
    match target.isa() {
        IsaKind::X86_64 => x86_64::emit_object(mf, target.abi(), opt == OptLevel::O2),
        IsaKind::AArch64 => aarch64::emit_object(mf, opt == OptLevel::O2),
    }
}
