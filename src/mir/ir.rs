//! Three-address MIR instruction set and function/module container types.

use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::cold_meta::{AsmDir, AsmOptions, InlineHint};
use crate::core::ext_meta::ExternAbi;
use crate::core::{BinaryOp, SymbolId};
use std::collections::HashMap;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MirOptStats {
    pub raw_inst_count: usize,
    pub opt_inst_count: usize,
    pub constants_folded: usize,
    pub algebraic_simplified: usize,
    pub copies_propagated: usize,
    pub branches_folded: usize,
    pub dead_insts_removed: usize,
    pub inlined_calls: usize,
    pub const_eval_calls: usize,
    pub passes_run: usize,
}

impl MirOptStats {
    pub fn reduction_percent(&self) -> f64 {
        if self.raw_inst_count == 0 {
            0.0
        } else {
            let saved = self.raw_inst_count.saturating_sub(self.opt_inst_count);
            (saved as f64 / self.raw_inst_count as f64) * 100.0
        }
    }
}

/// Built-in zero-libc operating system intrinsics lowered directly to native syscalls / Win64 IAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysIntrinsic {
    /// `fs_write(path, content) -> i32` (returns bytes written, or `-1` on failure)
    FsWrite { path_str: u16, content_str: u16 },
    /// `fs_size(path) -> i32` (returns file length in bytes, or `-1` on failure)
    FsSize { path_str: u16 },
    /// `fs_read_byte(path, index) -> i32` (returns byte `0..=255` at offset, or `-1` on EOF/error)
    FsReadByte { path_str: u16, index_reg: u16 },
    /// `os_alloc_page(bytes) -> i32` (allocates, probes, and releases anonymous OS pages; returns aligned size or `-1`)
    OsAllocPage { size_reg: u16 },
    /// `fs_read_all(path_slot) -> Result<String|Vec<u8>, i32>` (writes to `dst_vec_slot` 4-slot descriptor)
    FsReadAll {
        path_slot: u16,
        dst_vec_slot: u16,
        is_string: bool,
    },
    /// `cli_argc() -> i32`
    CliArgCount { dst: u16 },
    /// `cli_arg(idx_reg) -> String` (writes to `dst_str_slot` 4-slot descriptor)
    CliArgAt { idx_reg: u16, dst_str_slot: u16 },
    /// `__rux_assert_fail(line: u32)` (exits 101 in standalone or sets test-failed flag in VM/JIT)
    AssertFail { line: u32 },
}

/// Zero-CRT OS page-backed `Vec<T>` & `String` operations over a 4-slot (16-byte) stack descriptor:
/// `[slot+0: ptr_lo, slot+1: ptr_hi, slot+2: len, slot+3: cap]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirVecOp {
    /// Zero-initializes the 16-byte stack descriptor (`ptr = 0, len = 0, cap = 0`).
    Init { base_slot: u16 },
    /// Initializes a 4-slot read-only static slice view `[ptr_lo, ptr_hi, len, cap=0]` from `strings[str_idx]`.
    InitStaticStr { base_slot: u16, str_idx: u16 },
    /// Appends 32-bit `val_reg` to `Vec<i32>`, calling `__rux_rt_vec_grow(desc, 4)` when `len == cap`.
    Push { base_slot: u16, val_reg: u16 },
    /// Pops into an `Option<i32>` 2-slot stack aggregate (`[0, 0]` if empty, `[1, val]` otherwise).
    PopOption { base_slot: u16, dst_opt_slot: u16 },
    /// Bounds-checked element read: `dst = (index < len) ? ptr[index] : 0`.
    Get {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
    },
    /// Unchecked element read: `dst = ptr[index]` (BCE fast-path).
    GetUnchecked {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
    },
    /// Bounds-checked element write: `if index < len { ptr[index] = val_reg }`.
    Set {
        base_slot: u16,
        index_reg: u16,
        val_reg: u16,
    },
    /// Unchecked element write: `ptr[index] = val_reg` (BCE fast-path).
    SetUnchecked {
        base_slot: u16,
        index_reg: u16,
        val_reg: u16,
    },
    /// Appends a multi-slot aggregate element (`stride_slots * 4` bytes) from `src_slot`.
    PushSlots {
        base_slot: u16,
        src_slot: u16,
        stride_slots: u16,
    },
    /// Bounds-checked multi-slot element read into stack slots `[dst_slot..dst_slot+stride_slots]`.
    GetSlots {
        dst_slot: u16,
        base_slot: u16,
        index_reg: u16,
        stride_slots: u16,
    },
    /// Bounds-checked multi-slot element write from stack slots `[src_slot..src_slot+stride_slots]`.
    SetSlots {
        base_slot: u16,
        index_reg: u16,
        src_slot: u16,
        stride_slots: u16,
    },
    /// Single-slot field read from a multi-slot element: `dst = ptr[index * stride_slots + field_offset_slots]`.
    GetSlotField {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
        stride_slots: u16,
        field_offset_slots: u16,
    },
    /// Single-slot field write into a multi-slot element: `ptr[index * stride_slots + field_offset_slots] = src`.
    SetSlotField {
        base_slot: u16,
        index_reg: u16,
        src: u16,
        stride_slots: u16,
        field_offset_slots: u16,
    },
    /// Appends a single byte (`byte_reg & 0xFF`) to a zero-CRT `String`, growing with `elem_bytes = 1`.
    PushByte { base_slot: u16, byte_reg: u16 },
    /// Bounds-checked byte load (`u8 as i32`) from `String` at `index_reg`.
    GetByte {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
    },
    /// Prints a dynamic zero-CRT `String` slice `(ptr, len)` via `__rux_rt_print_str`.
    PrintDynStr { base_slot: u16 },
    /// Allocates a zero-initialized anonymous page table preserving any requested `cap` hint
    /// in `stack[base_slot + 3]` and sets `len = cap` so `0..cap` is indexable via `GetSlots`/`SetSlots`.
    AllocZero { base_slot: u16, stride_slots: u16 },
    /// Releases the OS anonymous page backing `stack[base_slot..base_slot+4]` and zeroes the descriptor.
    Free { base_slot: u16, elem_bytes: u16 },
}

/// Operations for passing and copying 64-bit frame pointers across non-inlined MIR calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirPtrOp {
    /// Stores 64-bit native ABI pointer parameter `param_idx` into `agg_slots[ptr_slot..ptr_slot+2]`.
    LoadParamPtr { ptr_slot: u16, param_idx: u8 },
    /// Copies `slot_count` 32-bit words from `*agg_slots[ptr_slot..ptr_slot+2]` into `agg_slots[dst_slot..]`.
    CopyFromPtr {
        dst_slot: u16,
        ptr_slot: u16,
        slot_count: u16,
    },
    /// Writes `slot_count` 32-bit words from `agg_slots[src_slot..]` back to `*agg_slots[ptr_slot..ptr_slot+2]`.
    CopyToPtr {
        ptr_slot: u16,
        src_slot: u16,
        slot_count: u16,
    },
    /// Stores address of `agg_slots[base_slot + (has_index ? regs[index_reg] : 0)]` into `agg_slots[ptr_slot..ptr_slot+2]`.
    AddrOfSlot {
        ptr_slot: u16,
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
    },
    /// Computes `dst_ptr = src_ptr + (word_offset + (has_index ? regs[index_reg] : 0)) * 4` bytes.
    OffsetPtr {
        dst_ptr_slot: u16,
        src_ptr_slot: u16,
        word_offset: u16,
        index_reg: u16,
        has_index: bool,
    },
    /// Stores address of heap Vec element `vec_slot.ptr + regs[index_reg] * stride_slots * 4` into `agg_slots[ptr_slot..ptr_slot+2]`.
    AddrOfVecElem {
        ptr_slot: u16,
        vec_slot: u16,
        index_reg: u16,
        stride_slots: u16,
    },
    /// Computes `dst_ptr = src_ptr + static_bytes + (has_index ? (regs[index_reg] as i64) * elem_bytes : 0)`
    /// using out-of-line [`MirPtrOffsetSpec`] stored in `MirFunction::ptr_offsets[spec_idx]`.
    OffsetBytes {
        spec_idx: u32,
        index_reg: u16,
        has_index: bool,
    },
    /// Byte-accurate scalar integer load from `*(ptr_slot + byte_offset)` for 1/2/4/8-byte widths.
    LoadFromPtrBytes {
        dst: u16,
        ptr_slot: u16,
        byte_offset: u32,
        width_bytes: u8,
        signed: bool,
    },
    /// Byte-accurate scalar integer store to `*(ptr_slot + byte_offset)` for 1/2/4/8-byte widths.
    StoreToPtrBytes {
        ptr_slot: u16,
        byte_offset: u32,
        src: u16,
        width_bytes: u8,
    },
    /// Byte-accurate IEEE-754 float load from `*(ptr_slot + byte_offset)`.
    LoadFloatFromPtr {
        dst: u16,
        ptr_slot: u16,
        byte_offset: u32,
        is_f64: bool,
    },
    /// Byte-accurate IEEE-754 float store to `*(ptr_slot + byte_offset)`.
    StoreFloatToPtr {
        ptr_slot: u16,
        byte_offset: u32,
        src: u16,
        is_f64: bool,
    },
    /// Byte-accurate scalar integer load from `agg_slots[base_slot] + byte_offset`.
    StackLoadBytes {
        dst: u16,
        base_slot: u16,
        byte_offset: u32,
        width_bytes: u8,
        signed: bool,
    },
    /// Byte-accurate scalar integer store to `agg_slots[base_slot] + byte_offset`.
    StackStoreBytes {
        base_slot: u16,
        byte_offset: u32,
        src: u16,
        width_bytes: u8,
    },
    /// Converts integer address register `addr_reg` into 64-bit pointer slot `dst_ptr_slot`.
    PtrFromInt {
        dst_ptr_slot: u16,
        addr_reg: u16,
    },
    /// Converts 64-bit pointer slot `ptr_slot` into integer register `dst`.
    PtrToInt {
        dst: u16,
        ptr_slot: u16,
    },
    /// Copies 64-bit pointer value from `src_ptr_slot` to `dst_ptr_slot`.
    CopyPtrSlot {
        dst_ptr_slot: u16,
        src_ptr_slot: u16,
    },
}

/// Four-lane (128-bit) SIMD vector operation kind executed over 4-slot aligned stack storage (`agg_slots[slot..slot+4]`) or scalar reductions.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirSimdKind {
    Load4I32 = 0, Store4I32 = 1, Load4Local = 2, Splat4I32 = 3, Splat4F32 = 4,
    Add4I32 = 5, Sub4I32 = 6, Mul4I32 = 7, Dot4I32 = 8, Sum4I32 = 9,
    Add4F32 = 10, Mul4F32 = 11, Fma4F32 = 12, Sum4F32 = 13,
}

/// Compact 10-byte descriptor for `MirInst::SimdOp`, keeping `size_of::<MirInst>() <= 16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirSimdOp {
    pub kind: MirSimdKind, pub lane_mask: u8,
    pub dst: u16, pub a: u16, pub b: u16, pub c: u16,
}

impl MirSimdOp {
    /// Visits all scalar virtual registers read or defined by this SIMD operation (`(vreg, is_def)`).
    #[inline]
    pub fn visit_vregs(self, mut f: impl FnMut(u16, bool)) {
        match self.kind {
            MirSimdKind::Load4I32 => f(self.b, false),
            MirSimdKind::Store4I32 => f(self.a, false),
            MirSimdKind::Splat4I32 | MirSimdKind::Splat4F32 => f(self.a, false),
            MirSimdKind::Sum4I32 | MirSimdKind::Sum4F32 => f(self.dst, true),
            _ => {}
        }
    }

    /// Rewrites scalar virtual registers referenced by this SIMD operation.
    #[inline]
    pub fn rewrite_vregs(&mut self, include_defs: bool, mut f: impl FnMut(u16) -> u16) {
        match self.kind {
            MirSimdKind::Load4I32 => self.b = f(self.b),
            MirSimdKind::Store4I32 | MirSimdKind::Splat4I32 | MirSimdKind::Splat4F32 => {
                self.a = f(self.a);
            }
            MirSimdKind::Sum4I32 | MirSimdKind::Sum4F32 if include_defs => self.dst = f(self.dst),
            _ => {}
        }
    }

    #[inline]
    pub fn max_vreg(self) -> u16 {
        let mut m = 0;
        self.visit_vregs(|r, _| m = m.max(r));
        m
    }
}

/// Binary arithmetic operations for IEEE-754 `f32`/`f64` scalar values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

/// IEEE-754 comparison predicates producing a `0`/`1` integer boolean register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatCmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Scalar conversions and bit-casts between integer/bit-pattern GPRs and IEEE-754 float registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatCvtKind {
    I32ToF32,
    I32ToF64,
    U32ToF32,
    U32ToF64,
    I64ToF32,
    I64ToF64,
    U64ToF32,
    U64ToF64,
    F32ToI32,
    F64ToI32,
    F32ToU32,
    F64ToU32,
    F32ToI64,
    F64ToI64,
    F32ToU64,
    F64ToU64,
    F32ToF64,
    F64ToF32,
    F32ToBits,
    F32FromBits,
    F64ToBits,
    F64FromBits,
}

/// Three-address IEEE-754 `f32`/`f64` scalar operations inside `MirInst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirFloatOp {
    LoadConst {
        dst: u16,
        pool_idx: u32,
        is_f64: bool,
    },
    LoadParam {
        dst: u16,
        param_idx: u8,
        is_f64: bool,
    },
    Bin {
        op: FloatBinOp,
        is_f64: bool,
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Cmp {
        op: FloatCmpOp,
        is_f64: bool,
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Neg {
        is_f64: bool,
        dst: u16,
        src: u16,
    },
    Cvt {
        kind: FloatCvtKind,
        dst: u16,
        src: u16,
    },
    StackLoad {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
        is_f64: bool,
    },
    StackStore {
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
        src: u16,
        is_f64: bool,
    },
    Print {
        src: u16,
        is_f64: bool,
        newline: bool,
    },
}

/// Memory ordering constraint for native `core::sync::atomic` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AtomicOrdering {
    Relaxed = 0,
    Acquire = 1,
    Release = 2,
    AcqRel = 3,
    SeqCst = 4,
}

impl AtomicOrdering {
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::Acquire,
            2 => Self::Release,
            3 => Self::AcqRel,
            4 => Self::SeqCst,
            _ => Self::Relaxed,
        }
    }
}

/// Read-modify-write arithmetic/bitwise opcode for `MirAtomicOp::Rmw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicRmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

/// Native hardware atomic operations lowered from `core::sync::atomic` intrinsics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirAtomicOp {
    Load {
        dst: u16,
        ptr_slot: u16,
        width_bytes: u8,
        ordering: AtomicOrdering,
    },
    Store {
        ptr_slot: u16,
        val_reg: u16,
        width_bytes: u8,
        ordering: AtomicOrdering,
    },
    Swap {
        dst: u16,
        ptr_slot: u16,
        val_reg: u16,
        width_bytes: u8,
        ordering: AtomicOrdering,
    },
    Cas {
        dst_old: u16,
        dst_ok: u16,
        ptr_slot: u16,
        expected_reg: u16,
        new_reg: u16,
        width_bytes: u8,
        ord_pair: u8,
    },
    Rmw {
        op: AtomicRmwOp,
        dst_old: u16,
        ptr_slot: u16,
        val_reg: u16,
        width_bytes: u8,
        ordering: AtomicOrdering,
    },
    Fence {
        ordering: AtomicOrdering,
        compiler_only: bool,
    },
}

impl MirAtomicOp {
    #[inline]
    pub const fn pack_cas_ord(succ: AtomicOrdering, fail: AtomicOrdering) -> u8 {
        ((succ as u8) << 4) | ((fail as u8) & 0x0F)
    }

    #[inline]
    pub const fn unpack_cas_ord(ord_pair: u8) -> (AtomicOrdering, AtomicOrdering) {
        (
            AtomicOrdering::from_u8((ord_pair >> 4) & 0x0F),
            AtomicOrdering::from_u8(ord_pair & 0x0F),
        )
    }
}

/// Bit-manipulation intrinsic operations lowered from `core::intrinsics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitIntrinsicKind {
    Ctlz,
    Cttz,
    Ctpop,
    Bswap,
    Rol,
    Ror,
}

/// Low-level `core::intrinsics` operations lowered into MIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirIntrinsicOp {
    MemCopy {
        dst_ptr_slot: u16,
        src_ptr_slot: u16,
        count_reg: u16,
        elem_bytes: u32,
        nonoverlapping: bool,
    },
    MemWriteBytes {
        dst_ptr_slot: u16,
        byte_reg: u16,
        count_reg: u16,
        elem_bytes: u32,
    },
    BitOp {
        op: BitIntrinsicKind,
        is_64: bool,
        dst: u16,
        src: u16,
        shift_reg: u16,
    },
    BlackBox {
        dst: u16,
        src: u16,
        is_64: bool,
    },
    Abort,
}

/// Wave C2 runtime operations for heap allocation, TLS, panic, and stack unwinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StdRtOp {
    Alloc = 0,
    AllocZeroed = 1,
    Realloc = 2,
    Dealloc = 3,
    TlsGet = 4,
    PanicAbort = 5,
    CatchUnwind = 6,
    UnwindPush = 7,
    UnwindPop = 8,
    UnwindRaise = 9,
}

impl StdRtOp {
    /// Returns `true` when this runtime op writes a return value to `dst`.
    #[inline]
    pub const fn has_dst(self) -> bool {
        matches!(
            self,
            Self::Alloc
                | Self::AllocZeroed
                | Self::Realloc
                | Self::TlsGet
                | Self::CatchUnwind
                | Self::UnwindPush
        )
    }

    /// Returns `Some(dst)` when `self.has_dst()` and `dst != u16::MAX`.
    #[inline]
    pub const fn dst_vreg(self, dst: u16) -> Option<u16> {
        if self.has_dst() && dst != u16::MAX {
            Some(dst)
        } else {
            None
        }
    }

    /// Visits all active operand virtual registers, passing `(vreg, is_def)`.
    /// Unused slots use `u16::MAX` as sentinel and are skipped.
    #[inline]
    pub fn visit_vregs(
        self,
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
        mut on_vreg: impl FnMut(u16, bool),
    ) {
        if a != u16::MAX {
            on_vreg(a, false);
        }
        if b != u16::MAX {
            on_vreg(b, false);
        }
        if c != u16::MAX {
            on_vreg(c, false);
        }
        if let Some(d) = self.dst_vreg(dst) {
            on_vreg(d, true);
        }
    }

    /// Returns the highest active virtual register ID referenced by this instruction.
    #[inline]
    pub fn max_vreg(self, dst: u16, a: u16, b: u16, c: u16) -> u16 {
        let mut max_r = 0u16;
        self.visit_vregs(dst, a, b, c, |r, _| max_r = max_r.max(r));
        max_r
    }

    /// Rewrites active operand virtual registers via `f` (including `dst` when `include_defs` is set).
    #[inline]
    pub fn rewrite_vregs(
        self,
        dst: &mut u16,
        a: &mut u16,
        b: &mut u16,
        c: &mut u16,
        include_defs: bool,
        mut f: impl FnMut(u16) -> u16,
    ) {
        if *a != u16::MAX {
            *a = f(*a);
        }
        if *b != u16::MAX {
            *b = f(*b);
        }
        if *c != u16::MAX {
            *c = f(*c);
        }
        if include_defs && self.has_dst() && *dst != u16::MAX {
            *dst = f(*dst);
        }
    }
}

impl MirIntrinsicOp {
    #[inline]
    pub fn visit_vregs(self, mut on_vreg: impl FnMut(u16, bool)) {
        match self {
            Self::MemCopy { count_reg, .. } => on_vreg(count_reg, false),
            Self::MemWriteBytes {
                byte_reg, count_reg, ..
            } => {
                on_vreg(byte_reg, false);
                on_vreg(count_reg, false);
            }
            Self::BitOp {
                op,
                dst,
                src,
                shift_reg,
                ..
            } => {
                on_vreg(src, false);
                if matches!(op, BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) {
                    on_vreg(shift_reg, false);
                }
                on_vreg(dst, true);
            }
            Self::BlackBox { dst, src, .. } => {
                on_vreg(src, false);
                on_vreg(dst, true);
            }
            Self::Abort => {}
        }
    }

    #[inline]
    pub fn max_vreg(self) -> u16 {
        let mut max_r = 0u16;
        self.visit_vregs(|r, _| max_r = max_r.max(r));
        max_r
    }

    #[inline]
    pub const fn dst_vreg(self) -> Option<u16> {
        match self {
            Self::BitOp { dst, .. } | Self::BlackBox { dst, .. } => Some(dst),
            Self::MemCopy { .. } | Self::MemWriteBytes { .. } | Self::Abort => None,
        }
    }

    #[inline]
    pub fn rewrite_vregs(&mut self, include_defs: bool, mut f: impl FnMut(u16) -> u16) {
        match self {
            Self::MemCopy { count_reg, .. } => *count_reg = f(*count_reg),
            Self::MemWriteBytes {
                byte_reg, count_reg, ..
            } => {
                *byte_reg = f(*byte_reg);
                *count_reg = f(*count_reg);
            }
            Self::BitOp {
                op,
                dst,
                src,
                shift_reg,
                ..
            } => {
                *src = f(*src);
                if matches!(op, BitIntrinsicKind::Rol | BitIntrinsicKind::Ror) {
                    *shift_reg = f(*shift_reg);
                }
                if include_defs {
                    *dst = f(*dst);
                }
            }
            Self::BlackBox { dst, src, .. } => {
                *src = f(*src);
                if include_defs {
                    *dst = f(*dst);
                }
            }
            Self::Abort => {}
        }
    }
}

/// Compact 4-byte call-argument descriptor stored in `MirFunction::call_args_pool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct CallArgEntry {
    pub reg_or_slot: u16,
    pub flags: u8,
    pub kind: u8,
}

impl CallArgEntry {
    pub const IS_PTR: u8 = 1 << 0;
    pub const IS_DEREF: u8 = 1 << 1;
    pub const IS_FP: u8 = 1 << 2;
    pub const IS_WIDE64: u8 = 1 << 3;

    pub const KIND_GP32: u8 = 0;
    pub const KIND_GP64: u8 = 1;
    pub const KIND_F32: u8 = 2;
    pub const KIND_F64: u8 = 3;
    pub const KIND_PTR: u8 = 4;
    /// Stack-allocated by-value C ABI aggregate copy slot (`reg_or_slot` = base agg slot).
    pub const KIND_C_BYVAL_COPY: u8 = 5;
    /// Hidden indirect return buffer pointer (`sret`) slot (`reg_or_slot` = base agg slot).
    pub const KIND_C_SRET: u8 = 6;
    /// Trailing metadata entry packing `c_abi_sig_idx`: `reg_or_slot` = lo16, `flags` = hi8.
    pub const KIND_C_ABI_SIG: u8 = 7;

    #[inline]
    pub const fn new(reg_or_slot: u16, flags: u8, kind: u8) -> Self {
        Self {
            reg_or_slot,
            flags,
            kind,
        }
    }

    #[inline]
    pub const fn is_ptr(self) -> bool {
        (self.flags & Self::IS_PTR) != 0
    }

    #[inline]
    pub const fn is_stack_slot(self) -> bool {
        self.is_ptr() || matches!(self.kind, Self::KIND_C_BYVAL_COPY | Self::KIND_C_SRET)
    }

    #[inline]
    pub const fn is_vreg(self) -> bool {
        !self.is_stack_slot() && self.kind != Self::KIND_C_ABI_SIG
    }

    #[inline]
    pub const fn is_deref(self) -> bool {
        (self.flags & Self::IS_DEREF) != 0
    }

    #[inline]
    pub const fn is_fp(self) -> bool {
        (self.flags & Self::IS_FP) != 0
    }

    #[inline]
    pub const fn is_wide64(self) -> bool {
        (self.flags & Self::IS_WIDE64) != 0
    }

    #[inline(always)]
    pub fn rewrite_vreg<F: FnOnce(u16) -> u16>(&mut self, f: F) {
        if self.is_vreg() {
            self.reg_or_slot = f(self.reg_or_slot);
        }
    }
}

/// Out-of-line byte-offset descriptor for `MirPtrOp::OffsetBytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct MirPtrOffsetSpec {
    pub dst_ptr_slot: u16,
    pub src_ptr_slot: u16,
    pub static_bytes: i32,
    pub elem_bytes: u32,
}

/// Single lowered operand binding for `MirInst::InlineAsm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirAsmOperand {
    pub dir: AsmDir,
    pub fixed_reg: Option<String>,
    pub vreg: u16,
}

/// Out-of-line inline assembly descriptor stored on `MirFunction::inline_asms`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirAsmSpec {
    pub template: String,
    pub operands: Vec<MirAsmOperand>,
    pub options: AsmOptions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirInst {
    LoadImm {
        dst: u16,
        imm: i32,
    },
    LoadParam {
        dst: u16,
        param_idx: u8,
    },
    /// Loads a packed 32-bit `(rodata_offset_u16 << 16) | len_u16` byte-slice handle.
    LoadByteSlice {
        dst: u16,
        str_idx: u16,
    },
    /// Extracts `dst = src & 0xFFFF` from a packed 32-bit byte-slice handle.
    SliceLen {
        dst: u16,
        src: u16,
    },
    /// Bounds-checked unsigned byte load from read-only image pool: `rodata[(slice >> 16) + index]`.
    SliceLoadByte {
        dst: u16,
        slice: u16,
        index: u16,
    },
    MoveReg {
        dst: u16,
        src: u16,
    },
    /// Conditional register select: `dst = (cond_reg != 0) ? true_val : false_val`.
    Select {
        dst: u16,
        cond_reg: u16,
        true_val: u16,
        false_val: u16,
    },
    BinOp {
        op: BinaryOp,
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    StackLoad {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
    },
    StackStore {
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
        src: u16,
    },
    Call {
        dst: u16,
        callee_idx: u16,
        arg_start: u32,
        arg_count: u16,
        ret_flags: u8,
    },
    /// Loads the 64-bit PC-relative address of function `fn_idx` into `agg_slots[dst_slot..dst_slot+2]`.
    FnAddr {
        dst_slot: u16,
        fn_idx: u32,
    },
    /// Loads the 64-bit PIC address of `MirModule::vtables[vtable_idx]` into `agg_slots[dst_slot..dst_slot+2]`.
    VTableAddr {
        dst_slot: u16,
        vtable_idx: u32,
    },
    /// Loads a VTable-Base-Relative method address from `*(vtable_ptr + 24 + method_slot * 8) + vtable_ptr`
    /// into `agg_slots[dst_fn_slot..dst_fn_slot+2]`.
    VTableLoadMethod {
        dst_fn_slot: u16,
        vtable_ptr_slot: u16,
        method_slot: u16,
    },
    /// Performs an indirect ABI call via the 64-bit function pointer in `agg_slots[fn_ptr_slot..fn_ptr_slot+2]`.
    CallIndirect {
        dst: u16,
        fn_ptr_slot: u16,
        arg_start: u32,
        arg_count: u16,
        ret_flags: u8,
    },
    /// Calls an external native function described by `MirModule::extern_imports[ext_idx]`.
    CallExtern {
        dst: u16,
        ext_idx: u16,
        arg_start: u32,
        arg_count: u16,
        ret_flags: u8,
    },
    PtrOp(MirPtrOp),
    SysCall {
        dst: u16,
        op: SysIntrinsic,
    },
    VecOp(MirVecOp),
    FloatOp(MirFloatOp),
    SimdOp(MirSimdOp),
    LoadImm64 {
        dst: u16,
        lo: u32,
        hi: u32,
    },
    BinOp64 {
        op: BinaryOp,
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    IntCvt {
        dst: u16,
        src: u16,
        src_bits: u8,
        dst_bits: u8,
        signed: bool,
    },
    LoadParam64 {
        dst: u16,
        param_idx: u8,
    },
    StackLoad64 {
        dst: u16,
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
    },
    StackStore64 {
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
        src: u16,
    },
    PrintInt64 {
        src: u16,
        signed: bool,
        newline: bool,
    },
    AtomicOp(MirAtomicOp),
    Intrinsic(MirIntrinsicOp),
    StdRt {
        op: StdRtOp,
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    InlineAsm {
        spec_idx: u32,
    },
    PrintInt {
        src: u16,
        newline: bool,
    },
    PrintStr {
        str_idx: u16,
        newline: bool,
    },
    Label(u16),
    Jump(u16),
    JumpIfZero {
        cond_reg: u16,
        target_label: u16,
    },
    Ret {
        src: u16,
    },
}

const _: () = assert!(std::mem::size_of::<MirInst>() <= 16);
const _: () = assert!(std::mem::size_of::<CallArgEntry>() == 4);

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub name_sym: SymbolId,
    pub symbol_name: String,
    pub agg_slots: usize,
    pub strings: Vec<String>,
    pub callees: Vec<String>,
    pub float_consts: Vec<u64>,
    pub inline_asms: Vec<MirAsmSpec>,
    pub call_args_pool: Vec<CallArgEntry>,
    pub ptr_offsets: Vec<MirPtrOffsetSpec>,
    pub insts: Vec<MirInst>,
    pub opt_stats: MirOptStats,
    pub inline_hint: InlineHint,
    pub is_cold: bool,
    pub c_abi_sig_idx: Option<u32>,
    pub export_symbol: Option<String>,
    pub c_call_metas: Vec<CAbiArgClass>,
    pub debug_meta: Option<Box<crate::core::debug_info::MirFnDebugMeta>>,
}

impl MirFunction {
    #[inline]
    pub fn call_args(&self, arg_start: u32, arg_count: u16) -> &[CallArgEntry] {
        call_args_slice(&self.call_args_pool, arg_start, arg_count)
    }
}

#[inline]
pub fn call_args_slice(pool: &[CallArgEntry], arg_start: u32, arg_count: u16) -> &[CallArgEntry] {
    let start = arg_start as usize;
    let end = start.saturating_add(arg_count as usize);
    if start <= pool.len() && end <= pool.len() {
        &pool[start..end]
    } else if start < pool.len() {
        &pool[start..]
    } else {
        &[]
    }
}

#[inline]
pub fn call_args_slice_mut(
    pool: &mut [CallArgEntry],
    arg_start: u32,
    arg_count: u16,
) -> &mut [CallArgEntry] {
    let start = arg_start as usize;
    let end = start.saturating_add(arg_count as usize);
    if start <= pool.len() && end <= pool.len() {
        &mut pool[start..end]
    } else if start < pool.len() {
        &mut pool[start..]
    } else {
        &mut []
    }
}

/// Static VTable-Base-Relative PIC vtable descriptor emitted into `.rodata` by `StaticLinker`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirVTable {
    pub symbol_name: String,
    pub concrete_size: u64,
    pub concrete_align: u64,
    pub drop_fn: Option<String>,
    pub methods: Vec<String>,
}

/// External native function import referenced by `MirInst::CallExtern { ext_idx, .. }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirExternImport {
    pub link_name: String,
    pub lib_name: Option<String>,
    pub abi: ExternAbi,
    pub c_abi_sig_idx: u32,
    pub is_variadic: bool,
}

#[derive(Debug, Clone)]
pub struct MirModule {
    pub functions: Vec<MirFunction>,
    pub entry_index: usize,
    pub sym_to_fn: HashMap<SymbolId, usize>,
    pub name_to_fn: HashMap<String, usize>,
    pub vtables: Vec<MirVTable>,
    pub extern_imports: Vec<MirExternImport>,
    pub c_abi_sigs: Vec<CAbiSignature>,
    pub source_files: Option<crate::core::debug_info::SourceFileTable>,
}

#[cfg(test)]
#[path = "ir_tests.rs"]
mod tests;

