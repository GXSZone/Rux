//! Three-address MIR instruction set and function/module container types.

use crate::core::cold_meta::{AsmDir, AsmOptions, InlineHint};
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
        if !self.is_ptr() {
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
    PtrOp(MirPtrOp),
    SysCall {
        dst: u16,
        op: SysIntrinsic,
    },
    VecOp(MirVecOp),
    FloatOp(MirFloatOp),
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

#[derive(Debug, Clone)]
pub struct MirModule {
    pub functions: Vec<MirFunction>,
    pub entry_index: usize,
    pub sym_to_fn: HashMap<SymbolId, usize>,
    pub name_to_fn: HashMap<String, usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mir_inst_and_float_op_remain_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<FloatBinOp>();
        assert_copy::<FloatCmpOp>();
        assert_copy::<FloatCvtKind>();
        assert_copy::<MirFloatOp>();
        assert_copy::<MirPtrOp>();
        assert_copy::<AtomicOrdering>();
        assert_copy::<AtomicRmwOp>();
        assert_copy::<MirAtomicOp>();
        assert_copy::<BitIntrinsicKind>();
        assert_copy::<MirIntrinsicOp>();
        assert_copy::<CallArgEntry>();
        assert_copy::<MirPtrOffsetSpec>();
        assert_copy::<MirInst>();
        assert!(
            std::mem::size_of::<MirInst>() <= 16,
            "MirInst size {} exceeds 16 bytes",
            std::mem::size_of::<MirInst>()
        );
        assert_eq!(std::mem::size_of::<CallArgEntry>(), 4);

        let ptr_ops = [
            MirPtrOp::OffsetBytes {
                spec_idx: 0,
                index_reg: 1,
                has_index: true,
            },
            MirPtrOp::LoadFromPtrBytes {
                dst: 3,
                ptr_slot: 0,
                byte_offset: 1,
                width_bytes: 2,
                signed: true,
            },
            MirPtrOp::StoreToPtrBytes {
                ptr_slot: 0,
                byte_offset: 2,
                src: 3,
                width_bytes: 1,
            },
            MirPtrOp::LoadFloatFromPtr {
                dst: 4,
                ptr_slot: 0,
                byte_offset: 8,
                is_f64: true,
            },
            MirPtrOp::StoreFloatToPtr {
                ptr_slot: 0,
                byte_offset: 8,
                src: 4,
                is_f64: false,
            },
            MirPtrOp::StackLoadBytes {
                dst: 5,
                base_slot: 4,
                byte_offset: 3,
                width_bytes: 1,
                signed: false,
            },
            MirPtrOp::StackStoreBytes {
                base_slot: 4,
                byte_offset: 3,
                src: 5,
                width_bytes: 2,
            },
            MirPtrOp::PtrFromInt {
                dst_ptr_slot: 6,
                addr_reg: 7,
            },
            MirPtrOp::PtrToInt {
                dst: 8,
                ptr_slot: 6,
            },
            MirPtrOp::CopyPtrSlot {
                dst_ptr_slot: 8,
                src_ptr_slot: 6,
            },
        ];
        for op in ptr_ops {
            let wrapped = MirInst::PtrOp(op);
            let copied = wrapped;
            assert_eq!(wrapped, copied);
        }

        let inst = MirInst::FloatOp(MirFloatOp::LoadConst {
            dst: 0,
            pool_idx: 1,
            is_f64: true,
        });
        let copied = inst;
        assert_eq!(inst, copied);

        let a3_insts = [
            MirInst::LoadImm64 { dst: 1, lo: 2, hi: 3 },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 1,
                rhs: 1,
            },
            MirInst::IntCvt {
                dst: 5,
                src: 4,
                src_bits: 64,
                dst_bits: 32,
                signed: true,
            },
            MirInst::LoadParam64 { dst: 6, param_idx: 0 },
            MirInst::StackLoad64 {
                dst: 7,
                base_slot: 0,
                index_reg: 5,
                has_index: true,
            },
            MirInst::StackStore64 {
                base_slot: 0,
                index_reg: 5,
                has_index: false,
                src: 7,
            },
            MirInst::PrintInt64 {
                src: 7,
                signed: false,
                newline: true,
            },
            MirInst::AtomicOp(MirAtomicOp::Cas {
                dst_old: 8,
                dst_ok: 9,
                ptr_slot: 2,
                expected_reg: 6,
                new_reg: 7,
                width_bytes: 8,
                ord_pair: MirAtomicOp::pack_cas_ord(
                    AtomicOrdering::AcqRel,
                    AtomicOrdering::Acquire,
                ),
            }),
            MirInst::AtomicOp(MirAtomicOp::Rmw {
                op: AtomicRmwOp::Xor,
                dst_old: 10,
                ptr_slot: 2,
                val_reg: 7,
                width_bytes: 8,
                ordering: AtomicOrdering::SeqCst,
            }),
            MirInst::AtomicOp(MirAtomicOp::Fence {
                ordering: AtomicOrdering::SeqCst,
                compiler_only: false,
            }),
            MirInst::InlineAsm { spec_idx: 0 },
            MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
                dst_ptr_slot: 0,
                src_ptr_slot: 2,
                count_reg: 1,
                elem_bytes: 4,
                nonoverlapping: true,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
                dst_ptr_slot: 0,
                byte_reg: 1,
                count_reg: 2,
                elem_bytes: 4,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BitOp {
                op: BitIntrinsicKind::Ctlz,
                is_64: true,
                dst: 3,
                src: 4,
                shift_reg: 0,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
                dst: 5,
                src: 4,
                is_64: false,
            }),
            MirInst::Intrinsic(MirIntrinsicOp::Abort),
            MirInst::Select {
                dst: 11,
                cond_reg: 1,
                true_val: 2,
                false_val: 3,
            },
            MirInst::VecOp(MirVecOp::GetUnchecked {
                dst: 12,
                base_slot: 0,
                index_reg: 1,
            }),
            MirInst::VecOp(MirVecOp::SetUnchecked {
                base_slot: 0,
                index_reg: 1,
                val_reg: 2,
            }),
            MirInst::VecOp(MirVecOp::GetSlotField {
                dst: 13,
                base_slot: 0,
                index_reg: 1,
                stride_slots: 4,
                field_offset_slots: 2,
            }),
            MirInst::VecOp(MirVecOp::SetSlotField {
                base_slot: 0,
                index_reg: 1,
                src: 13,
                stride_slots: 4,
                field_offset_slots: 3,
            }),
        ];
        for inst in a3_insts {
            let copied = inst;
            assert_eq!(inst, copied);
        }
    }
}

