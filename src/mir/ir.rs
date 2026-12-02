//! Three-address MIR instruction set and function/module container types.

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
    /// Bounds-checked element write: `if index < len { ptr[index] = val_reg }`.
    Set {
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
}

pub const MAX_CALL_ARGS: usize = 16;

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
        args: [u16; MAX_CALL_ARGS],
        arg_count: u8,
        ptr_arg_mask: u16,
        deref_arg_mask: u16,
    },
    PtrOp(MirPtrOp),
    SysCall {
        dst: u16,
        op: SysIntrinsic,
    },
    VecOp(MirVecOp),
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

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub name_sym: SymbolId,
    pub symbol_name: String,
    pub agg_slots: usize,
    pub strings: Vec<String>,
    pub callees: Vec<String>,
    pub insts: Vec<MirInst>,
    pub opt_stats: MirOptStats,
}

#[derive(Debug, Clone)]
pub struct MirModule {
    pub functions: Vec<MirFunction>,
    pub entry_index: usize,
    pub sym_to_fn: HashMap<SymbolId, usize>,
    pub name_to_fn: HashMap<String, usize>,
}

