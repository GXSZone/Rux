//! # DP6 `link` — Static Relocation Linking, Identical Code Folding (ICF), and Zero-Libc Native Runtime Synthesis
//!
//! Boundary invariant: depends solely on `crate::core`, `crate::mir`, and `crate::isa`.
//! Centralizes all inter-procedural relocations, read-only byte-slice pools, and OS syscall/IAT stubs
//! so that all four `emit` backends consume a fully relocated `LinkedImage`.

pub mod debug_merge;
pub mod ext;
mod icf;
pub mod linker;
mod rt_std;
mod runtime;
mod vtable;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod b2_tests;
#[cfg(test)]
mod b3_tests;

use crate::core::{OptLevel, TargetTriple};
use std::collections::HashMap;

/// Fixed `KERNEL32.dll` Import Address Table (IAT) slots for standalone Windows x86_64 PE32+ binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Win64Import {
    ExitProcess = 0,
    GetCommandLineA = 1,
    GetStdHandle = 2,
    WriteFile = 3,
    CreateFileA = 4,
    GetFileSize = 5,
    SetFilePointer = 6,
    ReadFile = 7,
    CloseHandle = 8,
    VirtualAlloc = 9,
    VirtualFree = 10,
}

impl Win64Import {
    pub const COUNT: usize = 11;

    pub const ALL_NAMES: [&'static str; Self::COUNT] = [
        "ExitProcess",
        "GetCommandLineA",
        "GetStdHandle",
        "WriteFile",
        "CreateFileA",
        "GetFileSize",
        "SetFilePointer",
        "ReadFile",
        "CloseHandle",
        "VirtualAlloc",
        "VirtualFree",
    ];

    #[inline(always)]
    pub const fn slot_index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn name(self) -> &'static str {
        Self::ALL_NAMES[self as usize]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IatPatch {
    /// Byte offset of the 4-byte RIP-relative `disp32` operand inside `LinkedImage::code`.
    pub disp32_offset_in_code: usize,
    /// Target `KERNEL32.dll` IAT slot.
    pub import: Win64Import,
}

/// Host function pointers injected for Wave C2 `std` allocator, TLS, panic, and unwind hooks.
#[derive(Debug, Clone, Copy, Default)]
pub struct StdHostCallbacks {
    pub heap_alloc_fn: usize,
    pub heap_alloc_zeroed_fn: usize,
    pub heap_realloc_fn: usize,
    pub heap_dealloc_fn: usize,
    pub tls_get_fn: usize,
    pub panic_abort_fn: usize,
    pub catch_unwind_fn: usize,
    pub unwind_push_fn: usize,
    pub unwind_pop_fn: usize,
    pub unwind_raise_fn: usize,
}

/// Host function pointers injected into in-memory JIT runtime trampolines.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostRuntimeCallbacks {
    pub print_i32_fn: usize,
    pub print_str_fn: usize,
    pub fs_write_fn: usize,
    pub fs_size_fn: usize,
    pub fs_read_byte_fn: usize,
    pub os_alloc_page_fn: usize,
    pub vec_grow_fn: usize,
    pub vec_free_fn: usize,
    pub fs_read_all_fn: usize,
    pub cli_argc_fn: usize,
    pub cli_arg_at_fn: usize,
    pub test_fail_fn: usize,
    pub print_f32_fn: usize,
    pub print_f64_fn: usize,
    pub print_i64_fn: usize,
    pub print_u64_fn: usize,
    pub std_cb: StdHostCallbacks,
}

#[derive(Debug, Clone, Default)]
pub struct IcfReport {
    pub total_functions: usize,
    pub unique_functions: usize,
    pub folded_functions: usize,
    pub raw_code_bytes: usize,
    pub folded_code_bytes: usize,
}

impl IcfReport {
    pub fn saved_bytes(&self) -> usize {
        self.raw_code_bytes.saturating_sub(self.folded_code_bytes)
    }

    pub fn savings_percent(&self) -> f64 {
        if self.raw_code_bytes == 0 {
            0.0
        } else {
            (self.saved_bytes() as f64 / self.raw_code_bytes as f64) * 100.0
        }
    }
}

/// Byte-exact breakdown of a linked machine-code image for container inspection and bloat reporting.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageLayoutStats {
    pub user_code_bytes: usize,
    pub runtime_stub_bytes: usize,
    pub rodata_bytes: usize,
    /// `(symbol_name, start_offset, byte_len)` for each emitted user function.
    pub function_spans: Vec<(String, usize, usize)>,
}

/// Machine-code relocation encoding kind for [`DynImportPatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DynImportPatchKind {
    X64RipDisp32 = 0,
    X64Rel32Plt = 1,
    AArch64Bl26 = 2,
    AArch64AdrpLdr = 3,
    Abs64 = 4,
}

/// Code-buffer relocation pointing to `(import_group_idx, sym_idx)` in `LinkedImage::ext_dyn_imports`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynImportPatch {
    pub patch_offset_in_code: usize,
    pub import_group_idx: u16,
    pub sym_idx: u16,
    pub kind: DynImportPatchKind,
}

/// Dynamic library import group (DLL, shared object, or dylib) and its imported symbols.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynImportGroup {
    pub lib_name: String,
    pub symbols: Vec<String>,
    pub patches: Vec<DynImportPatch>,
}

/// Code-buffer PC-relative relocation pointing into `.data` / `.bss` (`rw_data` + `bss`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RwDataReloc {
    pub patch_offset_in_code: usize,
    pub rw_offset: usize,
    pub kind: DynImportPatchKind,
}

/// Exported symbol descriptor for `cdylib`/`dylib` containers and `.edata`/`.dynsym`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSymbol {
    pub name: String,
    pub offset_in_code: usize,
    pub is_data: bool,
}

#[derive(Debug, Clone)]
pub struct LinkedImage {
    pub target: TargetTriple,
    pub opt_level: OptLevel,
    /// Relocated machine-code buffer containing user functions, ICF aliases, OS runtime stubs, and NUL-terminated rodata.
    pub code: Vec<u8>,
    /// Byte offset of the entry function within `code`.
    pub entry_offset: usize,
    pub has_console_io: bool,
    pub has_sys_io: bool,
    pub uses_cli_args: bool,
    pub win64_iat_patches: Vec<IatPatch>,
    pub symbol_offsets: HashMap<String, usize>,
    pub icf: IcfReport,
    pub sections: ImageLayoutStats,
    pub ext_dyn_imports: Vec<DynImportGroup>,
    pub rw_data: Vec<u8>,
    pub bss_size: usize,
    pub rw_relocs: Vec<RwDataReloc>,
    pub exports: Vec<ExportSymbol>,
    pub std_rt_mask: u8,
    pub debug_info: Option<crate::core::debug_info::DebugImageInfo>,
}

impl LinkedImage {
    /// Returns `true` when this image requires Wave C2 `std` runtime hooks (`std_rt_mask != 0`).
    #[inline]
    pub const fn has_std_rt(&self) -> bool {
        self.std_rt_mask != 0
    }

    /// Returns the deduplicated, order-preserving list of active `KERNEL32.dll` imports
    /// required by this image (`ExitProcess`, optional `GetCommandLineA`, and `win64_iat_patches`).
    pub fn active_win64_imports(&self) -> Vec<Win64Import> {
        let mut seen = [false; Win64Import::COUNT];
        let mut active = Vec::with_capacity(Win64Import::COUNT);

        let mut push_unique = |imp: Win64Import| {
            let idx = imp.slot_index();
            if !seen[idx] {
                seen[idx] = true;
                active.push(imp);
            }
        };

        push_unique(Win64Import::ExitProcess);
        if self.uses_cli_args {
            push_unique(Win64Import::GetCommandLineA);
        }
        for patch in &self.win64_iat_patches {
            push_unique(patch.import);
        }
        active
    }
}

/// Static PIC vtable layout specification passed to `StaticLinker`.
///
/// Emitted into 8-byte-aligned `.rodata` as:
/// `[size(u64), align(u64), drop_rel(i64), method_0_rel(i64), ...]`
/// where every non-zero function offset is signed relative to the vtable base address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkVTable {
    pub symbol_name: String,
    pub concrete_size: u64,
    pub concrete_align: u64,
    pub drop_fn: Option<String>,
    pub methods: Vec<String>,
}

pub use debug_merge::attach_debug_info;
pub use ext::dedup::is_weak_odr_symbol;
pub use ext::{emit_relocatable_object, emit_relocatable_object_with_externs};
pub use linker::{link_with_debug_level, StaticLinker};
pub use vtable::link_vtables_from_mir;
