//! # DP1 `core::debug_info` — Orthogonal Debug Metadata & Source Map Contracts
//!
//! Shared zero-dependency contracts connecting MIR lowering, ISA line/unwind emission,
//! static linking, and container-specific debug emitters (PE PDB/CodeView, ELF DWARF,
//! and Mach-O `__DWARF`/`.dSYM`).
//!
//! All debug metadata is carried out-of-line in `Option<...>` fields so default non-debug
//! builds incur strictly zero binary-size delta and zero hot-path memory overhead.

pub mod source_map;

pub use source_map::{
    DebugInfoLevel, DebugSpanRef, LineCol, SourceFileEntry, SourceFileTable,
};

use crate::core::hash::sha256;

/// Sparse association between a `MirFunction::insts` index and its originating source span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirDebugLoc {
    pub inst_idx: u32,
    pub span: DebugSpanRef,
}

/// Source-level local variable or function parameter descriptor for debug info emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugLocalVar {
    pub name: String,
    pub slot: u32,
    pub type_name: String,
    pub is_param: bool,
    pub span: DebugSpanRef,
}

/// Out-of-line per-function MIR debug metadata attached via `Option<Box<MirFnDebugMeta>>`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MirFnDebugMeta {
    pub file_id: u16,
    pub decl_span: DebugSpanRef,
    /// Sorted by `inst_idx`; entries are sparse and hold until the next recorded `inst_idx`.
    pub locs: Vec<MirDebugLoc>,
    pub locals: Vec<DebugLocalVar>,
}

impl MirFnDebugMeta {
    /// Records a sparse source location, collapsing consecutive identical spans.
    pub fn record_loc(&mut self, inst_idx: u32, span: DebugSpanRef) {
        if let Some(last) = self.locs.last_mut() {
            if last.span == span {
                return;
            }
            if last.inst_idx == inst_idx {
                last.span = span;
                return;
            }
        }
        self.locs.push(MirDebugLoc { inst_idx, span });
    }

    /// Resolves the active source span at `inst_idx` via binary search over sparse `locs`.
    pub fn lookup_loc(&self, inst_idx: u32) -> Option<DebugSpanRef> {
        let pos = self.locs.partition_point(|loc| loc.inst_idx <= inst_idx);
        if pos == 0 {
            None
        } else {
            Some(self.locs[pos - 1].span)
        }
    }

    /// Remaps `locs` after an optimization pass that maps `old_idx -> Option<new_idx>`.
    pub fn remap_inst_indices<F>(&mut self, mut map_idx: F)
    where
        F: FnMut(u32) -> Option<u32>,
    {
        let mut remapped = Vec::with_capacity(self.locs.len());
        for loc in &self.locs {
            if let Some(new_idx) = map_idx(loc.inst_idx) {
                if let Some(last) = remapped.last_mut() {
                    let prev: &mut MirDebugLoc = last;
                    if prev.span == loc.span {
                        continue;
                    }
                    if prev.inst_idx == new_idx {
                        prev.span = loc.span;
                        continue;
                    }
                }
                remapped.push(MirDebugLoc {
                    inst_idx: new_idx,
                    span: loc.span,
                });
            }
        }
        remapped.sort_by_key(|loc| loc.inst_idx);
        self.locs = remapped;
    }
}

/// Machine-code line-table entry emitted by ISA backends.
///
/// `code_offset` is relative to the start of the enclosing function (`ObjectCode::code[0]`
/// before linking, and relative to `DebugFunctionInfo::code_offset` after linking).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsaDebugLine {
    pub code_offset: u32,
    pub file_id: u16,
    pub line: u32,
    pub col: u32,
}

/// Architecture-neutral prologue unwind primitive used to synthesize Win64 `.xdata`
/// (`UNWIND_INFO`) and DWARF `.eh_frame` CFI instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsaUnwindOp {
    /// Pushes a single non-volatile register onto the stack (`push rXX` / single-reg save).
    PushReg { code_offset: u8, reg: u8 },
    /// Subtracts `bytes` from the stack pointer (`sub rsp, N` / `sub sp, sp, #N`).
    SubSp { code_offset: u8, bytes: u32 },
    /// Establishes a frame pointer (`mov rbp, rsp` / `mov x29, sp` / `add fp, sp, #off`).
    SetFp {
        code_offset: u8,
        fp_reg: u8,
        fp_offset: u8,
    },
    /// Saves a callee-saved register pair at `sp + sp_offset` (AArch64 `stp xA, xB, [sp, #off]`).
    SaveRegPair {
        code_offset: u8,
        reg1: u8,
        reg2: u8,
        sp_offset: u16,
    },
}

/// Prologue frame-unwinding summary attached to an ISA-emitted `ObjectCode`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct IsaFrameUnwind {
    pub prologue_size: u8,
    pub stack_alloc: u32,
    pub saved_regs: Vec<u8>,
    pub ops: Vec<IsaUnwindOp>,
}

/// Relocated per-function debug record inside [`DebugImageInfo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugFunctionInfo {
    pub symbol_name: String,
    /// Start byte offset within `LinkedImage::code`.
    pub code_offset: u32,
    /// Exact machine-code byte length of this function.
    pub code_size: u32,
    pub file_id: u16,
    pub decl_line: u32,
    pub decl_col: u32,
    /// Sorted line entries with `IsaDebugLine::code_offset` relative to `self.code_offset`.
    pub lines: Vec<IsaDebugLine>,
    pub locals: Vec<DebugLocalVar>,
    pub unwind: Option<IsaFrameUnwind>,
}

impl DebugFunctionInfo {
    /// Returns the exclusive end offset within `LinkedImage::code`.
    #[inline]
    pub const fn end_offset(&self) -> u32 {
        self.code_offset.saturating_add(self.code_size)
    }

    /// Sorts line-table entries monotonically by function-relative `code_offset`.
    #[inline]
    pub fn sort_lines(&mut self) {
        self.lines.sort_by_key(|l| l.code_offset);
    }

    /// Returns the number of line-table entries recorded for this function.
    #[inline]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Resolves a function-relative or image-relative code offset to the active line entry.
    pub fn lookup_line_at_image_offset(&self, image_code_offset: u32) -> Option<IsaDebugLine> {
        if image_code_offset < self.code_offset || image_code_offset >= self.end_offset() {
            return None;
        }
        let rel = image_code_offset - self.code_offset;
        let pos = self.lines.partition_point(|line| line.code_offset <= rel);
        if pos == 0 {
            None
        } else {
            Some(self.lines[pos - 1])
        }
    }
}

/// Linked debug payload carried on `LinkedImage::debug_info: Option<DebugImageInfo>`.
///
/// Always `None` on default non-debug builds so PE/ELF/Mach-O emitters stay byte-identical.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugImageInfo {
    pub level: DebugInfoLevel,
    pub dwarf_version: u8,
    pub source_files: SourceFileTable,
    /// Functions sorted monotonically by `code_offset` (required by PE `.pdata` and DWARF FDEs).
    pub functions: Vec<DebugFunctionInfo>,
    /// Deterministic 16-byte GUID/UUID derived from linked code and source-file digests.
    pub image_guid: [u8; 16],
    /// Monotonic PDB age (defaults to `1`).
    pub pdb_age: u32,
}

impl DebugImageInfo {
    /// Derives a deterministic 16-byte GUID/UUID from linked code bytes and source file digests.
    pub fn derive_guid(code_bytes: &[u8], source_files: &SourceFileTable) -> [u8; 16] {
        let code_hash = sha256(code_bytes);
        let src_hash = source_files.fingerprint_sha256();
        let mut seed = [0u8; 64];
        seed[..32].copy_from_slice(&code_hash);
        seed[32..].copy_from_slice(&src_hash);
        let combined = sha256(&seed);
        let mut guid = [0u8; 16];
        guid.copy_from_slice(&combined[..16]);
        // Set RFC 4122 version (4) and variant (10xx) bits for standard debugger compatibility.
        guid[6] = (guid[6] & 0x0F) | 0x40;
        guid[8] = (guid[8] & 0x3F) | 0x80;
        guid
    }

    /// Sorts `functions` monotonically by `code_offset` and each function's line entries.
    pub fn sort_functions_by_offset(&mut self) {
        self.functions.sort_by_key(|f| (f.code_offset, f.code_size));
        for func in &mut self.functions {
            func.sort_lines();
        }
    }

    /// Binary-searches the function covering `image_code_offset` (assuming sorted `functions`).
    pub fn find_function_at(&self, image_code_offset: u32) -> Option<&DebugFunctionInfo> {
        let pos = self
            .functions
            .partition_point(|f| f.code_offset <= image_code_offset);
        if pos == 0 {
            return None;
        }
        let func = &self.functions[pos - 1];
        if image_code_offset < func.end_offset() {
            Some(func)
        } else {
            None
        }
    }

    /// Resolves an image-relative code offset to `(file_id, LineCol)`.
    pub fn resolve_code_location(&self, image_code_offset: u32) -> Option<(u16, LineCol)> {
        let func = self.find_function_at(image_code_offset)?;
        if let Some(line) = func.lookup_line_at_image_offset(image_code_offset) {
            Some((line.file_id, LineCol::new(line.line, line.col)))
        } else {
            Some((func.file_id, LineCol::new(func.decl_line, func.decl_col)))
        }
    }

    /// Counts total line-table records across all linked functions.
    pub fn total_line_entries(&self) -> usize {
        self.functions.iter().map(DebugFunctionInfo::line_count).sum()
    }
}
