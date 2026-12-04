//! Source-file line/column mapping, deterministic content hashing, and debug-info level parsing.
//!
//! Kept strictly out-of-line from 8-byte `Span` and 16-byte `PodExpr`/`PodStmt`/`MirInst`
//! so non-debug compilation pays zero size or runtime overhead.

use crate::core::hash::{fnv1a_64, sha256};
use crate::core::Span;

/// Normalized debug-information emission level matching `rustc -g` and `-C debuginfo=...`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DebugInfoLevel {
    #[default]
    None,
    LineTablesOnly,
    Limited,
    Full,
}

impl DebugInfoLevel {
    /// Parses a `rustc -C debuginfo=<arg>` value into a typed `DebugInfoLevel`.
    ///
    /// Accepts numeric (`0`, `1`, `2`), named (`none`, `line-tables-only`,
    /// `line-directives-only`, `limited`, `full`), and boolean (`false`, `true`) forms.
    pub fn from_rustc_arg(arg: &str) -> Option<Self> {
        let normalized = arg.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "0" | "none" | "false" => Some(Self::None),
            "line-tables-only" | "line-directives-only" => Some(Self::LineTablesOnly),
            "1" | "limited" => Some(Self::Limited),
            "2" | "full" | "true" => Some(Self::Full),
            _ => None,
        }
    }

    /// Returns `true` when any debug information (line tables, unwind, or symbols) is enabled.
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` when local variable and parameter metadata should be tracked.
    #[inline]
    pub const fn has_variables(self) -> bool {
        matches!(self, Self::Limited | Self::Full)
    }

    /// Returns the compact numeric tier (`0`, `1`, or `2`) for downstream emitters.
    #[inline]
    pub const fn as_numeric(self) -> u8 {
        match self {
            Self::None => 0,
            Self::LineTablesOnly | Self::Limited => 1,
            Self::Full => 2,
        }
    }
}

/// Out-of-line file-qualified byte span referencing an entry in [`SourceFileTable`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DebugSpanRef {
    pub file_id: u16,
    pub start: u32,
    pub end: u32,
}

impl DebugSpanRef {
    #[inline]
    pub const fn new(file_id: u16, start: u32, end: u32) -> Self {
        Self {
            file_id,
            start,
            end,
        }
    }

    #[inline]
    pub const fn from_span(file_id: u16, span: Span) -> Self {
        Self {
            file_id,
            start: span.start,
            end: span.end,
        }
    }

    #[inline]
    pub const fn to_span(self) -> Span {
        Span {
            start: self.start,
            end: self.end,
        }
    }
}

/// 1-based source line and column pair resolved from a byte offset.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineCol {
    pub line: u32,
    pub col: u32,
}

impl LineCol {
    #[inline]
    pub const fn new(line: u32, col: u32) -> Self {
        Self { line, col }
    }
}

/// Indexed source file entry holding precomputed line-start offsets and deterministic hashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFileEntry {
    pub file_id: u16,
    pub path: String,
    /// Byte offsets where each 1-based line begins; always starts with `0`.
    pub line_starts: Vec<u32>,
    pub byte_len: u32,
    /// FIPS 180-4 SHA-256 digest of the source file bytes (used by CodeView/DWARF checksums).
    pub content_sha256: [u8; 32],
    /// Deterministic FNV-1a 64-bit hash of the normalized file path.
    pub path_hash: u64,
}

impl SourceFileEntry {
    /// Builds a `SourceFileEntry` by scanning line breaks (`\n` and `\r\n`) once.
    pub fn new(file_id: u16, path: impl Into<String>, source: &str) -> Self {
        let path = path.into();
        let bytes = source.as_bytes();
        let mut line_starts = Vec::with_capacity(64);
        line_starts.push(0);
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'\n' {
                let next = (idx + 1).min(u32::MAX as usize) as u32;
                line_starts.push(next);
            }
        }
        let byte_len = bytes.len().min(u32::MAX as usize) as u32;
        let content_sha256 = sha256(bytes);
        let path_hash = fnv1a_64(path.as_bytes());
        Self {
            file_id,
            path,
            line_starts,
            byte_len,
            content_sha256,
            path_hash,
        }
    }

    /// Resolves a 0-based byte offset into a 1-based `(line, col)` using binary search.
    ///
    /// Offsets past `byte_len` are clamped to `byte_len`. Handles both LF and CRLF inputs.
    pub fn resolve_line_col(&self, byte_offset: u32) -> LineCol {
        let clamped = byte_offset.min(self.byte_len);
        let idx = self
            .line_starts
            .partition_point(|&start| start <= clamped)
            .saturating_sub(1);
        let line_start = self.line_starts.get(idx).copied().unwrap_or(0);
        let line = (idx as u32).saturating_add(1);
        let col = clamped.saturating_sub(line_start).saturating_add(1);
        LineCol { line, col }
    }

    /// Returns the total number of indexed lines (at least 1).
    #[inline]
    pub fn line_count(&self) -> u32 {
        self.line_starts.len().max(1) as u32
    }

    /// Splits `path` into `(directory, file_name)` recognizing both `/` and `\` separators.
    pub fn split_dir_and_name(&self) -> (&str, &str) {
        match self.path.rfind(['/', '\\']) {
            Some(pos) => (&self.path[..pos], &self.path[pos + 1..]),
            None => ("", self.path.as_str()),
        }
    }
}

/// Multi-file source map table mapping compact `u16` file IDs to paths, line offsets, and digests.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SourceFileTable {
    files: Vec<SourceFileEntry>,
}

impl SourceFileTable {
    /// Creates an empty source file table.
    #[inline]
    pub fn new() -> Self {
        Self { files: Vec::new() }
    }

    /// Registers a source file and returns its `file_id`.
    ///
    /// If an entry with the exact same path already exists, its existing `file_id` is reused
    /// (updating line starts and checksums if the content differs).
    pub fn register_file(&mut self, path: impl Into<String>, source: &str) -> u16 {
        let path_str = path.into();
        if let Some(existing) = self.files.iter_mut().find(|f| f.path == path_str) {
            let file_id = existing.file_id;
            let content_sha256 = sha256(source.as_bytes());
            if existing.content_sha256 != content_sha256 {
                *existing = SourceFileEntry::new(file_id, path_str, source);
            }
            return file_id;
        }
        let file_id = self.files.len().min(u16::MAX as usize) as u16;
        self.files.push(SourceFileEntry::new(file_id, path_str, source));
        file_id
    }

    /// Looks up a registered file entry by its `file_id`.
    #[inline]
    pub fn get(&self, file_id: u16) -> Option<&SourceFileEntry> {
        self.files.get(file_id as usize)
    }

    /// Finds the `file_id` for a previously registered file path.
    pub fn find_by_path(&self, path: &str) -> Option<u16> {
        self.files
            .iter()
            .find(|entry| entry.path == path)
            .map(|entry| entry.file_id)
    }

    /// Returns all registered source file entries in `file_id` order.
    #[inline]
    pub fn files(&self) -> &[SourceFileEntry] {
        &self.files
    }

    /// Returns the number of registered source files.
    #[inline]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    /// Returns `true` if no source files have been registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Resolves `(file_id, byte_offset)` to a 1-based [`LineCol`], defaulting to `(1, 1)` if unknown.
    pub fn resolve_line_col(&self, file_id: u16, byte_offset: u32) -> LineCol {
        self.get(file_id)
            .map(|entry| entry.resolve_line_col(byte_offset))
            .unwrap_or(LineCol::new(1, 1))
    }

    /// Resolves the start offset of a [`DebugSpanRef`] to a 1-based [`LineCol`].
    #[inline]
    pub fn resolve_span(&self, span: DebugSpanRef) -> LineCol {
        self.resolve_line_col(span.file_id, span.start)
    }

    /// Computes a deterministic SHA-256 fingerprint across all registered paths and file digests.
    pub fn fingerprint_sha256(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(self.files.len() * 44);
        for entry in &self.files {
            buf.extend_from_slice(&entry.file_id.to_le_bytes());
            buf.extend_from_slice(&entry.path_hash.to_le_bytes());
            buf.extend_from_slice(&entry.content_sha256);
        }
        sha256(&buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::debug_info::{DebugFunctionInfo, DebugImageInfo, IsaDebugLine, MirDebugLoc, MirFnDebugMeta};

    #[test]
    fn parses_all_rustc_debuginfo_levels() {
        assert_eq!(DebugInfoLevel::from_rustc_arg("0"), Some(DebugInfoLevel::None));
        assert_eq!(DebugInfoLevel::from_rustc_arg("none"), Some(DebugInfoLevel::None));
        assert_eq!(DebugInfoLevel::from_rustc_arg("false"), Some(DebugInfoLevel::None));
        assert_eq!(
            DebugInfoLevel::from_rustc_arg("line-tables-only"),
            Some(DebugInfoLevel::LineTablesOnly)
        );
        assert_eq!(
            DebugInfoLevel::from_rustc_arg("line-directives-only"),
            Some(DebugInfoLevel::LineTablesOnly)
        );
        assert_eq!(DebugInfoLevel::from_rustc_arg("1"), Some(DebugInfoLevel::Limited));
        assert_eq!(DebugInfoLevel::from_rustc_arg("limited"), Some(DebugInfoLevel::Limited));
        assert_eq!(DebugInfoLevel::from_rustc_arg("2"), Some(DebugInfoLevel::Full));
        assert_eq!(DebugInfoLevel::from_rustc_arg("full"), Some(DebugInfoLevel::Full));
        assert_eq!(DebugInfoLevel::from_rustc_arg(" TRUE "), Some(DebugInfoLevel::Full));
        assert_eq!(DebugInfoLevel::from_rustc_arg("invalid"), None);

        assert!(!DebugInfoLevel::None.is_enabled());
        assert!(!DebugInfoLevel::None.has_variables());
        assert_eq!(DebugInfoLevel::None.as_numeric(), 0);

        assert!(DebugInfoLevel::LineTablesOnly.is_enabled());
        assert!(!DebugInfoLevel::LineTablesOnly.has_variables());
        assert_eq!(DebugInfoLevel::LineTablesOnly.as_numeric(), 1);

        assert!(DebugInfoLevel::Limited.is_enabled());
        assert!(DebugInfoLevel::Limited.has_variables());
        assert_eq!(DebugInfoLevel::Limited.as_numeric(), 1);

        assert!(DebugInfoLevel::Full.is_enabled());
        assert!(DebugInfoLevel::Full.has_variables());
        assert_eq!(DebugInfoLevel::Full.as_numeric(), 2);
    }

    #[test]
    fn resolves_multifile_lf_and_crlf_line_col_accurately() {
        let mut table = SourceFileTable::new();
        let lf_src = "fn main() {\n    let x = 1;\n    x\n}\n";
        let crlf_src = "fn helper() {\r\n    let y = 2;\r\n\r\n    y\r\n}";

        let f0 = table.register_file("src/main.rs", lf_src);
        let f1 = table.register_file("src\\helper.rs", crlf_src);
        assert_eq!(f0, 0);
        assert_eq!(f1, 1);
        assert_eq!(table.len(), 2);
        assert_eq!(table.find_by_path("src/main.rs"), Some(0));
        assert_eq!(table.register_file("src/main.rs", lf_src), 0);

        // LF offsets
        assert_eq!(table.resolve_line_col(f0, 0), LineCol::new(1, 1));
        assert_eq!(table.resolve_line_col(f0, 3), LineCol::new(1, 4));
        let let_x = lf_src.find("let x").unwrap() as u32;
        assert_eq!(table.resolve_line_col(f0, let_x), LineCol::new(2, 5));
        let tail_x = lf_src.rfind('x').unwrap() as u32;
        assert_eq!(table.resolve_line_col(f0, tail_x), LineCol::new(3, 5));
        let close_brace = lf_src.rfind('}').unwrap() as u32;
        assert_eq!(table.resolve_line_col(f0, close_brace), LineCol::new(4, 1));
        // Clamped EOF offset
        assert_eq!(table.resolve_line_col(f0, 9999), LineCol::new(5, 1));

        // CRLF offsets (including empty CRLF line 3)
        let let_y = crlf_src.find("let y").unwrap() as u32;
        assert_eq!(table.resolve_line_col(f1, let_y), LineCol::new(2, 5));
        let line3_cr = crlf_src.find("\r\n\r\n").unwrap() as u32 + 2;
        assert_eq!(table.resolve_line_col(f1, line3_cr), LineCol::new(3, 1));
        let tail_y = crlf_src.rfind('y').unwrap() as u32;
        assert_eq!(table.resolve_line_col(f1, tail_y), LineCol::new(4, 5));
        let close_crlf = crlf_src.rfind('}').unwrap() as u32;
        assert_eq!(table.resolve_line_col(f1, close_crlf), LineCol::new(5, 1));

        // Path splitting and deterministic hashes
        let e0 = table.get(f0).unwrap();
        let e1 = table.get(f1).unwrap();
        assert_eq!(e0.split_dir_and_name(), ("src", "main.rs"));
        assert_eq!(e1.split_dir_and_name(), ("src", "helper.rs"));
        assert_ne!(e0.content_sha256, e1.content_sha256);
        assert_ne!(e0.path_hash, e1.path_hash);

        // Unknown file fallback
        assert_eq!(table.resolve_line_col(99, 42), LineCol::new(1, 1));
    }

    #[test]
    fn mir_debug_meta_lookup_and_image_guid_are_deterministic() {
        let mut table = SourceFileTable::new();
        let f0 = table.register_file("app.rs", "fn a() {}\nfn b() {}\n");

        let meta = MirFnDebugMeta {
            file_id: f0,
            decl_span: DebugSpanRef::new(f0, 0, 9),
            locs: vec![
                MirDebugLoc {
                    inst_idx: 0,
                    span: DebugSpanRef::new(f0, 0, 4),
                },
                MirDebugLoc {
                    inst_idx: 5,
                    span: DebugSpanRef::new(f0, 10, 14),
                },
            ],
            locals: Vec::new(),
        };
        assert_eq!(meta.lookup_loc(0), Some(DebugSpanRef::new(f0, 0, 4)));
        assert_eq!(meta.lookup_loc(3), Some(DebugSpanRef::new(f0, 0, 4)));
        assert_eq!(meta.lookup_loc(7), Some(DebugSpanRef::new(f0, 10, 14)));

        let guid_a = DebugImageInfo::derive_guid(&[0x90, 0xC3], &table);
        let guid_b = DebugImageInfo::derive_guid(&[0x90, 0xC3], &table);
        let guid_c = DebugImageInfo::derive_guid(&[0x90, 0x90, 0xC3], &table);
        assert_eq!(guid_a, guid_b);
        assert_ne!(guid_a, guid_c);

        let mut img = DebugImageInfo {
            level: DebugInfoLevel::Full,
            dwarf_version: 4,
            source_files: table,
            functions: vec![
                DebugFunctionInfo {
                    symbol_name: "b".into(),
                    code_offset: 32,
                    code_size: 16,
                    file_id: f0,
                    decl_line: 2,
                    decl_col: 1,
                    lines: vec![IsaDebugLine {
                        code_offset: 0,
                        file_id: f0,
                        line: 2,
                        col: 1,
                    }],
                    locals: Vec::new(),
                    unwind: None,
                },
                DebugFunctionInfo {
                    symbol_name: "a".into(),
                    code_offset: 0,
                    code_size: 16,
                    file_id: f0,
                    decl_line: 1,
                    decl_col: 1,
                    lines: vec![IsaDebugLine {
                        code_offset: 4,
                        file_id: f0,
                        line: 1,
                        col: 5,
                    }],
                    locals: Vec::new(),
                    unwind: None,
                },
            ],
            image_guid: guid_a,
            pdb_age: 1,
        };
        img.sort_functions_by_offset();
        assert_eq!(img.functions[0].symbol_name, "a");
        assert_eq!(img.resolve_code_location(6), Some((f0, LineCol::new(1, 5))));
        assert_eq!(img.resolve_code_location(36), Some((f0, LineCol::new(2, 1))));
        assert_eq!(img.resolve_code_location(20), None);
    }
}
