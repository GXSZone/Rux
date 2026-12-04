//! # DP1 `core::ext_meta` — Frozen Phase C External FFI, Crate, and `cfg` Contracts
//!
//! Holds Phase C metadata descriptors (`ExternAbi`, `ExternFnDecl`, `FnExportMeta`,
//! `CfgEnv`, `CrateType`, `StdTierMode`) behind `AstExtMeta`, initialized lazily with
//! zero heap allocations when unused so `#![no_std]` programs incur zero overhead.

use crate::core::{Span, SymbolId, TargetTriple, TypeId};

/// Calling convention ABI for external declarations and exported functions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExternAbi {
    #[default]
    Rust = 0,
    C = 1,
    System = 2,
    CUnwind = 3,
    Stdcall = 4,
}

impl ExternAbi {
    /// Parses a Rust ABI literal string such as `"C"`, `"system"`, or `"C-unwind"`.
    pub fn parse(abi: &str) -> Option<Self> {
        match abi {
            "Rust" => Some(Self::Rust),
            "C" => Some(Self::C),
            "system" => Some(Self::System),
            "C-unwind" => Some(Self::CUnwind),
            "stdcall" => Some(Self::Stdcall),
            _ => None,
        }
    }

    /// Returns the canonical ABI spelling.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "Rust",
            Self::C => "C",
            Self::System => "system",
            Self::CUnwind => "C-unwind",
            Self::Stdcall => "stdcall",
        }
    }

    /// Returns `true` when this ABI uses an external C-compatible calling convention.
    #[inline]
    pub const fn is_c_abi(self) -> bool {
        !matches!(self, Self::Rust)
    }
}

/// Native library linkage kind parsed from `#[link(kind = "...")]` or `-l kind=name`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LinkLibKind {
    #[default]
    Dylib = 0,
    Static = 1,
    Framework = 2,
}

impl LinkLibKind {
    /// Parses a native link library kind string.
    pub fn parse(kind: &str) -> Option<Self> {
        match kind {
            "dylib" => Some(Self::Dylib),
            "static" => Some(Self::Static),
            "framework" => Some(Self::Framework),
            _ => None,
        }
    }
}

/// Native library link directive attached via `#[link(...)]` or CLI `-l`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternLinkLib {
    pub name: String,
    pub kind: LinkLibKind,
    pub modifiers: Vec<String>,
}

/// External function declaration parsed from an `extern "<abi>" { fn ...; }` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternFnDecl {
    pub local_name: SymbolId,
    pub link_name: String,
    pub lib_name: Option<String>,
    pub abi: ExternAbi,
    pub params: Vec<TypeId>,
    pub return_ty: TypeId,
    pub is_variadic: bool,
    pub is_unsafe: bool,
    pub span: Span,
}

/// External static declaration parsed from an `extern "<abi>" { static ...; }` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternStaticDecl {
    pub local_name: SymbolId,
    pub link_name: String,
    pub ty: TypeId,
    pub is_mut: bool,
    pub span: Span,
}

/// Export metadata for functions marked `#[no_mangle]`, `#[export_name]`, or `#[link_section]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnExportMeta {
    pub fn_idx: u32,
    pub abi: ExternAbi,
    pub export_name: Option<String>,
    pub no_mangle: bool,
    pub link_section: Option<String>,
}

/// Target and feature configuration environment used to evaluate `#[cfg(...)]` predicates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfgEnv {
    pub target: TargetTriple,
    pub features: Vec<String>,
    pub cfgs: Vec<(String, Option<String>)>,
    pub test_mode: bool,
    pub debug_assertions: bool,
}

impl Default for CfgEnv {
    #[inline]
    fn default() -> Self {
        Self::new(TargetTriple::host())
    }
}

impl CfgEnv {
    /// Creates a `CfgEnv` for `target` with empty feature/cfg vectors (zero heap allocation).
    #[inline]
    pub const fn new(target: TargetTriple) -> Self {
        Self {
            target,
            features: Vec::new(),
            cfgs: Vec::new(),
            test_mode: false,
            debug_assertions: false,
        }
    }

    /// Evaluates a single `#[cfg(...)]` atom `(key, optional_value)` against this environment.
    pub fn matches_atom(&self, key: &str, value: Option<&str>) -> bool {
        let (os, arch, family, env) = match self.target {
            TargetTriple::X86_64Windows => ("windows", "x86_64", "windows", "msvc"),
            TargetTriple::X86_64Linux => ("linux", "x86_64", "unix", "gnu"),
            TargetTriple::AArch64Linux => ("linux", "aarch64", "unix", "gnu"),
            TargetTriple::AArch64MacOS => ("macos", "aarch64", "unix", ""),
        };
        match (key, value) {
            ("windows", None) => family == "windows",
            ("unix", None) => family == "unix",
            ("test", None) => self.test_mode,
            ("debug_assertions", None) => self.debug_assertions,
            ("target_os", Some(v)) => v == os,
            ("target_arch", Some(v)) => v == arch,
            ("target_family", Some(v)) => v == family,
            ("target_env", Some(v)) => v == env,
            ("target_pointer_width", Some(v)) => v == "64",
            ("target_endian", Some(v)) => v == "little",
            ("feature", Some(v)) => self.features.iter().any(|f| f == v),
            _ => self
                .cfgs
                .iter()
                .any(|(k, v)| k == key && v.as_deref() == value),
        }
    }

    fn heap_bytes(&self) -> usize {
        self.features.capacity() * std::mem::size_of::<String>()
            + self.cfgs.capacity() * std::mem::size_of::<(String, Option<String>)>()
    }
}

/// Output artifact kind corresponding to `rustc --crate-type`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CrateType {
    #[default]
    Bin = 0,
    Lib = 1,
    Rlib = 2,
    Dylib = 3,
    Cdylib = 4,
    Staticlib = 5,
    ProcMacro = 6,
}

impl CrateType {
    /// Parses a `rustc --crate-type` string.
    pub fn parse(spec: &str) -> Option<Self> {
        match spec {
            "bin" => Some(Self::Bin),
            "lib" => Some(Self::Lib),
            "rlib" => Some(Self::Rlib),
            "dylib" => Some(Self::Dylib),
            "cdylib" => Some(Self::Cdylib),
            "staticlib" => Some(Self::Staticlib),
            "proc-macro" => Some(Self::ProcMacro),
            _ => None,
        }
    }

    /// Returns the canonical `rustc --crate-type` name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bin => "bin",
            Self::Lib => "lib",
            Self::Rlib => "rlib",
            Self::Dylib => "dylib",
            Self::Cdylib => "cdylib",
            Self::Staticlib => "staticlib",
            Self::ProcMacro => "proc-macro",
        }
    }
}

/// Crate standard library injection mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StdTierMode {
    NoStd = 0,
    #[default]
    StdTiered = 1,
}

/// Bitmask of lazily reachable `std` modules required by the crate.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StdModuleMask(pub u8);

impl StdModuleMask {
    pub const NONE: Self = Self(0);
    pub const CORE_ALLOC: Self = Self(1 << 0);
    pub const PANIC_TLS: Self = Self(1 << 1);
    pub const IO_FS: Self = Self(1 << 2);
    pub const ENV_PROC: Self = Self(1 << 3);
    pub const SYNC_THREAD: Self = Self(1 << 4);
    pub const NET_TIME: Self = Self(1 << 5);
    pub const COLLECTIONS_EXT: Self = Self(1 << 6);
    pub const ALL: Self = Self(0x3F);
    pub const WITH_COLLECTIONS_EXT: Self = Self(0x7F);

    /// Returns `true` when no `std` modules are enabled.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when every module bit in `other` is present in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Sets all module bits in `other` on `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Returns the union of module bits in `self` and `other`.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Read-only slice view over all Phase C extension metadata pools.
#[derive(Debug, Clone, Copy)]
pub struct AstExtView<'a> {
    pub link_libs: &'a [ExternLinkLib],
    pub extern_fns: &'a [ExternFnDecl],
    pub extern_statics: &'a [ExternStaticDecl],
    pub fn_exports: &'a [FnExportMeta],
    pub fn_ptr_abis: &'a [(u32, ExternAbi, bool)],
    pub cfg_env: Option<&'a CfgEnv>,
    pub crate_type: Option<CrateType>,
    pub std_mode: Option<StdTierMode>,
    pub std_mask: StdModuleMask,
}

/// Multi-variant configuration update operation for `AstExtMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtConfigOp {
    SetCfgEnv(Option<CfgEnv>),
    SetCrateType(Option<CrateType>),
    SetStdMode(Option<StdTierMode>),
    SetStdMask(StdModuleMask),
}

/// Deep Phase C extension metadata facade attached to `AstColdMeta`.
///
/// Initializes with zero heap allocations so `#![no_std]` programs without FFI pay zero cost.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AstExtMeta {
    pub link_libs: Vec<ExternLinkLib>,
    pub extern_fns: Vec<ExternFnDecl>,
    pub extern_statics: Vec<ExternStaticDecl>,
    pub fn_exports: Vec<FnExportMeta>,
    pub fn_ptr_abis: Vec<(u32, ExternAbi, bool)>,
    pub cfg_env: Option<CfgEnv>,
    pub crate_type: Option<CrateType>,
    pub std_mode: Option<StdTierMode>,
    pub std_mask: StdModuleMask,
}

impl AstExtMeta {
    /// Returns a methodless read-only view over all Phase C extension metadata pools.
    #[inline]
    pub fn view(&self) -> AstExtView<'_> {
        AstExtView {
            link_libs: &self.link_libs,
            extern_fns: &self.extern_fns,
            extern_statics: &self.extern_statics,
            fn_exports: &self.fn_exports,
            fn_ptr_abis: &self.fn_ptr_abis,
            cfg_env: self.cfg_env.as_ref(),
            crate_type: self.crate_type,
            std_mode: self.std_mode,
            std_mask: self.std_mask,
        }
    }

    /// Applies a crate-level Phase C configuration update (`cfg_env`, `crate_type`, `std_mode`, `std_mask`).
    #[inline]
    pub fn apply_config(&mut self, op: ExtConfigOp) {
        match op {
            ExtConfigOp::SetCfgEnv(env) => self.cfg_env = env,
            ExtConfigOp::SetCrateType(ct) => self.crate_type = ct,
            ExtConfigOp::SetStdMode(mode) => self.std_mode = mode,
            ExtConfigOp::SetStdMask(mask) => self.std_mask = mask,
        }
    }

    /// Registers a native library link directive, deduplicating by `(name, kind)`.
    pub fn register_link_lib(&mut self, lib: ExternLinkLib) -> usize {
        if let Some(pos) = self
            .link_libs
            .iter()
            .position(|existing| existing.name == lib.name && existing.kind == lib.kind)
        {
            return pos;
        }
        let idx = self.link_libs.len();
        self.link_libs.push(lib);
        idx
    }

    /// Appends or replaces an `extern` function declaration keyed by `local_name`.
    pub fn register_extern_fn(&mut self, decl: ExternFnDecl) -> u32 {
        if let Some(pos) = self
            .extern_fns
            .iter()
            .position(|existing| existing.local_name == decl.local_name)
        {
            self.extern_fns[pos] = decl;
            return pos as u32;
        }
        let idx = u32::try_from(self.extern_fns.len())
            .expect("ExternFnDecl pool exceeded u32 index space");
        self.extern_fns.push(decl);
        idx
    }

    /// Appends or replaces an `extern` static declaration keyed by `local_name`.
    pub fn register_extern_static(&mut self, decl: ExternStaticDecl) -> u32 {
        if let Some(pos) = self
            .extern_statics
            .iter()
            .position(|existing| existing.local_name == decl.local_name)
        {
            self.extern_statics[pos] = decl;
            return pos as u32;
        }
        let idx = u32::try_from(self.extern_statics.len())
            .expect("ExternStaticDecl pool exceeded u32 index space");
        self.extern_statics.push(decl);
        idx
    }

    /// Registers or updates function export metadata keyed by `fn_idx`.
    pub fn register_fn_export(&mut self, meta: FnExportMeta) -> u32 {
        if let Some(pos) = self
            .fn_exports
            .iter()
            .position(|existing| existing.fn_idx == meta.fn_idx)
        {
            self.fn_exports[pos] = meta;
            return pos as u32;
        }
        let idx = u32::try_from(self.fn_exports.len())
            .expect("FnExportMeta pool exceeded u32 index space");
        self.fn_exports.push(meta);
        idx
    }

    /// Returns `(abi, is_variadic)` for `fn_sig_idx`, defaulting to `(ExternAbi::Rust, false)`.
    #[inline]
    pub fn fn_ptr_abi(&self, fn_sig_idx: u32) -> (ExternAbi, bool) {
        self.fn_ptr_abis
            .iter()
            .find(|&&(idx, _, _)| idx == fn_sig_idx)
            .map_or((ExternAbi::Rust, false), |&(_, abi, is_var)| (abi, is_var))
    }

    /// Records non-default `(abi, is_variadic)` metadata for `fn_sig_idx`.
    pub fn set_fn_ptr_abi(&mut self, fn_sig_idx: u32, abi: ExternAbi, is_variadic: bool) {
        if let Some(pos) = self
            .fn_ptr_abis
            .iter()
            .position(|&(idx, _, _)| idx == fn_sig_idx)
        {
            if abi == ExternAbi::Rust && !is_variadic {
                self.fn_ptr_abis.swap_remove(pos);
            } else {
                self.fn_ptr_abis[pos] = (fn_sig_idx, abi, is_variadic);
            }
            return;
        }
        if abi != ExternAbi::Rust || is_variadic {
            self.fn_ptr_abis.push((fn_sig_idx, abi, is_variadic));
        }
    }

    /// Returns `true` when no Phase C extension metadata has been populated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.link_libs.is_empty()
            && self.extern_fns.is_empty()
            && self.extern_statics.is_empty()
            && self.fn_exports.is_empty()
            && self.fn_ptr_abis.is_empty()
            && self.cfg_env.is_none()
            && self.crate_type.is_none()
            && self.std_mode.is_none()
            && self.std_mask.is_empty()
    }

    /// Returns total allocated heap capacity in bytes across extension pools.
    pub fn heap_bytes(&self) -> usize {
        self.link_libs.capacity() * std::mem::size_of::<ExternLinkLib>()
            + self.extern_fns.capacity() * std::mem::size_of::<ExternFnDecl>()
            + self.extern_statics.capacity() * std::mem::size_of::<ExternStaticDecl>()
            + self.fn_exports.capacity() * std::mem::size_of::<FnExportMeta>()
            + self.fn_ptr_abis.capacity() * std::mem::size_of::<(u32, ExternAbi, bool)>()
            + self.cfg_env.as_ref().map_or(0, CfgEnv::heap_bytes)
    }

    /// Appends canonical Phase C extension metadata bytes for semantic hashing.
    pub(in crate::core) fn append_semantic_bytes(&self, out: &mut Vec<u8>) {
        if self.is_empty() {
            return;
        }
        out.push(b'C');
        out.push(self.crate_type.map_or(u8::MAX, |c| c as u8));
        out.push(self.std_mode.map_or(u8::MAX, |m| m as u8));
        out.push(self.std_mask.0);
        out.extend_from_slice(&(self.link_libs.len() as u32).to_le_bytes());
        for lib in &self.link_libs {
            out.push(lib.kind as u8);
            out.extend_from_slice(&(lib.name.len() as u32).to_le_bytes());
            out.extend_from_slice(lib.name.as_bytes());
        }
        out.extend_from_slice(&(self.extern_fns.len() as u32).to_le_bytes());
        for decl in &self.extern_fns {
            out.push(decl.abi as u8);
            out.push(u8::from(decl.is_variadic) | (u8::from(decl.is_unsafe) << 1));
            out.extend_from_slice(&decl.local_name.0.to_le_bytes());
            out.extend_from_slice(&(decl.link_name.len() as u32).to_le_bytes());
            out.extend_from_slice(decl.link_name.as_bytes());
            out.extend_from_slice(&(decl.params.len() as u32).to_le_bytes());
            for p in &decl.params {
                out.extend_from_slice(&p.0.to_le_bytes());
            }
            out.extend_from_slice(&decl.return_ty.0.to_le_bytes());
        }
        out.extend_from_slice(&(self.extern_statics.len() as u32).to_le_bytes());
        for st in &self.extern_statics {
            out.push(u8::from(st.is_mut));
            out.extend_from_slice(&st.local_name.0.to_le_bytes());
            out.extend_from_slice(&(st.link_name.len() as u32).to_le_bytes());
            out.extend_from_slice(st.link_name.as_bytes());
            out.extend_from_slice(&st.ty.0.to_le_bytes());
        }
        out.extend_from_slice(&(self.fn_exports.len() as u32).to_le_bytes());
        for exp in &self.fn_exports {
            out.extend_from_slice(&exp.fn_idx.to_le_bytes());
            out.push(exp.abi as u8);
            out.push(u8::from(exp.no_mangle));
            if let Some(name) = &exp.export_name {
                out.extend_from_slice(&(name.len() as u32).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
            } else {
                out.extend_from_slice(&u32::MAX.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.fn_ptr_abis.len() as u32).to_le_bytes());
        for &(idx, abi, is_var) in &self.fn_ptr_abis {
            out.extend_from_slice(&idx.to_le_bytes());
            out.push(abi as u8);
            out.push(u8::from(is_var));
        }
    }
}
