//! # DP1 `core` — Foundational Primitives, Target Specifications, and 16B POD Base
//!
//! Boundary invariant: sole zero-dependency leaf module ($DP_1$) in the compiler matrix.
//! Strictly downward-only: scalar primitives here never reference child submodules or upper layers.

pub mod c_abi;
pub mod cold;
pub use cold as cold_meta;
pub use cold::stream as cold_stream;
pub mod debug_info;
pub mod ext_meta;
pub mod hash;
pub mod layout;
pub mod mmap;
pub mod pod_ast;
mod pod_hash;
pub mod pod_pool;
pub mod rmeta;
pub use rmeta as rmeta_types;
pub mod slab_arena;
mod types;

pub use cold::{ProcMacroKind, ProcMacroMeta};
pub use types::snapshot_type_arena;
/// Phase B frozen function signature flags (bits 8..=11 of `FunctionSignature::_reserved`).
#[allow(dead_code)]
pub const FN_FLAG_ASYNC: u16 = 1 << 8;
#[allow(dead_code)]
pub const FN_FLAG_HAS_TRAIT_BOUNDS: u16 = 1 << 9;
#[allow(dead_code)]
pub const FN_FLAG_VTABLE_THUNK: u16 = 1 << 10;
#[allow(dead_code)]
pub const FN_FLAG_PROC_MACRO: u16 = 1 << 11;

/// Phase C frozen function signature flags (bits 12..=15 of `FunctionSignature::_reserved`).
#[allow(dead_code)]
pub const FN_FLAG_EXTERN: u16 = 1 << 12;
#[allow(dead_code)]
pub const FN_FLAG_VARIADIC: u16 = 1 << 13;
#[allow(dead_code)]
pub const FN_FLAG_NO_MANGLE: u16 = 1 << 14;
#[allow(dead_code)]
pub const FN_FLAG_EXPORTED: u16 = 1 << 15;

use std::collections::HashMap;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ExprId(pub u32);

impl ExprId {
    pub const NONE: ExprId = ExprId(u32::MAX);
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct StmtId(pub u32);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct FnId(pub u32);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct SymbolId(pub u32);

impl SymbolId {
    pub const NONE: SymbolId = SymbolId(u32::MAX);
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct TypeId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeKind {
    Primitive(&'static str),
    Struct(usize),
    ArrayI32(usize),
    Array(TypeId, usize),
    Enum(usize),
    Union(usize),
    Vec(TypeId),
    Map(TypeId, TypeId),
    RawPtr { inner: TypeId, mutable: bool },
}

impl TypeId {
    pub const UNKNOWN: TypeId = TypeId(0);
    pub const UNIT: TypeId = TypeId(1);
    pub const I32: TypeId = TypeId(2);
    pub const I64: TypeId = TypeId(3);
    pub const BOOL: TypeId = TypeId(4);
    pub const REF_I32: TypeId = TypeId(5);
    pub const MUT_REF_I32: TypeId = TypeId(6);
    pub const GENERIC_T: TypeId = TypeId(7);
    pub const STR: TypeId = TypeId(8);
    pub const BYTES: TypeId = TypeId(9);
    pub const CHAR: TypeId = TypeId(10);
    pub const STRING: TypeId = TypeId(11);
    pub const U8: TypeId = TypeId(12);
    pub const U16: TypeId = TypeId(13);
    pub const U32: TypeId = TypeId(14);
    pub const U64: TypeId = TypeId(15);
    pub const USIZE: TypeId = TypeId(16);
    pub const ISIZE: TypeId = TypeId(17);
    pub const F32: TypeId = TypeId(18);
    pub const F64: TypeId = TypeId(19);
    pub const I8: TypeId = TypeId(20);
    pub const I16: TypeId = TypeId(21);
    pub const NEVER: TypeId = TypeId(22);
    pub const ATOMIC_BOOL: TypeId = TypeId(23);
    pub const ATOMIC_I32: TypeId = TypeId(24);
    pub const ATOMIC_U32: TypeId = TypeId(25);
    pub const ATOMIC_I64: TypeId = TypeId(26);
    pub const ATOMIC_U64: TypeId = TypeId(27);
    pub const ATOMIC_ISIZE: TypeId = TypeId(28);
    pub const ATOMIC_USIZE: TypeId = TypeId(29);
    pub const ORDERING: TypeId = TypeId(30);
    pub const SELF_TYPE: TypeId = TypeId(31);
    pub const WAKER: TypeId = TypeId(32);
    pub const VEC_I32: TypeId = TypeId(types::VEC_BASE + Self::I32.0);

    #[inline(always)]
    pub const fn is_unsigned(self) -> bool {
        matches!(self.0, 12 | 13 | 14 | 15 | 16)
    }

    #[inline(always)]
    pub const fn is_integer(self) -> bool {
        matches!(self.0, 2 | 3 | 12 | 13 | 14 | 15 | 16 | 17 | 20 | 21)
    }

    #[inline(always)]
    pub const fn is_float(self) -> bool {
        matches!(self.0, 18 | 19)
    }

    #[inline(always)]
    pub const fn is_64bit_int(self) -> bool {
        matches!(self.0, 3 | 15 | 16 | 17)
    }

    #[inline]
    pub fn atomic_ptr_of(inner: TypeId) -> TypeId {
        TypeId(types::intern_tagged(7, inner.0, 0))
    }

    #[inline(always)]
    pub const fn is_interned(self) -> bool {
        (self.0 & types::INTERNED_TAG) != 0
    }

    #[inline(always)]
    pub const fn interned_idx(self) -> usize {
        (self.0 & !types::INTERNED_TAG) as usize
    }

    #[inline]
    pub fn lookup_interned_raw(self) -> Option<(u8, u32, u32)> {
        types::lookup_interned(self.0)
    }

    #[inline]
    pub fn from_interned_raw(kind: u8, first: u32, second: u32) -> TypeId {
        TypeId(types::intern_tagged(kind, first, second))
    }

    #[inline]
    pub fn atomic_info(self) -> Option<(TypeId, u8)> {
        types::atomic_info(self.0).map(|(raw, sz)| (TypeId(raw), sz))
    }

    #[inline]
    pub fn is_atomic(self) -> bool {
        self.atomic_info().is_some()
    }

    #[inline(always)]
    #[cfg(test)]
    pub const fn is_f64(self) -> bool {
        self.0 == 19
    }

    #[inline(always)]
    pub const fn struct_type(idx: u32) -> TypeId {
        TypeId(types::STRUCT_BASE + idx)
    }

    #[inline(always)]
    pub const fn array_i32(len: u32) -> TypeId {
        TypeId(types::ARRAY_I32_BASE + len)
    }

    #[inline]
    pub fn array_of(elem: TypeId, len: u32) -> TypeId {
        if elem == TypeId::I32 {
            Self::array_i32(len)
        } else {
            TypeId(types::intern_tagged(2, elem.0, len))
        }
    }

    #[inline(always)]
    pub const fn enum_type(idx: u32) -> TypeId {
        TypeId(types::ENUM_BASE + idx)
    }

    #[inline(always)]
    pub const fn union_type(idx: u32) -> TypeId {
        TypeId(types::UNION_BASE + idx)
    }

    #[inline]
    pub fn vec_of(elem: TypeId) -> TypeId {
        if elem.0 < types::MAP_BASE - types::VEC_BASE {
            TypeId(types::VEC_BASE + elem.0)
        } else {
            TypeId(types::intern_tagged(0, elem.0, 0))
        }
    }

    #[inline]
    pub fn map_of(key: TypeId, val: TypeId) -> TypeId {
        if key.0 < types::MAP_STRIDE && val.0 < types::MAP_STRIDE {
            TypeId(types::MAP_BASE + key.0 * types::MAP_STRIDE + val.0)
        } else {
            TypeId(types::intern_tagged(1, key.0, val.0))
        }
    }

    #[inline]
    pub fn ref_of_elem(inner: TypeId, kind: BorrowKind) -> TypeId {
        if matches!(inner, Self::STR | Self::BYTES) && kind == BorrowKind::Shared {
            return inner;
        }
        if inner == Self::I32 {
            return match kind {
                BorrowKind::Shared => Self::REF_I32,
                BorrowKind::Mutable => Self::MUT_REF_I32,
            };
        }
        let kind_tag = if kind == BorrowKind::Mutable { 4 } else { 3 };
        TypeId(types::intern_tagged(kind_tag, inner.0, 0))
    }

    #[inline]
    pub fn raw_ptr_of(inner: TypeId, mutable: bool) -> TypeId {
        let kind_tag = if mutable { 6 } else { 5 };
        TypeId(types::intern_tagged(kind_tag, inner.0, 0))
    }

    #[inline]
    pub fn fn_ptr(fn_sig_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(8, fn_sig_idx, 0))
    }

    #[inline]
    pub fn tuple(tuple_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(9, tuple_idx, 0))
    }

    #[inline]
    pub fn assoc_proj(proj_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(10, proj_idx, 0))
    }

    #[inline]
    pub fn closure_ty(closure_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(11, closure_idx, 0))
    }

    #[inline]
    pub fn impl_trait(bound_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(13, bound_idx, 0))
    }

    #[inline]
    pub fn dyn_trait(dyn_spec_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(12, dyn_spec_idx, 0))
    }

    #[inline]
    pub fn pin_ty(inner_ptr_ty: TypeId) -> TypeId {
        TypeId(types::intern_tagged(14, inner_ptr_ty.0, 0))
    }

    #[inline]
    pub fn future_sm(machine_idx: u32) -> TypeId {
        TypeId(types::intern_tagged(15, machine_idx, 0))
    }

    #[inline]
    pub fn c_variadic() -> TypeId {
        TypeId(types::intern_tagged(16, 0, 0))
    }

    #[inline]
    pub fn slice_of(elem_ty: TypeId) -> TypeId {
        TypeId(types::intern_tagged(17, elem_ty.0, 0))
    }

    #[inline]
    pub fn extern_opaque(sym_id: SymbolId) -> TypeId {
        TypeId(types::intern_tagged(18, sym_id.0, 0))
    }

    #[inline]
    pub fn fn_ptr_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((8, fn_sig_idx, _)) => Some(fn_sig_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_fn_ptr(self) -> bool {
        self.fn_ptr_idx().is_some()
    }

    #[inline]
    pub fn tuple_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((9, tuple_idx, _)) => Some(tuple_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_tuple(self) -> bool {
        self.tuple_idx().is_some()
    }

    #[inline]
    pub fn assoc_proj_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((10, proj_idx, _)) => Some(proj_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_assoc_proj(self) -> bool {
        self.assoc_proj_idx().is_some()
    }

    #[inline]
    pub fn closure_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((11, closure_idx, _)) => Some(closure_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_closure_ty(self) -> bool {
        self.closure_idx().is_some()
    }

    #[inline]
    pub fn impl_trait_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((13, bound_idx, _)) => Some(bound_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_impl_trait(self) -> bool {
        self.impl_trait_idx().is_some()
    }

    #[inline]
    pub fn dyn_trait_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((12, dyn_spec_idx, _)) => Some(dyn_spec_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_dyn_trait(self) -> bool {
        self.dyn_trait_idx().is_some()
    }

    #[inline]
    pub fn is_dyn_fat_ptr(self) -> bool {
        if self.is_explicit_ref() {
            return self.strip_one_ref().is_dyn_trait();
        }
        if let Some((inner, _)) = self.strip_one_raw_ptr() {
            return inner.is_dyn_trait();
        }
        false
    }

    #[inline]
    pub fn pin_inner_ty(self) -> Option<TypeId> {
        match types::lookup_interned(self.0) {
            Some((14, inner_ptr_ty, _)) => Some(TypeId(inner_ptr_ty)),
            _ => None,
        }
    }

    #[inline]
    pub fn is_pin(self) -> bool {
        self.pin_inner_ty().is_some()
    }

    #[inline]
    pub fn future_sm_idx(self) -> Option<u32> {
        match types::lookup_interned(self.0) {
            Some((15, machine_idx, _)) => Some(machine_idx),
            _ => None,
        }
    }

    #[inline]
    pub fn is_future_sm(self) -> bool {
        self.future_sm_idx().is_some()
    }

    #[inline]
    pub fn is_c_variadic(self) -> bool {
        matches!(types::lookup_interned(self.0), Some((16, _, _)))
    }

    #[inline]
    pub fn slice_elem_ty(self) -> Option<TypeId> {
        match types::lookup_interned(self.0) {
            Some((17, elem_ty, _)) => Some(TypeId(elem_ty)),
            _ => None,
        }
    }

    #[inline]
    pub fn is_slice(self) -> bool {
        self.slice_elem_ty().is_some()
    }

    #[inline]
    pub fn is_slice_fat_ptr(self) -> bool {
        if self.is_explicit_ref() {
            return self.strip_one_ref().is_slice();
        }
        if let Some((inner, _)) = self.strip_one_raw_ptr() {
            return inner.is_slice();
        }
        false
    }

    #[inline]
    pub fn extern_opaque_sym(self) -> Option<SymbolId> {
        match types::lookup_interned(self.0) {
            Some((18, sym_id, _)) => Some(SymbolId(sym_id)),
            _ => None,
        }
    }

    #[inline]
    pub fn is_extern_opaque(self) -> bool {
        self.extern_opaque_sym().is_some()
    }

    #[inline(always)]
    pub const fn is_self_type(self) -> bool {
        self.0 == Self::SELF_TYPE.0
    }

    #[inline]
    pub fn is_copy_default(self) -> bool {
        types::eval_pred(self.0, types::TypePred::CopyDefault).unwrap_or(false)
    }

    #[inline]
    pub fn is_sized_default(self) -> bool {
        types::eval_pred(self.0, types::TypePred::SizedDefault).unwrap_or(false)
    }

    #[inline]
    pub fn is_raw_ptr(self) -> bool {
        matches!(types::lookup_interned(self.0), Some((5 | 6, _, _)))
    }

    #[inline]
    #[cfg(test)]
    pub fn is_mut_raw_ptr(self) -> bool {
        matches!(types::lookup_interned(self.0), Some((6, _, _)))
    }

    #[inline]
    pub fn strip_one_raw_ptr(self) -> Option<(TypeId, bool)> {
        match types::lookup_interned(self.0) {
            Some((5, inner, _)) => Some((TypeId(inner), false)),
            Some((6, inner, _)) => Some((TypeId(inner), true)),
            _ => None,
        }
    }

    #[inline]
    #[cfg(test)]
    pub fn is_pointer_like(self) -> bool {
        self.is_explicit_ref() || self.is_raw_ptr() || self.is_fn_ptr()
    }

    #[inline]
    pub fn borrow_kind(self) -> Option<BorrowKind> {
        types::eval_pred(self.0, types::TypePred::BorrowIsMut)
            .map(|m| if m { BorrowKind::Mutable } else { BorrowKind::Shared })
    }

    #[inline]
    pub fn is_explicit_ref(self) -> bool {
        types::eval_pred(self.0, types::TypePred::ExplicitRef).unwrap_or(false)
    }

    #[inline]
    pub fn strip_one_ref(self) -> TypeId {
        TypeId(types::strip_ref_kind(self.0, true))
    }

    #[inline]
    pub fn strip_ref(self) -> TypeId {
        TypeId(types::strip_ref_kind(self.0, false))
    }

    #[inline]
    pub fn classify(self) -> TypeKind {
        match types::classify(self.0) {
            types::RawTypeKind::Primitive(s) => TypeKind::Primitive(s),
            types::RawTypeKind::Struct(i) => TypeKind::Struct(i),
            types::RawTypeKind::ArrayI32(l) => TypeKind::ArrayI32(l),
            types::RawTypeKind::Array(e, l) => TypeKind::Array(TypeId(e), l),
            types::RawTypeKind::Enum(i) => TypeKind::Enum(i),
            types::RawTypeKind::Union(i) => TypeKind::Union(i),
            types::RawTypeKind::Vec(e) => TypeKind::Vec(TypeId(e)),
            types::RawTypeKind::Map(k, v) => TypeKind::Map(TypeId(k), TypeId(v)),
            types::RawTypeKind::RawPtr { inner, mutable } => TypeKind::RawPtr {
                inner: TypeId(inner),
                mutable,
            },
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructFieldDef {
    pub name: SymbolId,
    pub ty: TypeId,
    pub offset_bytes: u32,
    pub slot_index: u32,
    pub span: Span,
}

impl Span {
    #[inline(always)]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BinaryOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Eq = 4,
    Ne = 5,
    Lt = 6,
    Le = 7,
    Gt = 8,
    Ge = 9,
    Rem = 10,
    BitAnd = 11,
    BitOr = 12,
    BitXor = 13,
    Shl = 14,
    Shr = 15,
    UDiv = 16,
    URem = 17,
    ULt = 18,
    ULe = 19,
    UGt = 20,
    UGe = 21,
    UShr = 22,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BorrowKind {
    Shared = 0,
    Mutable = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IsaKind {
    X86_64,
    AArch64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiKind {
    Win64,
    SysV64,
    Aapcs64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetTriple {
    X86_64Windows,
    X86_64Linux,
    AArch64Linux,
    AArch64MacOS,
}

impl TargetTriple {
    pub const ALL: [TargetTriple; 4] = [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ];

    pub const fn host() -> Self {
        if cfg!(windows) {
            Self::X86_64Windows
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Self::AArch64MacOS
        } else if cfg!(target_arch = "aarch64") {
            Self::AArch64Linux
        } else {
            Self::X86_64Linux
        }
    }

    pub fn parse(spec: &str) -> Result<Self, String> {
        Self::from_rustc_triple(spec)
    }

    /// Parses either a canonical rustc triple or a Rux short target alias.
    pub fn from_rustc_triple(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "x86_64-pc-windows-msvc"
            | "x86_64-pc-windows-gnu"
            | "x86_64-windows"
            | "win64"
            | "windows" => Ok(Self::X86_64Windows),
            "x86_64-unknown-linux-gnu"
            | "x86_64-unknown-linux-musl"
            | "x86_64-linux"
            | "linux-x64" => Ok(Self::X86_64Linux),
            "aarch64-unknown-linux-gnu"
            | "aarch64-unknown-linux-musl"
            | "aarch64-linux"
            | "arm64-linux"
            | "aarch64"
            | "arm64" => Ok(Self::AArch64Linux),
            "aarch64-apple-darwin" | "aarch64-macos" | "arm64-macos" | "macos" => {
                Ok(Self::AArch64MacOS)
            }
            _ => Err(format!(
                "Unsupported target `{}`. Valid: x86_64-windows, x86_64-linux, aarch64-linux, aarch64-macos, or canonical rustc triples",
                s
            )),
        }
    }

    pub const fn rustc_triple(self) -> &'static str {
        match self {
            Self::X86_64Windows => "x86_64-pc-windows-msvc",
            Self::X86_64Linux => "x86_64-unknown-linux-gnu",
            Self::AArch64Linux => "aarch64-unknown-linux-gnu",
            Self::AArch64MacOS => "aarch64-apple-darwin",
        }
    }

    pub const fn exe_suffix(self) -> &'static str {
        match self {
            Self::X86_64Windows => ".exe",
            Self::X86_64Linux | Self::AArch64Linux | Self::AArch64MacOS => "",
        }
    }

    pub const fn dylib_prefix_suffix(self) -> (&'static str, &'static str) {
        match self {
            Self::X86_64Windows => ("", ".dll"),
            Self::X86_64Linux | Self::AArch64Linux => ("lib", ".so"),
            Self::AArch64MacOS => ("lib", ".dylib"),
        }
    }

    pub const fn isa(self) -> IsaKind {
        match self {
            Self::X86_64Windows | Self::X86_64Linux => IsaKind::X86_64,
            Self::AArch64Linux | Self::AArch64MacOS => IsaKind::AArch64,
        }
    }

    pub const fn abi(self) -> AbiKind {
        match self {
            Self::X86_64Windows => AbiKind::Win64,
            Self::X86_64Linux => AbiKind::SysV64,
            Self::AArch64Linux | Self::AArch64MacOS => AbiKind::Aapcs64,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64Windows => "x86_64-windows",
            Self::X86_64Linux => "x86_64-linux",
            Self::AArch64Linux => "aarch64-linux",
            Self::AArch64MacOS => "aarch64-macos",
        }
    }

    #[cfg(test)]
    pub const fn default_ext(self) -> &'static str {
        match self {
            Self::X86_64Windows => ".exe",
            Self::X86_64Linux => ".x64.elf",
            Self::AArch64Linux => ".arm64.elf",
            Self::AArch64MacOS => ".arm64.macho",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptLevel {
    /// Debug fast path: direct MIR emission with stack-slot allocation.
    O0,
    /// Release optimization: multi-pass MIR folding/DCE, linear-scan register allocation, and ICF.
    O2,
}

#[derive(Debug, Default, Clone)]
pub struct SymbolInterner {
    map: HashMap<String, SymbolId>,
    strings: Vec<String>,
}

impl SymbolInterner {
    pub fn intern(&mut self, text: &str) -> SymbolId {
        if let Some(&id) = self.map.get(text) {
            return id;
        }
        let id = SymbolId(self.strings.len() as u32);
        let owned = text.to_string();
        self.strings.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    #[inline]
    pub fn lookup(&self, text: &str) -> Option<SymbolId> {
        self.map.get(text).copied()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.strings.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }

    #[inline]
    pub fn iter_strings(&self) -> &[String] {
        &self.strings
    }

    pub fn resolve(&self, id: SymbolId) -> &str {
        self.strings
            .get(id.0 as usize)
            .map(|s| s.as_str())
            .unwrap_or("<unknown>")
    }
}

#[cfg(test)]
mod tests;
