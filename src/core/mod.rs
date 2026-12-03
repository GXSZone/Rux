//! # DP1 `core` — Foundational Primitives, Target Specifications, and 16B POD Base
//!
//! Boundary invariant: sole zero-dependency leaf module ($DP_1$) in the compiler matrix.
//! Strictly downward-only: scalar primitives here never reference child submodules or upper layers.

pub mod cold_meta;
pub mod hash;
pub mod layout;
pub mod mmap;
pub mod pod_ast;
mod pod_hash;
pub mod pod_pool;
pub mod slab_arena;

/// Phase B frozen function signature flags (bits 8..=11 of `FunctionSignature::_reserved`).
#[allow(dead_code)]
pub const FN_FLAG_ASYNC: u16 = 1 << 8;
#[allow(dead_code)]
pub const FN_FLAG_HAS_TRAIT_BOUNDS: u16 = 1 << 9;
#[allow(dead_code)]
pub const FN_FLAG_VTABLE_THUNK: u16 = 1 << 10;
#[allow(dead_code)]
pub const FN_FLAG_PROC_MACRO: u16 = 1 << 11;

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
    pub const VEC_I32: TypeId = TypeId(Self::VEC_BASE + Self::I32.0);

    const STRUCT_BASE: u32 = 1000;
    const ARRAY_I32_BASE: u32 = 2000;
    const ENUM_BASE: u32 = 10_000;
    const UNION_BASE: u32 = 20_000;
    const VEC_BASE: u32 = 30_000;
    const MAP_BASE: u32 = 0x0400_0000;
    const MAP_STRIDE: u32 = 45_000;
    const MAP_END: u32 = Self::MAP_BASE + Self::MAP_STRIDE * Self::MAP_STRIDE;
    const INTERNED_TAG: u32 = 0x8000_0000;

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
        TypeId(Self::INTERNED_TAG | type_arena::intern_atomic_ptr(inner.0))
    }

    #[inline]
    fn lookup_interned(self) -> Option<(u8, u32, u32)> {
        if (self.0 & Self::INTERNED_TAG) != 0 {
            let idx = (self.0 & !Self::INTERNED_TAG) as usize;
            type_arena::lookup(idx)
        } else {
            None
        }
    }

    #[inline]
    pub fn atomic_info(self) -> Option<(TypeId, u8)> {
        if let Some((7, inner, _)) = self.lookup_interned() {
            return Some((Self::raw_ptr_of(TypeId(inner), true), 8));
        }
        if (self.0 & Self::INTERNED_TAG) != 0 {
            return None;
        }
        match self {
            Self::ATOMIC_BOOL => Some((Self::BOOL, 1)),
            Self::ATOMIC_I32 => Some((Self::I32, 4)),
            Self::ATOMIC_U32 => Some((Self::U32, 4)),
            Self::ATOMIC_I64 => Some((Self::I64, 8)),
            Self::ATOMIC_U64 => Some((Self::U64, 8)),
            Self::ATOMIC_ISIZE => Some((Self::ISIZE, 8)),
            Self::ATOMIC_USIZE => Some((Self::USIZE, 8)),
            _ => None,
        }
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
        TypeId(Self::STRUCT_BASE + idx)
    }

    #[inline(always)]
    pub const fn array_i32(len: u32) -> TypeId {
        TypeId(Self::ARRAY_I32_BASE + len)
    }

    #[inline]
    pub fn array_of(elem: TypeId, len: u32) -> TypeId {
        if elem == TypeId::I32 {
            Self::array_i32(len)
        } else {
            TypeId(Self::INTERNED_TAG | type_arena::intern_array(elem.0, len))
        }
    }

    #[inline(always)]
    pub const fn enum_type(idx: u32) -> TypeId {
        TypeId(Self::ENUM_BASE + idx)
    }

    #[inline(always)]
    pub const fn union_type(idx: u32) -> TypeId {
        TypeId(Self::UNION_BASE + idx)
    }

    #[inline]
    pub fn vec_of(elem: TypeId) -> TypeId {
        if elem.0 < Self::MAP_BASE - Self::VEC_BASE {
            TypeId(Self::VEC_BASE + elem.0)
        } else {
            TypeId(Self::INTERNED_TAG | type_arena::intern_vec(elem.0))
        }
    }

    #[inline]
    pub fn map_of(key: TypeId, val: TypeId) -> TypeId {
        if key.0 < Self::MAP_STRIDE && val.0 < Self::MAP_STRIDE {
            TypeId(Self::MAP_BASE + key.0 * Self::MAP_STRIDE + val.0)
        } else {
            TypeId(Self::INTERNED_TAG | type_arena::intern_map(key.0, val.0))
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
        TypeId(Self::INTERNED_TAG | type_arena::intern_ref(inner.0, kind as u8))
    }

    #[inline]
    pub fn raw_ptr_of(inner: TypeId, mutable: bool) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_raw_ptr(inner.0, mutable))
    }

    /// Interns an associated type projection (`<T as Trait<Args>>::Item<GatArgs>`)
    /// referencing cold metadata at `proj_idx`.
    #[inline]
    pub fn assoc_proj(proj_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_assoc_proj(proj_idx))
    }

    /// Interns an opaque `impl Trait` type referencing cold metadata at `bound_idx`.
    #[inline]
    pub fn impl_trait(bound_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_impl_trait(bound_idx))
    }

    /// Returns the cold metadata projection index when `self` is `AssocProj` (`kind = 10`).
    #[inline]
    pub fn assoc_proj_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((10, proj_idx, _)) => Some(proj_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an associated type projection (`AssocProj`).
    #[inline]
    pub fn is_assoc_proj(self) -> bool {
        self.assoc_proj_idx().is_some()
    }

    /// Returns the cold metadata bound index when `self` is `ImplTrait` (`kind = 13`).
    #[inline]
    pub fn impl_trait_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((13, bound_idx, _)) => Some(bound_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an opaque `impl Trait` type (`ImplTrait`).
    #[inline]
    pub fn is_impl_trait(self) -> bool {
        self.impl_trait_idx().is_some()
    }

    /// Returns `true` if `self` is the placeholder `Self` type (`TypeId::SELF_TYPE`).
    #[inline(always)]
    pub const fn is_self_type(self) -> bool {
        self.0 == Self::SELF_TYPE.0
    }

    /// Returns default `(size_bytes, align_bytes)` for built-in/primitive/pointer `TypeId`s.
    ///
    /// Unnormalized `AssocProj`, `ImplTrait`, and `Self` safely return `None`.
    #[inline]
    pub fn default_size_align(self) -> Option<(u32, u32)> {
        crate::core::layout::primitive_size_align(self)
    }

    /// Conservative default `Copy` predicate for built-in/interned `TypeId`s.
    ///
    /// Unnormalized `AssocProj`, `ImplTrait`, and `Self` return `false` until normalized.
    #[inline]
    pub fn is_copy_default(self) -> bool {
        if let Some(bk) = self.borrow_kind() {
            return bk == BorrowKind::Shared;
        }
        if self.is_raw_ptr() {
            return true;
        }
        if self.is_assoc_proj() || self.is_impl_trait() || self.is_self_type() || self.is_atomic()
        {
            return false;
        }
        self.is_integer()
            || self.is_float()
            || matches!(
                self,
                Self::BOOL
                    | Self::CHAR
                    | Self::UNIT
                    | Self::NEVER
                    | Self::STR
                    | Self::BYTES
                    | Self::ORDERING
                    | Self::REF_I32
            )
    }

    /// Conservative default `Sized` predicate for built-in/interned `TypeId`s.
    ///
    /// Unnormalized `AssocProj`, `ImplTrait`, and `Self` return `false` until resolved.
    #[inline]
    pub fn is_sized_default(self) -> bool {
        if self.is_assoc_proj() || self.is_impl_trait() || self.is_self_type() {
            return false;
        }
        !matches!(self, Self::UNKNOWN)
    }

    #[inline]
    pub fn is_raw_ptr(self) -> bool {
        matches!(self.lookup_interned(), Some((5 | 6, _, _)))
    }

    #[inline]
    #[cfg(test)]
    pub fn is_mut_raw_ptr(self) -> bool {
        matches!(self.lookup_interned(), Some((6, _, _)))
    }

    #[inline]
    pub fn strip_one_raw_ptr(self) -> Option<(TypeId, bool)> {
        match self.lookup_interned() {
            Some((5, inner, _)) => Some((TypeId(inner), false)),
            Some((6, inner, _)) => Some((TypeId(inner), true)),
            _ => None,
        }
    }

    #[inline]
    #[cfg(test)]
    pub fn is_pointer_like(self) -> bool {
        self.is_explicit_ref() || self.is_raw_ptr()
    }

    #[inline]
    pub fn borrow_kind(self) -> Option<BorrowKind> {
        if let Some((kind, _, _)) = self.lookup_interned() {
            return match kind {
                3 => Some(BorrowKind::Shared),
                4 => Some(BorrowKind::Mutable),
                _ => None,
            };
        }
        match self {
            Self::REF_I32 | Self::STR | Self::BYTES => Some(BorrowKind::Shared),
            Self::MUT_REF_I32 => Some(BorrowKind::Mutable),
            _ => None,
        }
    }

    #[inline]
    pub fn is_explicit_ref(self) -> bool {
        if let Some((kind, _, _)) = self.lookup_interned() {
            return matches!(kind, 3 | 4);
        }
        matches!(self, Self::REF_I32 | Self::MUT_REF_I32)
    }

    #[inline]
    pub fn strip_one_ref(self) -> TypeId {
        if self == Self::REF_I32 || self == Self::MUT_REF_I32 {
            return Self::I32;
        }
        if let Some((3 | 4, inner, _)) = self.lookup_interned() {
            return TypeId(inner);
        }
        self
    }

    #[inline]
    pub fn strip_ref(self) -> TypeId {
        let mut cur = self;
        for _ in 0..16 {
            if let Some((3 | 4, inner, _)) = cur.lookup_interned() {
                cur = TypeId(inner);
                continue;
            }
            break;
        }
        cur
    }

    fn classify_interned(kind: u8, first: u32, second: u32) -> TypeKind {
        match kind {
            0 => TypeKind::Vec(TypeId(first)),
            1 => TypeKind::Map(TypeId(first), TypeId(second)),
            2 => TypeKind::Array(TypeId(first), second as usize),
            5 => TypeKind::RawPtr {
                inner: TypeId(first),
                mutable: false,
            },
            6 => TypeKind::RawPtr {
                inner: TypeId(first),
                mutable: true,
            },
            7 => TypeKind::Primitive("AtomicPtr"),
            10 => TypeKind::Primitive("AssocProj"),
            13 => TypeKind::Primitive("ImplTrait"),
            _ => TypeKind::Primitive("Custom"),
        }
    }

    fn classify_primitive(id: u32) -> &'static str {
        match id {
            0 => "?",
            1 => "()",
            2 => "i32",
            3 => "i64",
            4 => "bool",
            5 => "&i32",
            6 => "&mut i32",
            7 => "T",
            8 => "&str",
            9 => "&[u8]",
            10 => "char",
            11 => "String",
            12 => "u8",
            13 => "u16",
            14 => "u32",
            15 => "u64",
            16 => "usize",
            17 => "isize",
            18 => "f32",
            19 => "f64",
            20 => "i8",
            21 => "i16",
            22 => "!",
            23 => "AtomicBool",
            24 => "AtomicI32",
            25 => "AtomicU32",
            26 => "AtomicI64",
            27 => "AtomicU64",
            28 => "AtomicIsize",
            29 => "AtomicUsize",
            30 => "Ordering",
            31 => "Self",
            32 => "Waker",
            _ => "Custom",
        }
    }

    fn classify_non_interned(target: TypeId) -> TypeKind {
        if target.0 >= Self::MAP_BASE && target.0 < Self::MAP_END {
            let encoded = target.0 - Self::MAP_BASE;
            TypeKind::Map(
                TypeId(encoded / Self::MAP_STRIDE),
                TypeId(encoded % Self::MAP_STRIDE),
            )
        } else if target.0 >= Self::MAP_END {
            TypeKind::Primitive("Custom")
        } else if target.0 >= Self::VEC_BASE {
            TypeKind::Vec(TypeId(target.0 - Self::VEC_BASE))
        } else if target.0 >= Self::UNION_BASE {
            TypeKind::Union((target.0 - Self::UNION_BASE) as usize)
        } else if target.0 >= Self::ENUM_BASE {
            TypeKind::Enum((target.0 - Self::ENUM_BASE) as usize)
        } else if target.0 >= Self::ARRAY_I32_BASE && target.0 < Self::ENUM_BASE {
            TypeKind::ArrayI32((target.0 - Self::ARRAY_I32_BASE) as usize)
        } else if target.0 >= Self::STRUCT_BASE && target.0 < Self::ARRAY_I32_BASE {
            TypeKind::Struct((target.0 - Self::STRUCT_BASE) as usize)
        } else {
            TypeKind::Primitive(Self::classify_primitive(target.0))
        }
    }

    #[inline]
    pub fn classify(self) -> TypeKind {
        let target = self.strip_ref();
        if let Some((kind, first, second)) = target.lookup_interned() {
            return Self::classify_interned(kind, first, second);
        }
        Self::classify_non_interned(target)
    }
}

mod type_arena {
    use std::collections::HashMap;
    use std::sync::{OnceLock, RwLock};

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    struct RawEntry {
        kind: u8,
        first: u32,
        second: u32,
    }

    #[derive(Default)]
    struct Arena {
        entries: Vec<RawEntry>,
        index: HashMap<RawEntry, u32>,
    }

    static ARENA: OnceLock<RwLock<Arena>> = OnceLock::new();

    fn arena() -> &'static RwLock<Arena> {
        ARENA.get_or_init(|| RwLock::new(Arena::default()))
    }

    fn intern(entry: RawEntry) -> u32 {
        let lock = arena();
        if let Ok(guard) = lock.read() {
            if let Some(&idx) = guard.index.get(&entry) {
                return idx;
            }
        }
        let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
        if let Some(&idx) = guard.index.get(&entry) {
            return idx;
        }
        let idx = u32::try_from(guard.entries.len())
            .expect("Composite type arena exceeded 31-bit index space");
        assert!(idx < 0x8000_0000, "Composite type index overflowed tag bit");
        guard.entries.push(entry);
        guard.index.insert(entry, idx);
        idx
    }

    pub(super) fn intern_vec(elem: u32) -> u32 {
        intern(RawEntry {
            kind: 0,
            first: elem,
            second: 0,
        })
    }

    pub(super) fn intern_map(key: u32, val: u32) -> u32 {
        intern(RawEntry {
            kind: 1,
            first: key,
            second: val,
        })
    }

    pub(super) fn intern_array(elem: u32, len: u32) -> u32 {
        intern(RawEntry {
            kind: 2,
            first: elem,
            second: len,
        })
    }

    pub(super) fn intern_ref(inner: u32, bor: u8) -> u32 {
        intern(RawEntry {
            kind: if bor == 1 { 4 } else { 3 },
            first: inner,
            second: 0,
        })
    }

    pub(super) fn intern_raw_ptr(inner: u32, mutable: bool) -> u32 {
        intern(RawEntry {
            kind: if mutable { 6 } else { 5 },
            first: inner,
            second: 0,
        })
    }

    pub(super) fn intern_atomic_ptr(inner: u32) -> u32 {
        intern(RawEntry {
            kind: 7,
            first: inner,
            second: 0,
        })
    }

    pub(super) fn intern_assoc_proj(proj_idx: u32) -> u32 {
        intern(RawEntry {
            kind: 10,
            first: proj_idx,
            second: 0,
        })
    }

    pub(super) fn intern_impl_trait(bound_idx: u32) -> u32 {
        intern(RawEntry {
            kind: 13,
            first: bound_idx,
            second: 0,
        })
    }

    pub(super) fn lookup(idx: usize) -> Option<(u8, u32, u32)> {
        let guard = arena().read().unwrap_or_else(|e| e.into_inner());
        guard
            .entries
            .get(idx)
            .map(|e| (e.kind, e.first, e.second))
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
        match spec.to_ascii_lowercase().as_str() {
            "x86_64-windows" | "win64" | "windows" => Ok(Self::X86_64Windows),
            "x86_64-linux" | "linux-x64" => Ok(Self::X86_64Linux),
            "aarch64-linux" | "arm64-linux" | "aarch64" | "arm64" => Ok(Self::AArch64Linux),
            "aarch64-macos" | "arm64-macos" | "macos" => Ok(Self::AArch64MacOS),
            _ => Err(format!(
                "Unsupported target `{}`. Valid: x86_64-windows, x86_64-linux, aarch64-linux, aarch64-macos",
                spec
            )),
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

    pub fn resolve(&self, id: SymbolId) -> &str {
        self.strings
            .get(id.0 as usize)
            .map(|s| s.as_str())
            .unwrap_or("<unknown>")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type_id_unsigned_and_integer_classification() {
        assert_eq!(std::mem::size_of::<TypeId>(), 4);
        assert!(TypeId::U8.is_unsigned());
        assert!(TypeId::U16.is_unsigned());
        assert!(TypeId::U32.is_unsigned());
        assert!(TypeId::U64.is_unsigned());
        assert!(TypeId::USIZE.is_unsigned());
        assert!(!TypeId::ISIZE.is_unsigned());
        assert!(!TypeId::I32.is_unsigned());
        assert!(!TypeId::I64.is_unsigned());
        assert!(!TypeId::BOOL.is_unsigned());

        for ty in [
            TypeId::I32,
            TypeId::I64,
            TypeId::I8,
            TypeId::I16,
            TypeId::U8,
            TypeId::U16,
            TypeId::U32,
            TypeId::U64,
            TypeId::USIZE,
            TypeId::ISIZE,
        ] {
            assert!(ty.is_integer());
            assert!(!ty.is_float());
        }
        assert!(TypeId::F32.is_float());
        assert!(!TypeId::F32.is_f64());
        assert!(!TypeId::F32.is_integer());
        assert!(TypeId::F64.is_float());
        assert!(TypeId::F64.is_f64());
        assert!(!TypeId::F64.is_integer());
        assert!(!TypeId::CHAR.is_integer());
        assert!(!TypeId::NEVER.is_integer());
        assert!(!TypeId::BOOL.is_integer());
        assert!(!TypeId::STRING.is_integer());
        assert_eq!(TypeId::CHAR.classify(), TypeKind::Primitive("char"));
        assert_eq!(TypeId::U8.classify(), TypeKind::Primitive("u8"));
        assert_eq!(TypeId::U16.classify(), TypeKind::Primitive("u16"));
        assert_eq!(TypeId::U32.classify(), TypeKind::Primitive("u32"));
        assert_eq!(TypeId::U64.classify(), TypeKind::Primitive("u64"));
        assert_eq!(TypeId::USIZE.classify(), TypeKind::Primitive("usize"));
        assert_eq!(TypeId::ISIZE.classify(), TypeKind::Primitive("isize"));
        assert_eq!(TypeId::F32.classify(), TypeKind::Primitive("f32"));
        assert_eq!(TypeId::F64.classify(), TypeKind::Primitive("f64"));
        assert_eq!(TypeId::I8.classify(), TypeKind::Primitive("i8"));
        assert_eq!(TypeId::I16.classify(), TypeKind::Primitive("i16"));
        assert_eq!(TypeId::NEVER.classify(), TypeKind::Primitive("!"));
    }

    #[test]
    fn test_map_of_no_14bit_truncation_for_vec_keys() {
        assert_eq!(TypeId::VEC_I32, TypeId::vec_of(TypeId::I32));

        let vec_i32 = TypeId::VEC_I32;
        let vec_str = TypeId::vec_of(TypeId::STRING);
        let vec_enum = TypeId::vec_of(TypeId::enum_type(42));
        let m1 = TypeId::map_of(vec_i32, TypeId::I32);
        let m2 = TypeId::map_of(vec_str, vec_enum);
        let m3 = TypeId::map_of(TypeId::enum_type(13_618), TypeId::I32);

        assert_eq!(m1.classify(), TypeKind::Map(vec_i32, TypeId::I32));
        assert_eq!(m2.classify(), TypeKind::Map(vec_str, vec_enum));
        assert_eq!(m3.classify(), TypeKind::Map(TypeId::enum_type(13_618), TypeId::I32));
        assert_ne!(m1, m3);
    }

    #[test]
    fn test_nested_vec_and_map_collision_free_and_no_u32_overflow() {
        // 1. Vec<Vec<Vec<i32>>> vs Enum(16002) in HashMap keys (former % 64_000 collision).
        let v1 = TypeId::vec_of(TypeId::I32);
        let v2 = TypeId::vec_of(v1);
        let v3 = TypeId::vec_of(v2);
        assert_eq!(v3.classify(), TypeKind::Vec(v2));

        let map_v3 = TypeId::map_of(v3, TypeId::I32);
        let map_enum = TypeId::map_of(TypeId::enum_type(16_002), TypeId::I32);
        assert_ne!(map_v3, map_enum);
        assert_eq!(map_v3.classify(), TypeKind::Map(v3, TypeId::I32));
        assert_eq!(map_enum.classify(), TypeKind::Map(TypeId::enum_type(16_002), TypeId::I32));

        // 2. HashMap<i32, HashMap<i32, i32>> round-trip.
        let inner_map = TypeId::map_of(TypeId::I32, TypeId::I32);
        let nested_map = TypeId::map_of(TypeId::I32, inner_map);
        assert_eq!(nested_map.classify(), TypeKind::Map(TypeId::I32, inner_map));
        assert_eq!(inner_map.classify(), TypeKind::Map(TypeId::I32, TypeId::I32));

        // 3. Vec<HashMap<Struct(12), i32>> (former u32 overflow panic) & Vec<HashMap<Vec<i32>, i32>>.
        let s12_map = TypeId::map_of(TypeId::struct_type(12), TypeId::I32);
        let vec_s12_map = TypeId::vec_of(s12_map);
        assert_eq!(vec_s12_map.classify(), TypeKind::Vec(s12_map));
        assert_eq!(s12_map.classify(), TypeKind::Map(TypeId::struct_type(12), TypeId::I32));

        let vec_map_vec = TypeId::vec_of(TypeId::map_of(v1, TypeId::I32));
        assert_eq!(
            vec_map_vec.classify(),
            TypeKind::Vec(TypeId::map_of(v1, TypeId::I32))
        );

        // 4. High struct index and deep heterogeneous composition + interning idempotency.
        let big_map = TypeId::map_of(TypeId::struct_type(1048), TypeId::STRING);
        let vec_big_map = TypeId::vec_of(big_map);
        let deep = TypeId::map_of(vec_big_map, nested_map);
        let deep_again = TypeId::map_of(TypeId::vec_of(TypeId::map_of(TypeId::struct_type(1048), TypeId::STRING)), nested_map);
        assert_eq!(deep_again, deep);
        assert_eq!(deep.classify(), TypeKind::Map(vec_big_map, nested_map));
        assert_eq!(vec_big_map.classify(), TypeKind::Vec(big_map));
        assert_eq!(big_map.classify(), TypeKind::Map(TypeId::struct_type(1048), TypeId::STRING));

        let arr_i32 = TypeId::array_of(TypeId::I32, 4);
        assert_eq!(arr_i32, TypeId::array_i32(4));
        assert_eq!(arr_i32.classify(), TypeKind::ArrayI32(4));

        let arr_str = TypeId::array_of(TypeId::STR, 3);
        let arr_str_again = TypeId::array_of(TypeId::STR, 3);
        assert_eq!(arr_str, arr_str_again);
        assert_eq!(arr_str.classify(), TypeKind::Array(TypeId::STR, 3));

        let arr_bytes = TypeId::array_of(TypeId::BYTES, 2);
        assert_eq!(arr_bytes.classify(), TypeKind::Array(TypeId::BYTES, 2));
        assert_ne!(arr_str, arr_bytes);
    }

    #[test]
    fn test_raw_ptr_and_union_type_isolation() {
        let u0 = TypeId::union_type(0);
        let u9 = TypeId::union_type(9);
        assert_eq!(u0.classify(), TypeKind::Union(0));
        assert_eq!(u9.classify(), TypeKind::Union(9));
        assert_ne!(u0, TypeId::enum_type(0));
        assert_ne!(u0, TypeId::VEC_I32);

        let p_const = TypeId::raw_ptr_of(TypeId::I32, false);
        let p_mut = TypeId::raw_ptr_of(TypeId::I32, true);
        assert_ne!(p_const, p_mut);
        assert_eq!(p_const, TypeId::raw_ptr_of(TypeId::I32, false));
        assert_eq!(p_mut, TypeId::raw_ptr_of(TypeId::I32, true));

        assert!(p_const.is_raw_ptr());
        assert!(!p_const.is_mut_raw_ptr());
        assert!(p_mut.is_raw_ptr());
        assert!(p_mut.is_mut_raw_ptr());
        assert!(p_const.is_pointer_like());
        assert!(p_mut.is_pointer_like());
        assert!(TypeId::REF_I32.is_pointer_like());
        assert!(TypeId::MUT_REF_I32.is_pointer_like());
        assert!(!TypeId::I32.is_pointer_like());

        assert_eq!(p_const.strip_one_raw_ptr(), Some((TypeId::I32, false)));
        assert_eq!(p_mut.strip_one_raw_ptr(), Some((TypeId::I32, true)));
        assert_eq!(TypeId::REF_I32.strip_one_raw_ptr(), None);

        // Raw pointers must never be treated as safe references.
        assert_eq!(p_const.borrow_kind(), None);
        assert_eq!(p_mut.borrow_kind(), None);
        assert!(!p_const.is_explicit_ref());
        assert!(!p_mut.is_explicit_ref());
        assert_eq!(p_const.strip_one_ref(), p_const);
        assert_eq!(p_mut.strip_one_ref(), p_mut);
        assert_eq!(p_const.strip_ref(), p_const);
        assert_eq!(p_mut.strip_ref(), p_mut);

        assert_eq!(
            p_const.classify(),
            TypeKind::RawPtr {
                inner: TypeId::I32,
                mutable: false
            }
        );
        assert_eq!(
            p_mut.classify(),
            TypeKind::RawPtr {
                inner: TypeId::I32,
                mutable: true
            }
        );

        let ref_to_raw = TypeId::ref_of_elem(p_const, BorrowKind::Shared);
        assert!(ref_to_raw.is_explicit_ref());
        assert!(!ref_to_raw.is_raw_ptr());
        assert_eq!(ref_to_raw.strip_ref(), p_const);
        assert_eq!(
            ref_to_raw.classify(),
            TypeKind::RawPtr {
                inner: TypeId::I32,
                mutable: false
            }
        );

        assert_eq!(crate::core::layout::primitive_size_align(p_const), Some((8, 8)));
        assert_eq!(crate::core::layout::primitive_size_align(p_mut), Some((8, 8)));
    }

    #[test]
    fn test_phase_b_frozen_constants_and_pod_sizes() {
        use crate::core::pod_ast::{FunctionSignature, PodExpr, PodStmt};

        assert_eq!(std::mem::size_of::<PodExpr>(), 16);
        assert_eq!(std::mem::size_of::<PodStmt>(), 16);
        assert_eq!(std::mem::size_of::<Span>(), 8);
        assert_eq!(std::mem::size_of::<FunctionSignature>(), 64);

        assert_eq!(TypeId::SELF_TYPE, TypeId(31));
        assert_eq!(TypeId::WAKER, TypeId(32));
        assert_eq!(TypeId::SELF_TYPE.classify(), TypeKind::Primitive("Self"));
        assert_eq!(TypeId::WAKER.classify(), TypeKind::Primitive("Waker"));

        assert_eq!(FN_FLAG_ASYNC, 1 << 8);
        assert_eq!(FN_FLAG_HAS_TRAIT_BOUNDS, 1 << 9);
        assert_eq!(FN_FLAG_VTABLE_THUNK, 1 << 10);
        assert_eq!(FN_FLAG_PROC_MACRO, 1 << 11);
        assert_eq!(FunctionSignature::FN_FLAG_ASYNC, FN_FLAG_ASYNC);
        assert_eq!(
            FunctionSignature::FN_FLAG_HAS_TRAIT_BOUNDS,
            FN_FLAG_HAS_TRAIT_BOUNDS
        );
        assert_eq!(FunctionSignature::FN_FLAG_VTABLE_THUNK, FN_FLAG_VTABLE_THUNK);
        assert_eq!(FunctionSignature::FN_FLAG_PROC_MACRO, FN_FLAG_PROC_MACRO);
    }

    #[test]
    fn test_assoc_proj_and_impl_trait_interning_and_defaults() {
        let proj0 = TypeId::assoc_proj(0);
        let proj0_dup = TypeId::assoc_proj(0);
        let proj1 = TypeId::assoc_proj(1);
        assert_eq!(proj0, proj0_dup);
        assert_ne!(proj0, proj1);
        assert!(proj0.is_assoc_proj());
        assert!(!proj0.is_impl_trait());
        assert_eq!(proj0.assoc_proj_idx(), Some(0));
        assert_eq!(proj1.assoc_proj_idx(), Some(1));
        assert_eq!(proj0.impl_trait_idx(), None);
        assert_eq!(proj0.classify(), TypeKind::Primitive("AssocProj"));
        assert_eq!(proj0.default_size_align(), None);
        assert!(!proj0.is_copy_default());
        assert!(!proj0.is_sized_default());

        let impl0 = TypeId::impl_trait(0);
        let impl0_dup = TypeId::impl_trait(0);
        let impl2 = TypeId::impl_trait(2);
        assert_eq!(impl0, impl0_dup);
        assert_ne!(impl0, impl2);
        assert_ne!(impl0, proj0);
        assert!(impl0.is_impl_trait());
        assert!(!impl0.is_assoc_proj());
        assert_eq!(impl0.impl_trait_idx(), Some(0));
        assert_eq!(impl2.impl_trait_idx(), Some(2));
        assert_eq!(impl0.assoc_proj_idx(), None);
        assert_eq!(impl0.classify(), TypeKind::Primitive("ImplTrait"));
        assert_eq!(impl0.default_size_align(), None);
        assert!(!impl0.is_copy_default());
        assert!(!impl0.is_sized_default());

        // References/raw pointers to abstract projections remain 8-byte thin pointers.
        let ref_proj = TypeId::ref_of_elem(proj0, BorrowKind::Shared);
        let ptr_impl = TypeId::raw_ptr_of(impl0, false);
        assert_eq!(ref_proj.default_size_align(), Some((8, 8)));
        assert_eq!(ptr_impl.default_size_align(), Some((8, 8)));
        assert!(ref_proj.is_copy_default());
        assert!(ptr_impl.is_copy_default());
        assert!(ref_proj.is_sized_default());
        assert!(ptr_impl.is_sized_default());

        assert!(TypeId::SELF_TYPE.is_self_type());
        assert!(!TypeId::I32.is_self_type());
        assert_eq!(TypeId::SELF_TYPE.default_size_align(), None);
        assert!(!TypeId::SELF_TYPE.is_copy_default());
        assert!(!TypeId::SELF_TYPE.is_sized_default());
    }
}
