//! # DP1 `core` — Foundational Primitives, Target Specifications, and 16B POD Base
//!
//! Boundary invariant: sole zero-dependency leaf module ($DP_1$) in the compiler matrix.
//! Strictly downward-only: scalar primitives here never reference child submodules or upper layers.

pub mod c_abi;
pub mod cold_meta;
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

pub use cold_meta::{ProcMacroKind, ProcMacroMeta};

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
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(7, inner.0, 0))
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

    #[inline(always)]
    pub const fn is_interned(self) -> bool { (self.0 & Self::INTERNED_TAG) != 0 }

    #[inline(always)]
    pub const fn interned_idx(self) -> usize { (self.0 & !Self::INTERNED_TAG) as usize }

    #[inline]
    pub fn lookup_interned_raw(self) -> Option<(u8, u32, u32)> { self.lookup_interned() }

    #[inline]
    pub fn from_interned_raw(kind: u8, first: u32, second: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(kind, first, second))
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
            TypeId(Self::INTERNED_TAG | type_arena::intern_kind(2, elem.0, len))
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
            TypeId(Self::INTERNED_TAG | type_arena::intern_kind(0, elem.0, 0))
        }
    }

    #[inline]
    pub fn map_of(key: TypeId, val: TypeId) -> TypeId {
        if key.0 < Self::MAP_STRIDE && val.0 < Self::MAP_STRIDE {
            TypeId(Self::MAP_BASE + key.0 * Self::MAP_STRIDE + val.0)
        } else {
            TypeId(Self::INTERNED_TAG | type_arena::intern_kind(1, key.0, val.0))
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
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(kind_tag, inner.0, 0))
    }

    #[inline]
    pub fn raw_ptr_of(inner: TypeId, mutable: bool) -> TypeId {
        let kind_tag = if mutable { 6 } else { 5 };
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(kind_tag, inner.0, 0))
    }

    /// Interns a bare function pointer `fn(Args...) -> Ret` referencing cold signature `fn_sig_idx`.
    #[inline]
    pub fn fn_ptr(fn_sig_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(8, fn_sig_idx, 0))
    }

    /// Interns a tuple type `(T0, T1, ...)` referencing cold metadata `tuple_idx`.
    #[inline]
    pub fn tuple(tuple_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(9, tuple_idx, 0))
    }

    /// Interns an associated type projection (`<T as Trait<Args>>::Item<GatArgs>`)
    /// referencing cold metadata at `proj_idx`.
    #[inline]
    pub fn assoc_proj(proj_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(10, proj_idx, 0))
    }

    /// Interns an anonymous closure type referencing cold metadata `closure_idx`.
    #[inline]
    pub fn closure_ty(closure_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(11, closure_idx, 0))
    }

    /// Interns an opaque `impl Trait` type referencing cold metadata at `bound_idx`.
    #[inline]
    pub fn impl_trait(bound_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(13, bound_idx, 0))
    }

    /// Interns a dynamic trait object DST type (`dyn Trait + Bounds`) referencing cold
    /// metadata at `dyn_spec_idx`.
    #[inline]
    pub fn dyn_trait(dyn_spec_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(12, dyn_spec_idx, 0))
    }

    /// Interns a `core::pin::Pin<P>` transparent wrapper around pointer type `inner_ptr_ty` (`kind = 14`).
    #[inline]
    pub fn pin_ty(inner_ptr_ty: TypeId) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(14, inner_ptr_ty.0, 0))
    }

    /// Interns an anonymous `async fn` / `async {}` stackless state machine (`kind = 15`).
    #[inline]
    pub fn future_sm(machine_idx: u32) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(15, machine_idx, 0))
    }

    /// Interns the C variadic parameter marker `...` (`kind = 16`).
    #[inline]
    pub fn c_variadic() -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(16, 0, 0))
    }

    /// Interns an unsized slice `[T]` (`kind = 17`).
    #[inline]
    pub fn slice_of(elem_ty: TypeId) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(17, elem_ty.0, 0))
    }

    /// Interns an external opaque type `extern type Foo;` (`kind = 18`).
    #[inline]
    pub fn extern_opaque(sym_id: SymbolId) -> TypeId {
        TypeId(Self::INTERNED_TAG | type_arena::intern_kind(18, sym_id.0, 0))
    }

    /// Returns the cold metadata signature index when `self` is `FnPtr` (`kind = 8`).
    #[inline]
    pub fn fn_ptr_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((8, fn_sig_idx, _)) => Some(fn_sig_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is a bare function pointer type (`FnPtr`).
    #[inline]
    pub fn is_fn_ptr(self) -> bool {
        self.fn_ptr_idx().is_some()
    }

    /// Returns the cold metadata tuple index when `self` is `Tuple` (`kind = 9`).
    #[inline]
    pub fn tuple_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((9, tuple_idx, _)) => Some(tuple_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is a tuple type (`Tuple`).
    #[inline]
    pub fn is_tuple(self) -> bool {
        self.tuple_idx().is_some()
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

    /// Returns the cold metadata closure index when `self` is `ClosureTy` (`kind = 11`).
    #[inline]
    pub fn closure_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((11, closure_idx, _)) => Some(closure_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an anonymous closure type (`ClosureTy`).
    #[inline]
    pub fn is_closure_ty(self) -> bool {
        self.closure_idx().is_some()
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

    /// Returns the cold metadata index when `self` is `DynTrait` (`kind = 12`).
    #[inline]
    pub fn dyn_trait_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((12, dyn_spec_idx, _)) => Some(dyn_spec_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an unsized dynamic trait object (`DynTrait`).
    #[inline]
    pub fn is_dyn_trait(self) -> bool {
        self.dyn_trait_idx().is_some()
    }

    /// Returns `true` if `self` is a 16-byte dynamic trait fat pointer (`&dyn`, `&mut dyn`,
    /// `*const dyn`, or `*mut dyn`).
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

    /// Returns the wrapped pointer `TypeId` when `self` is `Pin<P>` (`kind = 14`).
    #[inline]
    pub fn pin_inner_ty(self) -> Option<TypeId> {
        match self.lookup_interned() {
            Some((14, inner_ptr_ty, _)) => Some(TypeId(inner_ptr_ty)),
            _ => None,
        }
    }

    /// Returns `true` if `self` is `Pin<P>` (`kind = 14`).
    #[inline]
    pub fn is_pin(self) -> bool {
        self.pin_inner_ty().is_some()
    }

    /// Returns the cold metadata state-machine index when `self` is `FutureStateMachine` (`kind = 15`).
    #[inline]
    pub fn future_sm_idx(self) -> Option<u32> {
        match self.lookup_interned() {
            Some((15, machine_idx, _)) => Some(machine_idx),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an `async` stackless state machine (`FutureStateMachine`).
    #[inline]
    pub fn is_future_sm(self) -> bool {
        self.future_sm_idx().is_some()
    }

    /// Returns `true` if `self` is the C variadic marker `...` (`kind = 16`).
    #[inline]
    pub fn is_c_variadic(self) -> bool {
        matches!(self.lookup_interned(), Some((16, _, _)))
    }

    /// Returns the element `TypeId` when `self` is an unsized slice `[T]` (`kind = 17`).
    #[inline]
    pub fn slice_elem_ty(self) -> Option<TypeId> {
        match self.lookup_interned() {
            Some((17, elem_ty, _)) => Some(TypeId(elem_ty)),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an unsized slice `[T]` (`kind = 17`).
    #[inline]
    pub fn is_slice(self) -> bool {
        self.slice_elem_ty().is_some()
    }

    /// Returns `true` if `self` is a 16-byte slice fat pointer (`&[T]`, `&mut [T]`, `*const [T]`, `*mut [T]`).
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

    /// Returns the opaque symbol ID when `self` is `ExternOpaque` (`kind = 18`).
    #[inline]
    pub fn extern_opaque_sym(self) -> Option<SymbolId> {
        match self.lookup_interned() {
            Some((18, sym_id, _)) => Some(SymbolId(sym_id)),
            _ => None,
        }
    }

    /// Returns `true` if `self` is an external opaque type (`kind = 18`).
    #[inline]
    pub fn is_extern_opaque(self) -> bool {
        self.extern_opaque_sym().is_some()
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
        if let Some(inner) = self.pin_inner_ty() {
            return inner.is_copy_default();
        }
        if let Some(bk) = self.borrow_kind() {
            return bk == BorrowKind::Shared;
        }
        if self.is_raw_ptr() || self.is_fn_ptr() {
            return true;
        }
        if self.is_assoc_proj()
            || self.is_impl_trait()
            || self.is_self_type()
            || self.is_atomic()
            || self.is_tuple()
            || self.is_closure_ty()
            || self.is_dyn_trait()
            || self.is_future_sm()
            || self.is_c_variadic()
            || self.is_slice()
            || self.is_extern_opaque()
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
    /// Unnormalized `AssocProj`, `ImplTrait`, `DynTrait`, and `Self` return `false`.
    #[inline]
    pub fn is_sized_default(self) -> bool {
        if let Some(inner) = self.pin_inner_ty() {
            return inner.is_sized_default();
        }
        if self.is_assoc_proj()
            || self.is_impl_trait()
            || self.is_self_type()
            || self.is_dyn_trait()
            || self.is_c_variadic()
            || self.is_slice()
            || self.is_extern_opaque()
        {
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
        self.is_explicit_ref() || self.is_raw_ptr() || self.is_fn_ptr()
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
            8 => TypeKind::Primitive("FnPtr"),
            9 => TypeKind::Primitive("Tuple"),
            10 => TypeKind::Primitive("AssocProj"),
            11 => TypeKind::Primitive("ClosureTy"),
            12 => TypeKind::Primitive("DynTrait"),
            13 => TypeKind::Primitive("ImplTrait"),
            14 => TypeKind::Primitive("Pin"),
            15 => TypeKind::Primitive("FutureStateMachine"),
            16 => TypeKind::Primitive("CVariadic"),
            17 => TypeKind::Primitive("Slice"),
            18 => TypeKind::Primitive("ExternOpaque"),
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

    pub(super) fn intern_kind(kind: u8, first: u32, second: u32) -> u32 {
        intern(RawEntry {
            kind,
            first,
            second,
        })
    }

    pub(super) fn lookup(idx: usize) -> Option<(u8, u32, u32)> {
        let guard = arena().read().unwrap_or_else(|e| e.into_inner());
        guard
            .entries
            .get(idx)
            .map(|e| (e.kind, e.first, e.second))
    }

    pub(super) fn snapshot() -> Vec<(u8, u32, u32)> {
        let guard = arena().read().unwrap_or_else(|e| e.into_inner());
        guard.entries.iter().map(|e| (e.kind, e.first, e.second)).collect()
    }
}

/// Captures a point-in-time snapshot of the composite `TypeId` arena for `.rmeta` serialization.
pub fn snapshot_type_arena() -> Vec<(u8, u32, u32)> { type_arena::snapshot() }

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
