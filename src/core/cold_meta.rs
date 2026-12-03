//! # DP1 `core::cold_meta` — Cold Metadata Pool for `AstTable`
//!
//! Keeps hot 16-byte POD expression/statement nodes and `AstTable` headers compact by
//! storing out-of-line constant pools and future cold extension tables with zero upfront
//! heap allocation (`Vec::new()`).

use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::{
    BorrowKind, ExprId, Span, StructFieldDef, SymbolId, TypeId,
};
use std::collections::HashMap;

#[path = "cold_stream.rs"]
mod cold_stream;

/// Compiler-known language items registered via `#[lang = "..."]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LangItem {
    Sized,
    Copy,
    Clone,
    DropInPlace,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    PartialOrd,
    Index,
    IndexMut,
    Deref,
    DerefMut,
    Panic,
    PanicFmt,
    EhPersonality,
    Start,
    PhantomData,
    ManuallyDrop,
}

impl LangItem {
    /// Parses a canonical `#[lang = "..."]` attribute name into a [`LangItem`].
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "sized" => Some(Self::Sized),
            "copy" => Some(Self::Copy),
            "clone" => Some(Self::Clone),
            "drop_in_place" => Some(Self::DropInPlace),
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "rem" => Some(Self::Rem),
            "eq" => Some(Self::Eq),
            "partial_ord" => Some(Self::PartialOrd),
            "index" => Some(Self::Index),
            "index_mut" => Some(Self::IndexMut),
            "deref" => Some(Self::Deref),
            "deref_mut" => Some(Self::DerefMut),
            "panic" => Some(Self::Panic),
            "panic_fmt" => Some(Self::PanicFmt),
            "eh_personality" => Some(Self::EhPersonality),
            "start" => Some(Self::Start),
            "phantom_data" => Some(Self::PhantomData),
            "manually_drop" => Some(Self::ManuallyDrop),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Function inlining preference parsed from `#[inline(always)]` / `#[inline(never)]`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum InlineHint {
    #[default]
    None,
    Always,
    Never,
}

impl InlineHint {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Operand direction qualifier for `core::arch::asm!` inline assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AsmDir {
    In,
    Out,
    InOut,
    LateOut,
}

impl AsmDir {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Behavioral option flags parsed from `options(...)` in `core::arch::asm!`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AsmOptions {
    pub nomem: bool,
    pub nostack: bool,
    pub preserves_flags: bool,
    pub readonly: bool,
    pub pure: bool,
}

/// Single operand descriptor in an `InlineAsmSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmOperand {
    pub dir: AsmDir,
    pub fixed_reg: Option<String>,
    pub expr: ExprId,
    pub out_target: Option<SymbolId>,
}

/// Out-of-line inline assembly descriptor stored in `AstColdMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineAsmSpec {
    pub template: String,
    pub operands: Vec<AsmOperand>,
    pub options: AsmOptions,
}

/// Union declaration descriptor stored in cold metadata (`AstColdMeta`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnionDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub fields: Vec<StructFieldDef>,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u32,
    pub repr: ReprSpec,
    pub span: Span,
}

/// Discriminator for generic parameters declared on traits, impls, functions, or GATs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenericParamKind {
    Type,
    Lifetime,
}

/// Associated type equality binding inside a trait bound (e.g. `Item = i32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssocBindingSpec {
    pub name: SymbolId,
    pub ty: TypeId,
    pub span: Span,
}

/// Single trait bound specification (e.g. `Add<i32, Output = i32>`, `?Sized`, `!Send`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitBoundSpec {
    pub trait_name: SymbolId,
    pub type_args: Vec<TypeId>,
    pub assoc_bindings: Vec<AssocBindingSpec>,
    pub higher_ranked_lifetimes: Vec<SymbolId>,
    pub is_negative: bool,
    pub is_maybe: bool,
    pub span: Span,
}

/// Generic parameter specification for traits, impl blocks, functions, and GATs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenericParamSpec {
    pub name: SymbolId,
    pub kind: GenericParamKind,
    pub is_maybe_unsized: bool,
    pub bounds: Vec<TraitBoundSpec>,
    pub default_ty: Option<TypeId>,
    pub span: Span,
}

/// Single predicate in a `where` clause (e.g. `where T: Clone` or `where for<'a> F: Fn(&'a i32)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WherePredicateSpec {
    pub target_ty: TypeId,
    pub target_name: SymbolId,
    pub bounds: Vec<TraitBoundSpec>,
    pub lifetime_bounds: Vec<SymbolId>,
    pub hrtb_lifetimes: Vec<SymbolId>,
    pub span: Span,
}

/// Associated type declaration (in `trait`) or assignment (in `impl`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssocTypeSpec {
    pub name: SymbolId,
    pub generic_params: Vec<GenericParamSpec>,
    pub bounds: Vec<TraitBoundSpec>,
    pub where_clauses: Vec<WherePredicateSpec>,
    pub default_ty: Option<TypeId>,
    pub assigned_ty: Option<TypeId>,
    pub span: Span,
}

/// Method signature inside a `trait` definition, optionally holding default body tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitMethodSig {
    pub name: SymbolId,
    pub generic_params: Vec<GenericParamSpec>,
    pub receiver_borrow: Option<BorrowKind>,
    pub takes_self_value: bool,
    pub param_names: Vec<SymbolId>,
    pub param_types: Vec<TypeId>,
    pub return_ty: TypeId,
    pub where_clauses: Vec<WherePredicateSpec>,
    pub default_body_tokens: Option<String>,
    pub is_unsafe: bool,
    pub span: Span,
}

/// Cold-side extended trait definition linked to `AstTable::traits[trait_idx]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitDefExt {
    pub trait_idx: u32,
    pub name: SymbolId,
    pub generic_params: Vec<GenericParamSpec>,
    pub super_traits: Vec<TraitBoundSpec>,
    pub where_clauses: Vec<WherePredicateSpec>,
    pub assoc_types: Vec<AssocTypeSpec>,
    pub methods: Vec<TraitMethodSig>,
    pub is_unsafe: bool,
    pub is_auto: bool,
    pub span: Span,
}

/// Cold-side extended trait implementation linked to `AstTable::trait_impls[impl_idx]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitImplExt {
    pub impl_idx: u32,
    pub trait_name: SymbolId,
    pub trait_args: Vec<TypeId>,
    pub target_ty: TypeId,
    pub target_name: SymbolId,
    pub generic_params: Vec<GenericParamSpec>,
    pub where_clauses: Vec<WherePredicateSpec>,
    pub assoc_types: Vec<AssocTypeSpec>,
    pub is_negative: bool,
    pub is_unsafe: bool,
    pub span: Span,
}

/// Cold-side descriptor for `TypeId::assoc_proj(proj_idx)` (`kind = 10`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssocProjMeta {
    pub self_ty: TypeId,
    pub trait_name: Option<SymbolId>,
    pub trait_args: Vec<TypeId>,
    pub assoc_name: SymbolId,
    pub gat_args: Vec<TypeId>,
    pub resolved_ty: Option<TypeId>,
    pub span: Span,
}

/// Cold-side generic parameters and `where` predicates attached to a function (`fn_idx`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnTraitBoundsMeta {
    pub fn_idx: u32,
    pub generic_params: Vec<GenericParamSpec>,
    pub where_clauses: Vec<WherePredicateSpec>,
    pub span: Span,
}

/// Cold-side descriptor for `TypeId::impl_trait(bound_idx)` (`kind = 13`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplTraitBoundsMeta {
    pub bounds: Vec<TraitBoundSpec>,
    pub lifetime_bounds: Vec<SymbolId>,
    pub resolved_ty: Option<TypeId>,
    pub is_return_position: bool,
    pub span: Span,
}

/// Cold-side descriptor for `TypeId::tuple(tuple_idx)` (`kind = 9`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TupleMeta {
    pub elem_types: Vec<TypeId>,
    pub elem_offsets: Vec<u32>,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub is_copy: bool,
    pub span: Span,
}

/// Cold-side signature descriptor for `TypeId::fn_ptr(fn_sig_idx)` (`kind = 8`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnPtrSig {
    pub param_types: Vec<TypeId>,
    pub return_ty: TypeId,
    pub is_unsafe: bool,
    pub hrtb_lifetimes: Vec<SymbolId>,
    pub span: Span,
}

/// Minimal capture mode inferred for a single free variable captured by a closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CaptureMode {
    ByRef = 0,
    ByMutRef = 1,
    ByMove = 2,
}

/// Highest callable trait capability implemented by a closure environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ClosureFnKind {
    Fn = 0,
    FnMut = 1,
    FnOnce = 2,
}

/// Single captured environment field inside a [`ClosureMeta`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClosureCaptureSpec {
    pub name: SymbolId,
    pub ty: TypeId,
    pub mode: CaptureMode,
    pub field_idx: u32,
    pub span: Span,
}

/// Cold-side descriptor for a closure expression (`ExprView::Closure`) and `TypeId::closure_ty`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosureMeta {
    pub closure_idx: u32,
    pub env_struct_idx: Option<usize>,
    pub env_struct_name: SymbolId,
    pub fn_kind: ClosureFnKind,
    pub is_move: bool,
    pub is_copy: bool,
    pub param_names: Vec<SymbolId>,
    pub param_types: Vec<TypeId>,
    pub return_ty: TypeId,
    pub captures: Vec<ClosureCaptureSpec>,
    pub call_fn_name: SymbolId,
    pub call_mut_fn_name: SymbolId,
    pub call_once_fn_name: SymbolId,
    pub fn_ptr_adapter_name: SymbolId,
    pub span: Span,
}

const CRATE_FLAG_NO_STD: u8 = 1 << 0;
const CRATE_FLAG_NO_MAIN: u8 = 1 << 1;

/// Cold metadata storage attached to `AstTable`.
///
/// All backing vectors initialize empty with zero heap allocation until populated.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AstColdMeta {
    /// Interned IEEE-754 bit patterns (`f64::to_bits`, or zero-extended `f32::to_bits`).
    pub float_consts: Vec<u64>,
    /// Reserved cold attribute payload pool for upcoming syntax/macro waves.
    pub attr_blobs: Vec<u64>,
    /// Reserved cold generic/lifetime span table for upcoming type-system waves.
    pub cold_spans: Vec<u32>,
    /// Representation specs indexed by `struct_idx`.
    pub struct_reprs: Vec<ReprSpec>,
    /// Representation specs indexed by `enum_idx`.
    pub enum_reprs: Vec<ReprSpec>,
    /// Declared union types indexed by `TypeKind::Union(idx)`.
    pub unions: Vec<UnionDef>,
    /// Per-function `unsafe` qualifiers indexed by `fn_idx`.
    pub fn_is_unsafe: Vec<bool>,
    /// Out-of-line `core::arch::asm!` descriptors indexed by `ExprView::InlineAsm(idx)`.
    pub inline_asms: Vec<InlineAsmSpec>,
    /// Packed crate-level `#![no_std]` / `#![no_main]` flags.
    crate_flags: u8,
    /// Crate-level `#![feature(...)]` entries.
    features: Vec<String>,
    /// Registered `#[lang = "..."]` item symbols.
    pub lang_items: HashMap<LangItem, SymbolId>,
    /// Per-function `#[inline(...)]` hints indexed by `fn_idx`.
    pub fn_inline_hints: Vec<InlineHint>,
    /// Per-function `#[cold]` flags indexed by `fn_idx`.
    pub fn_is_cold: Vec<bool>,
    /// Per-function intrinsic flags indexed by `fn_idx`.
    pub fn_is_intrinsic: Vec<bool>,
    /// Extended trait declarations (`TraitDefExt`) populated on demand.
    trait_exts: Vec<TraitDefExt>,
    /// Extended trait implementations (`TraitImplExt`) populated on demand.
    trait_impl_exts: Vec<TraitImplExt>,
    /// Interned associated type projection metadata indexed by `TypeId::assoc_proj_idx()`.
    assoc_projs: Vec<AssocProjMeta>,
    /// Per-function generic parameters and `where` clauses keyed by `fn_idx`.
    fn_trait_bounds: Vec<FnTraitBoundsMeta>,
    /// Interned `impl Trait` bound metadata indexed by `TypeId::impl_trait_idx()`.
    impl_trait_bounds: Vec<ImplTraitBoundsMeta>,
    /// Interned tuple type descriptors indexed by `TypeId::tuple_idx()`.
    tuples: Vec<TupleMeta>,
    /// Interned bare function-pointer signatures indexed by `TypeId::fn_ptr_idx()`.
    fn_ptrs: Vec<FnPtrSig>,
    /// Closure environment and capability descriptors indexed by `closure_idx`.
    closures: Vec<ClosureMeta>,
}

impl AstColdMeta {
    /// Creates an empty cold metadata pool with zero upfront heap allocation.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn struct_repr(&self, struct_idx: usize) -> ReprSpec {
        self.struct_reprs
            .get(struct_idx)
            .copied()
            .unwrap_or_else(|| ReprSpec::of(ReprKind::Rust))
    }

    pub fn set_struct_repr(&mut self, struct_idx: usize, repr: ReprSpec) {
        if self.struct_reprs.len() <= struct_idx {
            self.struct_reprs
                .resize(struct_idx + 1, ReprSpec::of(ReprKind::Rust));
        }
        self.struct_reprs[struct_idx] = repr;
    }

    #[inline]
    pub fn enum_repr(&self, enum_idx: usize) -> ReprSpec {
        self.enum_reprs
            .get(enum_idx)
            .copied()
            .unwrap_or_else(|| ReprSpec::of(ReprKind::Rust))
    }

    pub fn set_enum_repr(&mut self, enum_idx: usize, repr: ReprSpec) {
        if self.enum_reprs.len() <= enum_idx {
            self.enum_reprs
                .resize(enum_idx + 1, ReprSpec::of(ReprKind::Rust));
        }
        self.enum_reprs[enum_idx] = repr;
    }

    #[inline]
    pub fn union_def(&self, union_idx: usize) -> Option<&UnionDef> {
        self.unions.get(union_idx)
    }

    #[inline]
    pub fn find_union_index(&self, name: SymbolId) -> Option<usize> {
        self.unions.iter().position(|u| u.name == name)
    }

    #[inline]
    pub(super) fn last_union_span_end(&self) -> Option<u32> {
        self.unions.last().map(|u| u.span.end)
    }

    pub fn push_union(&mut self, def: UnionDef) -> usize {
        let idx = self.unions.len();
        self.unions.push(def);
        idx
    }

    #[inline]
    pub fn fn_is_unsafe(&self, fn_idx: usize) -> bool {
        self.fn_is_unsafe.get(fn_idx).copied().unwrap_or(false)
    }

    pub fn set_fn_unsafe(&mut self, fn_idx: usize, is_unsafe: bool) {
        if self.fn_is_unsafe.len() <= fn_idx {
            self.fn_is_unsafe.resize(fn_idx + 1, false);
        }
        self.fn_is_unsafe[fn_idx] = is_unsafe;
    }

    /// Marks the crate as `#![no_std]`.
    #[inline]
    pub fn set_no_std(&mut self, enabled: bool) {
        if enabled {
            self.crate_flags |= CRATE_FLAG_NO_STD;
        } else {
            self.crate_flags &= !CRATE_FLAG_NO_STD;
        }
    }

    /// Returns whether `#![no_std]` is enabled.
    #[inline]
    pub fn is_no_std(&self) -> bool {
        (self.crate_flags & CRATE_FLAG_NO_STD) != 0
    }

    /// Marks the crate as `#![no_main]`.
    #[inline]
    pub fn set_no_main(&mut self, enabled: bool) {
        if enabled {
            self.crate_flags |= CRATE_FLAG_NO_MAIN;
        } else {
            self.crate_flags &= !CRATE_FLAG_NO_MAIN;
        }
    }

    /// Returns whether `#![no_main]` is enabled.
    #[inline]
    pub fn is_no_main(&self) -> bool {
        (self.crate_flags & CRATE_FLAG_NO_MAIN) != 0
    }

    /// Registers a `#![feature(...)]` flag if not already present.
    pub fn add_feature(&mut self, feature: String) {
        if !self.features.iter().any(|f| f == &feature) {
            self.features.push(feature);
        }
    }

    /// Returns whether `feature` is registered via `#![feature(...)]`.
    #[inline]
    pub fn has_feature(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }

    /// Returns all registered `#![feature(...)]` flags in declaration order.
    #[inline]
    pub fn features(&self) -> &[String] {
        &self.features
    }

    /// Registers a `#[lang = "..."]` item symbol.
    #[inline]
    pub fn set_lang_item(&mut self, item: LangItem, sym: SymbolId) {
        self.lang_items.insert(item, sym);
    }

    /// Resolves the symbol registered for `item`, if any.
    #[inline]
    pub fn lang_item(&self, item: LangItem) -> Option<SymbolId> {
        self.lang_items.get(&item).copied()
    }

    /// Returns whether `sym` is registered as any `#[lang = "..."]` item.
    #[inline]
    pub fn is_lang_item_symbol(&self, sym: SymbolId) -> bool {
        self.lang_items.values().any(|&s| s == sym)
    }

    /// Returns the inline hint for `fn_idx`, defaulting to [`InlineHint::None`].
    #[inline]
    pub fn fn_inline_hint(&self, fn_idx: usize) -> InlineHint {
        self.fn_inline_hints
            .get(fn_idx)
            .copied()
            .unwrap_or(InlineHint::None)
    }

    /// Sets the inline hint for `fn_idx`, growing the backing vector on demand.
    pub fn set_fn_inline_hint(&mut self, fn_idx: usize, hint: InlineHint) {
        if self.fn_inline_hints.len() <= fn_idx {
            self.fn_inline_hints.resize(fn_idx + 1, InlineHint::None);
        }
        self.fn_inline_hints[fn_idx] = hint;
    }

    /// Returns whether `fn_idx` is marked `#[cold]`.
    #[inline]
    pub fn fn_is_cold(&self, fn_idx: usize) -> bool {
        self.fn_is_cold.get(fn_idx).copied().unwrap_or(false)
    }

    /// Marks whether `fn_idx` has `#[cold]`, growing the backing vector on demand.
    pub fn set_fn_cold(&mut self, fn_idx: usize, is_cold: bool) {
        if self.fn_is_cold.len() <= fn_idx {
            self.fn_is_cold.resize(fn_idx + 1, false);
        }
        self.fn_is_cold[fn_idx] = is_cold;
    }

    /// Returns whether `fn_idx` is an intrinsic function.
    #[inline]
    pub fn fn_is_intrinsic(&self, fn_idx: usize) -> bool {
        self.fn_is_intrinsic.get(fn_idx).copied().unwrap_or(false)
    }

    /// Marks whether `fn_idx` is an intrinsic function, growing the backing vector on demand.
    pub fn set_fn_intrinsic(&mut self, fn_idx: usize, is_intrinsic: bool) {
        if self.fn_is_intrinsic.len() <= fn_idx {
            self.fn_is_intrinsic.resize(fn_idx + 1, false);
        }
        self.fn_is_intrinsic[fn_idx] = is_intrinsic;
    }

    /// Registers an extended trait declaration and returns its storage index.
    pub fn add_trait_ext(&mut self, ext: TraitDefExt) -> usize {
        if let Some(pos) = self.trait_exts.iter().position(|t| t.trait_idx == ext.trait_idx) {
            self.trait_exts[pos] = ext;
            return pos;
        }
        let idx = self.trait_exts.len();
        self.trait_exts.push(ext);
        idx
    }

    /// Resolves extended trait metadata by `AstTable::traits` index.
    #[inline]
    pub fn trait_ext(&self, trait_idx: u32) -> Option<&TraitDefExt> {
        self.trait_exts.iter().find(|t| t.trait_idx == trait_idx)
    }

    /// Returns all registered extended trait declarations.
    #[inline]
    pub fn trait_exts(&self) -> &[TraitDefExt] {
        &self.trait_exts
    }

    /// Finds extended trait metadata by trait symbol name.
    #[inline]
    pub fn find_trait_ext(&self, name: SymbolId) -> Option<&TraitDefExt> {
        self.trait_exts.iter().find(|t| t.name == name)
    }

    /// Registers an extended trait implementation and returns its storage index.
    pub fn add_trait_impl_ext(&mut self, ext: TraitImplExt) -> usize {
        if let Some(pos) = self.trait_impl_exts.iter().position(|i| i.impl_idx == ext.impl_idx) {
            self.trait_impl_exts[pos] = ext;
            return pos;
        }
        let idx = self.trait_impl_exts.len();
        self.trait_impl_exts.push(ext);
        idx
    }

    /// Resolves extended trait impl metadata by `AstTable::trait_impls` index.
    #[inline]
    pub fn trait_impl_ext(&self, impl_idx: u32) -> Option<&TraitImplExt> {
        self.trait_impl_exts.iter().find(|i| i.impl_idx == impl_idx)
    }

    /// Returns all registered extended trait implementations.
    #[inline]
    pub fn trait_impl_exts(&self) -> &[TraitImplExt] {
        &self.trait_impl_exts
    }

    /// Collects all extended trait implementations matching `trait_name`.
    pub fn find_trait_impl_exts(&self, trait_name: SymbolId) -> Vec<&TraitImplExt> {
        self.trait_impl_exts
            .iter()
            .filter(|i| i.trait_name == trait_name)
            .collect()
    }

    /// Interns an associated type projection descriptor and returns its `TypeId::assoc_proj` handle.
    pub fn intern_assoc_proj(&mut self, meta: AssocProjMeta) -> TypeId {
        if let Some(pos) = self.assoc_projs.iter().position(|existing| {
            existing.self_ty == meta.self_ty
                && existing.trait_name == meta.trait_name
                && existing.trait_args == meta.trait_args
                && existing.assoc_name == meta.assoc_name
                && existing.gat_args == meta.gat_args
        }) {
            return TypeId::assoc_proj(pos as u32);
        }
        let idx = u32::try_from(self.assoc_projs.len())
            .expect("AssocProj cold pool exceeded u32 index space");
        self.assoc_projs.push(meta);
        TypeId::assoc_proj(idx)
    }

    /// Resolves an associated type projection descriptor by projection pool index.
    #[inline]
    pub fn assoc_proj(&self, proj_idx: u32) -> Option<&AssocProjMeta> {
        self.assoc_projs.get(proj_idx as usize)
    }

    /// Resolves an associated type projection descriptor directly from a `TypeId`.
    #[inline]
    pub fn find_assoc_proj_by_type(&self, ty: TypeId) -> Option<&AssocProjMeta> {
        ty.assoc_proj_idx().and_then(|idx| self.assoc_proj(idx))
    }

    /// Records the normalized concrete type for an associated type projection.
    pub fn set_assoc_proj_resolved(&mut self, proj_idx: u32, resolved_ty: TypeId) -> bool {
        if let Some(entry) = self.assoc_projs.get_mut(proj_idx as usize) {
            entry.resolved_ty = Some(resolved_ty);
            true
        } else {
            false
        }
    }

    /// Returns all interned associated type projection descriptors.
    #[inline]
    pub fn assoc_projs(&self) -> &[AssocProjMeta] {
        &self.assoc_projs
    }

    /// Records or updates generic parameters and `where` clauses for `meta.fn_idx`.
    pub fn set_fn_trait_bounds(&mut self, meta: FnTraitBoundsMeta) {
        if let Some(existing) = self.fn_trait_bounds.iter_mut().find(|f| f.fn_idx == meta.fn_idx) {
            *existing = meta;
        } else {
            self.fn_trait_bounds.push(meta);
        }
    }

    /// Returns trait bounds metadata attached to `fn_idx`, if any.
    #[inline]
    pub fn fn_trait_bounds(&self, fn_idx: usize) -> Option<&FnTraitBoundsMeta> {
        let idx = u32::try_from(fn_idx).ok()?;
        self.fn_trait_bounds.iter().find(|f| f.fn_idx == idx)
    }

    /// Returns whether `fn_idx` has non-empty generic parameters or `where` clauses recorded.
    #[inline]
    pub fn fn_has_trait_bounds(&self, fn_idx: usize) -> bool {
        self.fn_trait_bounds(fn_idx)
            .is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty())
    }

    /// Returns all recorded per-function trait bound descriptors.
    #[inline]
    pub fn all_fn_trait_bounds(&self) -> &[FnTraitBoundsMeta] {
        &self.fn_trait_bounds
    }

    /// Interns an `impl Trait` bound descriptor and returns its `TypeId::impl_trait` handle.
    pub fn intern_impl_trait_bounds(&mut self, meta: ImplTraitBoundsMeta) -> TypeId {
        if let Some(pos) = self.impl_trait_bounds.iter().position(|existing| {
            existing.bounds == meta.bounds
                && existing.lifetime_bounds == meta.lifetime_bounds
                && existing.is_return_position == meta.is_return_position
        }) {
            return TypeId::impl_trait(pos as u32);
        }
        let idx = u32::try_from(self.impl_trait_bounds.len())
            .expect("ImplTrait cold pool exceeded u32 index space");
        self.impl_trait_bounds.push(meta);
        TypeId::impl_trait(idx)
    }

    /// Resolves an `impl Trait` bound descriptor by bound pool index.
    #[inline]
    pub fn impl_trait_bounds(&self, bound_idx: u32) -> Option<&ImplTraitBoundsMeta> {
        self.impl_trait_bounds.get(bound_idx as usize)
    }

    /// Resolves an `impl Trait` bound descriptor directly from a `TypeId`.
    #[inline]
    pub fn find_impl_trait_by_type(&self, ty: TypeId) -> Option<&ImplTraitBoundsMeta> {
        ty.impl_trait_idx()
            .and_then(|idx| self.impl_trait_bounds(idx))
    }

    /// Records the monomorphized concrete type for an opaque `impl Trait` descriptor.
    pub fn set_impl_trait_resolved(&mut self, bound_idx: u32, resolved_ty: TypeId) -> bool {
        if let Some(entry) = self.impl_trait_bounds.get_mut(bound_idx as usize) {
            entry.resolved_ty = Some(resolved_ty);
            true
        } else {
            false
        }
    }

    /// Returns all interned `impl Trait` bound descriptors.
    #[inline]
    pub fn all_impl_trait_bounds(&self) -> &[ImplTraitBoundsMeta] {
        &self.impl_trait_bounds
    }

    /// Interns an IEEE-754 bit pattern into `float_consts`, preserving exact bit identity
    /// (so `+0.0`, `-0.0`, and distinct NaN payloads never collide).
    pub fn intern_float(&mut self, bits: u64) -> u32 {
        if let Some(pos) = self.float_consts.iter().position(|&existing| existing == bits) {
            return u32::try_from(pos).expect("Float constant pool exceeded u32 index space");
        }
        let idx = u32::try_from(self.float_consts.len())
            .expect("Float constant pool exceeded u32 index space");
        self.float_consts.push(bits);
        idx
    }

    /// Resolves the interned 64-bit IEEE-754 pattern for a `FloatLit` pool index.
    #[inline]
    pub fn float_bits(&self, pool_idx: u32) -> Option<u64> {
        self.float_consts.get(pool_idx as usize).copied()
    }

    /// Interns a 64-bit integer bit pattern into `attr_blobs`, deduplicating identical patterns.
    pub fn intern_int64(&mut self, bits: u64) -> u32 {
        if let Some(pos) = self.attr_blobs.iter().position(|&existing| existing == bits) {
            return u32::try_from(pos).expect("Int64 constant pool exceeded u32 index space");
        }
        let idx = u32::try_from(self.attr_blobs.len())
            .expect("Int64 constant pool exceeded u32 index space");
        self.attr_blobs.push(bits);
        idx
    }

    /// Resolves the interned 64-bit integer pattern for an `Int64Lit` pool index.
    #[inline]
    pub fn int64_bits(&self, pool_idx: u32) -> Option<u64> {
        self.attr_blobs.get(pool_idx as usize).copied()
    }

    /// Appends an out-of-line `InlineAsmSpec` and returns its pool index for `ExprView::InlineAsm`.
    pub fn push_inline_asm(&mut self, spec: InlineAsmSpec) -> u32 {
        let idx = u32::try_from(self.inline_asms.len())
            .expect("InlineAsm pool exceeded u32 index space");
        self.inline_asms.push(spec);
        idx
    }

    /// Resolves an out-of-line `InlineAsmSpec` by pool index.
    #[inline]
    pub fn inline_asm(&self, asm_idx: u32) -> Option<&InlineAsmSpec> {
        self.inline_asms.get(asm_idx as usize)
    }

    /// Returns total allocated heap capacity in bytes across all cold metadata vectors.
    #[inline]
    #[cfg(test)]
    pub(super) fn heap_bytes(&self) -> usize {
        self.float_consts.capacity() * std::mem::size_of::<u64>()
            + self.attr_blobs.capacity() * std::mem::size_of::<u64>()
            + self.cold_spans.capacity() * std::mem::size_of::<u32>()
            + self.struct_reprs.capacity() * std::mem::size_of::<ReprSpec>()
            + self.enum_reprs.capacity() * std::mem::size_of::<ReprSpec>()
            + self.unions.capacity() * std::mem::size_of::<UnionDef>()
            + self.fn_is_unsafe.capacity() * std::mem::size_of::<bool>()
            + self.inline_asms.capacity() * std::mem::size_of::<InlineAsmSpec>()
            + self.features.capacity() * std::mem::size_of::<String>()
            + self.lang_items.capacity() * std::mem::size_of::<(LangItem, SymbolId)>()
            + self.fn_inline_hints.capacity() * std::mem::size_of::<InlineHint>()
            + self.fn_is_cold.capacity() * std::mem::size_of::<bool>()
            + self.fn_is_intrinsic.capacity() * std::mem::size_of::<bool>()
            + self.trait_exts.capacity() * std::mem::size_of::<TraitDefExt>()
            + self.trait_impl_exts.capacity() * std::mem::size_of::<TraitImplExt>()
            + self.assoc_projs.capacity() * std::mem::size_of::<AssocProjMeta>()
            + self.fn_trait_bounds.capacity() * std::mem::size_of::<FnTraitBoundsMeta>()
            + self.impl_trait_bounds.capacity() * std::mem::size_of::<ImplTraitBoundsMeta>()
            + self.tuples.capacity() * std::mem::size_of::<TupleMeta>()
            + self.fn_ptrs.capacity() * std::mem::size_of::<FnPtrSig>()
            + self.closures.capacity() * std::mem::size_of::<ClosureMeta>()
    }

    /// Releases all cold backing allocations and returns the reclaimed byte count.
    #[cfg(test)]
    fn reclaim(&mut self) -> usize {
        let before = self.heap_bytes();
        *self = Self::new();
        before.saturating_sub(self.heap_bytes())
    }
}

#[cfg(test)]
#[path = "cold_meta_tests.rs"]
mod tests;
