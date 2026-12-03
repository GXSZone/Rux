//! # DP1 `core::cold_meta` — Cold Metadata Pool for `AstTable`
//!
//! Keeps hot 16-byte POD expression/statement nodes and `AstTable` headers compact by
//! storing out-of-line constant pools and future cold extension tables with zero upfront
//! heap allocation (`Vec::new()`).

use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::{
    BorrowKind, ExprId, Span, StructFieldDef, SymbolId, SymbolInterner, TypeId,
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

/// Cold-side descriptor for `TypeId::dyn_trait(dyn_spec_idx)` (`kind = 12`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynTraitSpec {
    pub trait_name: SymbolId,
    pub trait_args: Vec<TypeId>,
    pub assoc_bindings: Vec<AssocBindingSpec>,
    pub auto_bounds: Vec<SymbolId>,
    pub lifetime_bound: Option<SymbolId>,
    pub span: Span,
}

/// Cold-side vtable specification emitted for `ExprView::DynCoerce`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VTableMeta {
    pub symbol_name: String,
    pub concrete_ty: TypeId,
    pub dyn_ty: TypeId,
    pub trait_name: SymbolId,
    pub drop_fn_name: Option<SymbolId>,
    pub method_fn_names: Vec<SymbolId>,
    pub concrete_size: u32,
    pub concrete_align: u32,
    pub span: Span,
}

/// Cold-side dynamic dispatch call-site metadata indexed by `ExprView::DynCall::dyn_call_idx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynCallMeta {
    pub dyn_ty: TypeId,
    pub trait_name: SymbolId,
    pub method_name: SymbolId,
    pub method_slot: u16,
    pub receiver_borrow: BorrowKind,
    pub param_types: Vec<TypeId>,
    pub return_ty: TypeId,
    pub span: Span,
}

/// Single variable live across `.await` points inside an [`AsyncMachineMeta`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncSuspendVarSpec {
    pub name: SymbolId,
    pub ty: TypeId,
    pub def_stage: u16,
    pub last_use_stage: u16,
    pub slot_offset: u32,
    pub field_idx: u32,
    pub span: Span,
}

/// Cold-side descriptor for an `async fn` / `async {}` stackless state machine (`kind = 15`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncMachineMeta {
    pub machine_idx: u32,
    pub fn_idx: Option<u32>,
    pub state_struct_idx: Option<usize>,
    pub state_struct_name: SymbolId,
    pub poll_fn_name: SymbolId,
    pub poll_fn_idx: Option<u32>,
    pub output_ty: TypeId,
    pub suspend_count: u16,
    pub is_move: bool,
    pub is_send: bool,
    pub suspend_vars: Vec<AsyncSuspendVarSpec>,
    pub span: Span,
}

/// Discriminator for Rust procedural macro entrypoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProcMacroKind {
    Function = 0,
    Derive = 1,
    Attribute = 2,
}

/// Cold-side descriptor for a procedural macro entrypoint registered via `#[proc_macro*]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcMacroMeta {
    pub kind: ProcMacroKind,
    pub macro_name: SymbolId,
    pub fn_name: SymbolId,
    pub fn_idx: Option<u32>,
    pub helper_attrs: Vec<SymbolId>,
    pub span: Span,
}

const CRATE_FLAG_NO_STD: u8 = 1 << 0;
const CRATE_FLAG_NO_MAIN: u8 = 1 << 1;

/// Composite kind selector for representation metadata queries and updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdReprTarget {
    Struct(usize),
    Enum(usize),
}

/// Snapshot of per-function cold attributes (`unsafe`, `inline`, `cold`, `intrinsic`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FnColdAttrs {
    pub is_unsafe: bool,
    pub inline_hint: InlineHint,
    pub is_cold: bool,
    pub is_intrinsic: bool,
}

/// Single per-function cold attribute update operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnColdAttr {
    Unsafe(bool),
    Inline(InlineHint),
    Cold(bool),
    Intrinsic(bool),
}

/// Crate-level cold attribute mutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrateAttrOp {
    NoStd(bool),
    NoMain(bool),
    Feature(String),
    LangItem(LangItem, SymbolId),
}

/// Crate-level cold attribute predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrateAttrQuery<'a> {
    NoStd,
    NoMain,
    Feature(&'a str),
    LangItemSymbol(SymbolId),
}

/// Lookup key for extended trait definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraitExtKey {
    Index(u32),
    Name(SymbolId),
}

/// Trait and function-bound metadata registration operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraitExtEntry {
    Trait(TraitDefExt),
    TraitImpl(TraitImplExt),
    FnBounds(FnTraitBoundsMeta),
}

/// 64-bit constant pool discriminator (`Float` vs `Int`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Const64Kind {
    Float,
    Int,
}

/// In-place resolution or layout update for an existing cold pool entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColdEntryUpdate {
    AssocProjResolved {
        proj_idx: u32,
        resolved_ty: TypeId,
    },
    ImplTraitResolved {
        bound_idx: u32,
        resolved_ty: TypeId,
    },
    TupleLayout {
        tuple_idx: u32,
        elem_offsets: Vec<u32>,
        size_bytes: u32,
        align_bytes: u32,
        is_copy: bool,
    },
    ClosureEnv {
        closure_idx: u32,
        env_struct_idx: usize,
        is_copy: bool,
    },
    VTableResolved {
        vtable_spec_idx: u32,
        drop_fn_name: Option<SymbolId>,
        method_fn_names: Vec<SymbolId>,
        concrete_size: u32,
        concrete_align: u32,
    },
    DynCallResolved {
        dyn_call_idx: u32,
        method_slot: u16,
        return_ty: TypeId,
    },
    AsyncMachineResolved {
        machine_idx: u32,
        state_struct_idx: Option<usize>,
        poll_fn_idx: Option<u32>,
        is_send: bool,
        suspend_vars: Vec<AsyncSuspendVarSpec>,
    },
    ProcMacroResolved {
        proc_idx: u32,
        fn_idx: Option<u32>,
    },
}

/// Unified read-only slice view over cold metadata pools.
#[derive(Debug, Clone, Copy)]
pub struct ColdPools<'a> {
    pub features: &'a [String],
    pub unions: &'a [UnionDef],
    pub inline_asms: &'a [InlineAsmSpec],
    pub trait_exts: &'a [TraitDefExt],
    pub trait_impl_exts: &'a [TraitImplExt],
    pub assoc_projs: &'a [AssocProjMeta],
    pub fn_trait_bounds: &'a [FnTraitBoundsMeta],
    pub impl_trait_bounds: &'a [ImplTraitBoundsMeta],
    pub tuples: &'a [TupleMeta],
    pub fn_ptrs: &'a [FnPtrSig],
    pub closures: &'a [ClosureMeta],
    pub dyn_traits: &'a [DynTraitSpec],
    pub vtable_specs: &'a [VTableMeta],
    pub dyn_calls: &'a [DynCallMeta],
    pub async_machines: &'a [AsyncMachineMeta],
    pub proc_macro_defs: &'a [ProcMacroMeta],
}

/// Unified mutable slice view over resolvable cold metadata pools.
#[derive(Debug)]
pub struct ColdPoolsMut<'a> {
    pub trait_exts: &'a mut [TraitDefExt],
    pub trait_impl_exts: &'a mut [TraitImplExt],
    pub assoc_projs: &'a mut [AssocProjMeta],
    pub impl_trait_bounds: &'a mut [ImplTraitBoundsMeta],
    pub tuples: &'a mut [TupleMeta],
    pub closures: &'a mut [ClosureMeta],
    pub dyn_traits: &'a mut [DynTraitSpec],
    pub vtable_specs: &'a mut [VTableMeta],
    pub dyn_calls: &'a mut [DynCallMeta],
    pub async_machines: &'a mut [AsyncMachineMeta],
    pub proc_macro_defs: &'a mut [ProcMacroMeta],
}

/// Stream encoding target within `crate::core`.
pub(in crate::core) enum ColdStreamKind<'a> {
    Semantic,
    UnionInterface(&'a SymbolInterner),
    CrateTraitInterface(&'a SymbolInterner),
    Repr(ReprSpec),
}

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
    /// Interned dynamic trait object descriptors indexed by `TypeId::dyn_trait_idx()`.
    dyn_traits: Vec<DynTraitSpec>,
    /// On-demand vtable metadata populated when `ExprView::DynCoerce` is emitted.
    vtable_specs: Vec<VTableMeta>,
    /// On-demand dynamic dispatch call-site metadata indexed by `ExprView::DynCall::dyn_call_idx`.
    dyn_calls: Vec<DynCallMeta>,
    /// Stackless `async` state machine descriptors indexed by `TypeId::future_sm_idx()`.
    async_machines: Vec<AsyncMachineMeta>,
    /// Procedural macro entrypoint descriptors registered via `#[proc_macro*]`.
    pub(super) proc_macro_defs: Vec<ProcMacroMeta>,
}

fn set_vec_slot<T: Clone>(vec: &mut Vec<T>, idx: usize, default: T, val: T) {
    if vec.len() <= idx {
        vec.resize(idx + 1, default);
    }
    vec[idx] = val;
}

impl AstColdMeta {
    /// Creates an empty cold metadata pool with zero upfront heap allocation.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a unified read-only slice view over all cold metadata pools.
    #[inline]
    pub fn pools(&self) -> ColdPools<'_> {
        ColdPools {
            features: &self.features,
            unions: &self.unions,
            inline_asms: &self.inline_asms,
            trait_exts: &self.trait_exts,
            trait_impl_exts: &self.trait_impl_exts,
            assoc_projs: &self.assoc_projs,
            fn_trait_bounds: &self.fn_trait_bounds,
            impl_trait_bounds: &self.impl_trait_bounds,
            tuples: &self.tuples,
            fn_ptrs: &self.fn_ptrs,
            closures: &self.closures,
            dyn_traits: &self.dyn_traits,
            vtable_specs: &self.vtable_specs,
            dyn_calls: &self.dyn_calls,
            async_machines: &self.async_machines,
            proc_macro_defs: &self.proc_macro_defs,
        }
    }

    /// Returns a unified mutable slice view over resolvable cold metadata pools.
    #[inline]
    pub fn pools_mut(&mut self) -> ColdPoolsMut<'_> {
        ColdPoolsMut {
            trait_exts: &mut self.trait_exts,
            trait_impl_exts: &mut self.trait_impl_exts,
            assoc_projs: &mut self.assoc_projs,
            impl_trait_bounds: &mut self.impl_trait_bounds,
            tuples: &mut self.tuples,
            closures: &mut self.closures,
            dyn_traits: &mut self.dyn_traits,
            vtable_specs: &mut self.vtable_specs,
            dyn_calls: &mut self.dyn_calls,
            async_machines: &mut self.async_machines,
            proc_macro_defs: &mut self.proc_macro_defs,
        }
    }

    /// Returns the representation spec for a struct or enum target, defaulting to `ReprKind::Rust`.
    #[inline]
    pub fn repr(&self, target: ColdReprTarget) -> ReprSpec {
        let slice = match target {
            ColdReprTarget::Struct(_) => &self.struct_reprs,
            ColdReprTarget::Enum(_) => &self.enum_reprs,
        };
        let idx = match target {
            ColdReprTarget::Struct(i) | ColdReprTarget::Enum(i) => i,
        };
        slice
            .get(idx)
            .copied()
            .unwrap_or_else(|| ReprSpec::of(ReprKind::Rust))
    }

    /// Sets the representation spec for a struct or enum target, growing storage on demand.
    pub fn set_repr(&mut self, target: ColdReprTarget, repr: ReprSpec) {
        let default = ReprSpec::of(ReprKind::Rust);
        match target {
            ColdReprTarget::Struct(idx) => set_vec_slot(&mut self.struct_reprs, idx, default, repr),
            ColdReprTarget::Enum(idx) => set_vec_slot(&mut self.enum_reprs, idx, default, repr),
        }
    }

    /// Resolves a declared union descriptor by pool index.
    #[inline]
    pub fn union_def(&self, union_idx: usize) -> Option<&UnionDef> {
        self.unions.get(union_idx)
    }

    /// Appends a union descriptor and returns its pool index.
    pub fn push_union(&mut self, def: UnionDef) -> usize {
        let idx = self.unions.len();
        self.unions.push(def);
        idx
    }

    /// Returns all per-function cold attributes (`unsafe`, `inline`, `cold`, `intrinsic`) for `fn_idx`.
    #[inline]
    pub fn fn_attrs(&self, fn_idx: usize) -> FnColdAttrs {
        FnColdAttrs {
            is_unsafe: self.fn_is_unsafe.get(fn_idx).copied().unwrap_or(false),
            inline_hint: self
                .fn_inline_hints
                .get(fn_idx)
                .copied()
                .unwrap_or(InlineHint::None),
            is_cold: self.fn_is_cold.get(fn_idx).copied().unwrap_or(false),
            is_intrinsic: self.fn_is_intrinsic.get(fn_idx).copied().unwrap_or(false),
        }
    }

    /// Updates a single per-function cold attribute for `fn_idx`, growing storage on demand.
    pub fn set_fn_attr(&mut self, fn_idx: usize, attr: FnColdAttr) {
        match attr {
            FnColdAttr::Unsafe(v) => set_vec_slot(&mut self.fn_is_unsafe, fn_idx, false, v),
            FnColdAttr::Inline(h) => {
                set_vec_slot(&mut self.fn_inline_hints, fn_idx, InlineHint::None, h)
            }
            FnColdAttr::Cold(v) => set_vec_slot(&mut self.fn_is_cold, fn_idx, false, v),
            FnColdAttr::Intrinsic(v) => set_vec_slot(&mut self.fn_is_intrinsic, fn_idx, false, v),
        }
    }

    fn set_crate_flag(&mut self, mask: u8, enabled: bool) {
        if enabled {
            self.crate_flags |= mask;
        } else {
            self.crate_flags &= !mask;
        }
    }

    /// Applies a crate-level cold attribute mutation (`no_std`, `no_main`, `feature`, `lang_item`).
    pub fn apply_crate_attr(&mut self, op: CrateAttrOp) {
        match op {
            CrateAttrOp::NoStd(enabled) => self.set_crate_flag(CRATE_FLAG_NO_STD, enabled),
            CrateAttrOp::NoMain(enabled) => self.set_crate_flag(CRATE_FLAG_NO_MAIN, enabled),
            CrateAttrOp::Feature(feat) => {
                if !self.features.iter().any(|f| f == &feat) {
                    self.features.push(feat);
                }
            }
            CrateAttrOp::LangItem(item, sym) => {
                self.lang_items.insert(item, sym);
            }
        }
    }

    /// Evaluates a crate-level cold attribute predicate.
    #[inline]
    pub fn query_crate_attr(&self, query: CrateAttrQuery<'_>) -> bool {
        match query {
            CrateAttrQuery::NoStd => (self.crate_flags & CRATE_FLAG_NO_STD) != 0,
            CrateAttrQuery::NoMain => (self.crate_flags & CRATE_FLAG_NO_MAIN) != 0,
            CrateAttrQuery::Feature(feat) => self.features.iter().any(|f| f == feat),
            CrateAttrQuery::LangItemSymbol(sym) => self.lang_items.values().any(|&s| s == sym),
        }
    }

    /// Resolves the symbol registered for `item`, if any.
    #[inline]
    pub fn lang_item(&self, item: LangItem) -> Option<SymbolId> {
        self.lang_items.get(&item).copied()
    }

    /// Registers or updates an extended trait, trait-impl, or function-bound descriptor.
    pub fn register_trait_ext(&mut self, entry: TraitExtEntry) -> usize {
        match entry {
            TraitExtEntry::Trait(ext) => {
                if let Some(pos) = self.trait_exts.iter().position(|t| t.trait_idx == ext.trait_idx) {
                    self.trait_exts[pos] = ext;
                    return pos;
                }
                let idx = self.trait_exts.len();
                self.trait_exts.push(ext);
                idx
            }
            TraitExtEntry::TraitImpl(ext) => {
                if let Some(pos) = self.trait_impl_exts.iter().position(|i| i.impl_idx == ext.impl_idx) {
                    self.trait_impl_exts[pos] = ext;
                    return pos;
                }
                let idx = self.trait_impl_exts.len();
                self.trait_impl_exts.push(ext);
                idx
            }
            TraitExtEntry::FnBounds(meta) => {
                if let Some(pos) = self.fn_trait_bounds.iter().position(|f| f.fn_idx == meta.fn_idx) {
                    self.fn_trait_bounds[pos] = meta;
                    return pos;
                }
                let idx = self.fn_trait_bounds.len();
                self.fn_trait_bounds.push(meta);
                idx
            }
        }
    }

    /// Finds extended trait metadata by storage trait index or trait symbol name.
    #[inline]
    pub fn find_trait_ext(&self, key: TraitExtKey) -> Option<&TraitDefExt> {
        match key {
            TraitExtKey::Index(idx) => self.trait_exts.iter().find(|t| t.trait_idx == idx),
            TraitExtKey::Name(name) => self.trait_exts.iter().find(|t| t.name == name),
        }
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

    /// Resolves an associated type projection descriptor directly from a `TypeId`.
    #[inline]
    pub fn find_assoc_proj_by_type(&self, ty: TypeId) -> Option<&AssocProjMeta> {
        let idx = ty.assoc_proj_idx()?;
        self.assoc_projs.get(idx as usize)
    }

    /// Returns trait bounds metadata attached to `fn_idx`, if any.
    #[inline]
    pub fn fn_trait_bounds(&self, fn_idx: usize) -> Option<&FnTraitBoundsMeta> {
        let idx = u32::try_from(fn_idx).ok()?;
        self.fn_trait_bounds.iter().find(|f| f.fn_idx == idx)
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

    /// Resolves an `impl Trait` bound descriptor directly from a `TypeId`.
    #[inline]
    pub fn find_impl_trait_by_type(&self, ty: TypeId) -> Option<&ImplTraitBoundsMeta> {
        let idx = ty.impl_trait_idx()?;
        self.impl_trait_bounds.get(idx as usize)
    }

    /// Updates an existing cold pool entry (resolved projection/opaque type, tuple layout, or closure env).
    pub fn update_entry(&mut self, update: ColdEntryUpdate) -> bool {
        match update {
            ColdEntryUpdate::AssocProjResolved {
                proj_idx,
                resolved_ty,
            } => {
                let Some(entry) = self.assoc_projs.get_mut(proj_idx as usize) else {
                    return false;
                };
                entry.resolved_ty = Some(resolved_ty);
                true
            }
            ColdEntryUpdate::ImplTraitResolved {
                bound_idx,
                resolved_ty,
            } => {
                let Some(entry) = self.impl_trait_bounds.get_mut(bound_idx as usize) else {
                    return false;
                };
                entry.resolved_ty = Some(resolved_ty);
                true
            }
            ColdEntryUpdate::TupleLayout {
                tuple_idx,
                elem_offsets,
                size_bytes,
                align_bytes,
                is_copy,
            } => {
                let Some(entry) = self.tuples.get_mut(tuple_idx as usize) else {
                    return false;
                };
                entry.elem_offsets = elem_offsets;
                entry.size_bytes = size_bytes;
                entry.align_bytes = align_bytes;
                entry.is_copy = is_copy;
                true
            }
            ColdEntryUpdate::ClosureEnv {
                closure_idx,
                env_struct_idx,
                is_copy,
            } => {
                let Some(entry) = self.closures.get_mut(closure_idx as usize) else {
                    return false;
                };
                entry.env_struct_idx = Some(env_struct_idx);
                entry.is_copy = is_copy;
                true
            }
            ColdEntryUpdate::VTableResolved {
                vtable_spec_idx,
                drop_fn_name,
                method_fn_names,
                concrete_size,
                concrete_align,
            } => {
                let Some(entry) = self.vtable_specs.get_mut(vtable_spec_idx as usize) else {
                    return false;
                };
                entry.drop_fn_name = drop_fn_name;
                entry.method_fn_names = method_fn_names;
                entry.concrete_size = concrete_size;
                entry.concrete_align = concrete_align;
                true
            }
            ColdEntryUpdate::DynCallResolved {
                dyn_call_idx,
                method_slot,
                return_ty,
            } => {
                let Some(entry) = self.dyn_calls.get_mut(dyn_call_idx as usize) else {
                    return false;
                };
                entry.method_slot = method_slot;
                entry.return_ty = return_ty;
                true
            }
            ColdEntryUpdate::AsyncMachineResolved {
                machine_idx,
                state_struct_idx,
                poll_fn_idx,
                is_send,
                suspend_vars,
            } => {
                let Some(entry) = self.async_machines.get_mut(machine_idx as usize) else {
                    return false;
                };
                entry.state_struct_idx = state_struct_idx;
                entry.poll_fn_idx = poll_fn_idx;
                entry.is_send = is_send;
                entry.suspend_vars = suspend_vars;
                true
            }
            ColdEntryUpdate::ProcMacroResolved { proc_idx, fn_idx } => {
                let Some(entry) = self.proc_macro_defs.get_mut(proc_idx as usize) else {
                    return false;
                };
                entry.fn_idx = fn_idx;
                true
            }
        }
    }

    /// Interns a 64-bit float or integer bit pattern with exact bit identity deduplication.
    pub fn intern_const64(&mut self, kind: Const64Kind, bits: u64) -> u32 {
        let pool = match kind {
            Const64Kind::Float => &mut self.float_consts,
            Const64Kind::Int => &mut self.attr_blobs,
        };
        if let Some(pos) = pool.iter().position(|&existing| existing == bits) {
            return u32::try_from(pos).expect("Const64 cold pool exceeded u32 index space");
        }
        let idx = u32::try_from(pool.len()).expect("Const64 cold pool exceeded u32 index space");
        pool.push(bits);
        idx
    }

    /// Resolves an interned 64-bit float or integer bit pattern by pool index.
    #[inline]
    pub fn const64_bits(&self, kind: Const64Kind, pool_idx: u32) -> Option<u64> {
        let pool = match kind {
            Const64Kind::Float => &self.float_consts,
            Const64Kind::Int => &self.attr_blobs,
        };
        pool.get(pool_idx as usize).copied()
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
            + self.dyn_traits.capacity() * std::mem::size_of::<DynTraitSpec>()
            + self.vtable_specs.capacity() * std::mem::size_of::<VTableMeta>()
            + self.dyn_calls.capacity() * std::mem::size_of::<DynCallMeta>()
            + self.async_machines.capacity() * std::mem::size_of::<AsyncMachineMeta>()
            + self.proc_macro_defs.capacity() * std::mem::size_of::<ProcMacroMeta>()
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
