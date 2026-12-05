//! Cold metadata descriptor types and slice views for `AstColdMeta`.

use crate::core::ext_meta::AstExtMeta;
use crate::core::layout::ReprSpec;
use crate::core::{BorrowKind, ExprId, Span, StructFieldDef, SymbolId, TypeId};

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

/// Cold-side test attribute metadata (`#[test]`, `#[ignore]`, `#[should_panic]`) for a function.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TestAttrMeta {
    pub is_test: bool,
    pub is_ignore: bool,
    pub ignore_reason: Option<String>,
    pub should_panic: bool,
    pub expected_panic: Option<String>,
}

impl TestAttrMeta {
    /// Returns `true` when any test-attribute field is populated beyond `Default`.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.is_test
            || self.is_ignore
            || self.ignore_reason.is_some()
            || self.should_panic
            || self.expected_panic.is_some()
    }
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
    RlibCrate(bool),
    Feature(String),
    LangItem(LangItem, SymbolId),
    Lint(LintAttrEntry),
    FnLint(usize, Vec<LintAttrEntry>),
    InlineImport(crate::core::pod_ast::ImportDecl),
}

/// Lint enforcement level encoded for cold attribute storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColdLintLevel {
    Allow = 0,
    Warn = 1,
    Deny = 2,
    Forbid = 3,
}

/// Single lint directive parsed from `#[allow(...)]` / `#![deny(...)]` attributes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintAttrEntry {
    pub level: ColdLintLevel,
    pub lint: String,
}

/// Crate-level cold attribute predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrateAttrQuery<'a> {
    NoStd,
    NoMain,
    RlibCrate,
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
    pub generic_templates: &'a [ExportedGenericTemplate],
    pub ext: &'a AstExtMeta,
    pub crate_lint_attrs: &'a [LintAttrEntry],
    pub fn_lint_attrs: &'a [Vec<LintAttrEntry>],
    pub inline_imports: &'a [crate::core::pod_ast::ImportDecl],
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
    pub generic_templates: &'a mut Vec<ExportedGenericTemplate>,
    pub ext: &'a mut AstExtMeta,
}


/// Exported generic `impl<...>` block snapshot serialized in `.rmeta` cold metadata.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExportedGenericImpl {
    pub trait_prefix: Option<String>,
    pub impl_type_params: Vec<String>,
    pub body_tokens: Vec<(bool, String)>,
}

/// Exported user generic `struct<T>` / `enum<T>` template serialized in `.rmeta` cold metadata.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExportedGenericTemplate {
    pub name: String,
    pub is_copy: bool,
    pub is_enum: bool,
    pub type_params: Vec<String>,
    pub body_tokens: Vec<(bool, String)>,
    pub impl_blocks: Vec<ExportedGenericImpl>,
}

/// Pattern node stored out-of-line in `AstColdMeta` for extended `match` arms and `let-else`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchPatKind {
    Wildcard,
    Binding(SymbolId),
    IntLit(i64),
    CharLit(u32),
    BoolLit(bool),
    StrLit(SymbolId),
    Range {
        start: i64,
        end: i64,
        inclusive: bool,
    },
    Or(Vec<MatchPatKind>),
    Tuple(Vec<MatchPatKind>),
    Variant {
        enum_name: SymbolId,
        variant_name: SymbolId,
        subpats: Vec<MatchPatKind>,
    },
}

/// Out-of-line extended `match` arm descriptor carrying complex patterns and optional guard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchArmExtMeta {
    pub arm_span: Span,
    pub guard: Option<ExprId>,
    pub pat: MatchPatKind,
}

/// Out-of-line `let <pat> = <init> else { ... };` statement descriptor indexed by `StmtView::LetElse(u32)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LetElseMeta {
    pub pat: MatchPatKind,
    pub init: ExprId,
    pub else_start: u32,
    pub else_len: u32,
    pub span: Span,
}

/// Out-of-line `#[path = "..."] mod <name>;` file mapping descriptor stored in `AstColdMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModPathMeta {
    pub mod_name: SymbolId,
    pub file_path: String,
    pub span: Span,
}
