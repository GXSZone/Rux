//! # DP1 `core::cold` — Cold Metadata Pool for `AstTable`
//!
//! Keeps hot 16-byte POD expression/statement nodes and `AstTable` headers compact by
//! storing out-of-line constant pools and future cold extension tables with zero upfront
//! heap allocation (`Vec::new()`).

mod specs;
pub use specs::*;
pub mod stream;
#[path = "../rmeta/cold_codec.rs"]
mod cold_codec;
pub(in crate::core) use cold_codec::{
    abi_from_u8, read_borrow_opt, write_borrow_opt, BinR, BinW,
};

use crate::core::ext_meta::AstExtMeta;
use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::{Span, SymbolId, SymbolInterner, TypeId};
use std::collections::HashMap;

const CRATE_FLAG_NO_STD: u8 = 1 << 0;
const CRATE_FLAG_NO_MAIN: u8 = 1 << 1;
const CRATE_FLAG_RLIB: u8 = 1 << 2;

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
    /// Phase C external FFI, crate, and `cfg` extension metadata facade (0 heap cost until used).
    pub ext: AstExtMeta,
    /// User-defined generic `struct<T>` / `enum<T>` templates exported for cross-crate instantiation.
    pub(in crate::core) generic_templates: Vec<ExportedGenericTemplate>,
    /// Per-function `#[test]` / `#[ignore]` / `#[should_panic]` cold metadata indexed by `fn_idx`.
    fn_test_attrs: Vec<TestAttrMeta>,
    /// Crate-level `#![allow/warn/deny/forbid(...)]` lint directives.
    crate_lint_attrs: Vec<LintAttrEntry>,
    /// Per-function `#[allow/warn/deny/forbid(...)]` lint directives indexed by `fn_idx`.
    fn_lint_attrs: Vec<Vec<LintAttrEntry>>,
    /// Inline-module `use` declarations tracked for `unused_imports` without triggering file loading.
    inline_imports: Vec<crate::core::pod_ast::ImportDecl>,
    /// Out-of-line extended `match` arm patterns and guards (`arm_span` keyed).
    match_arm_exts: Vec<MatchArmExtMeta>,
    /// Exported `&str` constant definitions `(qual_name, utf8_value)` for cross-crate metadata.
    str_const_pool: Vec<(SymbolId, String)>,
    /// Out-of-line `let ... else { ... }` statement descriptors indexed by `StmtView::LetElse(idx)`.
    let_elses: Vec<LetElseMeta>,
    /// Out-of-line `#[path = "..."]` module file overrides.
    mod_paths: Vec<ModPathMeta>,
}

fn set_vec_slot<T: Clone>(vec: &mut Vec<T>, idx: usize, default: T, val: T) {
    if vec.len() <= idx {
        vec.resize(idx + 1, default);
    }
    vec[idx] = val;
}

pub(in crate::core) fn retain_vec_by_mask<T>(vec: &mut Vec<T>, keep: &[bool]) {
    let mut idx = 0usize;
    vec.retain(|_| {
        let kept = keep.get(idx).copied().unwrap_or(false);
        idx += 1;
        kept
    });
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
            generic_templates: &self.generic_templates,
            ext: &self.ext,
            crate_lint_attrs: &self.crate_lint_attrs,
            fn_lint_attrs: &self.fn_lint_attrs,
            inline_imports: &self.inline_imports,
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
            generic_templates: &mut self.generic_templates,
            ext: &mut self.ext,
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

    /// Returns cold test attribute metadata (`#[test]`, `#[ignore]`, `#[should_panic]`) for `fn_idx`.
    #[inline]
    pub fn fn_test_attr(&self, fn_idx: usize) -> Option<&TestAttrMeta> {
        self.fn_test_attrs.get(fn_idx).filter(|meta| meta.is_active())
    }

    /// Sets cold test attribute metadata for `fn_idx`, growing storage on demand.
    pub fn set_fn_test_attr(&mut self, fn_idx: usize, meta: TestAttrMeta) {
        set_vec_slot(&mut self.fn_test_attrs, fn_idx, TestAttrMeta::default(), meta);
    }

    fn set_crate_flag(&mut self, mask: u8, enabled: bool) {
        if enabled {
            self.crate_flags |= mask;
        } else {
            self.crate_flags &= !mask;
        }
    }

    fn push_unique_feature(&mut self, feat: String) {
        if !self.features.iter().any(|f| f == &feat) {
            self.features.push(feat);
        }
    }

    fn apply_fn_lint(&mut self, fn_idx: usize, attrs: Vec<LintAttrEntry>) {
        if !attrs.is_empty() {
            set_vec_slot(&mut self.fn_lint_attrs, fn_idx, Vec::new(), attrs);
        }
    }

    /// Applies a crate-level cold attribute mutation (`no_std`, `no_main`, `feature`, `lang_item`).
    pub fn apply_crate_attr(&mut self, op: CrateAttrOp) {
        match op {
            CrateAttrOp::NoStd(enabled) => self.set_crate_flag(CRATE_FLAG_NO_STD, enabled),
            CrateAttrOp::NoMain(enabled) => self.set_crate_flag(CRATE_FLAG_NO_MAIN, enabled),
            CrateAttrOp::RlibCrate(enabled) => self.set_crate_flag(CRATE_FLAG_RLIB, enabled),
            CrateAttrOp::Feature(feat) => self.push_unique_feature(feat),
            CrateAttrOp::LangItem(item, sym) => {
                self.lang_items.insert(item, sym);
            }
            CrateAttrOp::Lint(entry) => self.crate_lint_attrs.push(entry),
            CrateAttrOp::FnLint(fn_idx, attrs) => self.apply_fn_lint(fn_idx, attrs),
            CrateAttrOp::InlineImport(imp) => self.inline_imports.push(imp),
        }
    }

    /// Evaluates a crate-level cold attribute predicate.
    #[inline]
    pub fn query_crate_attr(&self, query: CrateAttrQuery<'_>) -> bool {
        match query {
            CrateAttrQuery::NoStd => (self.crate_flags & CRATE_FLAG_NO_STD) != 0,
            CrateAttrQuery::NoMain => (self.crate_flags & CRATE_FLAG_NO_MAIN) != 0,
            CrateAttrQuery::RlibCrate => (self.crate_flags & CRATE_FLAG_RLIB) != 0,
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

    /// Resolves an out-of-line `InlineAsmSpec` by pool index.
    #[inline]
    pub fn inline_asm(&self, asm_idx: u32) -> Option<&InlineAsmSpec> {
        self.inline_asms.get(asm_idx as usize)
    }

    /// Appends an extended `match` arm descriptor and returns its pool index.
    pub fn push_match_arm_ext(&mut self, meta: MatchArmExtMeta) -> u32 {
        let idx = u32::try_from(self.match_arm_exts.len())
            .expect("MatchArmExtMeta cold pool exceeded u32 index space");
        self.match_arm_exts.push(meta);
        idx
    }

    /// Resolves an extended `match` arm descriptor by pool index.
    #[inline]
    pub fn match_arm_ext(&self, idx: u32) -> Option<&MatchArmExtMeta> {
        self.match_arm_exts.get(idx as usize)
    }

    /// Resolves an extended `match` arm descriptor matching `arm_span`.
    #[inline]
    pub fn match_arm_ext_by_span(&self, arm_span: Span) -> Option<&MatchArmExtMeta> {
        self.match_arm_exts.iter().find(|m| m.arm_span == arm_span)
    }

    /// Allocates two non-colliding synthetic match arm spans for desugared option/result combinators.
    pub fn alloc_synthetic_arm_spans(&self, base: Span) -> (Span, Span) {
        let salt = self.match_arm_exts.len() as u32;
        let mut arm0_sp = Span::new(base.start, base.start.saturating_add(salt + 1));
        while self.match_arm_ext_by_span(arm0_sp).is_some() {
            arm0_sp = Span::new(arm0_sp.start, arm0_sp.end.saturating_add(1));
        }
        let mut arm1_sp = Span::new(arm0_sp.end, arm0_sp.end.saturating_add(1));
        while self.match_arm_ext_by_span(arm1_sp).is_some() {
            arm1_sp = Span::new(arm1_sp.start, arm1_sp.end.saturating_add(1));
        }
        (arm0_sp, arm1_sp)
    }

    /// Returns all extended `match` arm descriptors.
    #[cfg(test)]
    #[inline]
    pub fn match_arm_exts(&self) -> &[MatchArmExtMeta] {
        &self.match_arm_exts
    }

    /// Appends a `let-else` descriptor and returns its pool index (`StmtView::LetElse(idx)`).
    pub fn push_let_else(&mut self, meta: LetElseMeta) -> u32 {
        let idx = u32::try_from(self.let_elses.len())
            .expect("LetElseMeta cold pool exceeded u32 index space");
        self.let_elses.push(meta);
        idx
    }

    /// Resolves a `let-else` descriptor by `StmtView::LetElse(idx)`.
    #[inline]
    pub fn let_else(&self, idx: u32) -> Option<&LetElseMeta> {
        self.let_elses.get(idx as usize)
    }

    /// Returns a mutable `let-else` descriptor by `StmtView::LetElse(idx)`.
    #[cfg(test)]
    #[inline]
    pub fn let_else_mut(&mut self, idx: u32) -> Option<&mut LetElseMeta> {
        self.let_elses.get_mut(idx as usize)
    }

    /// Returns all `let-else` descriptors.
    #[cfg(test)]
    #[inline]
    pub fn let_elses(&self) -> &[LetElseMeta] {
        &self.let_elses
    }

    /// Registers or updates a `#[path = "..."] mod <name>;` file override and returns its index.
    pub fn register_mod_path(&mut self, meta: ModPathMeta) -> u32 {
        if let Some(pos) = self.mod_paths.iter().position(|m| m.mod_name == meta.mod_name) {
            self.mod_paths[pos] = meta;
            return pos as u32;
        }
        let idx = u32::try_from(self.mod_paths.len())
            .expect("ModPathMeta cold pool exceeded u32 index space");
        self.mod_paths.push(meta);
        idx
    }

    /// Resolves a `#[path = "..."]` override for `mod_name`, if registered.
    #[inline]
    pub fn mod_path_by_name(&self, mod_name: SymbolId) -> Option<&ModPathMeta> {
        self.mod_paths.iter().find(|m| m.mod_name == mod_name)
    }

    /// Returns all `#[path = "..."]` module descriptors.
    #[cfg(test)]
    #[inline]
    pub fn mod_paths(&self) -> &[ModPathMeta] {
        &self.mod_paths
    }

    /// Clears `unused_imports` span tracking for inline imports matching `item`.
    pub fn clear_inline_import_span(&mut self, item: SymbolId) {
        for imp in &mut self.inline_imports {
            if imp.item_name == Some(item) {
                imp.span = Span::default();
            }
        }
    }

    /// Registers or updates an exported `&str` constant value for cross-crate propagation.
    pub fn push_const_str(&mut self, name: SymbolId, value: String) {
        if let Some(pos) = self.str_const_pool.iter().position(|(s, _)| *s == name) {
            self.str_const_pool[pos].1 = value;
        } else {
            self.str_const_pool.push((name, value));
        }
    }

    /// Iterates over all recorded `&str` constant definitions `(qual_name, utf8_value)`.
    #[inline]
    pub fn for_each_str_const(&self, mut f: impl FnMut(SymbolId, &str)) {
        for (sym, val) in &self.str_const_pool {
            f(*sym, val);
        }
    }

    /// Remaps all `fn_idx`-indexed cold metadata tables after pruning functions.
    pub(in crate::core) fn remap_fn_indices(
        &mut self,
        keep: &[bool],
        old_to_new: &[Option<usize>],
    ) {
        retain_vec_by_mask(&mut self.fn_is_unsafe, keep);
        retain_vec_by_mask(&mut self.fn_inline_hints, keep);
        retain_vec_by_mask(&mut self.fn_is_cold, keep);
        retain_vec_by_mask(&mut self.fn_is_intrinsic, keep);
        retain_vec_by_mask(&mut self.fn_test_attrs, keep);
        retain_vec_by_mask(&mut self.fn_lint_attrs, keep);

        let remap_u32 = |old: u32| -> Option<u32> {
            old_to_new
                .get(old as usize)
                .copied()
                .flatten()
                .map(|new_idx| new_idx as u32)
        };
        let remap_opt = |opt: &mut Option<u32>| {
            *opt = (*opt).and_then(remap_u32);
        };

        self.fn_trait_bounds.retain_mut(|fb| {
            let Some(new_idx) = remap_u32(fb.fn_idx) else {
                return false;
            };
            fb.fn_idx = new_idx;
            true
        });
        for am in &mut self.async_machines {
            remap_opt(&mut am.fn_idx);
            remap_opt(&mut am.poll_fn_idx);
        }
        for pm in &mut self.proc_macro_defs {
            remap_opt(&mut pm.fn_idx);
        }
        self.ext.fn_exports.retain_mut(|exp| {
            let Some(new_idx) = remap_u32(exp.fn_idx) else {
                return false;
            };
            exp.fn_idx = new_idx;
            true
        });
    }
}


#[cfg(test)]
#[path = "../tests/cold_meta_tests.rs"]
mod tests;
