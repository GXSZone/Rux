//! Streaming semantic and interface serialization for `AstColdMeta`.
//!
//! Isolated from `cold_meta.rs` as a private child module so `AstColdMeta` keeps
//! its fields encapsulated while avoiding oversized source files.

use crate::core::cold_meta::{
    AssocProjMeta, AssocTypeSpec, AstColdMeta, AsyncMachineMeta, ClosureMeta, ColdEntryUpdate,
    ColdStreamKind, Const64Kind, CrateAttrQuery, DynCallMeta, DynTraitSpec, FnPtrSig,
    FnTraitBoundsMeta, GenericParamKind, GenericParamSpec, ImplTraitBoundsMeta, InlineAsmSpec,
    MatchPatKind, ProcMacroKind, ProcMacroMeta,
    TraitBoundSpec, TraitDefExt, TraitImplExt, TraitMethodSig, TupleMeta, UnionDef, VTableMeta,
    WherePredicateSpec,
};
use crate::core::ext_meta::ExternAbi;
use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
use crate::core::{SymbolId, SymbolInterner, TypeId};

impl AstColdMeta {
    /// Interns a tuple descriptor by its element types and returns its `TypeId::tuple` handle.
    pub fn intern_tuple(&mut self, meta: TupleMeta) -> TypeId {
        if let Some(pos) = self
            .tuples
            .iter()
            .position(|existing| existing.elem_types == meta.elem_types)
        {
            return TypeId::tuple(pos as u32);
        }
        let idx = u32::try_from(self.tuples.len()).expect("Tuple cold pool exceeded u32 index space");
        self.tuples.push(meta);
        TypeId::tuple(idx)
    }

    /// Resolves a tuple descriptor by `TypeId::tuple_idx()`.
    #[inline]
    pub fn tuple_meta(&self, tuple_idx: u32) -> Option<&TupleMeta> {
        self.tuples.get(tuple_idx as usize)
    }

    /// Interns a bare Rust function-pointer signature and returns its `TypeId::fn_ptr` handle.
    #[inline]
    pub fn intern_fn_ptr(&mut self, sig: FnPtrSig) -> TypeId {
        self.intern_fn_ptr_with_abi(sig, ExternAbi::Rust, false)
    }

    /// Interns a function-pointer signature qualified by `(abi, is_variadic)`.
    pub fn intern_fn_ptr_with_abi(
        &mut self,
        sig: FnPtrSig,
        abi: ExternAbi,
        is_variadic: bool,
    ) -> TypeId {
        if let Some(pos) = self.fn_ptrs.iter().enumerate().position(|(idx, existing)| {
            existing.param_types == sig.param_types
                && existing.return_ty == sig.return_ty
                && existing.is_unsafe == sig.is_unsafe
                && existing.hrtb_lifetimes == sig.hrtb_lifetimes
                && self.ext.fn_ptr_abi(idx as u32) == (abi, is_variadic)
        }) {
            return TypeId::fn_ptr(pos as u32);
        }
        let idx = u32::try_from(self.fn_ptrs.len()).expect("FnPtr cold pool exceeded u32 index space");
        self.fn_ptrs.push(sig);
        if abi != ExternAbi::Rust || is_variadic {
            self.ext.set_fn_ptr_abi(idx, abi, is_variadic);
        }
        TypeId::fn_ptr(idx)
    }

    /// Returns `(abi, is_variadic)` for `TypeId::fn_ptr_idx()`, defaulting to `(ExternAbi::Rust, false)`.
    #[inline]
    pub fn fn_ptr_abi(&self, fn_sig_idx: u32) -> (ExternAbi, bool) {
        self.ext.fn_ptr_abi(fn_sig_idx)
    }

    /// Resolves a bare function-pointer signature by `TypeId::fn_ptr_idx()`.
    #[inline]
    pub fn fn_ptr_sig(&self, fn_sig_idx: u32) -> Option<&FnPtrSig> {
        self.fn_ptrs.get(fn_sig_idx as usize)
    }

    /// Appends a closure descriptor and returns `(closure_idx, TypeId::closure_ty(closure_idx))`.
    pub fn push_closure(&mut self, mut meta: ClosureMeta) -> (u32, TypeId) {
        let idx = u32::try_from(self.closures.len())
            .expect("Closure cold pool exceeded u32 index space");
        meta.closure_idx = idx;
        self.closures.push(meta);
        (idx, TypeId::closure_ty(idx))
    }

    /// Resolves a closure descriptor by `closure_idx`.
    #[inline]
    pub fn closure_meta(&self, closure_idx: u32) -> Option<&ClosureMeta> {
        self.closures.get(closure_idx as usize)
    }

    /// Interns a `DynTraitSpec` and returns its `TypeId::dyn_trait(dyn_spec_idx)` handle.
    pub fn intern_dyn_trait(&mut self, spec: DynTraitSpec) -> TypeId {
        if let Some(pos) = self.dyn_traits.iter().position(|existing| {
            existing.trait_name == spec.trait_name
                && existing.trait_args == spec.trait_args
                && existing.assoc_bindings.len() == spec.assoc_bindings.len()
                && existing
                    .assoc_bindings
                    .iter()
                    .zip(spec.assoc_bindings.iter())
                    .all(|(a, b)| a.name == b.name && a.ty == b.ty)
                && existing.auto_bounds == spec.auto_bounds
                && existing.lifetime_bound == spec.lifetime_bound
        }) {
            return TypeId::dyn_trait(pos as u32);
        }
        let idx = u32::try_from(self.dyn_traits.len())
            .expect("DynTrait cold pool exceeded u32 index space");
        self.dyn_traits.push(spec);
        TypeId::dyn_trait(idx)
    }

    /// Interns a vtable specification for `(concrete_ty, dyn_ty)` and returns its `vtable_spec_idx`.
    pub fn intern_vtable_spec(&mut self, meta: VTableMeta) -> u32 {
        if let Some(pos) = self.vtable_specs.iter().position(|existing| {
            existing.concrete_ty == meta.concrete_ty
                && existing.dyn_ty == meta.dyn_ty
                && existing.trait_name == meta.trait_name
        }) {
            return pos as u32;
        }
        let idx = u32::try_from(self.vtable_specs.len())
            .expect("VTableSpec cold pool exceeded u32 index space");
        self.vtable_specs.push(meta);
        idx
    }

    /// Appends a dynamic call-site metadata entry and returns its `dyn_call_idx`.
    pub fn push_dyn_call(&mut self, meta: DynCallMeta) -> u32 {
        let idx = u32::try_from(self.dyn_calls.len())
            .expect("DynCall cold pool exceeded u32 index space");
        self.dyn_calls.push(meta);
        idx
    }

    /// Appends an async state-machine descriptor and returns `(machine_idx, TypeId::future_sm(machine_idx))`.
    pub fn push_async_machine(&mut self, mut meta: AsyncMachineMeta) -> (u32, TypeId) {
        let idx = u32::try_from(self.async_machines.len())
            .expect("AsyncMachine cold pool exceeded u32 index space");
        meta.machine_idx = idx;
        self.async_machines.push(meta);
        (idx, TypeId::future_sm(idx))
    }

    /// Resolves an async state-machine descriptor by `machine_idx`.
    #[inline]
    pub fn async_machine_meta(&self, machine_idx: u32) -> Option<&AsyncMachineMeta> {
        self.async_machines.get(machine_idx as usize)
    }

    /// Registers or updates a procedural macro descriptor, deduplicating by `(kind, macro_name)`.
    pub fn push_proc_macro(&mut self, meta: ProcMacroMeta) -> u32 {
        if let Some(pos) = self
            .proc_macro_defs
            .iter()
            .position(|existing| existing.kind == meta.kind && existing.macro_name == meta.macro_name)
        {
            self.proc_macro_defs[pos] = meta;
            return pos as u32;
        }
        let idx = u32::try_from(self.proc_macro_defs.len())
            .expect("ProcMacro cold pool exceeded u32 index space");
        self.proc_macro_defs.push(meta);
        idx
    }

    /// Finds a registered procedural macro descriptor by `(kind, macro_name)`.
    #[inline]
    pub fn find_proc_macro(&self, kind: ProcMacroKind, name: SymbolId) -> Option<&ProcMacroMeta> {
        self.proc_macro_defs
            .iter()
            .find(|m| m.kind == kind && m.macro_name == name)
    }

    /// Encodes a cold metadata or interface stream within `crate::core`.
    pub(in crate::core) fn append_stream(&self, kind: ColdStreamKind<'_>, out: &mut Vec<u8>) {
        match kind {
            ColdStreamKind::Semantic => self.append_semantic_stream(out),
            ColdStreamKind::UnionInterface(symbols) => {
                self.append_union_interface_stream(symbols, out);
            }
            ColdStreamKind::CrateTraitInterface(symbols) => {
                self.append_crate_trait_interface_stream(symbols, out);
            }
            ColdStreamKind::Repr(repr) => Self::append_repr_bytes(out, repr),
        }
    }
    fn append_union_interface_item(
        symbols: &SymbolInterner,
        out: &mut Vec<u8>,
        udef: &UnionDef,
    ) {
        Self::push_bytes(out, symbols.resolve(udef.name).as_bytes());
        Self::push_u32(out, udef.size_bytes);
        Self::push_u32(out, udef.align_bytes);
        Self::append_repr_bytes(out, udef.repr);
        Self::push_u32(out, udef.fields.len() as u32);
        for field in &udef.fields {
            Self::push_bytes(out, symbols.resolve(field.name).as_bytes());
            Self::push_u32(out, field.ty.0);
            Self::push_u32(out, field.offset_bytes);
        }
    }

    fn append_union_interface_stream(&self, symbols: &SymbolInterner, out: &mut Vec<u8>) {
        self.unions
            .iter()
            .for_each(|udef| Self::append_union_interface_item(symbols, out, udef));
    }

    fn append_crate_features(&self, out: &mut Vec<u8>) {
        Self::push_u32(out, self.features.len() as u32);
        self.features
            .iter()
            .for_each(|feat| Self::push_bytes(out, feat.as_bytes()));
    }

    fn append_lang_items_named(&self, symbols: &SymbolInterner, out: &mut Vec<u8>) {
        let mut sorted_lang: Vec<(u8, SymbolId)> = self
            .lang_items
            .iter()
            .map(|(item, &sym)| (item.as_u8(), sym))
            .collect();
        sorted_lang.sort_unstable_by_key(|&(tag, sym)| (tag, sym.0));
        Self::push_u32(out, sorted_lang.len() as u32);
        for (tag, sym) in sorted_lang {
            out.push(tag);
            Self::push_bytes(out, symbols.resolve(sym).as_bytes());
        }
    }

    fn append_crate_interface_stream(
        &self,
        symbols: &SymbolInterner,
        out: &mut Vec<u8>,
    ) {
        out.push(u8::from(self.query_crate_attr(CrateAttrQuery::NoStd)));
        out.push(u8::from(self.query_crate_attr(CrateAttrQuery::NoMain)));
        self.append_crate_features(out);
        self.append_lang_items_named(symbols, out);
    }

    fn repr_kind_tag(kind: ReprKind) -> u8 {
        match kind {
            ReprKind::Rust => 0,
            ReprKind::C => 1,
            ReprKind::Transparent => 2,
        }
    }

    fn repr_int_tag(int_repr: Option<ReprInt>) -> u8 {
        match int_repr {
            None => 0,
            Some(ReprInt::U8) => 1,
            Some(ReprInt::I8) => 2,
            Some(ReprInt::U16) => 3,
            Some(ReprInt::I16) => 4,
            Some(ReprInt::U32) => 5,
            Some(ReprInt::I32) => 6,
            Some(ReprInt::U64) => 7,
            Some(ReprInt::I64) => 8,
            Some(ReprInt::Usize) => 9,
            Some(ReprInt::Isize) => 10,
        }
    }

    fn append_repr_bytes(out: &mut Vec<u8>, repr: ReprSpec) {
        out.push(Self::repr_kind_tag(repr.kind));
        Self::push_opt_u32(out, repr.packed);
        Self::push_opt_u32(out, repr.align);
        out.push(Self::repr_int_tag(repr.int_repr));
    }

    fn append_inline_asm_bytes(out: &mut Vec<u8>, spec: &InlineAsmSpec) {
        Self::push_bytes(out, spec.template.as_bytes());
        out.extend_from_slice(&[
            u8::from(spec.options.nomem),
            u8::from(spec.options.nostack),
            u8::from(spec.options.preserves_flags),
            u8::from(spec.options.readonly),
            u8::from(spec.options.pure),
        ]);
        Self::push_u32(out, spec.operands.len() as u32);
        for op in &spec.operands {
            out.push(op.dir.as_u8());
            if let Some(reg) = &op.fixed_reg {
                out.push(1);
                Self::push_bytes(out, reg.as_bytes());
            } else {
                out.push(0);
            }
            Self::push_u32(out, op.expr.0);
            Self::push_opt_u32(out, op.out_target.map(|s| s.0));
        }
    }

    fn append_u64_pool(out: &mut Vec<u8>, vals: &[u64]) {
        Self::push_u32(out, vals.len() as u32);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn append_repr_pool(out: &mut Vec<u8>, reprs: &[ReprSpec]) {
        Self::push_u32(out, reprs.len() as u32);
        for &repr in reprs {
            Self::append_repr_bytes(out, repr);
        }
    }

    fn append_union_bytes(out: &mut Vec<u8>, u: &UnionDef) {
        Self::push_u32(out, u.name.0);
        Self::push_u32(out, u.size_bytes);
        Self::push_u32(out, u.align_bytes);
        Self::append_repr_bytes(out, u.repr);
        Self::push_u32(out, u.fields.len() as u32);
        for f in &u.fields {
            Self::push_u32(out, f.name.0);
            Self::push_u32(out, f.ty.0);
            Self::push_u32(out, f.offset_bytes);
        }
    }

    #[inline]
    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
        Self::push_u32(out, bytes.len() as u32);
        out.extend_from_slice(bytes);
    }

    #[inline]
    fn push_opt_u32(out: &mut Vec<u8>, opt: Option<u32>) {
        match opt {
            Some(v) => {
                out.push(1);
                Self::push_u32(out, v);
            }
            None => out.push(0),
        }
    }

    fn push_u32_iter(out: &mut Vec<u8>, len: usize, vals: impl Iterator<Item = u32>) {
        Self::push_u32(out, len as u32);
        for v in vals {
            Self::push_u32(out, v);
        }
    }

    fn append_trait_bound_item(out: &mut Vec<u8>, b: &TraitBoundSpec) {
        Self::push_u32(out, b.trait_name.0);
        out.push(u8::from(b.is_negative) | (u8::from(b.is_maybe) << 1));
        Self::push_u32_iter(out, b.type_args.len(), b.type_args.iter().map(|t| t.0));
        Self::push_u32(out, b.assoc_bindings.len() as u32);
        for ab in &b.assoc_bindings {
            Self::push_u32(out, ab.name.0);
            Self::push_u32(out, ab.ty.0);
        }
        Self::push_u32_iter(
            out,
            b.higher_ranked_lifetimes.len(),
            b.higher_ranked_lifetimes.iter().map(|s| s.0),
        );
    }

    fn append_trait_bounds(out: &mut Vec<u8>, bounds: &[TraitBoundSpec]) {
        Self::push_u32(out, bounds.len() as u32);
        bounds
            .iter()
            .for_each(|b| Self::append_trait_bound_item(out, b));
    }

    fn append_generic_param_item(out: &mut Vec<u8>, p: &GenericParamSpec) {
        Self::push_u32(out, p.name.0);
        out.push(
            u8::from(matches!(p.kind, GenericParamKind::Lifetime))
                | (u8::from(p.is_maybe_unsized) << 1),
        );
        Self::push_u32(out, p.default_ty.map_or(u32::MAX, |t| t.0));
        Self::append_trait_bounds(out, &p.bounds);
    }

    fn append_generic_params(out: &mut Vec<u8>, params: &[GenericParamSpec]) {
        Self::push_u32(out, params.len() as u32);
        params
            .iter()
            .for_each(|p| Self::append_generic_param_item(out, p));
    }

    fn append_where_pred_item(out: &mut Vec<u8>, wp: &WherePredicateSpec) {
        Self::push_u32(out, wp.target_ty.0);
        Self::push_u32(out, wp.target_name.0);
        Self::append_trait_bounds(out, &wp.bounds);
        Self::push_u32_iter(
            out,
            wp.lifetime_bounds.len(),
            wp.lifetime_bounds.iter().map(|s| s.0),
        );
        Self::push_u32_iter(
            out,
            wp.hrtb_lifetimes.len(),
            wp.hrtb_lifetimes.iter().map(|s| s.0),
        );
    }

    fn append_where_preds(out: &mut Vec<u8>, preds: &[WherePredicateSpec]) {
        Self::push_u32(out, preds.len() as u32);
        preds
            .iter()
            .for_each(|wp| Self::append_where_pred_item(out, wp));
    }

    fn append_assoc_type_item(out: &mut Vec<u8>, a: &AssocTypeSpec) {
        Self::push_u32(out, a.name.0);
        Self::push_u32(out, a.default_ty.map_or(u32::MAX, |t| t.0));
        Self::push_u32(out, a.assigned_ty.map_or(u32::MAX, |t| t.0));
        Self::append_generic_params(out, &a.generic_params);
        Self::append_trait_bounds(out, &a.bounds);
        Self::append_where_preds(out, &a.where_clauses);
    }

    fn append_assoc_types(out: &mut Vec<u8>, assocs: &[AssocTypeSpec]) {
        Self::push_u32(out, assocs.len() as u32);
        assocs
            .iter()
            .for_each(|a| Self::append_assoc_type_item(out, a));
    }

    fn append_tuple_item(out: &mut Vec<u8>, t: &TupleMeta) {
        Self::push_u32_iter(out, t.elem_types.len(), t.elem_types.iter().map(|e| e.0));
        Self::push_u32_iter(out, t.elem_offsets.len(), t.elem_offsets.iter().copied());
        Self::push_u32(out, t.size_bytes);
        Self::push_u32(out, t.align_bytes);
        out.push(u8::from(t.is_copy));
    }

    fn append_tuple_bytes(out: &mut Vec<u8>, tuples: &[TupleMeta]) {
        Self::push_u32(out, tuples.len() as u32);
        tuples
            .iter()
            .for_each(|t| Self::append_tuple_item(out, t));
    }

    fn append_fn_ptr_item(out: &mut Vec<u8>, s: &FnPtrSig) {
        Self::push_u32_iter(out, s.param_types.len(), s.param_types.iter().map(|p| p.0));
        Self::push_u32(out, s.return_ty.0);
        out.push(u8::from(s.is_unsafe));
        Self::push_u32_iter(
            out,
            s.hrtb_lifetimes.len(),
            s.hrtb_lifetimes.iter().map(|l| l.0),
        );
    }

    fn append_fn_ptr_bytes(out: &mut Vec<u8>, sigs: &[FnPtrSig]) {
        Self::push_u32(out, sigs.len() as u32);
        sigs.iter()
            .for_each(|s| Self::append_fn_ptr_item(out, s));
    }

    fn append_closure_captures(out: &mut Vec<u8>, c: &ClosureMeta) {
        Self::push_u32(out, c.captures.len() as u32);
        for cap in &c.captures {
            Self::push_u32(out, cap.name.0);
            Self::push_u32(out, cap.ty.0);
            out.push(cap.mode as u8);
            Self::push_u32(out, cap.field_idx);
        }
    }

    fn append_closure_names(out: &mut Vec<u8>, c: &ClosureMeta) {
        Self::push_u32(out, c.call_fn_name.0);
        Self::push_u32(out, c.call_mut_fn_name.0);
        Self::push_u32(out, c.call_once_fn_name.0);
        Self::push_u32(out, c.fn_ptr_adapter_name.0);
    }

    fn append_closure_bytes(out: &mut Vec<u8>, closures: &[ClosureMeta]) {
        Self::push_u32(out, closures.len() as u32);
        for c in closures {
            Self::push_u32(out, c.closure_idx);
            Self::push_opt_u32(
                out,
                c.env_struct_idx.and_then(|v| u32::try_from(v).ok()),
            );
            Self::push_u32(out, c.env_struct_name.0);
            out.push(c.fn_kind as u8);
            out.push(u8::from(c.is_move) | (u8::from(c.is_copy) << 1));
            Self::push_u32_iter(out, c.param_names.len(), c.param_names.iter().map(|s| s.0));
            Self::push_u32_iter(out, c.param_types.len(), c.param_types.iter().map(|t| t.0));
            Self::push_u32(out, c.return_ty.0);
            Self::append_closure_captures(out, c);
            Self::append_closure_names(out, c);
        }
    }

    fn append_trait_method_bytes(out: &mut Vec<u8>, m: &TraitMethodSig) {
        Self::push_u32(out, m.name.0);
        Self::push_u32(out, m.return_ty.0);
        out.push(u8::from(m.takes_self_value) | (u8::from(m.is_unsafe) << 1));
        Self::append_generic_params(out, &m.generic_params);
        for ty in &m.param_types {
            Self::push_u32(out, ty.0);
        }
        Self::append_where_preds(out, &m.where_clauses);
    }

    fn append_trait_exts_bytes(out: &mut Vec<u8>, traits: &[TraitDefExt]) {
        Self::push_u32(out, traits.len() as u32);
        for t in traits {
            Self::push_u32(out, t.trait_idx);
            Self::push_u32(out, t.name.0);
            out.push(u8::from(t.is_unsafe) | (u8::from(t.is_auto) << 1));
            Self::append_generic_params(out, &t.generic_params);
            Self::append_trait_bounds(out, &t.super_traits);
            Self::append_where_preds(out, &t.where_clauses);
            Self::append_assoc_types(out, &t.assoc_types);
            Self::push_u32(out, t.methods.len() as u32);
            t.methods
                .iter()
                .for_each(|m| Self::append_trait_method_bytes(out, m));
        }
    }

    fn append_trait_impl_exts_bytes(out: &mut Vec<u8>, impls: &[TraitImplExt]) {
        Self::push_u32(out, impls.len() as u32);
        for imp in impls {
            Self::push_u32(out, imp.impl_idx);
            Self::push_u32(out, imp.trait_name.0);
            Self::push_u32(out, imp.target_ty.0);
            Self::push_u32(out, imp.target_name.0);
            out.push(u8::from(imp.is_negative) | (u8::from(imp.is_unsafe) << 1));
            Self::append_generic_params(out, &imp.generic_params);
            Self::append_where_preds(out, &imp.where_clauses);
            Self::append_assoc_types(out, &imp.assoc_types);
        }
    }

    fn append_fn_trait_bounds_bytes(out: &mut Vec<u8>, bounds: &[FnTraitBoundsMeta]) {
        Self::push_u32(out, bounds.len() as u32);
        for fb in bounds {
            Self::push_u32(out, fb.fn_idx);
            Self::append_generic_params(out, &fb.generic_params);
            Self::append_where_preds(out, &fb.where_clauses);
        }
    }

    fn append_impl_trait_bounds_bytes(out: &mut Vec<u8>, bounds: &[ImplTraitBoundsMeta]) {
        Self::push_u32(out, bounds.len() as u32);
        for ib in bounds {
            out.push(u8::from(ib.is_return_position));
            Self::append_trait_bounds(out, &ib.bounds);
        }
    }

    fn append_trait_interface_stream(&self, out: &mut Vec<u8>) {
        if !self.has_trait_cold_meta() {
            return;
        }
        out.push(b'X');
        Self::append_trait_exts_bytes(out, &self.trait_exts);
        Self::append_trait_impl_exts_bytes(out, &self.trait_impl_exts);
        Self::append_fn_trait_bounds_bytes(out, &self.fn_trait_bounds);
        Self::append_impl_trait_bounds_bytes(out, &self.impl_trait_bounds);
    }

    fn append_crate_trait_interface_stream(&self, symbols: &SymbolInterner, out: &mut Vec<u8>) {
        self.append_crate_interface_stream(symbols, out);
        self.append_trait_interface_stream(out);
    }

    #[inline]
    fn has_trait_cold_meta(&self) -> bool {
        !self.trait_exts.is_empty()
            || !self.trait_impl_exts.is_empty()
            || !self.assoc_projs.is_empty()
            || !self.fn_trait_bounds.is_empty()
            || !self.impl_trait_bounds.is_empty()
    }

    #[inline]
    fn has_b2_cold_meta(&self) -> bool {
        !self.tuples.is_empty() || !self.fn_ptrs.is_empty() || !self.closures.is_empty()
    }

    #[inline]
    fn has_b3_cold_meta(&self) -> bool {
        !self.dyn_traits.is_empty() || !self.vtable_specs.is_empty() || !self.dyn_calls.is_empty()
    }

    #[inline]
    fn has_b4_cold_meta(&self) -> bool {
        !self.async_machines.is_empty()
    }

    #[inline]
    fn has_b5_cold_meta(&self) -> bool {
        !self.proc_macro_defs.is_empty()
    }

    #[inline]
    fn has_d4_cold_meta(&self) -> bool {
        !self.match_arm_exts.is_empty()
            || !self.let_elses.is_empty()
            || !self.mod_paths.is_empty()
    }

    fn push_bools(out: &mut Vec<u8>, flags: &[bool]) {
        Self::push_u32(out, flags.len() as u32);
        for &f in flags {
            out.push(u8::from(f));
        }
    }

    fn has_any_cold_meta(&self) -> bool {
        !(self.float_consts.is_empty()
            && self.attr_blobs.is_empty()
            && self.cold_spans.is_empty()
            && self.struct_reprs.is_empty()
            && self.enum_reprs.is_empty()
            && self.unions.is_empty()
            && self.fn_is_unsafe.is_empty()
            && self.inline_asms.is_empty()
            && self.crate_flags == 0
            && self.features.is_empty()
            && self.lang_items.is_empty()
            && self.fn_inline_hints.is_empty()
            && self.fn_is_cold.is_empty()
            && self.fn_is_intrinsic.is_empty()
            && !self.has_trait_cold_meta()
            && !self.has_b2_cold_meta()
            && !self.has_b3_cold_meta()
            && !self.has_b4_cold_meta()
            && !self.has_b5_cold_meta()
            && !self.has_d4_cold_meta()
            && self.ext.is_empty())
    }

    fn append_lang_items_bytes(&self, out: &mut Vec<u8>) {
        let mut sorted_lang: Vec<(u8, u32)> = self
            .lang_items
            .iter()
            .map(|(i, s)| (i.as_u8(), s.0))
            .collect();
        sorted_lang.sort_unstable();
        Self::push_u32(out, sorted_lang.len() as u32);
        for (tag, sym_id) in sorted_lang {
            out.push(tag);
            Self::push_u32(out, sym_id);
        }
    }

    fn append_assoc_projs_bytes(out: &mut Vec<u8>, projs: &[AssocProjMeta]) {
        Self::push_u32(out, projs.len() as u32);
        for ap in projs {
            Self::push_u32(out, ap.self_ty.0);
            Self::push_u32(out, ap.trait_name.map_or(u32::MAX, |s| s.0));
            Self::push_u32(out, ap.assoc_name.0);
            Self::push_u32(out, ap.resolved_ty.map_or(u32::MAX, |t| t.0));
        }
    }

    fn append_b2_stream(&self, out: &mut Vec<u8>) {
        if !self.has_b2_cold_meta() {
            return;
        }
        out.push(b'2');
        Self::append_tuple_bytes(out, &self.tuples);
        Self::append_fn_ptr_bytes(out, &self.fn_ptrs);
        Self::append_closure_bytes(out, &self.closures);
    }

    fn append_b3_stream(&self, out: &mut Vec<u8>) {
        if !self.has_b3_cold_meta() {
            return;
        }
        out.push(b'3');
        Self::push_u32(out, self.dyn_traits.len() as u32);
        for dt in &self.dyn_traits {
            Self::push_u32(out, dt.trait_name.0);
            Self::push_u32_iter(out, dt.trait_args.len(), dt.trait_args.iter().map(|t| t.0));
            Self::push_u32(out, dt.assoc_bindings.len() as u32);
            for ab in &dt.assoc_bindings {
                Self::push_u32(out, ab.name.0);
                Self::push_u32(out, ab.ty.0);
            }
            Self::push_u32_iter(out, dt.auto_bounds.len(), dt.auto_bounds.iter().map(|s| s.0));
            Self::push_opt_u32(out, dt.lifetime_bound.map(|s| s.0));
        }
        Self::push_u32(out, self.vtable_specs.len() as u32);
        for vt in &self.vtable_specs {
            Self::push_bytes(out, vt.symbol_name.as_bytes());
            Self::push_u32(out, vt.concrete_ty.0);
            Self::push_u32(out, vt.dyn_ty.0);
            Self::push_u32(out, vt.trait_name.0);
            Self::push_opt_u32(out, vt.drop_fn_name.map(|s| s.0));
            Self::push_u32_iter(
                out,
                vt.method_fn_names.len(),
                vt.method_fn_names.iter().map(|s| s.0),
            );
            Self::push_u32(out, vt.concrete_size);
            Self::push_u32(out, vt.concrete_align);
        }
        Self::push_u32(out, self.dyn_calls.len() as u32);
        for dc in &self.dyn_calls {
            Self::push_u32(out, dc.dyn_ty.0);
            Self::push_u32(out, dc.trait_name.0);
            Self::push_u32(out, dc.method_name.0);
            Self::push_u32(out, dc.method_slot as u32);
            out.push(dc.receiver_borrow as u8);
            Self::push_u32_iter(out, dc.param_types.len(), dc.param_types.iter().map(|t| t.0));
            Self::push_u32(out, dc.return_ty.0);
        }
    }

    fn append_b4_stream(&self, out: &mut Vec<u8>) {
        if !self.has_b4_cold_meta() {
            return;
        }
        out.push(b'4');
        Self::push_u32(out, self.async_machines.len() as u32);
        for am in &self.async_machines {
            Self::push_u32(out, am.machine_idx);
            Self::push_opt_u32(out, am.fn_idx);
            Self::push_opt_u32(
                out,
                am.state_struct_idx.and_then(|v| u32::try_from(v).ok()),
            );
            Self::push_u32(out, am.state_struct_name.0);
            Self::push_u32(out, am.poll_fn_name.0);
            Self::push_opt_u32(out, am.poll_fn_idx);
            Self::push_u32(out, am.output_ty.0);
            Self::push_u32(out, am.suspend_count as u32);
            out.push(u8::from(am.is_move) | (u8::from(am.is_send) << 1));
            Self::push_u32(out, am.suspend_vars.len() as u32);
            for sv in &am.suspend_vars {
                Self::push_u32(out, sv.name.0);
                Self::push_u32(out, sv.ty.0);
                Self::push_u32(out, sv.def_stage as u32);
                Self::push_u32(out, sv.last_use_stage as u32);
                Self::push_u32(out, sv.slot_offset);
                Self::push_u32(out, sv.field_idx);
            }
        }
    }

    /// Appends canonical cold metadata bytes into a semantic hash stream.
    fn append_semantic_stream(&self, out: &mut Vec<u8>) {
        if !self.has_any_cold_meta() {
            return;
        }
        out.push(b'M');
        Self::append_u64_pool(out, &self.float_consts);
        Self::append_u64_pool(out, &self.attr_blobs);
        Self::push_u32_iter(out, self.cold_spans.len(), self.cold_spans.iter().copied());
        Self::append_repr_pool(out, &self.struct_reprs);
        Self::append_repr_pool(out, &self.enum_reprs);
        Self::push_u32(out, self.unions.len() as u32);
        self.unions.iter().for_each(|u| Self::append_union_bytes(out, u));
        Self::push_bools(out, &self.fn_is_unsafe);
        Self::push_u32(out, self.inline_asms.len() as u32);
        self.inline_asms
            .iter()
            .for_each(|s| Self::append_inline_asm_bytes(out, s));
        out.push(u8::from(self.query_crate_attr(CrateAttrQuery::NoStd)));
        out.push(u8::from(self.query_crate_attr(CrateAttrQuery::NoMain)));
        Self::push_u32(out, self.features.len() as u32);
        self.features
            .iter()
            .for_each(|f| Self::push_bytes(out, f.as_bytes()));
        self.append_lang_items_bytes(out);
        Self::push_u32(out, self.fn_inline_hints.len() as u32);
        self.fn_inline_hints
            .iter()
            .for_each(|h| out.push(h.as_u8()));
        Self::push_bools(out, &self.fn_is_cold);
        Self::push_bools(out, &self.fn_is_intrinsic);
        if self.has_trait_cold_meta() {
            self.append_trait_interface_stream(out);
            Self::append_assoc_projs_bytes(out, &self.assoc_projs);
        }
        self.append_b2_stream(out);
        self.append_b3_stream(out);
        self.append_b4_stream(out);
        self.append_b5_stream(out);
        self.append_d4_stream(out);
        self.ext.append_semantic_bytes(out);
    }

    fn append_match_pat_bytes(out: &mut Vec<u8>, pat: &MatchPatKind) {
        match pat {
            MatchPatKind::Wildcard => out.push(0),
            MatchPatKind::Binding(sym) => {
                out.push(1);
                Self::push_u32(out, sym.0);
            }
            MatchPatKind::IntLit(v) => {
                out.push(2);
                out.extend_from_slice(&v.to_le_bytes());
            }
            MatchPatKind::CharLit(ch) => {
                out.push(3);
                Self::push_u32(out, *ch);
            }
            MatchPatKind::BoolLit(b) => {
                out.push(4);
                out.push(u8::from(*b));
            }
            MatchPatKind::StrLit(sym) => {
                out.push(9);
                Self::push_u32(out, sym.0);
            }
            MatchPatKind::Range { start, end, inclusive } => {
                out.push(5);
                out.extend_from_slice(&start.to_le_bytes());
                out.extend_from_slice(&end.to_le_bytes());
                out.push(u8::from(*inclusive));
            }
            MatchPatKind::Or(items) => {
                out.push(6);
                Self::push_u32(out, items.len() as u32);
                items.iter().for_each(|p| Self::append_match_pat_bytes(out, p));
            }
            MatchPatKind::Tuple(items) => {
                out.push(7);
                Self::push_u32(out, items.len() as u32);
                items.iter().for_each(|p| Self::append_match_pat_bytes(out, p));
            }
            MatchPatKind::Variant { enum_name, variant_name, subpats } => {
                out.push(8);
                Self::push_u32(out, enum_name.0);
                Self::push_u32(out, variant_name.0);
                Self::push_u32(out, subpats.len() as u32);
                subpats.iter().for_each(|p| Self::append_match_pat_bytes(out, p));
            }
        }
    }

    fn append_d4_stream(&self, out: &mut Vec<u8>) {
        if !self.has_d4_cold_meta() {
            return;
        }
        out.push(b'D');
        Self::push_u32(out, self.match_arm_exts.len() as u32);
        for arm in &self.match_arm_exts {
            Self::push_opt_u32(out, arm.guard.map(|g| g.0));
            Self::append_match_pat_bytes(out, &arm.pat);
        }
        Self::push_u32(out, self.let_elses.len() as u32);
        for le in &self.let_elses {
            Self::append_match_pat_bytes(out, &le.pat);
            Self::push_u32(out, le.init.0);
            Self::push_u32(out, le.else_start);
            Self::push_u32(out, le.else_len);
        }
        Self::push_u32(out, self.mod_paths.len() as u32);
        for mp in &self.mod_paths {
            Self::push_u32(out, mp.mod_name.0);
            Self::push_bytes(out, mp.file_path.as_bytes());
        }
    }

    fn append_b5_stream(&self, out: &mut Vec<u8>) {
        if !self.has_b5_cold_meta() {
            return;
        }
        out.push(b'5');
        Self::push_u32(out, self.proc_macro_defs.len() as u32);
        for pm in &self.proc_macro_defs {
            out.push(pm.kind as u8);
            Self::push_u32(out, pm.macro_name.0);
            Self::push_u32(out, pm.fn_name.0);
            Self::push_opt_u32(out, pm.fn_idx);
            Self::push_u32_iter(
                out,
                pm.helper_attrs.len(),
                pm.helper_attrs.iter().map(|s| s.0),
            );
        }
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

    /// Returns total allocated heap capacity in bytes across all cold metadata vectors.
    #[inline]
    #[cfg(test)]
    pub(in crate::core) fn heap_bytes(&self) -> usize {
        use crate::core::cold_meta::{
            InlineHint, LangItem, LetElseMeta, MatchArmExtMeta, ModPathMeta,
        };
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
            + self.match_arm_exts.capacity() * std::mem::size_of::<MatchArmExtMeta>()
            + self.let_elses.capacity() * std::mem::size_of::<LetElseMeta>()
            + self.mod_paths.capacity() * std::mem::size_of::<ModPathMeta>()
            + self.ext.heap_bytes()
    }

    /// Releases all cold backing allocations and returns the reclaimed byte count.
    #[cfg(test)]
    pub(in crate::core) fn reclaim(&mut self) -> usize {
        let before = self.heap_bytes();
        *self = Self::new();
        before.saturating_sub(self.heap_bytes())
    }
}
