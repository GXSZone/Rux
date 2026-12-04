//! Cross-crate AST type and symbol remapper for monomorphization.

use super::registry::{format_canonical_type, qual_name, up_sym, ExternCrateRegistry, UpstreamCrateUnit};
use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, ColdReprTarget, DynTraitSpec, FnPtrSig, ImplTraitBoundsMeta,
    TraitBoundSpec, TupleMeta, UnionDef,
};
use crate::core::pod_ast::{AstTable, EnumDef, EnumVariantDef, StructDef};
use crate::core::{ExprId, StructFieldDef, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

pub(super) struct MonoAstRemapper<'a> {
    pub(super) crate_name: &'a str,
    pub(super) unit: &'a UpstreamCrateUnit,
    pub(super) dst: &'a mut AstTable,
    pub(super) generic_subst: TypeId,
    sym_map: HashMap<SymbolId, SymbolId>,
    struct_map: HashMap<usize, usize>,
    enum_map: HashMap<usize, usize>,
    union_map: HashMap<usize, usize>,
    pub(super) const64_map: HashMap<(u8, u32), u32>,
    pub(super) asm_map: HashMap<u32, u32>,
    pub(super) expr_map: HashMap<ExprId, ExprId>,
    pub(super) pending_calls: Vec<(String, String, Vec<TypeId>)>,
    pub(super) callee_rewrites: &'a HashMap<(String, Vec<TypeId>), SymbolId>,
    pub(super) import_aliases: &'a HashMap<String, String>,
    pub(super) registry: &'a ExternCrateRegistry,
}

impl<'a> MonoAstRemapper<'a> {
    pub(super) fn new(
        crate_name: &'a str,
        unit: &'a UpstreamCrateUnit,
        dst: &'a mut AstTable,
        generic_subst: TypeId,
        callee_rewrites: &'a HashMap<(String, Vec<TypeId>), SymbolId>,
        import_aliases: &'a HashMap<String, String>,
        registry: &'a ExternCrateRegistry,
    ) -> Self {
        Self {
            crate_name,
            unit,
            dst,
            generic_subst,
            sym_map: HashMap::new(),
            struct_map: HashMap::new(),
            enum_map: HashMap::new(),
            union_map: HashMap::new(),
            const64_map: HashMap::new(),
            asm_map: HashMap::new(),
            expr_map: HashMap::new(),
            pending_calls: Vec::new(),
            callee_rewrites,
            import_aliases,
            registry,
        }
    }

    pub(super) fn remap_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        if let Some(&m) = self.sym_map.get(&sym) {
            return m;
        }
        let s = up_sym(&self.unit.blob, sym);
        let mapped = if s.is_empty() {
            SymbolId::NONE
        } else {
            self.dst.symbols.intern(s)
        };
        self.sym_map.insert(sym, mapped);
        mapped
    }

    pub(super) fn remap_qual_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        let raw = up_sym(&self.unit.blob, sym);
        if raw.is_empty() {
            return SymbolId::NONE;
        }
        self.dst.symbols.intern(&qual_name(self.crate_name, raw))
    }

    pub(super) fn specialized_struct_qsym(&mut self, up_idx: usize, sym: SymbolId) -> SymbolId {
        let raw = up_sym(&self.unit.blob, sym);
        if raw.is_empty() {
            return SymbolId::NONE;
        }
        let base = qual_name(self.crate_name, raw);
        let has_generic = self.generic_subst != TypeId::UNKNOWN
            && self
                .unit
                .blob
                .structs
                .get(up_idx)
                .is_some_and(|st| st.fields.iter().any(|f| f.ty == TypeId::GENERIC_T));
        if has_generic {
            let tag = format_canonical_type(self.dst, self.generic_subst, 0);
            self.dst.symbols.intern(&format!("{}__M_{}", base, tag))
        } else {
            self.dst.symbols.intern(&base)
        }
    }

    pub(super) fn ensure_struct_remapped(&mut self, up_idx: usize) -> usize {
        if let Some(&mapped) = self.struct_map.get(&up_idx) {
            return mapped;
        }
        let Some(st) = self.unit.blob.structs.get(up_idx).cloned() else {
            return up_idx;
        };
        let qsym = self.specialized_struct_qsym(up_idx, st.name);
        if let Some(pos) = self.dst.structs.iter().position(|d| d.name == qsym) {
            self.struct_map.insert(up_idx, pos);
            return pos;
        }
        let pos = self.dst.structs.len();
        self.struct_map.insert(up_idx, pos);
        self.dst.structs.push(StructDef {
            name: qsym,
            name_span: st.name_span,
            fields: Vec::new(),
            size_bytes: st.size_bytes,
            align_bytes: st.align_bytes,
            total_slots: st.total_slots,
            is_copy: st.is_copy,
            span: st.span,
        });
        let fields = st
            .fields
            .iter()
            .map(|f| StructFieldDef {
                name: self.remap_sym(f.name),
                ty: self.remap_type(f.ty, 0),
                offset_bytes: f.offset_bytes,
                slot_index: f.slot_index,
                span: f.span,
            })
            .collect();
        self.dst.structs[pos].fields = fields;
        let has_drop = self
            .unit
            .blob
            .struct_has_drop
            .get(up_idx)
            .copied()
            .unwrap_or(false);
        self.dst.set_struct_has_drop(pos, has_drop);
        if let Some(borrows) = self.unit.blob.struct_field_borrows.get(up_idx).cloned() {
            self.dst.set_struct_field_borrows(pos, borrows);
        }
        let repr = self.unit.cold.repr(ColdReprTarget::Struct(up_idx));
        self.dst.cold.set_repr(ColdReprTarget::Struct(pos), repr);
        pos
    }

    fn ensure_enum_remapped(&mut self, up_idx: usize) -> usize {
        if let Some(&mapped) = self.enum_map.get(&up_idx) {
            return mapped;
        }
        let Some(en) = self.unit.blob.enums.get(up_idx).cloned() else {
            return up_idx;
        };
        let qsym = self.remap_qual_sym(en.name);
        if let Some(pos) = self.dst.enums.iter().position(|d| d.name == qsym) {
            self.enum_map.insert(up_idx, pos);
            return pos;
        }
        let pos = self.dst.enums.len();
        self.enum_map.insert(up_idx, pos);
        self.dst.enums.push(EnumDef {
            name: qsym,
            name_span: en.name_span,
            variants: Vec::new(),
            max_payload_slots: en.max_payload_slots,
            total_slots: en.total_slots,
            span: en.span,
        });
        let variants = en
            .variants
            .iter()
            .map(|v| EnumVariantDef {
                name: self.remap_sym(v.name),
                name_span: v.name_span,
                discriminant: v.discriminant,
                payload_types: v
                    .payload_types
                    .iter()
                    .map(|&t| self.remap_type(t, 0))
                    .collect(),
                span: v.span,
            })
            .collect();
        self.dst.enums[pos].variants = variants;
        let repr = self.unit.cold.repr(ColdReprTarget::Enum(up_idx));
        self.dst.cold.set_repr(ColdReprTarget::Enum(pos), repr);
        pos
    }

    fn ensure_union_remapped(&mut self, up_idx: usize) -> usize {
        if let Some(&mapped) = self.union_map.get(&up_idx) {
            return mapped;
        }
        let Some(un) = self.unit.cold.union_def(up_idx).cloned() else {
            return up_idx;
        };
        let qsym = self.remap_qual_sym(un.name);
        if let Some(pos) = self
            .dst
            .cold
            .pools()
            .unions
            .iter()
            .position(|d| d.name == qsym)
        {
            self.union_map.insert(up_idx, pos);
            return pos;
        }
        let pre_pos = self.dst.cold.pools().unions.len();
        self.union_map.insert(up_idx, pre_pos);
        let fields = un
            .fields
            .iter()
            .map(|f| StructFieldDef {
                name: self.remap_sym(f.name),
                ty: self.remap_type(f.ty, 0),
                offset_bytes: f.offset_bytes,
                slot_index: f.slot_index,
                span: f.span,
            })
            .collect();
        let actual_pos = self.dst.cold.push_union(UnionDef {
            name: qsym,
            name_span: un.name_span,
            fields,
            size_bytes: un.size_bytes,
            align_bytes: un.align_bytes,
            total_slots: un.total_slots,
            repr: un.repr,
            span: un.span,
        });
        self.union_map.insert(up_idx, actual_pos);
        actual_pos
    }

    pub(super) fn remap_type(&mut self, ty: TypeId, depth: usize) -> TypeId {
        if depth >= 32 {
            return ty;
        }
        if ty == TypeId::GENERIC_T && self.generic_subst != TypeId::UNKNOWN {
            return self.generic_subst;
        }
        if let Some(bk) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            return if inner != ty {
                TypeId::ref_of_elem(self.remap_type(inner, depth + 1), bk)
            } else {
                ty
            };
        }
        if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
            return TypeId::raw_ptr_of(self.remap_type(inner, depth + 1), mutable);
        }
        if let Some(inner) = ty.pin_inner_ty() {
            return TypeId::pin_ty(self.remap_type(inner, depth + 1));
        }
        if let Some(elem) = ty.slice_elem_ty() {
            return TypeId::slice_of(self.remap_type(elem, depth + 1));
        }
        if let Some(sym) = ty.extern_opaque_sym() {
            return TypeId::extern_opaque(self.remap_qual_sym(sym));
        }
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(meta) = self.unit.cold.tuple_meta(tidx).cloned() {
                let elem_types = meta
                    .elem_types
                    .iter()
                    .map(|&e| self.remap_type(e, depth + 1))
                    .collect();
                return self.dst.cold.intern_tuple(TupleMeta { elem_types, ..meta });
            }
            return ty;
        }
        if let Some(fidx) = ty.fn_ptr_idx() {
            if let Some(sig) = self.unit.cold.fn_ptr_sig(fidx).cloned() {
                let (abi, is_variadic) = self.unit.cold.pools().ext.fn_ptr_abi(fidx);
                let param_types = sig
                    .param_types
                    .iter()
                    .map(|&p| self.remap_type(p, depth + 1))
                    .collect();
                let return_ty = self.remap_type(sig.return_ty, depth + 1);
                let hrtb_lifetimes = sig
                    .hrtb_lifetimes
                    .iter()
                    .map(|&s| self.remap_sym(s))
                    .collect();
                return self.dst.cold.intern_fn_ptr_with_abi(
                    FnPtrSig {
                        param_types,
                        return_ty,
                        is_unsafe: sig.is_unsafe,
                        hrtb_lifetimes,
                        span: sig.span,
                    },
                    abi,
                    is_variadic,
                );
            }
            return ty;
        }
        if let Some(didx) = ty.dyn_trait_idx() {
            if let Some(spec) = self.unit.cold.pools().dyn_traits.get(didx as usize).cloned() {
                let remapped = DynTraitSpec {
                    trait_name: self.remap_qual_sym(spec.trait_name),
                    trait_args: spec
                        .trait_args
                        .iter()
                        .map(|&t| self.remap_type(t, depth + 1))
                        .collect(),
                    assoc_bindings: spec
                        .assoc_bindings
                        .iter()
                        .map(|b| AssocBindingSpec {
                            name: self.remap_sym(b.name),
                            ty: self.remap_type(b.ty, depth + 1),
                            span: b.span,
                        })
                        .collect(),
                    auto_bounds: spec
                        .auto_bounds
                        .iter()
                        .map(|&s| self.remap_qual_sym(s))
                        .collect(),
                    lifetime_bound: spec.lifetime_bound.map(|s| self.remap_sym(s)),
                    span: spec.span,
                };
                return self.dst.cold.intern_dyn_trait(remapped);
            }
            return ty;
        }
        if ty.assoc_proj_idx().is_some() {
            if let Some(meta) = self.unit.cold.find_assoc_proj_by_type(ty).cloned() {
                let proj = AssocProjMeta {
                    self_ty: self.remap_type(meta.self_ty, depth + 1),
                    trait_name: meta.trait_name.map(|s| self.remap_qual_sym(s)),
                    trait_args: meta
                        .trait_args
                        .iter()
                        .map(|&t| self.remap_type(t, depth + 1))
                        .collect(),
                    assoc_name: self.remap_sym(meta.assoc_name),
                    gat_args: meta
                        .gat_args
                        .iter()
                        .map(|&t| self.remap_type(t, depth + 1))
                        .collect(),
                    resolved_ty: meta.resolved_ty.map(|t| self.remap_type(t, depth + 1)),
                    span: meta.span,
                };
                return self.dst.cold.intern_assoc_proj(proj);
            }
            return ty;
        }
        if ty.impl_trait_idx().is_some() {
            if let Some(meta) = self.unit.cold.find_impl_trait_by_type(ty).cloned() {
                let itb = ImplTraitBoundsMeta {
                    bounds: meta
                        .bounds
                        .iter()
                        .map(|b| self.remap_trait_bound(b, depth + 1))
                        .collect(),
                    lifetime_bounds: meta
                        .lifetime_bounds
                        .iter()
                        .map(|&s| self.remap_sym(s))
                        .collect(),
                    resolved_ty: meta.resolved_ty.map(|t| self.remap_type(t, depth + 1)),
                    is_return_position: meta.is_return_position,
                    span: meta.span,
                };
                return self.dst.cold.intern_impl_trait_bounds(itb);
            }
            return ty;
        }
        match ty.classify() {
            TypeKind::Struct(idx) => TypeId::struct_type(self.ensure_struct_remapped(idx) as u32),
            TypeKind::Enum(idx) => TypeId::enum_type(self.ensure_enum_remapped(idx) as u32),
            TypeKind::Union(idx) => TypeId::union_type(self.ensure_union_remapped(idx) as u32),
            TypeKind::Vec(e) => TypeId::vec_of(self.remap_type(e, depth + 1)),
            TypeKind::Map(k, v) => TypeId::map_of(
                self.remap_type(k, depth + 1),
                self.remap_type(v, depth + 1),
            ),
            TypeKind::Array(e, n) => TypeId::array_of(self.remap_type(e, depth + 1), n as u32),
            TypeKind::ArrayI32(_) | TypeKind::RawPtr { .. } | TypeKind::Primitive(_) => ty,
        }
    }

    fn remap_trait_bound(&mut self, b: &TraitBoundSpec, depth: usize) -> TraitBoundSpec {
        TraitBoundSpec {
            trait_name: self.remap_qual_sym(b.trait_name),
            type_args: b
                .type_args
                .iter()
                .map(|&t| self.remap_type(t, depth + 1))
                .collect(),
            assoc_bindings: b
                .assoc_bindings
                .iter()
                .map(|ab| AssocBindingSpec {
                    name: self.remap_sym(ab.name),
                    ty: self.remap_type(ab.ty, depth + 1),
                    span: ab.span,
                })
                .collect(),
            higher_ranked_lifetimes: b
                .higher_ranked_lifetimes
                .iter()
                .map(|&s| self.remap_sym(s))
                .collect(),
            is_negative: b.is_negative,
            is_maybe: b.is_maybe,
            span: b.span,
        }
    }
}
