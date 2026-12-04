//! Cross-crate generic and `#[inline]` AST-to-MIR monomorphization (`_RM_<sig_hash16>_<ident>`)
//! and external `pub` symbol lowering (`MirExternImport`) for `rux::mir::lower`.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::mir`.

use crate::core::cold_meta::{
    AsmOperand, AssocBindingSpec, AssocProjMeta, AstColdMeta, ColdReprTarget, Const64Kind,
    DynTraitSpec, FnColdAttr, FnPtrSig, ImplTraitBoundsMeta, InlineAsmSpec, InlineHint,
    TraitBoundSpec, TupleMeta, UnionDef,
};
use crate::core::ext_meta::ExternFnDecl;
use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FnAttrFlags, FunctionDef, MatchArm, StmtView,
    StructDef,
};
use crate::core::pod_pool::PodPool;
use crate::core::rmeta::{
    mangle_crate_pub_symbol, mangle_mono_symbol, CrateExportEntry, CrateMetadataBlob,
    ExportItemKind,
};
use crate::core::{
    BorrowKind, ExprId, OptLevel, Span, StmtId, StructFieldDef, SymbolId, TargetTriple, TypeId,
    TypeKind,
};
use crate::mir::agg_help::resolve_type_layout_mir;
use crate::mir::ir::{MirFunction, MirModule, MirVTable};
use crate::mir::opt::optimize_mir_module;
use std::collections::{HashMap, HashSet};

/// Decoded upstream crate metadata together with its lossless `PodPool` and `AstColdMeta`.
#[derive(Debug, Clone)]
pub struct UpstreamCrateUnit {
    pub blob: CrateMetadataBlob,
    pub pod: PodPool,
    pub cold: AstColdMeta,
}

impl UpstreamCrateUnit {
    /// Decodes `ruxast_bytes` and `cold_bytes` from a [`CrateMetadataBlob`].
    pub fn from_blob(blob: CrateMetadataBlob) -> Result<Self, String> {
        let pod = if blob.ruxast_bytes.is_empty() {
            PodPool::default()
        } else {
            PodPool::decode_ruxast_full_snapshot(&blob.ruxast_bytes)?
        };
        let cold = if blob.cold_bytes.is_empty() {
            AstColdMeta::new()
        } else {
            AstColdMeta::decode_snapshot(&blob.cold_bytes)?
        };
        Ok(Self { blob, pod, cold })
    }

    /// Constructs a unit from pre-decoded parts.
    pub fn from_parts(blob: CrateMetadataBlob, pod: PodPool, cold: AstColdMeta) -> Self {
        Self { blob, pod, cold }
    }
}

/// Registry of decoded upstream crates used during cross-crate monomorphization.
#[derive(Debug, Default, Clone)]
pub struct ExternCrateRegistry {
    units: Vec<UpstreamCrateUnit>,
    by_name: HashMap<String, usize>,
}

impl ExternCrateRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a registry by decoding all `blobs`.
    pub fn from_blobs(blobs: &[CrateMetadataBlob]) -> Result<Self, String> {
        let mut reg = Self::new();
        for blob in blobs {
            reg.register_blob(blob.clone())?;
        }
        Ok(reg)
    }

    pub fn register_blob(&mut self, blob: CrateMetadataBlob) -> Result<(), String> {
        self.register_unit(UpstreamCrateUnit::from_blob(blob)?);
        Ok(())
    }

    pub fn register_unit(&mut self, unit: UpstreamCrateUnit) {
        let name = unit.blob.crate_name.clone();
        if let Some(&idx) = self.by_name.get(&name) {
            self.units[idx] = unit;
        } else {
            let idx = self.units.len();
            self.by_name.insert(name, idx);
            self.units.push(unit);
        }
    }

    #[inline]
    pub fn get(&self, crate_name: &str) -> Option<&UpstreamCrateUnit> {
        self.by_name.get(crate_name).and_then(|&i| self.units.get(i))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.units.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// Collects all qualified upstream function names across registered crates.
    fn collect_upstream_fn_names(&self) -> HashSet<String> {
        self.units
            .iter()
            .flat_map(|u| {
                u.blob
                    .functions
                    .iter()
                    .map(|f| qual_name(&u.blob.crate_name, up_sym(&u.blob, f.name)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}

/// Explicit request to monomorphize a specific upstream generic or `#[inline]` item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonoInstantiationRequest {
    pub crate_name: String,
    pub item_name: String,
    pub concrete_type_args: Vec<TypeId>,
}

fn up_sym(blob: &CrateMetadataBlob, sym: SymbolId) -> &str {
    if sym == SymbolId::NONE {
        return "";
    }
    blob.symbols.get(sym.0 as usize).map(String::as_str).unwrap_or("")
}

fn qual_name(crate_name: &str, raw: &str) -> String {
    let pfx = format!("{}::", crate_name);
    if raw.starts_with(&pfx) { raw.to_string() } else { format!("{}{}", pfx, raw) }
}

fn format_canonical_type(table: &AstTable, ty: TypeId, depth: usize) -> String {
    if depth >= 16 {
        return "?".to_string();
    }
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            let pfx = if bk == BorrowKind::Mutable { "&mut " } else { "&" };
            return format!("{}{}", pfx, format_canonical_type(table, inner, depth + 1));
        }
    }
    if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
        let pfx = if mutable { "*mut " } else { "*const " };
        return format!("{}{}", pfx, format_canonical_type(table, inner, depth + 1));
    }
    if let Some(tidx) = ty.tuple_idx() {
        if let Some(meta) = table.cold.tuple_meta(tidx) {
            let parts: Vec<String> = meta
                .elem_types
                .iter()
                .map(|&e| format_canonical_type(table, e, depth + 1))
                .collect();
            return format!("({})", parts.join(","));
        }
    }
    match ty.classify() {
        TypeKind::Struct(idx) => table
            .structs
            .get(idx)
            .map(|s| table.symbols.resolve(s.name).to_string())
            .unwrap_or_else(|| format!("struct#{}", idx)),
        TypeKind::Enum(idx) => table
            .enums
            .get(idx)
            .map(|e| table.symbols.resolve(e.name).to_string())
            .unwrap_or_else(|| format!("enum#{}", idx)),
        TypeKind::Union(idx) => table
            .cold
            .union_def(idx)
            .map(|u| table.symbols.resolve(u.name).to_string())
            .unwrap_or_else(|| format!("union#{}", idx)),
        TypeKind::Vec(e) => format!("Vec<{}>", format_canonical_type(table, e, depth + 1)),
        TypeKind::Map(k, v) => format!(
            "Map<{},{}>",
            format_canonical_type(table, k, depth + 1),
            format_canonical_type(table, v, depth + 1)
        ),
        TypeKind::ArrayI32(n) => format!("[i32;{}]", n),
        TypeKind::Array(e, n) => format!("[{};{}]", format_canonical_type(table, e, depth + 1), n),
        TypeKind::RawPtr { inner, mutable } => format!(
            "{}{}",
            if mutable { "*mut " } else { "*const " },
            format_canonical_type(table, inner, depth + 1)
        ),
        TypeKind::Primitive(lbl) => lbl.to_string(),
    }
}

/// Computes a deterministic 64-bit signature hash across crate, item, concrete type args, and signature.
pub fn compute_mono_sig_hash(
    crate_name: &str,
    item_name: &str,
    param_tys: &[TypeId],
    ret_ty: TypeId,
    type_args: &[TypeId],
    table: &AstTable,
) -> u64 {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(b"MONO1\0");
    buf.extend_from_slice(crate_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(item_name.as_bytes());
    buf.push(1);
    for &t in type_args {
        buf.extend_from_slice(format_canonical_type(table, t, 0).as_bytes());
        buf.push(b',');
    }
    buf.push(2);
    for &p in param_tys {
        buf.extend_from_slice(format_canonical_type(table, p, 0).as_bytes());
        buf.push(b',');
    }
    buf.push(3);
    buf.extend_from_slice(format_canonical_type(table, ret_ty, 0).as_bytes());
    fnv1a_64(&buf)
}

struct MonoAstRemapper<'a> {
    crate_name: &'a str,
    unit: &'a UpstreamCrateUnit,
    dst: &'a mut AstTable,
    generic_subst: TypeId,
    sym_map: HashMap<SymbolId, SymbolId>,
    struct_map: HashMap<usize, usize>,
    enum_map: HashMap<usize, usize>,
    union_map: HashMap<usize, usize>,
    const64_map: HashMap<(u8, u32), u32>,
    asm_map: HashMap<u32, u32>,
    expr_map: HashMap<ExprId, ExprId>,
    pending_calls: Vec<(String, String, Vec<TypeId>)>,
    callee_rewrites: &'a HashMap<(String, Vec<TypeId>), SymbolId>,
    import_aliases: &'a HashMap<String, String>,
    registry: &'a ExternCrateRegistry,
}

impl<'a> MonoAstRemapper<'a> {
    fn new(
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

    fn remap_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        if let Some(&m) = self.sym_map.get(&sym) {
            return m;
        }
        let s = up_sym(&self.unit.blob, sym);
        let mapped = if s.is_empty() { SymbolId::NONE } else { self.dst.symbols.intern(s) };
        self.sym_map.insert(sym, mapped);
        mapped
    }

    fn remap_qual_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        let raw = up_sym(&self.unit.blob, sym);
        if raw.is_empty() {
            return SymbolId::NONE;
        }
        self.dst.symbols.intern(&qual_name(self.crate_name, raw))
    }

    fn specialized_struct_qsym(&mut self, up_idx: usize, sym: SymbolId) -> SymbolId {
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

    fn ensure_struct_remapped(&mut self, up_idx: usize) -> usize {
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
        let has_drop = self.unit.blob.struct_has_drop.get(up_idx).copied().unwrap_or(false);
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
                payload_types: v.payload_types.iter().map(|&t| self.remap_type(t, 0)).collect(),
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
        if let Some(pos) = self.dst.cold.pools().unions.iter().position(|d| d.name == qsym) {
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

    fn remap_type(&mut self, ty: TypeId, depth: usize) -> TypeId {
        if depth >= 32 {
            return ty;
        }
        if ty == TypeId::GENERIC_T && self.generic_subst != TypeId::UNKNOWN {
            return self.generic_subst;
        }
        if let Some(bk) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            return if inner != ty { TypeId::ref_of_elem(self.remap_type(inner, depth + 1), bk) } else { ty };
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
                let elem_types = meta.elem_types.iter().map(|&e| self.remap_type(e, depth + 1)).collect();
                return self.dst.cold.intern_tuple(TupleMeta { elem_types, ..meta });
            }
            return ty;
        }
        if let Some(fidx) = ty.fn_ptr_idx() {
            if let Some(sig) = self.unit.cold.fn_ptr_sig(fidx).cloned() {
                let (abi, is_variadic) = self.unit.cold.pools().ext.fn_ptr_abi(fidx);
                let param_types = sig.param_types.iter().map(|&p| self.remap_type(p, depth + 1)).collect();
                let return_ty = self.remap_type(sig.return_ty, depth + 1);
                let hrtb_lifetimes = sig.hrtb_lifetimes.iter().map(|&s| self.remap_sym(s)).collect();
                return self.dst.cold.intern_fn_ptr_with_abi(
                    FnPtrSig { param_types, return_ty, is_unsafe: sig.is_unsafe, hrtb_lifetimes, span: sig.span },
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
                    trait_args: spec.trait_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
                    assoc_bindings: spec
                        .assoc_bindings
                        .iter()
                        .map(|b| AssocBindingSpec { name: self.remap_sym(b.name), ty: self.remap_type(b.ty, depth + 1), span: b.span })
                        .collect(),
                    auto_bounds: spec.auto_bounds.iter().map(|&s| self.remap_qual_sym(s)).collect(),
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
                    trait_args: meta.trait_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
                    assoc_name: self.remap_sym(meta.assoc_name),
                    gat_args: meta.gat_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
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
                    bounds: meta.bounds.iter().map(|b| self.remap_trait_bound(b, depth + 1)).collect(),
                    lifetime_bounds: meta.lifetime_bounds.iter().map(|&s| self.remap_sym(s)).collect(),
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
            TypeKind::Map(k, v) => TypeId::map_of(self.remap_type(k, depth + 1), self.remap_type(v, depth + 1)),
            TypeKind::Array(e, n) => TypeId::array_of(self.remap_type(e, depth + 1), n as u32),
            TypeKind::ArrayI32(_) | TypeKind::RawPtr { .. } | TypeKind::Primitive(_) => ty,
        }
    }

    fn remap_trait_bound(&mut self, b: &TraitBoundSpec, depth: usize) -> TraitBoundSpec {
        TraitBoundSpec {
            trait_name: self.remap_qual_sym(b.trait_name),
            type_args: b.type_args.iter().map(|&t| self.remap_type(t, depth + 1)).collect(),
            assoc_bindings: b
                .assoc_bindings
                .iter()
                .map(|ab| AssocBindingSpec { name: self.remap_sym(ab.name), ty: self.remap_type(ab.ty, depth + 1), span: ab.span })
                .collect(),
            higher_ranked_lifetimes: b.higher_ranked_lifetimes.iter().map(|&s| self.remap_sym(s)).collect(),
            is_negative: b.is_negative,
            is_maybe: b.is_maybe,
            span: b.span,
        }
    }

    fn remap_const64(&mut self, kind: Const64Kind, idx: u32) -> u32 {
        let tag = match kind { Const64Kind::Float => 0u8, Const64Kind::Int => 1u8 };
        if let Some(&m) = self.const64_map.get(&(tag, idx)) {
            return m;
        }
        let bits = self.unit.cold.const64_bits(kind, idx).unwrap_or(0);
        let mapped = self.dst.cold.intern_const64(kind, bits);
        self.const64_map.insert((tag, idx), mapped);
        mapped
    }

    fn remap_asm_pool(&mut self, idx: u32) -> u32 {
        if let Some(&m) = self.asm_map.get(&idx) {
            return m;
        }
        let Some(spec) = self.unit.cold.inline_asm(idx).cloned() else {
            return idx;
        };
        let operands = spec
            .operands
            .into_iter()
            .map(|op| AsmOperand {
                dir: op.dir,
                fixed_reg: op.fixed_reg,
                expr: self.remap_expr(op.expr, 0),
                out_target: op.out_target.map(|s| self.remap_sym(s)),
            })
            .collect();
        let mapped = self.dst.cold.push_inline_asm(InlineAsmSpec {
            template: spec.template,
            operands,
            options: spec.options,
        });
        self.asm_map.insert(idx, mapped);
        mapped
    }

    fn remap_callee_symbol(&mut self, sym: SymbolId, args: &[ExprId]) -> SymbolId {
        let raw = up_sym(&self.unit.blob, sym).to_string();
        let resolved = self.import_aliases.get(&raw).cloned().unwrap_or_else(|| {
            if !raw.contains("::") && self.unit.blob.functions.iter().any(|f| f.name == sym) {
                qual_name(self.crate_name, &raw)
            } else {
                raw.clone()
            }
        });
        if let Some((cn, item)) = resolved.split_once("::") {
            let arg_tys = infer_call_arg_types_in(self.dst, args);
            if let Some(&mono_sym) = self.callee_rewrites.get(&(resolved.clone(), arg_tys.clone())) {
                return mono_sym;
            }
            if let Some(u) = self.registry.get(cn) {
                if u.blob.functions.iter().any(|f| {
                    up_sym(&u.blob, f.name) == item || qual_name(cn, up_sym(&u.blob, f.name)) == resolved
                }) {
                    self.pending_calls.push((cn.to_string(), item.to_string(), arg_tys));
                    return self.dst.symbols.intern(&resolved);
                }
            }
        }
        self.remap_sym(sym)
    }

    fn remap_expr_list(&mut self, start: u32, len: u16, depth: usize) -> (u32, u16, Vec<ExprId>) {
        let items = self.unit.pod.expr_list(start, len).to_vec();
        let mapped: Vec<ExprId> = items.into_iter().map(|e| self.remap_expr(e, depth + 1)).collect();
        let (s, l) = self.dst.pod.push_expr_list(&mapped);
        (s, l, mapped)
    }

    fn remap_expr(&mut self, eid: ExprId, depth: usize) -> ExprId {
        if eid == ExprId::NONE || depth >= 128 {
            return ExprId::NONE;
        }
        if let Some(&m) = self.expr_map.get(&eid) {
            return m;
        }
        let Some((view, span)) = self.unit.pod.expr_node(eid) else {
            return ExprId::NONE;
        };
        let new_view = match view {
            ExprView::Tombstone => ExprView::Tombstone,
            ExprView::IntLit(v) => ExprView::IntLit(v),
            ExprView::BoolLit(b) => ExprView::BoolLit(b),
            ExprView::StrLit(s) => ExprView::StrLit(self.remap_sym(s)),
            ExprView::ByteStrLit(s) => ExprView::ByteStrLit(self.remap_sym(s)),
            ExprView::Var(s) => ExprView::Var(self.remap_sym(s)),
            ExprView::Binary { op, lhs, rhs } => ExprView::Binary { op, lhs: self.remap_expr(lhs, depth + 1), rhs: self.remap_expr(rhs, depth + 1) },
            ExprView::Borrow { kind, target } => ExprView::Borrow { kind, target: self.remap_sym(target) },
            ExprView::BorrowField { kind, base, field } => ExprView::BorrowField { kind, base: self.remap_sym(base), field: self.remap_sym(field) },
            ExprView::Deref(inner) => ExprView::Deref(self.remap_expr(inner, depth + 1)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess { base: self.remap_expr(base, depth + 1), field: self.remap_sym(field) },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex { base: self.remap_sym(base), index: self.remap_expr(index, depth + 1) },
            ExprView::SliceLen(inner) => ExprView::SliceLen(self.remap_expr(inner, depth + 1)),
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex { base: self.remap_expr(base, depth + 1), index: self.remap_expr(index, depth + 1) },
            ExprView::StructInit { struct_name, list_start, list_len } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, list_len, depth + 1);
                let mapped_name = if let Some(idx) = self.unit.blob.structs.iter().position(|s| s.name == struct_name) {
                    self.ensure_struct_remapped(idx);
                    self.specialized_struct_qsym(idx, struct_name)
                } else {
                    self.remap_sym(struct_name)
                };
                ExprView::StructInit { struct_name: mapped_name, list_start: ls, list_len: ll }
            }
            ExprView::EnumInit { enum_name, variant, list_start, payload_len } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, payload_len as u16, depth + 1);
                let mapped_name = if self.unit.blob.enums.iter().any(|e| e.name == enum_name) {
                    self.remap_qual_sym(enum_name)
                } else {
                    self.remap_sym(enum_name)
                };
                ExprView::EnumInit { enum_name: mapped_name, variant: self.remap_sym(variant), list_start: ls, payload_len: ll.min(255) as u8 }
            }
            ExprView::ArrayLit { list_start, list_len } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::ArrayLit { list_start: ls, list_len: ll }
            }
            ExprView::Call { callee, list_start, arg_count } => {
                let (ls, ac, mapped_args) = self.remap_expr_list(list_start, arg_count, depth + 1);
                let mapped_callee = self.remap_callee_symbol(callee, &mapped_args);
                ExprView::Call { callee: mapped_callee, list_start: ls, arg_count: ac }
            }
            ExprView::If { cond, then_expr, else_expr, has_else } => ExprView::If {
                cond: self.remap_expr(cond, depth + 1),
                then_expr: self.remap_expr(then_expr, depth + 1),
                else_expr: self.remap_expr(else_expr, depth + 1),
                has_else,
            },
            ExprView::Match { scrutinee, arm_start, arm_count } => {
                let scrut = self.remap_expr(scrutinee, depth + 1);
                let orig_arms = self.unit.pod.match_arms(arm_start, arm_count).to_vec();
                let mut_masks = self.unit.pod.match_arm_mut_masks(arm_start, arm_count).to_vec();
                let ref_masks = self.unit.pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
                let mut new_arms = Vec::with_capacity(orig_arms.len());
                for arm in orig_arms {
                    let mut bindings = [SymbolId(0); crate::core::pod_ast::MAX_MATCH_BINDINGS];
                    for (i, &b) in arm.bindings.iter().enumerate() {
                        bindings[i] = self.remap_sym(b);
                    }
                    new_arms.push(MatchArm {
                        enum_name: self.remap_sym(arm.enum_name),
                        variant_name: self.remap_sym(arm.variant_name),
                        is_wildcard: arm.is_wildcard,
                        bindings,
                        binding_count: arm.binding_count,
                        body: self.remap_expr(arm.body, depth + 1),
                        span: arm.span,
                    });
                }
                let (as_, ac) = self.dst.pod.push_match_arms_with_muts_and_refs(&new_arms, &mut_masks, &ref_masks);
                ExprView::Match { scrutinee: scrut, arm_start: as_, arm_count: ac }
            }
            ExprView::SubSlice { base, start, end } => ExprView::SubSlice { base: self.remap_expr(base, depth + 1), start: self.remap_expr(start, depth + 1), end: self.remap_expr(end, depth + 1) },
            ExprView::Try(inner) => ExprView::Try(self.remap_expr(inner, depth + 1)),
            ExprView::Block { stmt_start, stmt_len, tail } => {
                let (ns, nl) = self.remap_stmt_range(stmt_start, stmt_len as u32, depth + 1);
                ExprView::Block { stmt_start: ns, stmt_len: nl.min(u16::MAX as u32) as u16, tail: self.remap_expr(tail, depth + 1) }
            }
            ExprView::Cast { expr, ty } => ExprView::Cast { expr: self.remap_expr(expr, depth + 1), ty: self.remap_type(ty, depth + 1) },
            ExprView::FloatLit { is_f64, pool_idx } => ExprView::FloatLit { is_f64, pool_idx: self.remap_const64(Const64Kind::Float, pool_idx) },
            ExprView::UnaryNeg(inner) => ExprView::UnaryNeg(self.remap_expr(inner, depth + 1)),
            ExprView::UnsafeBlock(inner) => ExprView::UnsafeBlock(self.remap_expr(inner, depth + 1)),
            ExprView::RawAddrOf { is_mut, target } => ExprView::RawAddrOf { is_mut, target: self.remap_expr(target, depth + 1) },
            ExprView::SizeOf(ty) => ExprView::SizeOf(self.remap_type(ty, depth + 1)),
            ExprView::AlignOf(ty) => ExprView::AlignOf(self.remap_type(ty, depth + 1)),
            ExprView::UnionInit { union_name, field, value } => ExprView::UnionInit { union_name: self.remap_sym(union_name), field: self.remap_sym(field), value: self.remap_expr(value, depth + 1) },
            ExprView::InlineAsm(asm_idx) => ExprView::InlineAsm(self.remap_asm_pool(asm_idx)),
            ExprView::Int64Lit { is_unsigned, pool_idx } => ExprView::Int64Lit { is_unsigned, pool_idx: self.remap_const64(Const64Kind::Int, pool_idx) },
            ExprView::Transmute { expr, target_ty } => ExprView::Transmute { expr: self.remap_expr(expr, depth + 1), target_ty: self.remap_type(target_ty, depth + 1) },
            ExprView::Closure { closure_idx, env_init, is_move } => ExprView::Closure { closure_idx, env_init: self.remap_expr(env_init, depth + 1), is_move },
            ExprView::DynCoerce { expr, vtable_spec_idx, is_mut } => ExprView::DynCoerce { expr: self.remap_expr(expr, depth + 1), vtable_spec_idx, is_mut },
            ExprView::DynCall { dyn_call_idx, receiver, list_start, arg_count } => {
                let (ls, ac, _) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::DynCall { dyn_call_idx, receiver: self.remap_expr(receiver, depth + 1), list_start: ls, arg_count: ac }
            }
            ExprView::AsyncBlock { machine_idx, env_init, is_move } => ExprView::AsyncBlock { machine_idx, env_init: self.remap_expr(env_init, depth + 1), is_move },
            ExprView::Await { future_expr, suspend_id } => ExprView::Await { future_expr: self.remap_expr(future_expr, depth + 1), suspend_id },
            ExprView::TupleLit { list_start, list_len } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::TupleLit { list_start: ls, list_len: ll }
            }
            ExprView::FnPtrCall { fn_expr, list_start, arg_count } => {
                let (ls, ac, _) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::FnPtrCall { fn_expr: self.remap_expr(fn_expr, depth + 1), list_start: ls, arg_count: ac }
            }
        };
        let out_id = self.dst.pod.push_expr(new_view, span);
        self.expr_map.insert(eid, out_id);
        out_id
    }

    fn remap_stmt_range(&mut self, start: u32, len: u32, depth: usize) -> (u32, u32) {
        if len == 0 || depth >= 128 {
            return (0, 0);
        }
        let mut out = Vec::with_capacity(len as usize);
        for off in 0..len {
            let Some((sv, sp)) = self.unit.pod.stmt_node(StmtId(start + off)) else { continue; };
            let mapped = match sv {
                StmtView::Let { name, mutable, ty, init } => StmtView::Let {
                    name: self.remap_sym(name),
                    mutable,
                    ty: self.remap_type(ty, depth + 1),
                    init: self.remap_expr(init, depth + 1),
                },
                StmtView::Assign { target, value } => StmtView::Assign { target: self.remap_sym(target), value: self.remap_expr(value, depth + 1) },
                StmtView::FieldAssign { base, field, value } => StmtView::FieldAssign { base: self.remap_sym(base), field: self.remap_sym(field), value: self.remap_expr(value, depth + 1) },
                StmtView::IndexAssign { base, index, value } => StmtView::IndexAssign { base: self.remap_sym(base), index: self.remap_expr(index, depth + 1), value: self.remap_expr(value, depth + 1) },
                StmtView::DerefAssign { target, value } => StmtView::DerefAssign { target: self.remap_sym(target), value: self.remap_expr(value, depth + 1) },
                StmtView::Move { source, dest } => StmtView::Move { source: self.remap_sym(source), dest: self.remap_sym(dest) },
                StmtView::While { cond, body_start, body_len } => {
                    let (bs, bl) = self.remap_stmt_range(body_start, body_len, depth + 1);
                    StmtView::While { cond: self.remap_expr(cond, depth + 1), body_start: bs, body_len: bl }
                }
                StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                    let c = self.remap_expr(cond, depth + 1);
                    let mut items = Vec::with_capacity((then_len + else_len) as usize);
                    for i in 0..then_len as u32 {
                        let (bs, bl) = self.remap_stmt_range(then_start + i, 1, depth + 1);
                        if bl == 1 {
                            if let Some(pair) = self.dst.pod.stmt_node(StmtId(bs)) { items.push(pair); }
                        }
                    }
                    let new_then_len = items.len() as u16;
                    for i in 0..else_len as u32 {
                        let (bs, bl) = self.remap_stmt_range(then_start + then_len as u32 + i, 1, depth + 1);
                        if bl == 1 {
                            if let Some(pair) = self.dst.pod.stmt_node(StmtId(bs)) { items.push(pair); }
                        }
                    }
                    let new_else_len = (items.len() as u16).saturating_sub(new_then_len);
                    let (ts, _) = self.dst.pod.push_stmts(&items);
                    StmtView::IfStmt { cond: c, then_start: ts, then_len: new_then_len, else_len: new_else_len }
                }
                StmtView::Print { value, newline } => StmtView::Print { value: self.remap_expr(value, depth + 1), newline },
                StmtView::Return(v) => StmtView::Return(self.remap_expr(v, depth + 1)),
                StmtView::Expr(v) => StmtView::Expr(self.remap_expr(v, depth + 1)),
                StmtView::PathFieldAssign { target_expr, value } => StmtView::PathFieldAssign { target_expr: self.remap_expr(target_expr, depth + 1), value: self.remap_expr(value, depth + 1) },
                StmtView::RawDerefAssign { ptr_expr, value } => StmtView::RawDerefAssign { ptr_expr: self.remap_expr(ptr_expr, depth + 1), value: self.remap_expr(value, depth + 1) },
                StmtView::Break => StmtView::Break,
                StmtView::Continue => StmtView::Continue,
            };
            out.push((mapped, sp));
        }
        self.dst.pod.push_stmts(&out)
    }

    fn register_extern_fn_from_upstream(
        &mut self,
        qsym: SymbolId,
        link_name: String,
        abi: crate::core::ext_meta::ExternAbi,
        up_fn: &FunctionDef,
        is_unsafe: bool,
    ) {
        let params: Vec<TypeId> = up_fn.params.iter().map(|&(_, t)| self.remap_type(t, 0)).collect();
        let return_ty = self.remap_type(up_fn.return_ty, 0);
        self.dst.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
            local_name: qsym,
            link_name,
            lib_name: Some(self.crate_name.to_string()),
            abi,
            params,
            return_ty,
            is_variadic: false,
            is_unsafe,
            span: up_fn.span,
        });
    }

    fn instantiate_fn(
        &mut self,
        item: &str,
        qname: &str,
        qsym: SymbolId,
        arg_tys: &[TypeId],
        up_fn: &FunctionDef,
    ) -> (FunctionDef, SymbolId, Vec<(String, String, Vec<TypeId>)>) {
        let params: Vec<(SymbolId, TypeId)> = up_fn
            .params
            .iter()
            .map(|&(ps, pt)| (self.remap_sym(ps), self.remap_type(pt, 0)))
            .collect();
        let ret_ty = self.remap_type(up_fn.return_ty, 0);
        let recv_struct = up_fn.receiver_struct.map(|s| self.ensure_struct_remapped(s));
        let (stmt_start, stmt_len) = self.remap_stmt_range(up_fn.stmt_start, up_fn.stmt_len, 0);
        let pending = std::mem::take(&mut self.pending_calls);
        let param_tys: Vec<TypeId> = params.iter().map(|&(_, t)| t).collect();
        let sig_hash = compute_mono_sig_hash(self.crate_name, item, &param_tys, ret_ty, arg_tys, self.dst);
        let mono_sym = self.dst.symbols.intern(&mangle_mono_symbol(sig_hash, qname));
        self.dst.cold.pools_mut().ext.extern_fns.retain(|ef| ef.local_name != qsym);
        let def = FunctionDef {
            name: mono_sym,
            name_span: up_fn.name_span,
            params,
            return_ty: ret_ty,
            is_generic: false,
            receiver_struct: recv_struct,
            receiver_borrow: up_fn.receiver_borrow,
            self_read_mask: up_fn.self_read_mask,
            self_write_mask: up_fn.self_write_mask,
            stmt_start,
            stmt_len,
            span: up_fn.span,
        };
        (def, mono_sym, pending)
    }
}

fn infer_expr_ty_in(table: &AstTable, vars: &HashMap<SymbolId, TypeId>, eid: ExprId, depth: usize) -> TypeId {
    if eid == ExprId::NONE || depth >= 16 {
        return TypeId::UNKNOWN;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return TypeId::UNKNOWN;
    };
    match view {
        ExprView::IntLit(_) => TypeId::I32,
        ExprView::BoolLit(_) => TypeId::BOOL,
        ExprView::StrLit(_) => TypeId::STR,
        ExprView::ByteStrLit(_) => TypeId::BYTES,
        ExprView::Int64Lit { is_unsigned, .. } => if is_unsigned { TypeId::U64 } else { TypeId::I64 },
        ExprView::FloatLit { is_f64, .. } => if is_f64 { TypeId::F64 } else { TypeId::F32 },
        ExprView::Var(s) => vars.get(&s).copied().unwrap_or(TypeId::UNKNOWN),
        ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => ty,
        ExprView::StructInit { struct_name, .. } => table
            .structs
            .iter()
            .position(|s| s.name == struct_name)
            .map(|i| TypeId::struct_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::EnumInit { enum_name, .. } => table
            .enums
            .iter()
            .position(|e| e.name == enum_name)
            .map(|i| TypeId::enum_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::Binary { lhs, .. } => infer_expr_ty_in(table, vars, lhs, depth + 1),
        ExprView::Block { tail, .. } => infer_expr_ty_in(table, vars, tail, depth + 1),
        _ => TypeId::UNKNOWN,
    }
}

fn infer_call_arg_types_in(table: &AstTable, args: &[ExprId]) -> Vec<TypeId> {
    let empty = HashMap::new();
    args.iter()
        .map(|&e| {
            let t = infer_expr_ty_in(table, &empty, e, 0);
            if t == TypeId::UNKNOWN { TypeId::I32 } else { t }
        })
        .collect()
}

fn build_alias_map(table: &AstTable) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for imp in &table.imports {
        if let Some(item) = imp.item_name {
            let mod_s = table.symbols.resolve(imp.module_name);
            let it_s = table.symbols.resolve(item);
            if !it_s.contains("::") {
                map.insert(it_s.to_string(), format!("{}::{}", mod_s, it_s));
            }
        }
    }
    map
}

struct CallWalkCtx<'a> {
    alias_map: &'a HashMap<String, String>,
    registry: &'a ExternCrateRegistry,
    collected: Vec<(String, String, Vec<TypeId>)>,
    rewrites: Option<&'a HashMap<(String, Vec<TypeId>), SymbolId>>,
}

impl<'a> CallWalkCtx<'a> {
    fn walk_stmts(
        &mut self,
        table: &mut AstTable,
        start: u32,
        len: u32,
        vars: &mut HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> (u32, u32) {
        if len == 0 || depth >= 32 {
            return (start, len);
        }
        let mut out = if self.rewrites.is_some() { Vec::with_capacity(len as usize) } else { Vec::new() };
        for off in 0..len {
            let Some((sv, sp)) = table.pod.stmt_node(StmtId(start + off)) else { continue; };
            let mapped = match sv {
                StmtView::Let { name, mutable, ty, init } => {
                    let ni = self.walk_expr(table, init, vars, depth + 1);
                    let resolved = if ty != TypeId::UNKNOWN { ty } else { infer_expr_ty_in(table, vars, ni, 0) };
                    if resolved != TypeId::UNKNOWN {
                        vars.insert(name, resolved);
                    }
                    StmtView::Let { name, mutable, ty, init: ni }
                }
                StmtView::Assign { target, value } => StmtView::Assign { target, value: self.walk_expr(table, value, vars, depth + 1) },
                StmtView::FieldAssign { base, field, value } => StmtView::FieldAssign { base, field, value: self.walk_expr(table, value, vars, depth + 1) },
                StmtView::IndexAssign { base, index, value } => StmtView::IndexAssign {
                    base,
                    index: self.walk_expr(table, index, vars, depth + 1),
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::DerefAssign { target, value } => StmtView::DerefAssign { target, value: self.walk_expr(table, value, vars, depth + 1) },
                StmtView::Print { value, newline } => StmtView::Print { value: self.walk_expr(table, value, vars, depth + 1), newline },
                StmtView::Return(v) => StmtView::Return(self.walk_expr(table, v, vars, depth + 1)),
                StmtView::Expr(v) => StmtView::Expr(self.walk_expr(table, v, vars, depth + 1)),
                StmtView::PathFieldAssign { target_expr, value } => StmtView::PathFieldAssign {
                    target_expr: self.walk_expr(table, target_expr, vars, depth + 1),
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::RawDerefAssign { ptr_expr, value } => StmtView::RawDerefAssign {
                    ptr_expr: self.walk_expr(table, ptr_expr, vars, depth + 1),
                    value: self.walk_expr(table, value, vars, depth + 1),
                },
                StmtView::While { cond, body_start, body_len } => {
                    let nc = self.walk_expr(table, cond, vars, depth + 1);
                    let (bs, bl) = self.walk_stmts(table, body_start, body_len, vars, depth + 1);
                    StmtView::While { cond: nc, body_start: bs, body_len: bl }
                }
                StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                    let nc = self.walk_expr(table, cond, vars, depth + 1);
                    let (ts, _) = self.walk_stmts(table, then_start, (then_len + else_len) as u32, vars, depth + 1);
                    StmtView::IfStmt { cond: nc, then_start: ts, then_len, else_len }
                }
                other => other,
            };
            if self.rewrites.is_some() {
                out.push((mapped, sp));
            }
        }
        if self.rewrites.is_some() { table.pod.push_stmts(&out) } else { (start, len) }
    }

    fn walk_expr_list(
        &mut self,
        table: &mut AstTable,
        start: u32,
        len: u16,
        vars: &mut HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> (u32, u16, Vec<ExprId>) {
        let orig = table.pod.expr_list(start, len).to_vec();
        let mapped: Vec<ExprId> = orig.iter().map(|&a| self.walk_expr(table, a, vars, depth + 1)).collect();
        if self.rewrites.is_some() {
            let (ns, nl) = table.pod.push_expr_list(&mapped);
            (ns, nl, mapped)
        } else {
            (start, len, mapped)
        }
    }

    fn walk_expr(
        &mut self,
        table: &mut AstTable,
        eid: ExprId,
        vars: &mut HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> ExprId {
        if eid == ExprId::NONE || depth >= 64 {
            return eid;
        }
        let Some((view, span)) = table.pod.expr_node(eid) else { return eid; };
        let new_view = match view {
            ExprView::Call { callee, list_start, arg_count } => {
                let (nls, nac, mapped_args) = self.walk_expr_list(table, list_start, arg_count, vars, depth);
                let raw = table.symbols.resolve(callee);
                let resolved = self.alias_map.get(raw).map(String::as_str).unwrap_or(raw).to_string();
                let arg_tys: Vec<TypeId> = mapped_args
                    .iter()
                    .map(|&a| {
                        let t = infer_expr_ty_in(table, vars, a, 0);
                        if t == TypeId::UNKNOWN { TypeId::I32 } else { t }
                    })
                    .collect();
                if self.rewrites.is_none() {
                    if let Some((cn, item)) = resolved.split_once("::") {
                        if self.registry.get(cn).is_some() {
                            self.collected.push((cn.to_string(), item.to_string(), arg_tys));
                        }
                    }
                    return eid;
                }
                let new_callee = self.rewrites.and_then(|r| r.get(&(resolved, arg_tys)).copied()).unwrap_or(callee);
                ExprView::Call { callee: new_callee, list_start: nls, arg_count: nac }
            }
            ExprView::Binary { op, lhs, rhs } => ExprView::Binary {
                op,
                lhs: self.walk_expr(table, lhs, vars, depth + 1),
                rhs: self.walk_expr(table, rhs, vars, depth + 1),
            },
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex {
                base: self.walk_expr(table, base, vars, depth + 1),
                index: self.walk_expr(table, index, vars, depth + 1),
            },
            ExprView::Deref(i) => ExprView::Deref(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess { base: self.walk_expr(table, base, vars, depth + 1), field },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex { base, index: self.walk_expr(table, index, vars, depth + 1) },
            ExprView::SliceLen(i) => ExprView::SliceLen(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::Try(i) => ExprView::Try(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::Cast { expr, ty } => ExprView::Cast { expr: self.walk_expr(table, expr, vars, depth + 1), ty },
            ExprView::UnaryNeg(i) => ExprView::UnaryNeg(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::UnsafeBlock(i) => ExprView::UnsafeBlock(self.walk_expr(table, i, vars, depth + 1)),
            ExprView::RawAddrOf { is_mut, target } => ExprView::RawAddrOf { is_mut, target: self.walk_expr(table, target, vars, depth + 1) },
            ExprView::Transmute { expr, target_ty } => ExprView::Transmute { expr: self.walk_expr(table, expr, vars, depth + 1), target_ty },
            ExprView::UnionInit { union_name, field, value } => ExprView::UnionInit { union_name, field, value: self.walk_expr(table, value, vars, depth + 1) },
            ExprView::If { cond, then_expr, else_expr, has_else } => ExprView::If {
                cond: self.walk_expr(table, cond, vars, depth + 1),
                then_expr: self.walk_expr(table, then_expr, vars, depth + 1),
                else_expr: if has_else { self.walk_expr(table, else_expr, vars, depth + 1) } else { else_expr },
                has_else,
            },
            ExprView::Block { stmt_start, stmt_len, tail } => {
                let (ns, nl) = self.walk_stmts(table, stmt_start, stmt_len as u32, vars, depth + 1);
                ExprView::Block { stmt_start: ns, stmt_len: nl.min(u16::MAX as u32) as u16, tail: self.walk_expr(table, tail, vars, depth + 1) }
            }
            ExprView::Match { scrutinee, arm_start, arm_count } => {
                let scrut = self.walk_expr(table, scrutinee, vars, depth + 1);
                let orig = table.pod.match_arms(arm_start, arm_count).to_vec();
                let mut_masks = table.pod.match_arm_mut_masks(arm_start, arm_count).to_vec();
                let ref_masks = table.pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
                let mut new_arms = Vec::with_capacity(orig.len());
                for mut arm in orig {
                    arm.body = self.walk_expr(table, arm.body, vars, depth + 1);
                    new_arms.push(arm);
                }
                if self.rewrites.is_none() {
                    return eid;
                }
                let (nas, nac) = table.pod.push_match_arms_with_muts_and_refs(&new_arms, &mut_masks, &ref_masks);
                ExprView::Match { scrutinee: scrut, arm_start: nas, arm_count: nac }
            }
            ExprView::StructInit { struct_name, list_start, list_len } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, list_len, vars, depth);
                ExprView::StructInit { struct_name, list_start: nls, list_len: nll }
            }
            ExprView::EnumInit { enum_name, variant, list_start, payload_len } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, payload_len as u16, vars, depth);
                ExprView::EnumInit { enum_name, variant, list_start: nls, payload_len: nll.min(255) as u8 }
            }
            ExprView::ArrayLit { list_start, list_len } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, list_len, vars, depth);
                ExprView::ArrayLit { list_start: nls, list_len: nll }
            }
            ExprView::TupleLit { list_start, list_len } => {
                let (nls, nll, _) = self.walk_expr_list(table, list_start, list_len, vars, depth);
                ExprView::TupleLit { list_start: nls, list_len: nll }
            }
            other => other,
        };
        if self.rewrites.is_some() { table.pod.push_expr(new_view, span) } else { eid }
    }
}

fn find_upstream_fn<'a>(
    unit: &'a UpstreamCrateUnit,
    item_name: &str,
) -> Option<(usize, &'a FunctionDef, Option<&'a CrateExportEntry>)> {
    let crate_name = &unit.blob.crate_name;
    let target_qual = qual_name(crate_name, item_name);
    for (idx, f) in unit.blob.functions.iter().enumerate() {
        let raw = up_sym(&unit.blob, f.name);
        if raw == item_name || qual_name(crate_name, raw) == target_qual {
            let exp = unit
                .blob
                .exports
                .iter()
                .find(|e| e.kind == ExportItemKind::Function && e.item_idx as usize == idx);
            return Some((idx, f, exp));
        }
    }
    None
}

/// Prepares a downstream [`AstTable`] by monomorphizing cross-crate generic and `#[inline]`
/// calls into `_RM_<sig_hash16>_<ident>` functions and registering non-generic `pub`
/// upstream imports as `ExternFnDecl` entries.
pub fn prepare_extern_mono_ast(
    downstream: &AstTable,
    registry: &ExternCrateRegistry,
    extra_requests: &[MonoInstantiationRequest],
) -> AstTable {
    let mut work = downstream.clone();
    let alias_map = build_alias_map(&work);
    let upstream_qual_names = registry.collect_upstream_fn_names();
    work.functions.retain(|f| !upstream_qual_names.contains(work.symbols.resolve(f.name)));

    let mut collector = CallWalkCtx { alias_map: &alias_map, registry, collected: Vec::new(), rewrites: None };
    for i in 0..work.functions.len() {
        let f = &work.functions[i];
        if f.is_generic {
            continue;
        }
        let (stmt_start, stmt_len) = (f.stmt_start, f.stmt_len);
        let mut vars: HashMap<SymbolId, TypeId> = f.params.iter().copied().collect();
        collector.walk_stmts(&mut work, stmt_start, stmt_len, &mut vars, 0);
    }
    let mut worklist = collector.collected;
    for req in extra_requests {
        worklist.push((req.crate_name.clone(), req.item_name.clone(), req.concrete_type_args.clone()));
    }

    let mut instantiated: HashSet<(String, String, Vec<TypeId>)> = HashSet::new();
    let mut rewrites: HashMap<(String, Vec<TypeId>), SymbolId> = HashMap::new();
    let mut mono_fns: Vec<(FunctionDef, FnAttrFlags, bool, InlineHint)> = Vec::new();

    while let Some((cn, item, arg_tys)) = worklist.pop() {
        let Some(unit) = registry.get(&cn) else { continue; };
        let Some((up_idx, up_fn, exp_opt)) = find_upstream_fn(unit, &item) else { continue; };
        let cold_attrs = unit.cold.fn_attrs(up_idx);
        let inline_hint = exp_opt
            .map(|e| e.inline_hint)
            .filter(|&h| h != InlineHint::None)
            .unwrap_or(cold_attrs.inline_hint);
        let is_generic = up_fn.is_generic || exp_opt.is_some_and(|e| e.is_generic);
        let is_inline = inline_hint == InlineHint::Always;

        let qname = qual_name(&cn, &item);
        let qsym = work.symbols.intern(&qname);

        if !is_generic && !is_inline {
            let Some(exp) = exp_opt else { continue; };
            let link_name = if !exp.link_name.is_empty() {
                exp.link_name.clone()
            } else {
                mangle_crate_pub_symbol(unit.blob.header.crate_svh, &unit.blob.crate_name, "", &item)
            };
            let mut tmp = MonoAstRemapper::new(&cn, unit, &mut work, TypeId::UNKNOWN, &rewrites, &alias_map, registry);
            tmp.register_extern_fn_from_upstream(qsym, link_name, exp.abi, up_fn, cold_attrs.is_unsafe);
            continue;
        }

        if !instantiated.insert((cn.clone(), item.clone(), arg_tys.clone())) {
            continue;
        }
        let subst_ty = arg_tys.first().copied().unwrap_or(TypeId::I32);
        let mut remapper = MonoAstRemapper::new(&cn, unit, &mut work, subst_ty, &rewrites, &alias_map, registry);
        let (def, mono_sym, extra) = remapper.instantiate_fn(&item, &qname, qsym, &arg_tys, up_fn);
        worklist.extend(extra);
        rewrites.insert((qname, arg_tys), mono_sym);

        mono_fns.push((
            def,
            unit.blob.fn_attrs.get(up_idx).copied().unwrap_or_default(),
            cold_attrs.is_unsafe,
            inline_hint,
        ));
    }

    let mut rewriter = CallWalkCtx { alias_map: &alias_map, registry, collected: Vec::new(), rewrites: Some(&rewrites) };
    for i in 0..work.functions.len() {
        if work.functions[i].is_generic {
            continue;
        }
        let (stmt_start, stmt_len) = (work.functions[i].stmt_start, work.functions[i].stmt_len);
        let mut vars: HashMap<SymbolId, TypeId> = work.functions[i].params.iter().copied().collect();
        let (ns, nl) = rewriter.walk_stmts(&mut work, stmt_start, stmt_len, &mut vars, 0);
        work.functions[i].stmt_start = ns;
        work.functions[i].stmt_len = nl;
    }

    for (def, attrs, is_unsafe, inline_hint) in mono_fns {
        let fn_idx = work.functions.len();
        work.functions.push(def);
        work.set_fn_attrs(fn_idx, attrs);
        if is_unsafe {
            work.cold.set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
        }
        if inline_hint != InlineHint::None {
            work.cold.set_fn_attr(fn_idx, FnColdAttr::Inline(inline_hint));
        }
    }
    work
}

fn lower_prepared_module(table: &AstTable, opt: OptLevel, target: TargetTriple) -> MirModule {
    let mut functions = Vec::with_capacity(table.functions.len());
    let mut sym_to_fn = HashMap::new();
    let mut name_to_fn = HashMap::new();
    let mut entry_index = 0usize;
    let mut c_abi_ctx = super::c_abi::CAbiLowerCtx::new(target);
    c_abi_ctx.prepopulate_module(table, &[]);
    c_abi_ctx.preregister_module_c_fns(table, &[], None);

    let unwind_fns = super::std_rt::compute_catch_unwind_reachable(table, &[]);
    let mut extra_fns: Vec<MirFunction> = Vec::new();
    for func in &table.functions {
        if func.is_generic {
            continue;
        }
        let idx = functions.len();
        let raw_name = table.symbols.resolve(func.name);
        if raw_name == "main" {
            entry_index = idx;
        }
        let is_unwind = unwind_fns.contains(raw_name);
        let mf = super::compile_fn_with_unwind(
            table,
            &[],
            None,
            func,
            TypeId::I32,
            opt,
            true,
            0,
            Some(&mut c_abi_ctx),
            is_unwind,
            Some(&mut extra_fns),
        );
        sym_to_fn.insert(func.name, idx);
        name_to_fn.insert(mf.symbol_name.clone(), idx);
        functions.push(mf);
    }
    for ef in extra_fns {
        if !name_to_fn.contains_key(&ef.symbol_name) {
            let idx = functions.len();
            name_to_fn.insert(ef.symbol_name.clone(), idx);
            functions.push(ef);
        }
    }
    let vtables: Vec<MirVTable> = table
        .cold
        .pools()
        .vtable_specs
        .iter()
        .map(|spec| {
            let (sz, al) = if spec.concrete_align > 0 {
                (spec.concrete_size as u64, spec.concrete_align as u64)
            } else {
                let (s, a) = resolve_type_layout_mir(table, &[], spec.concrete_ty);
                (s as u64, a.max(1) as u64)
            };
            MirVTable {
                symbol_name: spec.symbol_name.clone(),
                concrete_size: sz,
                concrete_align: al,
                drop_fn: spec.drop_fn_name.map(|s| table.symbols.resolve(s).to_string()),
                methods: spec.method_fn_names.iter().map(|&s| table.symbols.resolve(s).to_string()).collect(),
            }
        })
        .collect();
    let mut module = MirModule {
        functions,
        entry_index,
        sym_to_fn,
        name_to_fn,
        vtables,
        extern_imports: c_abi_ctx.extern_imports,
        c_abi_sigs: c_abi_ctx.c_abi_sigs,
    };
    if opt == OptLevel::O2 {
        optimize_mir_module(&mut module);
    }
    module
}

/// Instantiates cross-crate generic functions/methods/structs & `#[inline]` functions into
/// monomorphized `MirFunction`s with deterministic `_RM_<sig_hash16>_<ident>` symbols, while
/// ensuring non-generic `pub` upstream functions lower as `MirExternImport` calls.
pub fn lower_with_extern_crates(
    downstream: &AstTable,
    registry: &ExternCrateRegistry,
    extra_requests: &[MonoInstantiationRequest],
    opt: OptLevel,
    target: TargetTriple,
) -> MirModule {
    let work = prepare_extern_mono_ast(downstream, registry, extra_requests);
    lower_prepared_module(&work, opt, target)
}

/// Convenience helper compiling a single cross-crate generic/`#[inline]` [`FunctionDef`]
/// directly into a standalone [`MirFunction`] named `_RM_<sig_hash16>_<ident>`.
pub fn instantiate_cross_crate_fn(
    unit: &UpstreamCrateUnit,
    item_name: &str,
    concrete_type_args: &[TypeId],
    opt: OptLevel,
) -> Option<MirFunction> {
    let mut table = AstTable::default();
    let reg = ExternCrateRegistry::from_blobs(&[unit.blob.clone()]).ok()?;
    let req = MonoInstantiationRequest {
        crate_name: unit.blob.crate_name.clone(),
        item_name: item_name.to_string(),
        concrete_type_args: concrete_type_args.to_vec(),
    };
    let dummy_sym = table.symbols.intern("__mono_probe");
    table.functions.push(FunctionDef {
        name: dummy_sym,
        name_span: Span::default(),
        params: Vec::new(),
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: Span::default(),
    });
    let mir = lower_with_extern_crates(&table, &reg, &[req], opt, TargetTriple::host());
    mir.functions.into_iter().find(|f| f.symbol_name.starts_with("_RM_"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ext_meta::ExternAbi;
    use crate::core::rmeta::{
        compute_crate_svh, encode_cold_meta_snapshot, CrateExportEntry, RmetaHeader, RUXM01_MAGIC,
        RUXM01_VERSION,
    };
    use crate::core::{BinaryOp, SymbolInterner};
    use crate::mir::ir::MirInst;

    fn build_upstream_unit() -> UpstreamCrateUnit {
        let mut syms = SymbolInterner::default();
        let mut pod = PodPool::default();
        let mut cold = AstColdMeta::new();

        // Generic fn `id<T>(x: T) -> T { return x; }`
        let id_sym = syms.intern("id");
        let x_sym = syms.intern("x");
        let x_expr = pod.push_expr(ExprView::Var(x_sym), Span::new(1, 2));
        let (id_s, id_l) = pod.push_stmts(&[(StmtView::Return(x_expr), Span::new(1, 3))]);

        // #[inline(always)] fn `add_one(v: i32) -> i32 { return v + 1; }`
        let add1_sym = syms.intern("add_one");
        let v_sym = syms.intern("v");
        let v_e = pod.push_expr(ExprView::Var(v_sym), Span::new(4, 5));
        let one_e = pod.push_expr(ExprView::IntLit(1), Span::new(6, 7));
        let sum_e = pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: v_e, rhs: one_e }, Span::new(4, 7));
        let (a1_s, a1_l) = pod.push_stmts(&[(StmtView::Return(sum_e), Span::new(4, 8))]);
        cold.set_fn_attr(1, FnColdAttr::Inline(InlineHint::Always));

        // Non-generic pub fn `ext_mul(a: i32, b: i32) -> i32`
        let mul_sym = syms.intern("ext_mul");
        let a_sym = syms.intern("a");
        let b_sym = syms.intern("b");

        // Generic struct `Boxed<T> { val: T }`
        let boxed_sym = syms.intern("Boxed");
        let val_sym = syms.intern("val");
        let structs = vec![StructDef {
            name: boxed_sym,
            name_span: Span::default(),
            fields: vec![StructFieldDef { name: val_sym, ty: TypeId::GENERIC_T, offset_bytes: 0, slot_index: 0, span: Span::default() }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: Span::default(),
        }];

        // Generic fn `wrap<T>(x: T) -> Boxed<T> { return Boxed { val: x }; }`
        let wrap_sym = syms.intern("wrap");
        let wx_e = pod.push_expr(ExprView::Var(x_sym), Span::new(8, 9));
        let (w_ls, w_ll) = pod.push_expr_list(&[wx_e]);
        let st_init = pod.push_expr(ExprView::StructInit { struct_name: boxed_sym, list_start: w_ls, list_len: w_ll }, Span::new(8, 10));
        let (wr_s, wr_l) = pod.push_stmts(&[(StmtView::Return(st_init), Span::new(8, 11))]);

        let functions = vec![
            FunctionDef {
                name: id_sym, name_span: Span::default(), params: vec![(x_sym, TypeId::GENERIC_T)],
                return_ty: TypeId::GENERIC_T, is_generic: true, receiver_struct: None, receiver_borrow: None,
                self_read_mask: 0, self_write_mask: 0, stmt_start: id_s, stmt_len: id_l, span: Span::default(),
            },
            FunctionDef {
                name: add1_sym, name_span: Span::default(), params: vec![(v_sym, TypeId::I32)],
                return_ty: TypeId::I32, is_generic: false, receiver_struct: None, receiver_borrow: None,
                self_read_mask: 0, self_write_mask: 0, stmt_start: a1_s, stmt_len: a1_l, span: Span::default(),
            },
            FunctionDef {
                name: mul_sym, name_span: Span::default(), params: vec![(a_sym, TypeId::I32), (b_sym, TypeId::I32)],
                return_ty: TypeId::I32, is_generic: false, receiver_struct: None, receiver_borrow: None,
                self_read_mask: 0, self_write_mask: 0, stmt_start: 0, stmt_len: 0, span: Span::default(),
            },
            FunctionDef {
                name: wrap_sym, name_span: Span::default(), params: vec![(x_sym, TypeId::GENERIC_T)],
                return_ty: TypeId::struct_type(0), is_generic: true, receiver_struct: None, receiver_borrow: None,
                self_read_mask: 0, self_write_mask: 0, stmt_start: wr_s, stmt_len: wr_l, span: Span::default(),
            },
        ];

        let svh = compute_crate_svh("math_dep", None, &[], &[]);
        let exports = vec![
            CrateExportEntry {
                kind: ExportItemKind::Function, item_idx: 0, name_sym: id_sym,
                link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "id"),
                abi: ExternAbi::Rust, inline_hint: InlineHint::None, is_generic: true, sig_hash: 101,
            },
            CrateExportEntry {
                kind: ExportItemKind::Function, item_idx: 1, name_sym: add1_sym,
                link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "add_one"),
                abi: ExternAbi::Rust, inline_hint: InlineHint::Always, is_generic: false, sig_hash: 102,
            },
            CrateExportEntry {
                kind: ExportItemKind::Function, item_idx: 2, name_sym: mul_sym,
                link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "ext_mul"),
                abi: ExternAbi::Rust, inline_hint: InlineHint::None, is_generic: false, sig_hash: 103,
            },
            CrateExportEntry {
                kind: ExportItemKind::Function, item_idx: 3, name_sym: wrap_sym,
                link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "wrap"),
                abi: ExternAbi::Rust, inline_hint: InlineHint::None, is_generic: true, sig_hash: 104,
            },
        ];
        let ruxast_bytes = pod.encode_ruxast_full_snapshot();
        let cold_bytes = encode_cold_meta_snapshot(&cold);
        let blob = CrateMetadataBlob {
            header: RmetaHeader {
                magic: RUXM01_MAGIC, version: RUXM01_VERSION, target_id: 0, crate_type: 2, edition: 21, flags: 0,
                crate_svh: svh, crate_name_off: 64, crate_name_len: 8, exports_off: 0, exports_len: 0,
                ruxast_off: 0, ruxast_len: ruxast_bytes.len() as u32, cold_off: 0, cold_len: cold_bytes.len() as u32, header_checksum: 0,
            },
            crate_name: "math_dep".to_string(),
            deps: Vec::new(),
            link_libs: Vec::new(),
            symbols: syms.iter_strings().to_vec(),
            exports, functions, fn_attrs: Vec::new(), structs, enums: Vec::new(),
            traits: Vec::new(), trait_impls: Vec::new(), constants: Vec::new(), imports: Vec::new(),
            macro_rules: Vec::new(), fn_param_borrows: Vec::new(), fn_param_muts: Vec::new(),
            fn_ret_borrows: Vec::new(), struct_has_drop: Vec::new(), struct_field_borrows: Vec::new(),
            ruxast_bytes, cold_bytes,
        };
        UpstreamCrateUnit::from_blob(blob).expect("decode unit")
    }

    #[test]
    fn cross_crate_generic_inline_mono_and_extern_pub_lowering() {
        let unit = build_upstream_unit();
        let reg = ExternCrateRegistry::from_blobs(&[unit.blob.clone()]).expect("registry");

        let mut downstream = AstTable::default();
        let id_sym = downstream.symbols.intern("math_dep::id");
        let add1_sym = downstream.symbols.intern("math_dep::add_one");
        let mul_sym = downstream.symbols.intern("math_dep::ext_mul");
        let main_sym = downstream.symbols.intern("main");

        let c10 = downstream.pod.push_expr(ExprView::IntLit(10), Span::default());
        let (a0_s, a0_c) = downstream.pod.push_expr_list(&[c10]);
        let call_id_i32 = downstream.pod.push_expr(ExprView::Call { callee: id_sym, list_start: a0_s, arg_count: a0_c }, Span::default());

        let (a1_s, a1_c) = downstream.pod.push_expr_list(&[call_id_i32]);
        let call_add1 = downstream.pod.push_expr(ExprView::Call { callee: add1_sym, list_start: a1_s, arg_count: a1_c }, Span::default());

        let c2 = downstream.pod.push_expr(ExprView::IntLit(2), Span::default());
        let (a2_s, a2_c) = downstream.pod.push_expr_list(&[call_add1, c2]);
        let call_mul = downstream.pod.push_expr(ExprView::Call { callee: mul_sym, list_start: a2_s, arg_count: a2_c }, Span::default());

        let (ms, ml) = downstream.pod.push_stmts(&[(StmtView::Return(call_mul), Span::default())]);
        downstream.functions.push(FunctionDef {
            name: main_sym, name_span: Span::default(), params: Vec::new(), return_ty: TypeId::I32,
            is_generic: false, receiver_struct: None, receiver_borrow: None, self_read_mask: 0, self_write_mask: 0,
            stmt_start: ms, stmt_len: ml, span: Span::default(),
        });

        let extra = [
            MonoInstantiationRequest { crate_name: "math_dep".into(), item_name: "wrap".into(), concrete_type_args: vec![TypeId::I32] },
            MonoInstantiationRequest { crate_name: "math_dep".into(), item_name: "wrap".into(), concrete_type_args: vec![TypeId::BOOL] },
        ];
        let mir = lower_with_extern_crates(&downstream, &reg, &extra, OptLevel::O0, TargetTriple::X86_64Linux);

        let mono_id = mir.functions.iter().find(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("id"))
            .expect("monomorphized _RM_* id function");
        let mono_add1 = mir.functions.iter().find(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("add_one"))
            .expect("monomorphized _RM_* add_one function");
        let mono_wraps: Vec<&MirFunction> = mir.functions.iter()
            .filter(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("wrap"))
            .collect();
        assert_eq!(mono_wraps.len(), 2, "distinct concrete type instantiations must produce distinct _RM_* symbols");
        assert_ne!(mono_wraps[0].symbol_name, mono_wraps[1].symbol_name);
        assert!(mono_id.symbol_name.starts_with("_RM_"));
        assert!(mono_add1.symbol_name.starts_with("_RM_"));

        let ext_imp = mir.extern_imports.iter().find(|imp| imp.link_name.contains("ext_mul"))
            .expect("MirExternImport for non-generic pub fn");
        assert!(ext_imp.link_name.starts_with("_R"));
        assert_eq!(ext_imp.abi, ExternAbi::Rust);

        let main_fn = &mir.functions[mir.entry_index];
        assert!(main_fn.insts.iter().any(|inst| matches!(inst, MirInst::CallExtern { .. })));

        let solo = instantiate_cross_crate_fn(&unit, "id", &[TypeId::I32], OptLevel::O0).expect("solo");
        assert_eq!(solo.symbol_name, mono_id.symbol_name);
    }
}
