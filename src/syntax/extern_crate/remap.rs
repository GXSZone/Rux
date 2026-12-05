//! Upstream item injection into downstream `AstTable` and `ColdMeta`.

use super::remap_ast::CrateAstRemapper;
use super::table::{
    up_sym_str, ExternCrateTable, InjectedExternState, StagedExternFnTemplate,
};
use crate::core::cold_meta::{
    ColdReprTarget, FnColdAttr, FnTraitBoundsMeta, InlineHint, ProcMacroMeta, TraitDefExt,
    TraitExtEntry, TraitExtKey, TraitImplExt, TraitMethodSig, UnionDef,
};
use crate::core::ext_meta::ExternFnDecl;
use crate::core::pod_ast::{
    AstTable, ConstDef, EnumDef, EnumVariantDef, FunctionDef, FunctionSignature, ImportDecl,
    StructDef, TraitDef, TraitImplDef,
};
use crate::core::rmeta::{
    is_implicit_std_item_name, mangle_crate_pub_symbol, CrateExportEntry, ExportItemKind,
};
use crate::core::{
    Span, StructFieldDef, SymbolId, TypeId, FN_FLAG_EXPORTED, FN_FLAG_EXTERN,
};
use std::collections::HashMap;

impl<'a> CrateAstRemapper<'a> {
    fn preallocate_types(&mut self, dst_imports: &mut Vec<SymbolId>) {
        for (up_idx, st) in self.blob.structs.iter().enumerate() {
            let raw = up_sym_str(self.blob, st.name);
            if is_implicit_std_item_name(raw) {
                let raw_sym = self.dst.symbols.intern(raw);
                if let Some(pos) = self.dst.structs.iter().position(|d| d.name == raw_sym) {
                    self.struct_map.insert(up_idx, pos);
                }
                continue;
            }
            let name = self.remap_qual_sym(st.name);
            dst_imports.push(name);
            let pos = self
                .dst
                .structs
                .iter()
                .position(|d| d.name == name)
                .unwrap_or_else(|| {
                    let i = self.dst.structs.len();
                    self.dst.structs.push(StructDef {
                        name,
                        name_span: st.name_span,
                        fields: Vec::new(),
                        size_bytes: st.size_bytes,
                        align_bytes: st.align_bytes,
                        total_slots: st.total_slots,
                        is_copy: st.is_copy,
                        span: st.span,
                    });
                    i
                });
            self.struct_map.insert(up_idx, pos);
        }
        for (up_idx, en) in self.blob.enums.iter().enumerate() {
            let raw = up_sym_str(self.blob, en.name);
            if is_implicit_std_item_name(raw) {
                let raw_sym = self.dst.symbols.intern(raw);
                if let Some(pos) = self.dst.enums.iter().position(|d| d.name == raw_sym) {
                    self.enum_map.insert(up_idx, pos);
                }
                continue;
            }
            let name = self.remap_qual_sym(en.name);
            dst_imports.push(name);
            let pos = self
                .dst
                .enums
                .iter()
                .position(|d| d.name == name)
                .unwrap_or_else(|| {
                    let i = self.dst.enums.len();
                    self.dst.enums.push(EnumDef {
                        name,
                        name_span: en.name_span,
                        variants: Vec::new(),
                        max_payload_slots: en.max_payload_slots,
                        total_slots: en.total_slots,
                        span: en.span,
                    });
                    i
                });
            self.enum_map.insert(up_idx, pos);
        }
        let mut next_union_idx = self.dst.cold.pools().unions.len();
        for (up_idx, un) in self.up_cold.pools().unions.iter().enumerate() {
            let name = self.remap_qual_sym(un.name);
            dst_imports.push(name);
            if let Some(existing) = self
                .dst
                .cold
                .pools()
                .unions
                .iter()
                .position(|d| d.name == name)
            {
                self.union_map.insert(up_idx, existing);
                self.pending_unions.push((up_idx, false));
            } else {
                self.union_map.insert(up_idx, next_union_idx);
                next_union_idx += 1;
                self.pending_unions.push((up_idx, true));
            }
        }
    }

    fn populate_types_and_traits(
        &mut self,
        dst_imports: &mut Vec<SymbolId>,
        state: &mut InjectedExternState,
    ) {
        for up_idx in 0..self.blob.structs.len() {
            if is_implicit_std_item_name(up_sym_str(self.blob, self.blob.structs[up_idx].name)) {
                continue;
            }
            let st = self.blob.structs[up_idx].clone();
            let dst_idx = self.struct_map[&up_idx];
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
            self.dst.structs[dst_idx].fields = fields;
            self.dst.structs[dst_idx].size_bytes = st.size_bytes;
            self.dst.structs[dst_idx].align_bytes = st.align_bytes;
            self.dst.structs[dst_idx].total_slots = st.total_slots;
            self.dst.structs[dst_idx].is_copy = st.is_copy;
            self.dst.set_struct_has_drop(
                dst_idx,
                self.blob
                    .struct_has_drop
                    .get(up_idx)
                    .copied()
                    .unwrap_or(false),
            );
            if let Some(b) = self.blob.struct_field_borrows.get(up_idx).cloned() {
                self.dst.set_struct_field_borrows(dst_idx, b);
            }
            let repr = self.up_cold.repr(ColdReprTarget::Struct(up_idx));
            self.dst
                .cold
                .set_repr(ColdReprTarget::Struct(dst_idx), repr);
        }
        for up_idx in 0..self.blob.enums.len() {
            if is_implicit_std_item_name(up_sym_str(self.blob, self.blob.enums[up_idx].name)) {
                continue;
            }
            let en = self.blob.enums[up_idx].clone();
            let dst_idx = self.enum_map[&up_idx];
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
            self.dst.enums[dst_idx].variants = variants;
            self.dst.enums[dst_idx].max_payload_slots = en.max_payload_slots;
            self.dst.enums[dst_idx].total_slots = en.total_slots;
            let repr = self.up_cold.repr(ColdReprTarget::Enum(up_idx));
            self.dst.cold.set_repr(ColdReprTarget::Enum(dst_idx), repr);
        }
        let pending_unions = self.pending_unions.clone();
        for (up_idx, should_push) in pending_unions {
            if !should_push {
                continue;
            }
            let Some(un) = self.up_cold.union_def(up_idx).cloned() else {
                continue;
            };
            let name = self.remap_qual_sym(un.name);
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
            self.dst.cold.push_union(UnionDef {
                name,
                name_span: un.name_span,
                fields,
                size_bytes: un.size_bytes,
                align_bytes: un.align_bytes,
                total_slots: un.total_slots,
                repr: un.repr,
                span: un.span,
            });
        }
        for tr in &self.blob.traits.clone() {
            if is_implicit_std_item_name(up_sym_str(self.blob, tr.name)) {
                continue;
            }
            let name = self.remap_qual_sym(tr.name);
            dst_imports.push(name);
            let required_methods = tr
                .required_methods
                .iter()
                .map(|&m| self.remap_sym(m))
                .collect();
            let dst_trait_idx = self
                .dst
                .traits
                .iter()
                .position(|t| t.name == name)
                .unwrap_or_else(|| {
                    let i = self.dst.traits.len();
                    self.dst.traits.push(TraitDef {
                        name,
                        name_span: tr.name_span,
                        required_methods,
                        span: tr.span,
                    });
                    i
                }) as u32;
            if let Some(ext) = self.up_cold.find_trait_ext(TraitExtKey::Name(tr.name)).cloned() {
                let methods = ext
                    .methods
                    .iter()
                    .map(|m| TraitMethodSig {
                        name: self.remap_sym(m.name),
                        generic_params: m
                            .generic_params
                            .iter()
                            .map(|g| self.remap_generic_param(g, 0))
                            .collect(),
                        receiver_borrow: m.receiver_borrow,
                        takes_self_value: m.takes_self_value,
                        param_names: m.param_names.iter().map(|&s| self.remap_sym(s)).collect(),
                        param_types: m
                            .param_types
                            .iter()
                            .map(|&t| self.remap_type(t, 0))
                            .collect(),
                        return_ty: self.remap_type(m.return_ty, 0),
                        where_clauses: m
                            .where_clauses
                            .iter()
                            .map(|w| self.remap_where_pred(w, 0))
                            .collect(),
                        default_body_tokens: m.default_body_tokens.clone(),
                        is_unsafe: m.is_unsafe,
                        span: m.span,
                    })
                    .collect();
                let trait_ext = TraitDefExt {
                    trait_idx: dst_trait_idx,
                    name,
                    generic_params: ext
                        .generic_params
                        .iter()
                        .map(|g| self.remap_generic_param(g, 0))
                        .collect(),
                    super_traits: ext
                        .super_traits
                        .iter()
                        .map(|b| self.remap_trait_bound(b, 0))
                        .collect(),
                    where_clauses: ext
                        .where_clauses
                        .iter()
                        .map(|w| self.remap_where_pred(w, 0))
                        .collect(),
                    assoc_types: ext
                        .assoc_types
                        .iter()
                        .map(|a| self.remap_assoc_type(a, 0))
                        .collect(),
                    methods,
                    is_unsafe: ext.is_unsafe,
                    is_auto: ext.is_auto,
                    span: ext.span,
                };
                self.dst
                    .cold
                    .register_trait_ext(TraitExtEntry::Trait(trait_ext));
            }
        }
        for ti in &self.blob.trait_impls.clone() {
            let raw_tr = up_sym_str(self.blob, ti.trait_name);
            let raw_st = up_sym_str(self.blob, ti.struct_name);
            if is_implicit_std_item_name(raw_tr) || is_implicit_std_item_name(raw_st) {
                continue;
            }
            let def = TraitImplDef {
                trait_name: self.remap_qual_sym(ti.trait_name),
                struct_name: self.remap_qual_sym(ti.struct_name),
                implemented_methods: ti
                    .implemented_methods
                    .iter()
                    .map(|&s| self.remap_sym(s))
                    .collect(),
                span: ti.span,
            };
            state
                .imported_trait_impls
                .push((self.crate_name.to_string(), def));
        }
        const EXTERN_IMPL_IDX_BASE: u32 = 0x4000_0000;
        let mut next_impl_idx = EXTERN_IMPL_IDX_BASE.max(
            self.dst
                .cold
                .pools()
                .trait_impl_exts
                .iter()
                .map(|e| e.impl_idx.saturating_add(1))
                .max()
                .unwrap_or(EXTERN_IMPL_IDX_BASE),
        );
        for imp_ext in self.up_cold.pools().trait_impl_exts.to_vec() {
            let raw_tr = up_sym_str(self.blob, imp_ext.trait_name);
            let raw_tg = up_sym_str(self.blob, imp_ext.target_name);
            if is_implicit_std_item_name(raw_tr) || is_implicit_std_item_name(raw_tg) {
                continue;
            }
            let impl_idx = next_impl_idx;
            next_impl_idx += 1;
            let remapped_imp = TraitImplExt {
                impl_idx,
                trait_name: self.remap_qual_sym(imp_ext.trait_name),
                trait_args: imp_ext
                    .trait_args
                    .iter()
                    .map(|&t| self.remap_type(t, 0))
                    .collect(),
                target_ty: self.remap_type(imp_ext.target_ty, 0),
                target_name: self.remap_qual_sym(imp_ext.target_name),
                generic_params: imp_ext
                    .generic_params
                    .iter()
                    .map(|g| self.remap_generic_param(g, 0))
                    .collect(),
                where_clauses: imp_ext
                    .where_clauses
                    .iter()
                    .map(|w| self.remap_where_pred(w, 0))
                    .collect(),
                assoc_types: imp_ext
                    .assoc_types
                    .iter()
                    .map(|a| self.remap_assoc_type(a, 0))
                    .collect(),
                is_negative: imp_ext.is_negative,
                is_unsafe: imp_ext.is_unsafe,
                span: imp_ext.span,
            };
            self.dst
                .cold
                .register_trait_ext(TraitExtEntry::TraitImpl(remapped_imp));
        }
        for c in &self.blob.constants.clone() {
            let name = self.remap_qual_sym(c.name);
            if !self.dst.constants.iter().any(|existing| existing.name == name) {
                self.dst.constants.push(ConstDef {
                    name,
                    value: c.value,
                    span: c.span,
                });
            }
        }
    }

    fn inject_functions_and_macros(&mut self, state: &mut InjectedExternState) {
        let export_by_fn_idx: HashMap<usize, CrateExportEntry> = self
            .blob
            .exports
            .iter()
            .filter(|e| e.kind == ExportItemKind::Function)
            .map(|e| (e.item_idx as usize, e.clone()))
            .collect();

        for up_idx in 0..self.blob.functions.len() {
            let func = self.blob.functions[up_idx].clone();
            let raw_fn_name = up_sym_str(self.blob, func.name);
            if is_implicit_std_item_name(raw_fn_name) {
                continue;
            }
            let exp_opt = export_by_fn_idx.get(&up_idx).cloned();
            let cold_attrs = self.up_cold.fn_attrs(up_idx);
            let inline_hint = exp_opt
                .as_ref()
                .map(|e| e.inline_hint)
                .filter(|&h| h != InlineHint::None)
                .unwrap_or(cold_attrs.inline_hint);
            let is_generic = func.is_generic || exp_opt.as_ref().is_some_and(|e| e.is_generic);
            let is_inline = inline_hint == InlineHint::Always;

            let qual_sym = self.remap_qual_sym(func.name);
            let qual_name = self.dst.symbols.resolve(qual_sym).to_string();
            let remapped_params: Vec<(SymbolId, TypeId)> = func
                .params
                .iter()
                .map(|&(ps, pt)| (self.remap_sym(ps), self.remap_type(pt, 0)))
                .collect();
            let remapped_ret = self.remap_type(func.return_ty, 0);
            let remapped_recv_struct = func
                .receiver_struct
                .and_then(|s| self.struct_map.get(&s).copied());

            if is_generic || is_inline {
                let (stmt_start, stmt_len) =
                    self.remap_stmt_range(func.stmt_start, func.stmt_len, 0);
                let new_def = FunctionDef {
                    name: qual_sym,
                    name_span: func.name_span,
                    params: remapped_params,
                    return_ty: remapped_ret,
                    is_generic,
                    receiver_struct: remapped_recv_struct,
                    receiver_borrow: func.receiver_borrow,
                    self_read_mask: func.self_read_mask,
                    self_write_mask: func.self_write_mask,
                    stmt_start,
                    stmt_len,
                    span: func.span,
                };
                let dst_fn_idx = if let Some(pos) = self
                    .dst
                    .functions
                    .iter()
                    .position(|e| e.name == qual_sym)
                {
                    self.dst.functions[pos] = new_def.clone();
                    pos
                } else {
                    let pos = self.dst.functions.len();
                    self.dst.functions.push(new_def.clone());
                    pos
                };
                if let Some(bounds) = self.up_cold.fn_trait_bounds(up_idx).cloned() {
                    let remapped_bounds = FnTraitBoundsMeta {
                        fn_idx: dst_fn_idx as u32,
                        generic_params: bounds
                            .generic_params
                            .iter()
                            .map(|g| self.remap_generic_param(g, 0))
                            .collect(),
                        where_clauses: bounds
                            .where_clauses
                            .iter()
                            .map(|w| self.remap_where_pred(w, 0))
                            .collect(),
                        span: bounds.span,
                    };
                    self.dst
                        .cold
                        .register_trait_ext(TraitExtEntry::FnBounds(remapped_bounds));
                }
                if cold_attrs.is_unsafe {
                    self.dst
                        .cold
                        .set_fn_attr(dst_fn_idx, FnColdAttr::Unsafe(true));
                }
                if inline_hint != InlineHint::None {
                    self.dst
                        .cold
                        .set_fn_attr(dst_fn_idx, FnColdAttr::Inline(inline_hint));
                }
                self.dst.set_fn_attrs(
                    dst_fn_idx,
                    self.blob.fn_attrs.get(up_idx).copied().unwrap_or_default(),
                );
                if let Some(pb) = self.blob.fn_param_borrows.get(up_idx).cloned() {
                    self.dst.set_fn_param_borrows(dst_fn_idx, pb);
                }
                if let Some(pm) = self.blob.fn_param_muts.get(up_idx).cloned() {
                    self.dst.set_fn_param_muts(dst_fn_idx, pm);
                }
                if let Some(rb) = self.blob.fn_ret_borrows.get(up_idx).copied() {
                    self.dst.set_fn_ret_borrow(dst_fn_idx, rb);
                }
                state.staged_templates.push(StagedExternFnTemplate {
                    crate_name: self.crate_name.to_string(),
                    qual_name,
                    upstream_fn_idx: up_idx,
                    downstream_fn_idx: dst_fn_idx,
                    def: new_def,
                    inline_hint,
                    is_generic,
                });
                continue;
            }

            let Some(exp) = exp_opt else {
                continue;
            };
            let link_name = if !exp.link_name.is_empty() {
                exp.link_name
            } else {
                mangle_crate_pub_symbol(
                    self.blob.header.crate_svh,
                    &self.blob.crate_name,
                    "",
                    up_sym_str(self.blob, func.name),
                )
            };
            let param_tys: Vec<TypeId> = remapped_params
                .iter()
                .enumerate()
                .map(|(pidx, &(_, t))| {
                    let borrow = self
                        .blob
                        .fn_param_borrows
                        .get(up_idx)
                        .and_then(|v| v.get(pidx))
                        .copied()
                        .flatten()
                        .or_else(|| (pidx == 0).then_some(func.receiver_borrow).flatten());
                    if let Some(bk) = borrow {
                        if !t.is_explicit_ref() {
                            return TypeId::ref_of_elem(t, bk);
                        }
                    }
                    t
                })
                .collect();
            self.dst.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
                local_name: qual_sym,
                link_name,
                lib_name: Some(self.crate_name.to_string()),
                abi: exp.abi,
                params: param_tys,
                return_ty: remapped_ret,
                is_variadic: false,
                is_unsafe: cold_attrs.is_unsafe,
                span: func.span,
            });
            let stub = FunctionDef {
                name: qual_sym,
                name_span: func.name_span,
                params: remapped_params,
                return_ty: remapped_ret,
                is_generic: false,
                receiver_struct: remapped_recv_struct,
                receiver_borrow: func.receiver_borrow,
                self_read_mask: func.self_read_mask,
                self_write_mask: func.self_write_mask,
                stmt_start: 0,
                stmt_len: 0,
                span: func.span,
            };
            let mut sig = self.dst.signature(&qual_name, Some(&stub));
            sig.set_fn_flag(FN_FLAG_EXTERN, true);
            sig.set_fn_flag(FN_FLAG_EXPORTED, true);
            if cold_attrs.is_unsafe {
                sig.set_fn_flag(FunctionSignature::FN_FLAG_UNSAFE, true);
            }
            state.extern_fn_sigs.insert(qual_sym, sig);
        }

        for mr in &self.blob.macro_rules {
            state.macro_rules_sources.push((
                self.crate_name.to_string(),
                mr.name.clone(),
                mr.raw_source.clone(),
            ));
        }
        for pm in self.up_cold.pools().proc_macro_defs.to_vec() {
            let remapped = ProcMacroMeta {
                kind: pm.kind,
                macro_name: self.remap_sym(pm.macro_name),
                fn_name: self.remap_qual_sym(pm.fn_name),
                fn_idx: pm.fn_idx,
                helper_attrs: pm
                    .helper_attrs
                    .iter()
                    .map(|&s| self.remap_sym(s))
                    .collect(),
                span: pm.span,
            };
            self.dst.cold.push_proc_macro(remapped.clone());
            state
                .proc_macros
                .push((self.crate_name.to_string(), remapped));
        }
    }
}

/// Injects exported structs, enums, unions, traits, constants, non-generic extern fn decls,
/// staged generic/`#[inline]` AST templates, `macro_rules!`, and `ProcMacroMeta` into `dst`.
pub fn inject_extern_crate_items(
    externs: &ExternCrateTable,
    dst: &mut AstTable,
) -> InjectedExternState {
    let mut state = InjectedExternState::default();
    for entry in externs.iter() {
        for lib in &entry.blob.link_libs {
            dst.cold.pools_mut().ext.register_link_lib(lib.clone());
        }
        let crate_sym = dst.symbols.intern(&entry.crate_name);
        let mut imported_syms = Vec::new();
        {
            let mut remapper = CrateAstRemapper::new(
                &entry.crate_name,
                &entry.blob,
                &entry.pod,
                &entry.cold,
                dst,
            );
            remapper.preallocate_types(&mut imported_syms);
            remapper.populate_types_and_traits(&mut imported_syms, &mut state);
            remapper.inject_functions_and_macros(&mut state);
        }
        for sym in imported_syms {
            if !dst
                .imports
                .iter()
                .any(|imp| imp.module_name == crate_sym && imp.item_name == Some(sym))
            {
                dst.imports.push(ImportDecl {
                    module_name: crate_sym,
                    item_name: Some(sym),
                    span: Span::default(),
                });
            }
        }
    }
    super::dyn_coerce::coerce_extern_dyn_calls(dst);
    state
}
