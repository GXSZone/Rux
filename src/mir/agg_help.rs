//! Read-only cross-module AST callee & aggregate layout resolution helpers for MIR lowering.
//!
//! Boundary invariant: depends solely on `crate::core` (never referencing `super::FnLowerer`).

use crate::core::cold_meta::{ColdReprTarget};
use crate::core::layout::{
    primitive_size_align, FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind,
};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef};
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::mir) struct CompositeFieldLayout {
    pub slot_index: u16,
    pub offset_bytes: u32,
    pub ty: TypeId,
    pub is_packed_or_union: bool,
}

const TYPE_INTERNED_TAG: u32 = 0x8000_0000;

/// Resolves normalized `AssocProj`, `ImplTrait`, and wrapped `TypeId`s to concrete types.
///
/// Fast-path avoids cold metadata lookups for non-interned scalar/struct/enum/vec/map types.
#[inline(always)]
pub(in crate::mir) fn resolve_mir_type(table: &AstTable, ty: TypeId) -> TypeId {
    if (ty.0 & TYPE_INTERNED_TAG) == 0 && ty != TypeId::SELF_TYPE {
        return ty;
    }
    resolve_mir_type_cold(table, ty, None, 0)
}

fn resolve_mir_type_cold(
    table: &AstTable,
    ty: TypeId,
    self_ty: Option<TypeId>,
    depth: usize,
) -> TypeId {
    if depth >= 16 {
        return ty;
    }
    if ty == TypeId::SELF_TYPE {
        return self_ty.map_or(ty, |st| resolve_mir_type_cold(table, st, None, depth + 1));
    }
    if let Some(inner) = ty.pin_inner_ty() {
        return resolve_mir_type_cold(table, inner, self_ty, depth + 1);
    }
    if (ty.0 & TYPE_INTERNED_TAG) == 0 {
        return ty;
    }
    if let Some(meta) = table.cold.find_assoc_proj_by_type(ty) {
        let base_self = resolve_mir_type_cold(table, meta.self_ty, self_ty, depth + 1);
        if let Some(resolved) = meta.resolved_ty {
            if resolved != ty {
                return resolve_mir_type_cold(table, resolved, Some(base_self), depth + 1);
            }
        }
        return ty;
    }
    if let Some(meta) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = meta.resolved_ty {
            if resolved != ty {
                return resolve_mir_type_cold(table, resolved, self_ty, depth + 1);
            }
        }
        return ty;
    }
    if ty.is_explicit_ref() {
        if let Some(bk) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            let resolved_inner = resolve_mir_type_cold(table, inner, self_ty, depth + 1);
            if resolved_inner != inner {
                return TypeId::ref_of_elem(resolved_inner, bk);
            }
        }
        return ty;
    }
    if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
        let resolved_inner = resolve_mir_type_cold(table, inner, self_ty, depth + 1);
        if resolved_inner != inner {
            return TypeId::raw_ptr_of(resolved_inner, mutable);
        }
        return ty;
    }
    match ty.classify() {
        TypeKind::Array(elem, len) => {
            let resolved_elem = resolve_mir_type_cold(table, elem, self_ty, depth + 1);
            if resolved_elem != elem {
                TypeId::array_of(resolved_elem, len as u32)
            } else {
                ty
            }
        }
        TypeKind::Vec(elem) => {
            let resolved_elem = resolve_mir_type_cold(table, elem, self_ty, depth + 1);
            if resolved_elem != elem {
                TypeId::vec_of(resolved_elem)
            } else {
                ty
            }
        }
        TypeKind::Map(k, v) => {
            let rk = resolve_mir_type_cold(table, k, self_ty, depth + 1);
            let rv = resolve_mir_type_cold(table, v, self_ty, depth + 1);
            if rk != k || rv != v {
                TypeId::map_of(rk, rv)
            } else {
                ty
            }
        }
        _ => ty,
    }
}

#[inline]
pub(in crate::mir) fn ty_byte_width_and_signed(ty: TypeId) -> Option<(u8, bool)> {
    let bare = ty.strip_ref();
    if ty.is_dyn_fat_ptr() || bare.is_dyn_fat_ptr() || bare.is_dyn_trait() {
        return None;
    }
    if bare.is_raw_ptr() {
        return Some((8, false));
    }
    match bare {
        TypeId::I8 => Some((1, true)),
        TypeId::U8 | TypeId::BOOL => Some((1, false)),
        TypeId::I16 => Some((2, true)),
        TypeId::U16 => Some((2, false)),
        TypeId::I32 => Some((4, true)),
        TypeId::U32 | TypeId::CHAR => Some((4, false)),
        TypeId::I64 | TypeId::ISIZE => Some((8, true)),
        TypeId::U64 | TypeId::USIZE => Some((8, false)),
        _ => None,
    }
}

#[inline]
pub(in crate::mir) fn subword_array_elem_bytes(elem: TypeId) -> Option<(u8, bool)> {
    ty_byte_width_and_signed(elem).filter(|&(w, _)| w < 4)
}

pub(in crate::mir) fn resolve_tuple_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    tuple_idx: u32,
    depth: usize,
) -> Option<super::b2_meta::TupleLayoutInfo> {
    super::b2_meta::resolve_tuple_layout_with(table, all_modules, tuple_idx, depth, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, all_modules, ety, d)
    })
}

pub(in crate::mir) fn resolve_type_layout_mir_depth(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
    depth: usize,
) -> Option<(u32, u32)> {
    if depth > 16 {
        return None;
    }
    let ty = resolve_mir_type(table, ty);
    if let Some(pair) = primitive_size_align(ty).or_else(|| {
        super::b2_meta::b2_type_layout_with(table, all_modules, ty, depth, &mut |t, ety, d| {
            resolve_type_layout_mir_depth(t, all_modules, ety, d)
        })
    }) {
        return Some(pair);
    }
    if let Some((_, w)) = ty.strip_ref().atomic_info() {
        return Some((w as u32, w as u32));
    }
    if ty.strip_ref() == TypeId::ORDERING {
        return Some((4, 4));
    }
    match ty.classify() {
        TypeKind::Array(elem, len) => {
            let (es, ea) = resolve_type_layout_mir_depth(table, all_modules, elem, depth + 1)?;
            let count = u32::try_from(len).ok()?;
            Some((es.checked_mul(count)?, ea))
        }
        TypeKind::Struct(sidx) => {
            let sdef = table.structs.get(sidx)?;
            let repr = table.cold.repr(ColdReprTarget::Struct(sidx));
            let mut inputs = Vec::with_capacity(sdef.fields.len());
            for f in &sdef.fields {
                let (sz, al) = resolve_type_layout_mir_depth(table, all_modules, f.ty, depth + 1)?;
                inputs.push(FieldLayoutInput::new(f.ty, sz, al));
            }
            let opts = LayoutOptions {
                preserve_decl_order: repr.kind == ReprKind::C,
            };
            LayoutEngine::compute_struct_layout(repr, &inputs, opts)
                .ok()
                .map(|c| (c.size_bytes, c.align_bytes))
        }
        TypeKind::Union(uidx) => {
            let udef = table.cold.union_def(uidx)?;
            let mut inputs = Vec::with_capacity(udef.fields.len());
            for f in &udef.fields {
                let (sz, al) = resolve_type_layout_mir_depth(table, all_modules, f.ty, depth + 1)?;
                inputs.push(FieldLayoutInput::new(f.ty, sz, al));
            }
            LayoutEngine::compute_union_layout(udef.repr, &inputs)
                .ok()
                .map(|c| (c.size_bytes, c.align_bytes))
        }
        TypeKind::Enum(eidx) => {
            let edef = table.enums.get(eidx)?;
            let repr = table.cold.repr(ColdReprTarget::Enum(eidx));
            let mut var_inputs = Vec::with_capacity(edef.variants.len());
            for v in &edef.variants {
                let mut fields = Vec::with_capacity(v.payload_types.len());
                for &pty in &v.payload_types {
                    let (sz, al) =
                        resolve_type_layout_mir_depth(table, all_modules, pty, depth + 1)?;
                    fields.push(FieldLayoutInput::new(pty, sz, al));
                }
                var_inputs.push(fields);
            }
            let slices: Vec<&[FieldLayoutInput]> =
                var_inputs.iter().map(|v| v.as_slice()).collect();
            LayoutEngine::compute_enum_layout(repr, &slices)
                .ok()
                .map(|c| (c.size_bytes, c.align_bytes))
        }
        _ => None,
    }
}

pub(in crate::mir) fn resolve_type_layout_mir(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
) -> (u32, u32) {
    resolve_type_layout_mir_depth(table, all_modules, ty, 0).unwrap_or((4, 4))
}

#[inline]
pub(in crate::mir) fn is_str_like_ty(ty: TypeId) -> bool {
    ty.borrow_kind() != Some(BorrowKind::Mutable)
        && matches!(ty.strip_ref(), TypeId::STRING | TypeId::STR | TypeId::BYTES)
}

pub(in crate::mir) fn build_import_aliases(table: &AstTable) -> HashMap<String, String> {
    let mut import_aliases = HashMap::new();
    for imp in &table.imports {
        if let Some(item_sym) = imp.item_name {
            let mod_str = table.symbols.resolve(imp.module_name);
            let item_str = table.symbols.resolve(item_sym);
            import_aliases.insert(item_str.to_string(), format!("{}::{}", mod_str, item_str));
        }
    }
    import_aliases
}

pub(in crate::mir) fn resolve_composite_field_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> CompositeFieldLayout {
    let bare = resolve_mir_type(table, sty).strip_ref();
    let fname = table.symbols.resolve(field);
    if let Some(tidx) = bare.tuple_idx() {
        if let Some(idx) = super::b2_meta::parse_tuple_field_index(fname) {
            if let Some(tlayout) = resolve_tuple_layout(table, all_modules, tidx, 0)
            {
                if let Some(elem) = tlayout.elems.get(idx) {
                    return CompositeFieldLayout {
                        slot_index: elem.slot_index,
                        offset_bytes: elem.offset_bytes,
                        ty: elem.ty,
                        is_packed_or_union: !elem.offset_bytes.is_multiple_of(4),
                    };
                }
            }
        }
    }
    let bare = if let Some(cidx) = bare.closure_idx() {
        super::b2_meta::resolve_closure_env_struct(table, all_modules, cidx)
            .map(|(_, sidx, _)| TypeId::struct_type(sidx as u32))
            .unwrap_or(bare)
    } else if let Some(midx) = bare.future_sm_idx() {
        super::b2_meta::resolve_async_state_struct(table, all_modules, midx)
            .map(|(_, sidx, _)| TypeId::struct_type(sidx as u32))
            .unwrap_or(bare)
    } else {
        bare
    };
    match bare.classify() {
        TypeKind::Union(uidx) => {
            if let Some(udef) = table.cold.union_def(uidx) {
                if let Some(fd) = udef.fields.iter().find(|f| f.name == field) {
                    return CompositeFieldLayout {
                        slot_index: 0,
                        offset_bytes: 0,
                        ty: resolve_mir_type(table, fd.ty),
                        is_packed_or_union: true,
                    };
                }
            }
            for (_, mtable) in all_modules {
                let mut uidx = 0usize;
                while let Some(udef) = mtable.cold.union_def(uidx) {
                    uidx += 1;
                    if let Some(fd) = udef
                        .fields
                        .iter()
                        .find(|f| mtable.symbols.resolve(f.name) == fname)
                    {
                        return CompositeFieldLayout {
                            slot_index: 0,
                            offset_bytes: 0,
                            ty: resolve_mir_type(mtable, fd.ty),
                            is_packed_or_union: true,
                        };
                    }
                }
            }
        }
        TypeKind::Struct(sidx) => {
            let found = table
                .structs
                .get(sidx)
                .and_then(|d| {
                    d.fields
                        .iter()
                        .position(|f| f.name == field)
                        .map(|fi| (table, sidx, d, fi))
                })
                .or_else(|| {
                    for (_, mtable) in all_modules {
                        for (mi, sdef) in mtable.structs.iter().enumerate() {
                            if let Some(fi) = sdef
                                .fields
                                .iter()
                                .position(|f| mtable.symbols.resolve(f.name) == fname)
                            {
                                return Some((mtable, mi, sdef, fi));
                            }
                        }
                    }
                    None
                });
            if let Some((ftable, fsidx, sdef, fi)) = found {
                let fd = &sdef.fields[fi];
                let repr = ftable.cold.repr(ColdReprTarget::Struct(fsidx));
                let is_packed = repr.packed.is_some();
                let has_explicit_byte_offsets = sdef.fields.iter().any(|f| {
                    f.offset_bytes > 0 && f.offset_bytes != f.slot_index.saturating_mul(4)
                });
                let offset_bytes =
                    if has_explicit_byte_offsets && !(fd.offset_bytes == 0 && fd.slot_index > 0) {
                        fd.offset_bytes
                    } else if is_packed
                        || repr.kind == ReprKind::C
                        || repr.kind == ReprKind::Transparent
                    {
                        let mut inputs = Vec::with_capacity(sdef.fields.len());
                        let mut ok = true;
                        for f in &sdef.fields {
                            if let Some((sz, al)) =
                                resolve_type_layout_mir_depth(ftable, all_modules, f.ty, 0)
                            {
                                inputs.push(FieldLayoutInput::new(f.ty, sz, al));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            LayoutEngine::compute_struct_layout(
                                repr,
                                &inputs,
                                LayoutOptions::default(),
                            )
                            .ok()
                            .and_then(|c| c.field_offsets.get(fi).copied())
                            .unwrap_or_else(|| fd.slot_index.saturating_mul(4))
                        } else {
                            fd.slot_index.saturating_mul(4)
                        }
                    } else {
                        fd.slot_index.saturating_mul(4)
                    };
                return CompositeFieldLayout {
                    slot_index: (offset_bytes / 4) as u16,
                    offset_bytes,
                    ty: resolve_mir_type(ftable, fd.ty),
                    is_packed_or_union: is_packed,
                };
            }
        }
        _ => {
            if fname == "pointer"
                && (bare.is_explicit_ref() || bare.is_raw_ptr() || bare.is_dyn_fat_ptr())
            {
                return CompositeFieldLayout {
                    slot_index: 0,
                    offset_bytes: 0,
                    ty: bare,
                    is_packed_or_union: false,
                };
            }
        }
    }
    CompositeFieldLayout {
        slot_index: 0,
        offset_bytes: 0,
        ty: TypeId::I32,
        is_packed_or_union: false,
    }
}

pub(in crate::mir) fn resolve_struct_field_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> (u16, TypeId) {
    let layout = resolve_composite_field_layout(table, all_modules, sty, field);
    (layout.slot_index, layout.ty)
}

pub(in crate::mir) fn resolve_nested_agg_slot(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<(u16, TypeId)> {
    let expr_id = super::b2_meta::unwrap_pin_syntax_expr(table, expr_id);
    match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => agg_vars.get(&sym).copied(),
        ExprView::BorrowField { base, field, .. } => {
            let (bslot, sty) = agg_vars.get(&base).copied()?;
            let (fslot, fty) = resolve_struct_field_layout(table, all_modules, sty, field);
            Some((bslot + fslot, fty))
        }
        ExprView::Deref(inner) | ExprView::UnsafeBlock(inner) => {
            resolve_nested_agg_slot(table, all_modules, agg_vars, inner)
        }
        ExprView::FieldAccess { base, field } => {
            let (bslot, sty) = resolve_nested_agg_slot(table, all_modules, agg_vars, base)?;
            if super::b2_meta::is_pin_pointer_field_for_ty(table, resolve_mir_type(table, sty), field) {
                return Some((bslot, sty));
            }
            let (fslot, fty) = resolve_struct_field_layout(table, all_modules, sty, field);
            Some((bslot + fslot, fty))
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } if table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
            let exprs = table.pod.expr_list(list_start, arg_count);
            exprs
                .last()
                .and_then(|&e| resolve_nested_agg_slot(table, all_modules, agg_vars, e))
        }
        _ => None,
    }
}

#[inline]
pub(in crate::mir) fn is_option_enum_name(name: &str) -> bool {
    name == "Option" || name.starts_with("__Option_")
}

#[inline]
pub(in crate::mir) fn is_result_enum_name(name: &str) -> bool {
    name == "Result" || name.starts_with("__Result_")
}

pub(in crate::mir) fn resolve_agg_path_with_ancestors(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<(SymbolId, u16, TypeId, Vec<usize>)> {
    match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
            let &(bslot, bty) = agg_vars.get(&sym)?;
            let bty = resolve_mir_type(table, bty);
            Some((sym, bslot, bty, Vec::new()))
        }
        ExprView::BorrowField { base, .. } => {
            let &(bslot, sty) = agg_vars.get(&base)?;
            let sty = resolve_mir_type(table, sty);
            let mut ancestors = Vec::new();
            if let TypeKind::Struct(sidx) = sty.classify() {
                ancestors.push(sidx);
            }
            Some((base, bslot, sty, ancestors))
        }
        ExprView::Deref(inner) => {
            resolve_agg_path_with_ancestors(table, all_modules, agg_vars, inner)
        }
        ExprView::FieldAccess { base, .. } => {
            let (root_sym, root_base, root_ty, mut ancestors) =
                resolve_agg_path_with_ancestors(table, all_modules, agg_vars, base)?;
            if let Some((_, parent_ty)) =
                resolve_nested_agg_slot(table, all_modules, agg_vars, base)
            {
                let parent_ty = resolve_mir_type(table, parent_ty);
                if let TypeKind::Struct(sidx) = parent_ty.classify() {
                    ancestors.push(sidx);
                }
            }
            Some((root_sym, root_base, root_ty, ancestors))
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } if table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
            let exprs = table.pod.expr_list(list_start, arg_count);
            exprs
                .last()
                .and_then(|&e| resolve_agg_path_with_ancestors(table, all_modules, agg_vars, e))
        }
        _ => None,
    }
}

pub(in crate::mir) fn resolve_struct_field_slot(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> u16 {
    resolve_struct_field_layout(table, all_modules, sty, field).0
}

pub(in crate::mir) fn resolve_agg_root_and_rel_offset(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<(SymbolId, u16)> {
    match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(sym) if agg_vars.contains_key(&sym) => Some((sym, 0)),
        ExprView::Deref(inner) => {
            resolve_agg_root_and_rel_offset(table, all_modules, agg_vars, inner)
        }
        ExprView::BorrowField { base, field, .. } => {
            let &(_, sty) = agg_vars.get(&base)?;
            let fslot = resolve_struct_field_slot(table, all_modules, sty, field);
            Some((base, fslot))
        }
        ExprView::FieldAccess { base, field } => {
            let (root_sym, base_off) =
                resolve_agg_root_and_rel_offset(table, all_modules, agg_vars, base)?;
            let (_, parent_sty) = resolve_nested_agg_slot(table, all_modules, agg_vars, base)?;
            let fslot = resolve_struct_field_slot(table, all_modules, parent_sty, field);
            Some((root_sym, base_off + fslot))
        }
        _ => None,
    }
}

pub(in crate::mir) fn resolve_field_path_struct_borrow(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> bool {
    let mut cur = expr_id;
    for _ in 0..16 {
        let Some((view, _)) = table.pod.expr_node(cur) else {
            return false;
        };
        match view {
            ExprView::FieldAccess { base, field } => {
                if let Some((_, parent_sty)) =
                    resolve_nested_agg_slot(table, all_modules, agg_vars, base)
                {
                    let parent_sty = resolve_mir_type(table, parent_sty);
                    if let TypeKind::Struct(sidx) = parent_sty.classify() {
                        if let Some(sdef) = table.structs.get(sidx) {
                            let fname = table.symbols.resolve(field);
                            if let Some(fi) = sdef.fields.iter().position(|f| {
                                f.name == field || table.symbols.resolve(f.name) == fname
                            }) {
                                if table
                                    .struct_field_borrows
                                    .get(sidx)
                                    .and_then(|v| v.get(fi))
                                    .copied()
                                    .flatten()
                                    .is_some()
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
                cur = base;
            }
            ExprView::Deref(inner) => cur = inner,
            _ => return false,
        }
    }
    false
}

fn find_fn_by_exact_str<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    target: &str,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    if let Some(f) = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == target)
    {
        return Some((table, module_prefix, f));
    }
    for (mname, mtable) in all_modules {
        if let Some(f) = mtable
            .functions
            .iter()
            .find(|f| mtable.symbols.resolve(f.name) == target)
        {
            let pfx = if mname == "__entry__" {
                None
            } else {
                Some(mname.as_str())
            };
            return Some((mtable, pfx, f));
        }
    }
    None
}

pub(in crate::mir) fn resolve_ast_callee_with_self<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    callee_sym: SymbolId,
    self_prefix: Option<&str>,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    if let Some(f) = table.functions.iter().find(|f| f.name == callee_sym) {
        return Some((table, module_prefix, f));
    }
    let raw = table.symbols.resolve(callee_sym);
    if let Some(rest) = raw.strip_prefix("Self::") {
        if let Some(spfx) = self_prefix {
            let scoped = format!("{}::{}", spfx, rest);
            if let Some(found) = find_fn_by_exact_str(table, module_prefix, all_modules, &scoped) {
                return Some(found);
            }
        }
        let suffix = format!("::{}", rest);
        if let Some(f) = table
            .functions
            .iter()
            .find(|f| table.symbols.resolve(f.name).ends_with(&suffix))
        {
            return Some((table, module_prefix, f));
        }
        for (mname, mtable) in all_modules {
            if let Some(f) = mtable
                .functions
                .iter()
                .find(|f| mtable.symbols.resolve(f.name).ends_with(&suffix))
            {
                let pfx = if mname == "__entry__" {
                    None
                } else {
                    Some(mname.as_str())
                };
                return Some((mtable, pfx, f));
            }
        }
    }
    if let Some(inner) = raw.strip_prefix('<') {
        if let Some((ty_part, method_part)) = inner.split_once(">::") {
            let clean_ty = ty_part
                .split(" as ")
                .next()
                .unwrap_or(ty_part)
                .trim()
                .trim_start_matches('&')
                .trim_start_matches("mut ")
                .trim();
            let candidate = format!("{}::{}", clean_ty, method_part);
            if let Some(found) = find_fn_by_exact_str(table, module_prefix, all_modules, &candidate)
            {
                return Some(found);
            }
        }
    }
    if all_modules.is_empty() {
        return None;
    }
    let qualified = import_aliases.get(raw).map(|s| s.as_str()).unwrap_or(raw);
    if let Some((mod_part, item_part)) = qualified.split_once("::") {
        for (mname, mtable) in all_modules {
            if mname == mod_part {
                if let Some(f) = mtable
                    .functions
                    .iter()
                    .find(|f| mtable.symbols.resolve(f.name) == item_part)
                {
                    let pfx = if mname == "__entry__" {
                        None
                    } else {
                        Some(mname.as_str())
                    };
                    return Some((mtable, pfx, f));
                }
            }
        }
    }
    for (mname, mtable) in all_modules {
        if let Some(f) = mtable
            .functions
            .iter()
            .find(|f| mtable.symbols.resolve(f.name) == qualified)
        {
            let pfx = if mname == "__entry__" {
                None
            } else {
                Some(mname.as_str())
            };
            return Some((mtable, pfx, f));
        }
    }
    None
}

pub(in crate::mir) fn resolve_ast_callee<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    callee_sym: SymbolId,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    resolve_ast_callee_with_self(table, module_prefix, all_modules, import_aliases, callee_sym, None)
}

pub(in crate::mir) fn map_callee_agg_type(
    local_table: &AstTable,
    ctable: &AstTable,
    cty: TypeId,
) -> Option<(TypeId, u16)> {
    let cty = resolve_mir_type(ctable, cty);
    if cty.is_dyn_fat_ptr() {
        return Some((cty, 4));
    }
    if matches!(cty, TypeId::MUT_REF_I32 | TypeId::REF_I32) {
        return None;
    }
    if let Some(bk) = cty.borrow_kind() {
        if cty.is_explicit_ref() {
            let bare = cty.strip_ref();
            let mapped_bare = map_callee_agg_type(local_table, ctable, bare)
                .map(|(t, _)| t)
                .unwrap_or(bare);
            if !ty_is_agg(local_table, mapped_bare) {
                return None;
            }
            let wrapped = TypeId::ref_of_elem(mapped_bare, bk);
            let slots = if bk == BorrowKind::Mutable {
                2
            } else {
                elem_stride(local_table, wrapped)
            };
            return Some((wrapped, slots));
        }
    }
    if is_str_like_ty(cty) {
        return Some((cty, 4));
    }
    if let Some(slots) = super::b2_meta::b2_type_slots_with(ctable, cty, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, &[], ety, d)
    }) {
        if let Some(midx) = cty.future_sm_idx() {
            if let Some((_, _, cdef)) = super::b2_meta::resolve_async_state_struct(ctable, &[], midx) {
                let cname = ctable.symbols.resolve(cdef.name);
                if let Some(local_idx) = local_table
                    .structs
                    .iter()
                    .position(|s| local_table.symbols.resolve(s.name) == cname)
                {
                    return Some((TypeId::struct_type(local_idx as u32), slots));
                }
            }
        }
        return Some((cty, slots));
    }
    match cty.classify() {
        TypeKind::Vec(elem) => {
            let local_elem = map_callee_agg_type(local_table, ctable, elem)
                .map(|(t, _)| t)
                .unwrap_or(elem);
            Some((TypeId::vec_of(local_elem), 4))
        }
        TypeKind::Map(k, v) => {
            let lk = map_callee_agg_type(local_table, ctable, k).map(|(t, _)| t).unwrap_or(k);
            let lv = map_callee_agg_type(local_table, ctable, v).map(|(t, _)| t).unwrap_or(v);
            Some((TypeId::map_of(lk, lv), 6))
        }
        TypeKind::Struct(csidx) => {
            let cdef = ctable.structs.get(csidx)?;
            let cname = ctable.symbols.resolve(cdef.name);
            let local_idx = local_table
                .structs
                .iter()
                .position(|s| local_table.symbols.resolve(s.name) == cname)
                .unwrap_or(csidx);
            Some((TypeId::struct_type(local_idx as u32), cdef.total_slots as u16))
        }
        TypeKind::Enum(ceidx) => {
            let cdef = ctable.enums.get(ceidx)?;
            if cdef.max_payload_slots == 0 {
                return None;
            }
            let cname = ctable.symbols.resolve(cdef.name);
            let local_idx = local_table
                .enums
                .iter()
                .position(|e| local_table.symbols.resolve(e.name) == cname)
                .unwrap_or(ceidx);
            Some((TypeId::enum_type(local_idx as u32), cdef.total_slots as u16))
        }
        TypeKind::ArrayI32(n) if n > 1 => Some((TypeId::array_i32(n as u32), n as u16)),
        TypeKind::Union(cuidx) => {
            let cdef = ctable.cold.union_def(cuidx)?;
            let cname = ctable.symbols.resolve(cdef.name);
            let mut local_idx = cuidx;
            let mut uidx = 0usize;
            while let Some(udef) = local_table.cold.union_def(uidx) {
                if local_table.symbols.resolve(udef.name) == cname {
                    local_idx = uidx;
                    break;
                }
                uidx += 1;
            }
            Some((TypeId::union_type(local_idx as u32), cdef.total_slots.max(1) as u16))
        }
        TypeKind::RawPtr { inner, mutable } => {
            let local_inner = map_callee_agg_type(local_table, ctable, inner)
                .map(|(t, _)| t)
                .unwrap_or(inner);
            Some((TypeId::raw_ptr_of(local_inner, mutable), 2))
        }
        TypeKind::Array(elem, n) => {
            let local_elem = map_callee_agg_type(local_table, ctable, elem)
                .map(|(t, _)| t)
                .unwrap_or(elem);
            if n > 1
                || local_elem.strip_ref().is_float()
                || local_elem.strip_ref().is_64bit_int()
                || ty_is_agg(local_table, local_elem)
            {
                let arr_ty = TypeId::array_of(local_elem, n as u32);
                let slots = agg_type_slots(local_table, arr_ty);
                Some((arr_ty, slots))
            } else {
                None
            }
        }
        _ if cty.strip_ref().is_atomic() => {
            let bare = cty.strip_ref();
            let slots = bare.atomic_info().map(|(_, w)| if w == 8 { 2 } else { 1 }).unwrap_or(1);
            Some((bare, slots))
        }
        _ => None,
    }
}

pub(in crate::mir) fn expr_has_borrow_root(table: &AstTable, mut expr_id: ExprId) -> bool {
    for _ in 0..16 {
        match table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. }) => return true,
            Some(ExprView::Call { callee, .. })
                if table.symbols.resolve(callee) == "__elem_borrow" =>
            {
                return true;
            }
            Some(ExprView::Call {
                callee,
                list_start,
                arg_count,
            }) if super::b2_meta::is_pin_passthrough_callee_name(table.symbols.resolve(callee))
                && arg_count >= 1 =>
            {
                expr_id = table.pod.expr_list(list_start, arg_count)[0];
            }
            Some(
                ExprView::FieldAccess { base, .. }
                | ExprView::Deref(base)
                | ExprView::UnsafeBlock(base),
            ) => {
                expr_id = base;
            }
            _ => return false,
        }
    }
    false
}

pub(in crate::mir) fn ty_is_agg(table: &AstTable, ty: TypeId) -> bool {
    let ty = resolve_mir_type(table, ty);
    if super::b2_meta::is_dyn_fat_ptr_or_ref(ty) {
        return true;
    }
    if ty.strip_ref().is_atomic() {
        return true;
    }
    if ty == TypeId::MUT_REF_I32 {
        return false;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        let bare = strip_mut_ref_target(ty);
        if bare.is_float() || bare.is_integer() || matches!(bare, TypeId::BOOL | TypeId::CHAR) {
            return false;
        }
        return true;
    }
    let bare = ty.strip_ref();
    if is_str_like_ty(ty) || bare.is_tuple() || bare.is_fn_ptr() || bare.is_closure_ty() || bare.is_future_sm() {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(_)
        | TypeKind::Map(_, _)
        | TypeKind::Struct(_)
        | TypeKind::Union(_)
        | TypeKind::RawPtr { .. } => true,
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| e.max_payload_slots > 0)
            .unwrap_or(false),
        TypeKind::ArrayI32(n) => n > 1,
        TypeKind::Array(elem, n) => {
            n > 1
                || elem.borrow_kind() == Some(BorrowKind::Mutable)
                || elem.strip_ref().is_float()
                || elem.strip_ref().is_64bit_int()
                || ty_is_agg(table, elem)
        }
        _ => false,
    }
}

pub(in crate::mir) fn call_exprs_pass_agg(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    exprs: &[ExprId],
) -> bool {
    exprs.iter().any(|&eid| {
        resolve_nested_agg_slot(table, all_modules, agg_vars, eid)
            .map(|(_, ty)| ty_is_agg(table, ty))
            .unwrap_or(false)
    })
}

pub(in crate::mir) fn agg_type_slots(table: &AstTable, ty: TypeId) -> u16 {
    let ty = resolve_mir_type(table, ty);
    if let Some(slots) = super::b2_meta::b3_dyn_fat_ptr_slots(ty) {
        return slots;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return 2;
    }
    if matches!(ty.classify(), TypeKind::Vec(_)) || is_str_like_ty(ty) {
        return 4;
    }
    if let Some(slots) = super::b2_meta::b2_type_slots_with(table, ty, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, &[], ety, d)
    }) {
        return slots;
    }
    if matches!(ty.classify(), TypeKind::Map(_, _)) {
        return 6;
    }
    match ty.classify() {
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)
            .map(|s| {
                if s.total_slots > 0 {
                    s.total_slots as u16
                } else {
                    resolve_type_layout_mir_depth(table, &[], ty, 0)
                        .map(|(sz, _)| sz.div_ceil(4).max(1) as u16)
                        .unwrap_or(1)
                }
            })
            .unwrap_or(2),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| e.total_slots as u16)
            .unwrap_or(2),
        TypeKind::Union(uidx) => {
            let def_slots = table
                .cold
                .union_def(uidx)
                .map(|u| u.total_slots.max(1) as u16)
                .unwrap_or(2);
            let layout_slots = resolve_type_layout_mir_depth(table, &[], ty, 0)
                .map(|(sz, _)| sz.div_ceil(4).max(1) as u16)
                .unwrap_or(def_slots);
            def_slots.max(layout_slots)
        }
        TypeKind::ArrayI32(n) => n.max(1) as u16,
        TypeKind::Array(elem, n) => {
            if let Some((w, _)) = subword_array_elem_bytes(elem) {
                ((n.max(1) as u32) * (w as u32)).div_ceil(4).max(1) as u16
            } else {
                (n.max(1) as u16).saturating_mul(elem_stride(table, elem))
            }
        }
        TypeKind::Primitive(_) if ty.strip_ref().is_atomic() => ty
            .strip_ref()
            .atomic_info()
            .map(|(_, w)| if w == 8 { 2 } else { 1 })
            .unwrap_or(1),
        TypeKind::Primitive(_)
            if ty.strip_ref() == TypeId::F64 || ty.strip_ref().is_64bit_int() =>
        {
            2
        }
        TypeKind::Primitive(_) => 1,
        TypeKind::RawPtr { .. } => 2,
        TypeKind::Vec(_) => 4,
        TypeKind::Map(_, _) => 6,
    }
}

pub(in crate::mir) fn elem_stride(table: &AstTable, elem_ty: TypeId) -> u16 {
    let elem_ty = resolve_mir_type(table, elem_ty);
    if let Some(slots) = super::b2_meta::b3_dyn_fat_ptr_slots(elem_ty) {
        return slots;
    }
    if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return 2;
    }
    if let Some(slots) = super::b2_meta::b2_type_slots_with(table, elem_ty, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, &[], ety, d)
    }) {
        return slots;
    }
    if let Some((_, w)) = elem_ty.strip_ref().atomic_info() {
        return if w == 8 { 2 } else { 1 };
    }
    match elem_ty.classify() {
        TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Union(_) => {
            agg_type_slots(table, elem_ty)
        }
        TypeKind::ArrayI32(n) => (n as u16).max(1),
        TypeKind::Array(_, _) => agg_type_slots(table, elem_ty),
        TypeKind::RawPtr { .. } => 2,
        TypeKind::Vec(_) => 4,
        TypeKind::Map(_, _) => 6,
        TypeKind::Primitive(_) if is_str_like_ty(elem_ty) => 4,
        TypeKind::Primitive(_)
            if elem_ty.strip_ref() == TypeId::F64 || elem_ty.strip_ref().is_64bit_int() =>
        {
            2
        }
        TypeKind::Primitive(_) => 1,
    }
}

pub(in crate::mir) fn resolve_vec_slot_and_elem(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> (u16, TypeId) {
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => agg_vars
            .get(&sym)
            .map(|&(s, ty)| match resolve_mir_type(table, ty).classify() {
                TypeKind::Vec(elem) => (s, resolve_mir_type(table, elem)),
                _ => (s, TypeId::I32),
            })
            .unwrap_or((0, TypeId::I32)),
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((slot, ty)) =
                resolve_nested_agg_slot(table, all_modules, agg_vars, expr_id)
            {
                match resolve_mir_type(table, ty).classify() {
                    TypeKind::Vec(elem) => (slot, resolve_mir_type(table, elem)),
                    _ => (slot, TypeId::I32),
                }
            } else {
                (0, TypeId::I32)
            }
        }
        Some(ExprView::Deref(inner)) => {
            resolve_vec_slot_and_elem(table, all_modules, agg_vars, inner)
        }
        _ => (0, TypeId::I32),
    }
}

#[inline]
pub(in crate::mir) fn strip_mut_ref_target(ty: TypeId) -> TypeId {
    ty.strip_one_ref()
}
