//! Read-only cross-module AST callee & aggregate layout resolution helpers for MIR lowering.
//!
//! Boundary invariant: depends solely on `crate::core` (never referencing `super::FnLowerer`).

use crate::core::layout::{
    primitive_size_align, FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind,
};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::mir) struct CompositeFieldLayout {
    pub slot_index: u16,
    pub offset_bytes: u32,
    pub ty: TypeId,
    pub is_packed_or_union: bool,
}

#[inline]
pub(in crate::mir) fn ty_byte_width_and_signed(ty: TypeId) -> Option<(u8, bool)> {
    let bare = ty.strip_ref();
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

fn resolve_type_layout_mir_depth(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
    depth: usize,
) -> Option<(u32, u32)> {
    if depth > 16 {
        return None;
    }
    if let Some(pair) = primitive_size_align(ty) {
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
            let repr = table.cold.struct_repr(sidx);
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
            let repr = table.cold.enum_repr(eidx);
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
pub(super) fn is_str_like_ty(ty: TypeId) -> bool {
    ty.borrow_kind() != Some(BorrowKind::Mutable)
        && matches!(ty.strip_ref(), TypeId::STRING | TypeId::STR | TypeId::BYTES)
}

pub(super) fn build_import_aliases(table: &AstTable) -> HashMap<String, String> {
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
    let bare = sty.strip_ref();
    let fname = table.symbols.resolve(field);
    match bare.classify() {
        TypeKind::Union(uidx) => {
            if let Some(udef) = table.cold.union_def(uidx) {
                if let Some(fd) = udef.fields.iter().find(|f| f.name == field) {
                    return CompositeFieldLayout {
                        slot_index: 0,
                        offset_bytes: 0,
                        ty: fd.ty,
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
                            ty: fd.ty,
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
                let repr = ftable.cold.struct_repr(fsidx);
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
                    ty: fd.ty,
                    is_packed_or_union: is_packed,
                };
            }
        }
        _ => {}
    }
    CompositeFieldLayout {
        slot_index: 0,
        offset_bytes: 0,
        ty: TypeId::I32,
        is_packed_or_union: false,
    }
}

pub(super) fn resolve_struct_field_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> (u16, TypeId) {
    let layout = resolve_composite_field_layout(table, all_modules, sty, field);
    (layout.slot_index, layout.ty)
}

pub(super) fn resolve_nested_agg_slot(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<(u16, TypeId)> {
    match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => agg_vars.get(&sym).copied(),
        ExprView::BorrowField { base, field, .. } => {
            let (bslot, sty) = agg_vars.get(&base).copied()?;
            let (fslot, fty) = resolve_struct_field_layout(table, all_modules, sty, field);
            Some((bslot + fslot, fty))
        }
        ExprView::Deref(inner) => resolve_nested_agg_slot(table, all_modules, agg_vars, inner),
        ExprView::FieldAccess { base, field } => {
            let (bslot, sty) = resolve_nested_agg_slot(table, all_modules, agg_vars, base)?;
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
pub(super) fn is_option_enum_name(name: &str) -> bool {
    name == "Option" || name.starts_with("__Option_")
}

#[inline]
pub(super) fn is_result_enum_name(name: &str) -> bool {
    name == "Result" || name.starts_with("__Result_")
}

pub(super) fn resolve_agg_path_with_ancestors(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<(SymbolId, u16, TypeId, Vec<usize>)> {
    match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
            let &(bslot, bty) = agg_vars.get(&sym)?;
            Some((sym, bslot, bty, Vec::new()))
        }
        ExprView::BorrowField { base, .. } => {
            let &(bslot, sty) = agg_vars.get(&base)?;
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

pub(super) fn resolve_struct_field_slot(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> u16 {
    resolve_struct_field_layout(table, all_modules, sty, field).0
}

pub(super) fn resolve_agg_root_and_rel_offset(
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

pub(super) fn resolve_field_path_struct_borrow(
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
                    if let TypeKind::Struct(sidx) = parent_sty.classify() {
                        if let Some(sdef) = table.structs.get(sidx) {
                            let fname = table.symbols.resolve(field);
                            if let Some(fi) = sdef
                                .fields
                                .iter()
                                .position(|f| f.name == field || table.symbols.resolve(f.name) == fname)
                            {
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

pub(super) fn resolve_ast_callee<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    callee_sym: SymbolId,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    if let Some(f) = table.functions.iter().find(|f| f.name == callee_sym) {
        return Some((table, module_prefix, f));
    }
    let raw = table.symbols.resolve(callee_sym);
    if let Some(rest) = raw.strip_prefix("Self::") {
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

pub(super) fn map_callee_agg_type(
    local_table: &AstTable,
    ctable: &AstTable,
    cty: TypeId,
) -> Option<(TypeId, u16)> {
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

pub(super) fn expr_has_borrow_root(table: &AstTable, mut expr_id: ExprId) -> bool {
    for _ in 0..16 {
        match table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. }) => return true,
            Some(ExprView::Call { callee, .. })
                if table.symbols.resolve(callee) == "__elem_borrow" =>
            {
                return true;
            }
            Some(ExprView::FieldAccess { base, .. } | ExprView::Deref(base)) => {
                expr_id = base;
            }
            _ => return false,
        }
    }
    false
}

pub(in crate::mir) fn ty_is_agg(table: &AstTable, ty: TypeId) -> bool {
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
    if is_str_like_ty(ty) {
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

pub(super) fn call_exprs_pass_agg(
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

pub(super) fn agg_type_slots(table: &AstTable, ty: TypeId) -> u16 {
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return 2;
    }
    if matches!(ty.classify(), TypeKind::Vec(_)) || is_str_like_ty(ty) {
        return 4;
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
        TypeKind::Primitive(_) if ty.strip_ref().is_atomic() => {
            ty.strip_ref()
                .atomic_info()
                .map(|(_, w)| if w == 8 { 2 } else { 1 })
                .unwrap_or(1)
        }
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

pub(super) fn elem_stride(table: &AstTable, elem_ty: TypeId) -> u16 {
    if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return 2;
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

pub(super) fn resolve_vec_slot_and_elem(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> (u16, TypeId) {
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => agg_vars
            .get(&sym)
            .map(|&(s, ty)| match ty.classify() {
                TypeKind::Vec(elem) => (s, elem),
                _ => (s, TypeId::I32),
            })
            .unwrap_or((0, TypeId::I32)),
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((slot, ty)) =
                resolve_nested_agg_slot(table, all_modules, agg_vars, expr_id)
            {
                match ty.classify() {
                    TypeKind::Vec(elem) => (slot, elem),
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

pub(super) fn resolve_enum_discriminant(
    table: &AstTable,
    enum_name: SymbolId,
    variant: SymbolId,
) -> i32 {
    if let Some(edef) = table.enums.iter().find(|d| d.name == enum_name) {
        if let Some(v) = edef.variants.iter().find(|v| v.name == variant) {
            return v.discriminant;
        }
    }
    match table.symbols.resolve(variant) {
        "None" | "Err" => 0,
        "Some" | "Ok" => 1,
        _ => 0,
    }
}

pub(super) fn resolve_arm_discriminant(
    table: &AstTable,
    enum_idx: Option<usize>,
    arm: &MatchArm,
) -> i32 {
    if arm.enum_name != SymbolId::NONE {
        if let Some(edef) = table.enums.iter().find(|d| d.name == arm.enum_name) {
            if let Some(v) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                return v.discriminant;
            }
        }
        match table.symbols.resolve(arm.variant_name) {
            "None" | "Err" => return 0,
            "Some" | "Ok" => return 1,
            _ => {}
        }
    }
    if let Some(eidx) = enum_idx {
        if let Some(edef) = table.enums.get(eidx) {
            if let Some(v) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                return v.discriminant;
            }
        }
    }
    table
        .symbols
        .resolve(arm.variant_name)
        .parse::<i32>()
        .unwrap_or(0)
}

#[inline]
pub(super) fn strip_mut_ref_target(ty: TypeId) -> TypeId {
    ty.strip_one_ref()
}

fn scan_expr_has_dyn_str_source(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    expr_id: ExprId,
    visited: &mut HashSet<usize>,
    depth: usize,
) -> bool {
    if expr_id == ExprId::NONE || depth >= 64 {
        return false;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return false;
    };
    match view {
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                stmt_start as usize,
                stmt_len as usize,
                visited,
                depth + 1,
            ) || scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                tail,
                visited,
                depth + 1,
            )
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, cond, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    then_expr,
                    visited,
                    depth + 1,
                )
                || (has_else
                    && scan_expr_has_dyn_str_source(
                        table,
                        all_modules,
                        import_aliases,
                        else_expr,
                        visited,
                        depth + 1,
                    ))
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            if scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                scrutinee,
                visited,
                depth + 1,
            ) {
                return true;
            }
            let arms = table.pod.match_arms(arm_start, arm_count).to_vec();
            arms.into_iter().any(|arm| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    arm.body,
                    visited,
                    depth + 1,
                )
            })
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            if matches!(
                cname,
                "String::new"
                    | "String::from"
                    | "to_string"
                    | "__rux_fs_read_to_string"
                    | "__rux_cli_arg"
                    | "String::as_str"
                    | "String::as_bytes"
                    | "HashMap::index"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
            ) {
                return true;
            }
            let args = table.pod.expr_list(list_start, arg_count).to_vec();
            if args.into_iter().any(|a| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    a,
                    visited,
                    depth + 1,
                )
            }) {
                return true;
            }
            if let Some((ctable, _, f)) =
                resolve_ast_callee(table, None, all_modules, import_aliases, callee)
            {
                return f.return_ty == TypeId::STRING
                    || fn_uses_str_sret_inner(ctable, all_modules, f, visited)
                    || ty_contains_str_like(ctable, f.return_ty, 0);
            }
            false
        }
        ExprView::StructInit {
            list_start,
            list_len,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            let args = table.pod.expr_list(list_start, list_len).to_vec();
            args.into_iter().any(|a| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    a,
                    visited,
                    depth + 1,
                )
            })
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            let args = table.pod.expr_list(list_start, payload_len as u16).to_vec();
            args.into_iter().any(|a| {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    a,
                    visited,
                    depth + 1,
                )
            })
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, lhs, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    rhs,
                    visited,
                    depth + 1,
                )
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, base, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    start,
                    visited,
                    depth + 1,
                )
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    end,
                    visited,
                    depth + 1,
                )
        }
        ExprView::SliceIndex { base, index } => {
            scan_expr_has_dyn_str_source(table, all_modules, import_aliases, base, visited, depth + 1)
                || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    index,
                    visited,
                    depth + 1,
                )
        }
        ExprView::ArrayIndex { index, .. } => scan_expr_has_dyn_str_source(
            table,
            all_modules,
            import_aliases,
            index,
            visited,
            depth + 1,
        ),
        ExprView::FieldAccess { base, .. }
        | ExprView::Deref(base)
        | ExprView::SliceLen(base)
        | ExprView::Try(base) => scan_expr_has_dyn_str_source(
            table,
            all_modules,
            import_aliases,
            base,
            visited,
            depth + 1,
        ),
        _ => false,
    }
}

fn scan_stmts_has_dyn_str_source(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    start: usize,
    len: usize,
    visited: &mut HashSet<usize>,
    depth: usize,
) -> bool {
    if depth >= 64 {
        return false;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        let found = match stmt {
            StmtView::Let { ty, init, .. } => {
                (ty != TypeId::UNKNOWN && ty_is_agg(table, ty))
                    || matches!(
                        table.pod.expr_node(init).map(|(v, _)| v),
                        Some(
                            ExprView::StrLit(_)
                                | ExprView::ByteStrLit(_)
                                | ExprView::SubSlice { .. }
                        )
                    )
                    || scan_expr_has_dyn_str_source(
                        table,
                        all_modules,
                        import_aliases,
                        init,
                        visited,
                        depth + 1,
                    )
            }
            StmtView::Assign { value, .. }
            | StmtView::FieldAssign { value, .. }
            | StmtView::PathFieldAssign { value, .. }
            | StmtView::DerefAssign { value, .. }
            | StmtView::Print { value, .. }
            | StmtView::Return(value)
            | StmtView::Expr(value) => scan_expr_has_dyn_str_source(
                table,
                all_modules,
                import_aliases,
                value,
                visited,
                depth + 1,
            ),
            StmtView::IndexAssign { index, value, .. }
            | StmtView::RawDerefAssign {
                ptr_expr: index,
                value,
            } => {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    index,
                    visited,
                    depth + 1,
                ) || scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    value,
                    visited,
                    depth + 1,
                )
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    cond,
                    visited,
                    depth + 1,
                ) || scan_stmts_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    then_start as usize,
                    then_len as usize,
                    visited,
                    depth + 1,
                ) || (else_len > 0
                    && scan_stmts_has_dyn_str_source(
                        table,
                        all_modules,
                        import_aliases,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        visited,
                        depth + 1,
                    ))
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    cond,
                    visited,
                    depth + 1,
                ) || scan_stmts_has_dyn_str_source(
                    table,
                    all_modules,
                    import_aliases,
                    body_start as usize,
                    body_len as usize,
                    visited,
                    depth + 1,
                )
            }
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue => false,
        };
        if found {
            return true;
        }
    }
    false
}

fn fn_uses_str_sret_inner(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
    visited: &mut HashSet<usize>,
) -> bool {
    if !matches!(func.return_ty, TypeId::STR | TypeId::BYTES)
        || func.params.len() >= crate::mir::ir::MAX_CALL_ARGS
    {
        return false;
    }
    let ptr = func as *const FunctionDef as usize;
    if !visited.insert(ptr) {
        return false;
    }
    if func.receiver_struct.is_some()
        || func.params.iter().any(|&(_, pty)| {
            is_str_like_ty(pty)
                || matches!(
                    pty.classify(),
                    TypeKind::Struct(_)
                        | TypeKind::Enum(_)
                        | TypeKind::Vec(_)
                        | TypeKind::Map(_, _)
                        | TypeKind::Array(_, _)
                )
        })
    {
        return true;
    }
    let import_aliases = build_import_aliases(table);
    scan_stmts_has_dyn_str_source(
        table,
        all_modules,
        &import_aliases,
        func.stmt_start as usize,
        func.stmt_len as usize,
        visited,
        0,
    )
}

fn ty_contains_str_like(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth >= 16 {
        return false;
    }
    if is_str_like_ty(ty) {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(elem) | TypeKind::Array(elem, _) => {
            ty_contains_str_like(table, elem, depth + 1)
        }
        TypeKind::Map(k, v) => {
            ty_contains_str_like(table, k, depth + 1)
                || ty_contains_str_like(table, v, depth + 1)
        }
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)
            .map(|s| {
                s.fields
                    .iter()
                    .any(|f| ty_contains_str_like(table, f.ty, depth + 1))
            })
            .unwrap_or(false),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| {
                e.variants.iter().any(|v| {
                    v.payload_types
                        .iter()
                        .any(|&pty| ty_contains_str_like(table, pty, depth + 1))
                })
            })
            .unwrap_or(false),
        _ => false,
    }
}

pub(super) fn fn_uses_str_sret(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
) -> bool {
    let mut visited = HashSet::new();
    fn_uses_str_sret_inner(table, all_modules, func, &mut visited)
}

pub(super) fn fn_effective_return_ty(table: &AstTable, func: &FunctionDef) -> TypeId {
    if func.return_ty.borrow_kind().is_some() {
        return func.return_ty;
    }
    let fn_idx = table
        .functions
        .iter()
        .position(|f| std::ptr::eq(f, func))
        .or_else(|| {
            table
                .functions
                .iter()
                .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
        });
    if fn_idx.and_then(|idx| table.ret_borrow(idx)) == Some(BorrowKind::Mutable) {
        TypeId::ref_of_elem(func.return_ty, BorrowKind::Mutable)
    } else {
        func.return_ty
    }
}

pub(super) fn fn_uses_agg_sret(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
) -> Option<(TypeId, u16)> {
    if func.params.len() >= crate::mir::ir::MAX_CALL_ARGS {
        return None;
    }
    let eff_ret = fn_effective_return_ty(table, func);
    if eff_ret.borrow_kind() == Some(BorrowKind::Mutable) {
        return Some((eff_ret, 2));
    }
    if matches!(eff_ret.strip_ref(), TypeId::STR | TypeId::BYTES) {
        return fn_uses_str_sret(table, all_modules, func).then_some((eff_ret, 4));
    }
    if ty_is_agg(table, eff_ret) {
        return Some((eff_ret, agg_type_slots(table, eff_ret).max(1)));
    }
    None
}

