//! Type resolution, aggregate byte/slot sizing, and composite field layout helpers for MIR lowering.

use crate::core::cold_meta::ColdReprTarget;
use crate::core::layout::{
    primitive_size_align, FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind,
};
use crate::core::pod_ast::{AstTable, StructDef};
use crate::core::{BorrowKind, SymbolId, TypeId, TypeKind};
use crate::mir::b2_meta;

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

fn resolve_cold_nominal_type(
    table: &AstTable,
    ty: TypeId,
    self_ty: Option<TypeId>,
    depth: usize,
) -> Option<TypeId> {
    if let Some(meta) = table.cold.find_assoc_proj_by_type(ty) {
        let base_self = resolve_mir_type_cold(table, meta.self_ty, self_ty, depth + 1);
        if let Some(resolved) = meta.resolved_ty {
            if resolved != ty {
                return Some(resolve_mir_type_cold(
                    table,
                    resolved,
                    Some(base_self),
                    depth + 1,
                ));
            }
        }
        return Some(ty);
    }
    if let Some(meta) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = meta.resolved_ty {
            if resolved != ty {
                return Some(resolve_mir_type_cold(table, resolved, self_ty, depth + 1));
            }
        }
        return Some(ty);
    }
    None
}

fn resolve_cold_compound_type(
    table: &AstTable,
    ty: TypeId,
    self_ty: Option<TypeId>,
    depth: usize,
) -> TypeId {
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
    if let Some(resolved) = resolve_cold_nominal_type(table, ty, self_ty, depth) {
        return resolved;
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
    resolve_cold_compound_type(table, ty, self_ty, depth)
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
) -> Option<b2_meta::TupleLayoutInfo> {
    b2_meta::resolve_tuple_layout_with(table, all_modules, tuple_idx, depth, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, all_modules, ety, d)
    })
}

fn resolve_struct_type_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sidx: usize,
    depth: usize,
) -> Option<(u32, u32)> {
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
        .map(|c| {
            let eff_sz = if repr == crate::core::layout::ReprSpec::of(ReprKind::Rust) {
                c.size_bytes.max(sdef.size_bytes)
            } else {
                c.size_bytes
            };
            (eff_sz, c.align_bytes)
        })
}

fn resolve_union_type_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    uidx: usize,
    depth: usize,
) -> Option<(u32, u32)> {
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

fn resolve_enum_type_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    eidx: usize,
    depth: usize,
) -> Option<(u32, u32)> {
    let edef = table.enums.get(eidx)?;
    let repr = table.cold.repr(ColdReprTarget::Enum(eidx));
    let mut var_inputs = Vec::with_capacity(edef.variants.len());
    for v in &edef.variants {
        let mut fields = Vec::with_capacity(v.payload_types.len());
        for &pty in &v.payload_types {
            let (sz, al) = resolve_type_layout_mir_depth(table, all_modules, pty, depth + 1)?;
            fields.push(FieldLayoutInput::new(pty, sz, al));
        }
        var_inputs.push(fields);
    }
    let slices: Vec<&[FieldLayoutInput]> = var_inputs.iter().map(|v| v.as_slice()).collect();
    LayoutEngine::compute_enum_layout(repr, &slices)
        .ok()
        .map(|c| (c.size_bytes, c.align_bytes))
}

pub(super) fn resolve_type_layout_mir_depth(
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
        b2_meta::b2_type_layout_with(table, all_modules, ty, depth, &mut |t, ety, d| {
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
        TypeKind::Struct(sidx) => resolve_struct_type_layout(table, all_modules, sidx, depth),
        TypeKind::Union(uidx) => resolve_union_type_layout(table, all_modules, uidx, depth),
        TypeKind::Enum(eidx) => resolve_enum_type_layout(table, all_modules, eidx, depth),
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

#[inline]
pub(in crate::mir) fn strip_mut_ref_target(ty: TypeId) -> TypeId {
    ty.strip_one_ref()
}

fn resolve_tuple_field_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    tidx: u32,
    fname: &str,
) -> Option<CompositeFieldLayout> {
    let idx = b2_meta::parse_tuple_field_index(fname)?;
    let tlayout = resolve_tuple_layout(table, all_modules, tidx, 0)?;
    let elem = tlayout.elems.get(idx)?;
    Some(CompositeFieldLayout {
        slot_index: elem.slot_index,
        offset_bytes: elem.offset_bytes,
        ty: elem.ty,
        is_packed_or_union: !elem.offset_bytes.is_multiple_of(4),
    })
}

fn unwrap_env_struct_ty(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    bare: TypeId,
) -> TypeId {
    if let Some(cidx) = bare.closure_idx() {
        b2_meta::resolve_closure_env_struct(table, all_modules, cidx)
            .map(|(_, sidx, _)| TypeId::struct_type(sidx as u32))
            .unwrap_or(bare)
    } else if let Some(midx) = bare.future_sm_idx() {
        b2_meta::resolve_async_state_struct(table, all_modules, midx)
            .map(|(_, sidx, _)| TypeId::struct_type(sidx as u32))
            .unwrap_or(bare)
    } else {
        bare
    }
}

fn resolve_union_field_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    uidx: usize,
    field: SymbolId,
    fname: &str,
) -> Option<CompositeFieldLayout> {
    if let Some(udef) = table.cold.union_def(uidx) {
        if let Some(fd) = udef.fields.iter().find(|f| f.name == field) {
            return Some(CompositeFieldLayout {
                slot_index: 0,
                offset_bytes: 0,
                ty: resolve_mir_type(table, fd.ty),
                is_packed_or_union: true,
            });
        }
    }
    for (_, mtable) in all_modules {
        let mut cur_uidx = 0usize;
        while let Some(udef) = mtable.cold.union_def(cur_uidx) {
            cur_uidx += 1;
            if let Some(fd) = udef
                .fields
                .iter()
                .find(|f| mtable.symbols.resolve(f.name) == fname)
            {
                return Some(CompositeFieldLayout {
                    slot_index: 0,
                    offset_bytes: 0,
                    ty: resolve_mir_type(mtable, fd.ty),
                    is_packed_or_union: true,
                });
            }
        }
    }
    None
}

fn find_struct_field_def<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    sidx: usize,
    field: SymbolId,
    fname: &str,
) -> Option<(&'a AstTable, usize, &'a StructDef, usize)> {
    if let Some(found) = table.structs.get(sidx).and_then(|d| {
        d.fields
            .iter()
            .position(|f| f.name == field)
            .map(|fi| (table, sidx, d, fi))
    }) {
        return Some(found);
    }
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
}

fn compute_layout_engine_field_offset(
    ftable: &AstTable,
    all_modules: &[(String, AstTable)],
    repr: crate::core::layout::ReprSpec,
    sdef: &StructDef,
    fi: usize,
) -> Option<u32> {
    let mut inputs = Vec::with_capacity(sdef.fields.len());
    for f in &sdef.fields {
        let (sz, al) = resolve_type_layout_mir_depth(ftable, all_modules, f.ty, 0)?;
        inputs.push(FieldLayoutInput::new(f.ty, sz, al));
    }
    LayoutEngine::compute_struct_layout(repr, &inputs, LayoutOptions::default())
        .ok()
        .and_then(|c| c.field_offsets.get(fi).copied())
}

fn compute_struct_field_offset(
    ftable: &AstTable,
    all_modules: &[(String, AstTable)],
    fsidx: usize,
    sdef: &StructDef,
    fi: usize,
) -> (u32, bool) {
    let fd = &sdef.fields[fi];
    let repr = ftable.cold.repr(ColdReprTarget::Struct(fsidx));
    let is_packed = repr.packed.is_some();
    let has_explicit_byte_offsets = sdef
        .fields
        .iter()
        .any(|f| f.offset_bytes > 0 && f.offset_bytes != f.slot_index.saturating_mul(4));
    let offset_bytes =
        if has_explicit_byte_offsets && !(fd.offset_bytes == 0 && fd.slot_index > 0) {
            fd.offset_bytes
        } else if is_packed || repr.kind == ReprKind::C || repr.kind == ReprKind::Transparent {
            compute_layout_engine_field_offset(ftable, all_modules, repr, sdef, fi)
                .unwrap_or_else(|| fd.slot_index.saturating_mul(4))
        } else {
            fd.slot_index.saturating_mul(4)
        };
    (offset_bytes, is_packed)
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
        if let Some(layout) = resolve_tuple_field_layout(table, all_modules, tidx, fname) {
            return layout;
        }
    }
    let bare = unwrap_env_struct_ty(table, all_modules, bare);
    match bare.classify() {
        TypeKind::Union(uidx) => {
            if let Some(layout) =
                resolve_union_field_layout(table, all_modules, uidx, field, fname)
            {
                return layout;
            }
        }
        TypeKind::Struct(sidx) => {
            if let Some((ftable, fsidx, sdef, fi)) =
                find_struct_field_def(table, all_modules, sidx, field, fname)
            {
                let (offset_bytes, is_packed) =
                    compute_struct_field_offset(ftable, all_modules, fsidx, sdef, fi);
                return CompositeFieldLayout {
                    slot_index: (offset_bytes / 4) as u16,
                    offset_bytes,
                    ty: resolve_mir_type(ftable, sdef.fields[fi].ty),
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

pub(in crate::mir) fn resolve_struct_field_slot(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> u16 {
    resolve_struct_field_layout(table, all_modules, sty, field).0
}

pub(in crate::mir) fn ty_is_agg(table: &AstTable, ty: TypeId) -> bool {
    let ty = resolve_mir_type(table, ty);
    if b2_meta::is_dyn_fat_ptr_or_ref(ty) || ty.strip_ref().is_atomic() {
        return true;
    }
    if ty == TypeId::MUT_REF_I32 {
        return false;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        let bare = strip_mut_ref_target(ty);
        return !(bare.is_float() || bare.is_integer() || matches!(bare, TypeId::BOOL | TypeId::CHAR));
    }
    let bare = ty.strip_ref();
    if is_str_like_ty(ty)
        || bare.is_tuple()
        || bare.is_fn_ptr()
        || bare.is_closure_ty()
        || bare.is_future_sm()
    {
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

fn agg_nominal_type_slots(table: &AstTable, ty: TypeId) -> Option<u16> {
    match ty.classify() {
        TypeKind::Struct(sidx) => Some(
            table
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
        ),
        TypeKind::Enum(eidx) => Some(
            table
                .enums
                .get(eidx)
                .map(|e| e.total_slots as u16)
                .unwrap_or(2),
        ),
        TypeKind::Union(uidx) => {
            let def_slots = table
                .cold
                .union_def(uidx)
                .map(|u| u.total_slots.max(1) as u16)
                .unwrap_or(2);
            let layout_slots = resolve_type_layout_mir_depth(table, &[], ty, 0)
                .map(|(sz, _)| sz.div_ceil(4).max(1) as u16)
                .unwrap_or(def_slots);
            Some(def_slots.max(layout_slots))
        }
        _ => None,
    }
}

fn agg_primitive_slots(ty: TypeId) -> u16 {
    if ty.strip_ref().is_atomic() {
        return ty
            .strip_ref()
            .atomic_info()
            .map(|(_, w)| if w == 8 { 2 } else { 1 })
            .unwrap_or(1);
    }
    if ty.strip_ref() == TypeId::F64 || ty.strip_ref().is_64bit_int() {
        2
    } else {
        1
    }
}

pub(in crate::mir) fn agg_type_slots(table: &AstTable, ty: TypeId) -> u16 {
    let ty = resolve_mir_type(table, ty);
    if let Some(slots) = b2_meta::b3_dyn_fat_ptr_slots(ty) {
        return slots;
    }
    if super::ty_is_ref_ptr_slot(table, ty) {
        return 2;
    }
    if matches!(ty.classify(), TypeKind::Vec(_)) || is_str_like_ty(ty) {
        return 4;
    }
    if let Some(slots) = b2_meta::b2_type_slots_with(table, ty, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, &[], ety, d)
    }) {
        return slots;
    }
    if let Some(slots) = agg_nominal_type_slots(table, ty) {
        return slots;
    }
    match ty.classify() {
        TypeKind::ArrayI32(n) => n.max(1) as u16,
        TypeKind::Array(elem, n) => {
            if let Some((w, _)) = subword_array_elem_bytes(elem) {
                ((n.max(1) as u32) * (w as u32)).div_ceil(4).max(1) as u16
            } else {
                (n.max(1) as u16).saturating_mul(elem_stride(table, elem))
            }
        }
        TypeKind::Primitive(_) => agg_primitive_slots(ty),
        TypeKind::RawPtr { .. } => 2,
        TypeKind::Vec(_) => 4,
        TypeKind::Map(_, _) => 6,
        TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Union(_) => 2,
    }
}

fn elem_compound_stride(table: &AstTable, elem_ty: TypeId) -> u16 {
    match elem_ty.classify() {
        TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Union(_) | TypeKind::Array(_, _) => {
            agg_type_slots(table, elem_ty)
        }
        TypeKind::ArrayI32(n) => (n as u16).max(1),
        TypeKind::RawPtr { .. } => 2,
        TypeKind::Vec(_) => 4,
        TypeKind::Map(_, _) => 6,
        TypeKind::Primitive(_) if is_str_like_ty(elem_ty) => 4,
        TypeKind::Primitive(_) => agg_primitive_slots(elem_ty),
    }
}

pub(in crate::mir) fn elem_stride(table: &AstTable, elem_ty: TypeId) -> u16 {
    let elem_ty = resolve_mir_type(table, elem_ty);
    if let Some(slots) = b2_meta::b3_dyn_fat_ptr_slots(elem_ty) {
        return slots;
    }
    if super::ty_is_ref_ptr_slot(table, elem_ty) {
        return 2;
    }
    if let Some(slots) = b2_meta::b2_type_slots_with(table, elem_ty, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, &[], ety, d)
    }) {
        return slots;
    }
    if let Some((_, w)) = elem_ty.strip_ref().atomic_info() {
        return if w == 8 { 2 } else { 1 };
    }
    elem_compound_stride(table, elem_ty)
}

pub(in crate::mir) fn resolve_composite_field_layout_d5(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> CompositeFieldLayout {
    let fname = table.symbols.resolve(field);
    if !fname.is_empty() && fname.bytes().all(|b| b.is_ascii_digit()) {
        let bare = resolve_mir_type(table, sty).strip_ref();
        if let TypeKind::Struct(sidx) = bare.classify() {
            if let Some(sdef) = table.structs.get(sidx) {
                let has_exact = sdef
                    .fields
                    .iter()
                    .any(|f| table.symbols.resolve(f.name) == fname);
                if !has_exact {
                    if let Ok(idx) = fname.parse::<usize>() {
                        let underscore_name = format!("_{idx}");
                        if let Some(f) = sdef
                            .fields
                            .iter()
                            .find(|f| table.symbols.resolve(f.name) == underscore_name)
                            .or_else(|| sdef.fields.get(idx))
                        {
                            return resolve_composite_field_layout(table, all_modules, sty, f.name);
                        }
                    }
                }
            }
        }
    }
    resolve_composite_field_layout(table, all_modules, sty, field)
}
