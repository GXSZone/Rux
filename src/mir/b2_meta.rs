//! Tuple layout computation, closure environment resolution, and function-pointer
//! metadata helpers for MIR lowering (`crate::core` only).

use crate::core::cold_meta::{
    AsyncMachineMeta, CaptureMode, ClosureMeta, DynCallMeta, FnPtrSig, VTableMeta,
};
use crate::core::layout::{FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind, ReprSpec};
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, StructDef};
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};

const TYPE_INTERNED_TAG: u32 = 0x8000_0000;

#[inline]
fn resolve_assoc_ty_local(table: &AstTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        if (ty.0 & TYPE_INTERNED_TAG) == 0 {
            break;
        }
        if let Some(next) = table
            .cold
            .find_assoc_proj_by_type(ty)
            .and_then(|m| m.resolved_ty)
            .or_else(|| {
                table
                    .cold
                    .find_impl_trait_by_type(ty)
                    .and_then(|m| m.resolved_ty)
            })
        {
            if next != ty {
                ty = next;
                continue;
            }
        }
        break;
    }
    ty
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::mir) struct TupleElemLayout {
    pub offset_bytes: u32,
    pub slot_index: u16,
    pub ty: TypeId,
    pub size_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::mir) struct TupleLayoutInfo {
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u16,
    pub elems: Vec<TupleElemLayout>,
    pub is_copy: bool,
}

/// Parses a tuple field name (`"_0"`, `"_1"`, or `"0"`, `"1"`, ...) into a 0-based element index.
#[inline]
pub(in crate::mir) fn parse_tuple_field_index(name: &str) -> Option<usize> {
    let raw = name.strip_prefix('_').unwrap_or(name);
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<usize>().ok()
}

/// Computes or reads the byte-exact layout of `TypeId::tuple(tuple_idx)` using `resolve_elem_layout`.
pub(in crate::mir) fn resolve_tuple_layout_with<F>(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    tuple_idx: u32,
    depth: usize,
    resolve_elem_layout: &mut F,
) -> Option<TupleLayoutInfo>
where
    F: FnMut(&AstTable, TypeId, usize) -> Option<(u32, u32)>,
{
    if depth > 16 {
        return None;
    }
    let (src_table, meta) = table
        .cold
        .tuple_meta(tuple_idx)
        .map(|m| (table, m))
        .or_else(|| {
            all_modules
                .iter()
                .find_map(|(_, mt)| mt.cold.tuple_meta(tuple_idx).map(|m| (mt, m)))
        })?;

    if meta.elem_types.is_empty() {
        return Some(TupleLayoutInfo {
            size_bytes: 0,
            align_bytes: 1,
            total_slots: 1,
            elems: Vec::new(),
            is_copy: true,
        });
    }

    let mut elem_sizes = Vec::with_capacity(meta.elem_types.len());
    let mut inputs = Vec::with_capacity(meta.elem_types.len());
    for &raw_ty in &meta.elem_types {
        let elem_ty = resolve_assoc_ty_local(src_table, raw_ty);
        let (mut sz, mut al) = resolve_elem_layout(src_table, elem_ty, depth + 1).unwrap_or((4, 4));
        if elem_ty.borrow_kind() == Some(BorrowKind::Shared) {
            let inner = elem_ty.strip_ref();
            if inner != elem_ty {
                if let Some((isz, ial)) = resolve_elem_layout(src_table, inner, depth + 1) {
                    if isz > sz {
                        sz = isz;
                        al = al.max(ial);
                    }
                }
            }
        }
        elem_sizes.push((elem_ty, sz, al.max(1)));
        inputs.push(FieldLayoutInput::new(elem_ty, sz, al.max(1)));
    }

    let cached_stale = meta.elem_offsets.len() != meta.elem_types.len()
        || meta.align_bytes == 0
        || inputs.iter().zip(meta.elem_offsets.iter()).enumerate().any(|(i, (inp, &off))| {
            let end = off.saturating_add(inp.size);
            end > meta.size_bytes
                || (i + 1 < meta.elem_offsets.len() && end > meta.elem_offsets[i + 1])
        });
    let (size_bytes, align_bytes, offsets) = if !cached_stale {
        (meta.size_bytes, meta.align_bytes, meta.elem_offsets.clone())
    } else {
        let computed = LayoutEngine::compute_struct_layout(
            ReprSpec::of(ReprKind::Rust),
            &inputs,
            LayoutOptions {
                preserve_decl_order: true,
            },
        )
        .ok()?;
        (
            computed.size_bytes,
            computed.align_bytes,
            computed.field_offsets,
        )
    };

    let elems = elem_sizes
        .into_iter()
        .zip(offsets)
        .map(|((ty, sz, _), offset_bytes)| TupleElemLayout {
            offset_bytes,
            slot_index: (offset_bytes / 4) as u16,
            ty,
            size_bytes: sz,
        })
        .collect();

    Some(TupleLayoutInfo {
        size_bytes,
        align_bytes,
        total_slots: size_bytes.div_ceil(4).max(1) as u16,
        elems,
        is_copy: meta.is_copy,
    })
}

/// Finds an interned `TypeId::tuple(...)` matching the given resolved element types.
pub(in crate::mir) fn find_tuple_type_by_elems(table: &AstTable, elems: &[TypeId]) -> Option<TypeId> {
    for idx in 0u32.. {
        let Some(tm) = table.cold.tuple_meta(idx) else {
            break;
        };
        if tm.elem_types.len() == elems.len()
            && tm
                .elem_types
                .iter()
                .zip(elems)
                .all(|(&a, &b)| resolve_assoc_ty_local(table, a) == resolve_assoc_ty_local(table, b))
        {
            return Some(TypeId::tuple(idx));
        }
    }
    None
}

/// Resolves a `ClosureMeta` by `closure_idx` across the current table or module list.
pub(in crate::mir) fn find_closure_meta<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    closure_idx: u32,
) -> Option<(&'a AstTable, &'a ClosureMeta)> {
    table
        .cold
        .closure_meta(closure_idx)
        .map(|m| (table, m))
        .or_else(|| {
            all_modules
                .iter()
                .find_map(|(_, mt)| mt.cold.closure_meta(closure_idx).map(|m| (mt, m)))
        })
}

/// Resolves the `__ClosureEnv_N` struct definition for `closure_idx`, if one exists.
pub(in crate::mir) fn resolve_closure_env_struct<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    closure_idx: u32,
) -> Option<(&'a AstTable, usize, &'a StructDef)> {
    let (ctable, meta) = find_closure_meta(table, all_modules, closure_idx)?;
    if let Some(sidx) = meta.env_struct_idx {
        if let Some(sdef) = ctable.structs.get(sidx) {
            return Some((ctable, sidx, sdef));
        }
    }
    if meta.env_struct_name != SymbolId::NONE {
        if let Some((sidx, sdef)) = ctable
            .structs
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == meta.env_struct_name)
        {
            return Some((ctable, sidx, sdef));
        }
        let target_name = ctable.symbols.resolve(meta.env_struct_name);
        if let Some((sidx, sdef)) = table
            .structs
            .iter()
            .enumerate()
            .find(|(_, s)| table.symbols.resolve(s.name) == target_name)
        {
            return Some((table, sidx, sdef));
        }
    }
    None
}

/// Returns the preferred function symbol for coercing a 0-capture closure to `fn(...)`.
pub(in crate::mir) fn resolve_closure_fn_ptr_callee<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    closure_idx: u32,
) -> Option<(&'a AstTable, SymbolId)> {
    let (ctable, meta) = find_closure_meta(table, all_modules, closure_idx)?;
    for sym in [
        meta.fn_ptr_adapter_name,
        meta.call_fn_name,
        meta.call_mut_fn_name,
        meta.call_once_fn_name,
    ] {
        if sym != SymbolId::NONE {
            return Some((ctable, sym));
        }
    }
    None
}

/// Returns `true` when the closure has at least one captured environment field.
#[inline]
pub(in crate::mir) fn closure_has_captures(table: &AstTable, closure_idx: u32) -> bool {
    table
        .cold
        .closure_meta(closure_idx)
        .is_some_and(|m| !m.captures.is_empty())
}

/// Returns `true` when capture field `field_idx` inside `closure_idx` is a borrow (`ByRef`/`ByMutRef`).
#[inline]
pub(in crate::mir) fn closure_capture_is_borrowed(
    table: &AstTable,
    closure_idx: u32,
    field_idx: usize,
) -> bool {
    table
        .cold
        .closure_meta(closure_idx)
        .and_then(|m| m.captures.get(field_idx))
        .is_some_and(|c| c.mode != CaptureMode::ByMove)
}

/// Resolves an `AsyncMachineMeta` by `machine_idx` across the current table or module list.
pub(in crate::mir) fn find_async_machine_meta<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    machine_idx: u32,
) -> Option<(&'a AstTable, &'a AsyncMachineMeta)> {
    table
        .cold
        .async_machine_meta(machine_idx)
        .map(|m| (table, m))
        .or_else(|| {
            all_modules
                .iter()
                .find_map(|(_, mt)| mt.cold.async_machine_meta(machine_idx).map(|m| (mt, m)))
        })
}

/// Resolves the `__AsyncState_N` struct definition for `machine_idx`, if one exists.
pub(in crate::mir) fn resolve_async_state_struct<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    machine_idx: u32,
) -> Option<(&'a AstTable, usize, &'a StructDef)> {
    let (ctable, meta) = find_async_machine_meta(table, all_modules, machine_idx)?;
    if let Some(sidx) = meta.state_struct_idx {
        if let Some(sdef) = ctable.structs.get(sidx) {
            return Some((ctable, sidx, sdef));
        }
    }
    if meta.state_struct_name != SymbolId::NONE {
        if let Some((sidx, sdef)) = ctable
            .structs
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == meta.state_struct_name)
        {
            return Some((ctable, sidx, sdef));
        }
        let target_name = ctable.symbols.resolve(meta.state_struct_name);
        if let Some((sidx, sdef)) = table
            .structs
            .iter()
            .enumerate()
            .find(|(_, s)| table.symbols.resolve(s.name) == target_name)
        {
            return Some((table, sidx, sdef));
        }
    }
    None
}

/// Returns the `machine_idx` whose `__AsyncState_N` struct matches `struct_idx`, if any.
pub(in crate::mir) fn find_async_machine_by_struct_idx(
    table: &AstTable,
    struct_idx: usize,
) -> Option<u32> {
    let machines = table.cold.pools().async_machines;
    if machines.is_empty() {
        return None;
    }
    let sname = table
        .structs
        .get(struct_idx)
        .map(|s| table.symbols.resolve(s.name));
    for meta in machines {
        if meta.state_struct_idx == Some(struct_idx)
            || sname.is_some_and(|n| table.symbols.resolve(meta.state_struct_name) == n)
        {
            return Some(meta.machine_idx);
        }
    }
    None
}

/// Resolves `(size_bytes, align_bytes)` for Wave B2/B4 types (`Tuple`, `FnPtr`, `ClosureTy`, `FutureStateMachine`).
pub(in crate::mir) fn b2_type_layout_with<F>(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
    depth: usize,
    resolve_elem_layout: &mut F,
) -> Option<(u32, u32)>
where
    F: FnMut(&AstTable, TypeId, usize) -> Option<(u32, u32)>,
{
    if ty.is_fn_ptr() {
        return Some((8, 8));
    }
    if let Some(tidx) = ty.tuple_idx() {
        return resolve_tuple_layout_with(
            table,
            all_modules,
            tidx,
            depth + 1,
            resolve_elem_layout,
        )
        .map(|l| (l.size_bytes, l.align_bytes));
    }
    if let Some(cidx) = ty.closure_idx() {
        return Some(
            resolve_closure_env_struct(table, all_modules, cidx)
                .map(|(_, _, sdef)| (sdef.size_bytes, sdef.align_bytes.max(1)))
                .unwrap_or((0, 1)),
        );
    }
    if let Some(midx) = ty.future_sm_idx() {
        return Some(
            resolve_async_state_struct(table, all_modules, midx)
                .map(|(_, _, sdef)| (sdef.size_bytes, sdef.align_bytes.max(1)))
                .unwrap_or((4, 4)),
        );
    }
    None
}

/// Resolves MIR stack slot count for Wave B2/B4 types (`FnPtr`, `Tuple`, `ClosureTy`, `FutureStateMachine`).
pub(in crate::mir) fn b2_type_slots_with<F>(
    table: &AstTable,
    ty: TypeId,
    resolve_elem_layout: &mut F,
) -> Option<u16>
where
    F: FnMut(&AstTable, TypeId, usize) -> Option<(u32, u32)>,
{
    let bare = ty.strip_ref();
    if bare.is_fn_ptr() {
        return Some(2);
    }
    if let Some(tidx) = bare.tuple_idx() {
        return Some(
            resolve_tuple_layout_with(table, &[], tidx, 0, resolve_elem_layout)
                .map(|l| l.total_slots)
                .unwrap_or(1),
        );
    }
    if let Some(cidx) = bare.closure_idx() {
        return Some(
            resolve_closure_env_struct(table, &[], cidx)
                .map(|(_, _, s)| s.total_slots.max(1) as u16)
                .unwrap_or(2),
        );
    }
    if let Some(midx) = bare.future_sm_idx() {
        return Some(
            resolve_async_state_struct(table, &[], midx)
                .map(|(_, _, s)| s.total_slots.max(1) as u16)
                .unwrap_or(2),
        );
    }
    None
}

/// Resolves a bare function-pointer signature from `TypeId::fn_ptr(...)`.
pub(in crate::mir) fn fn_ptr_sig_for_ty<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    ty: TypeId,
) -> Option<(&'a AstTable, &'a FnPtrSig)> {
    let sig_idx = ty.fn_ptr_idx()?;
    table
        .cold
        .fn_ptr_sig(sig_idx)
        .map(|s| (table, s))
        .or_else(|| {
            all_modules
                .iter()
                .find_map(|(_, mt)| mt.cold.fn_ptr_sig(sig_idx).map(|s| (mt, s)))
        })
}

/// Resolves a `VTableMeta` entry by `vtable_spec_idx` across the current table or module list.
pub(in crate::mir) fn find_vtable_meta<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    vtable_spec_idx: u32,
) -> Option<(&'a AstTable, &'a VTableMeta)> {
    table
        .cold
        .pools()
        .vtable_specs
        .get(vtable_spec_idx as usize)
        .map(|m| (table, m))
        .or_else(|| {
            all_modules.iter().find_map(|(_, mt)| {
                mt.cold
                    .pools()
                    .vtable_specs
                    .get(vtable_spec_idx as usize)
                    .map(|m| (mt, m))
            })
        })
}

/// Resolves a `DynCallMeta` entry by `dyn_call_idx` across the current table or module list.
pub(in crate::mir) fn find_dyn_call_meta<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    dyn_call_idx: u32,
) -> Option<(&'a AstTable, &'a DynCallMeta)> {
    table
        .cold
        .pools()
        .dyn_calls
        .get(dyn_call_idx as usize)
        .map(|m| (table, m))
        .or_else(|| {
            all_modules.iter().find_map(|(_, mt)| {
                mt.cold
                    .pools()
                    .dyn_calls
                    .get(dyn_call_idx as usize)
                    .map(|m| (mt, m))
            })
        })
}

/// Returns `true` when `ty` is a 16B `dyn Trait` fat pointer or a direct reference to one.
#[inline]
pub(in crate::mir) fn is_dyn_fat_ptr_or_ref(ty: TypeId) -> bool {
    ty.is_dyn_fat_ptr() || (ty.is_explicit_ref() && ty.strip_one_ref().is_dyn_fat_ptr())
}

/// Returns the MIR stack slot count for a `dyn Trait` fat pointer or reference to one.
#[inline]
pub(in crate::mir) fn b3_dyn_fat_ptr_slots(ty: TypeId) -> Option<u16> {
    if ty.is_dyn_fat_ptr() {
        return Some(4);
    }
    if ty.is_explicit_ref() && ty.strip_one_ref().is_dyn_fat_ptr() {
        return Some(if ty.borrow_kind() == Some(BorrowKind::Mutable) {
            2
        } else {
            4
        });
    }
    None
}

pub(in crate::mir) fn resolve_enum_discriminant(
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

pub(in crate::mir) fn resolve_arm_discriminant(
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

pub(in crate::mir) fn is_pin_passthrough_callee_name(cname: &str) -> bool {
    if cname.starts_with("__pin_new_unchecked_") || cname.starts_with("__pin_get_unchecked_mut_")
    {
        return true;
    }
    let method = if let Some(rest) = cname
        .strip_prefix("core::pin::Pin::")
        .or_else(|| cname.strip_prefix("std::pin::Pin::"))
        .or_else(|| cname.strip_prefix("Pin::"))
    {
        rest
    } else {
        return false;
    };
    matches!(
        method,
        "new_unchecked"
            | "new"
            | "get_unchecked_mut"
            | "into_inner_unchecked"
            | "into_inner"
            | "as_mut"
            | "as_ref"
            | "get_ref"
    )
}

pub(in crate::mir) fn is_pin_pointer_field_for_ty(
    table: &AstTable,
    resolved_base_ty: TypeId,
    field: SymbolId,
) -> bool {
    if table.symbols.resolve(field) != "pointer" {
        return false;
    }
    let bare = resolved_base_ty.strip_ref();
    match bare.classify() {
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)
            .is_none_or(|s| !s.fields.iter().any(|f| f.name == field)),
        TypeKind::Union(uidx) => table
            .cold
            .union_def(uidx)
            .is_none_or(|u| !u.fields.iter().any(|f| f.name == field)),
        _ => !bare.is_tuple() && !bare.is_closure_ty() && !bare.is_future_sm(),
    }
}

pub(in crate::mir) fn is_async_internal_field_name(name: &str) -> bool {
    name == "__state" || name.starts_with("__await_fut_") || name.starts_with("__live_slot_")
}

pub(in crate::mir) fn unwrap_pin_syntax_expr(table: &AstTable, mut eid: ExprId) -> ExprId {
    for _ in 0..16 {
        let Some((view, _)) = table.pod.expr_node(eid) else {
            break;
        };
        match view {
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } if arg_count >= 1
                && is_pin_passthrough_callee_name(table.symbols.resolve(callee)) =>
            {
                eid = table.pod.expr_list(list_start, arg_count)[0];
            }
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len: 1,
            } if table.symbols.resolve(struct_name) == "Pin" => {
                eid = table.pod.expr_list(list_start, 1)[0];
            }
            _ => break,
        }
    }
    eid
}

#[inline]
pub(in crate::mir) fn ext_extern_fns(
    table: &AstTable,
) -> &[crate::core::ext_meta::ExternFnDecl] {
    table.cold.pools().ext.view().extern_fns
}

#[inline]
pub(in crate::mir) fn ext_fn_exports(
    table: &AstTable,
) -> &[crate::core::ext_meta::FnExportMeta] {
    table.cold.pools().ext.view().fn_exports
}

#[inline]
pub(in crate::mir) fn ext_cfg_target(table: &AstTable) -> Option<crate::core::TargetTriple> {
    table.cold.pools().ext.view().cfg_env.map(|c| c.target)
}

#[inline]
fn ext_extern_statics(table: &AstTable) -> &[crate::core::ext_meta::ExternStaticDecl] {
    table.cold.pools().ext.view().extern_statics
}

/// Resolves an external FFI function declaration across the local module, import aliases, and dependency modules.
pub(in crate::mir) fn find_extern_fn_decl<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    import_aliases: &std::collections::HashMap<String, String>,
    callee: crate::core::SymbolId,
    callee_name: &str,
) -> Option<(&'a AstTable, &'a crate::core::ext_meta::ExternFnDecl)> {
    let local_fns = ext_extern_fns(table);
    if !local_fns.is_empty() {
        if let Some(d) = local_fns
            .iter()
            .find(|d| d.local_name == callee || table.symbols.resolve(d.local_name) == callee_name)
        {
            return Some((table, d));
        }
    }
    let resolved = import_aliases
        .get(callee_name)
        .map(|s| s.as_str())
        .unwrap_or(callee_name);
    if let Some((mod_name, fn_name)) = resolved.rsplit_once("::") {
        for (mname, mtable) in all_modules {
            if mname == mod_name {
                if let Some(d) = ext_extern_fns(mtable)
                    .iter()
                    .find(|d| mtable.symbols.resolve(d.local_name) == fn_name)
                {
                    return Some((mtable, d));
                }
            }
        }
    }
    let mut found = None;
    for (_, mtable) in all_modules {
        let mod_fns = ext_extern_fns(mtable);
        if mod_fns.is_empty() {
            continue;
        }
        if let Some(d) = mod_fns
            .iter()
            .find(|d| mtable.symbols.resolve(d.local_name) == callee_name)
        {
            if found.is_some() {
                return None;
            }
            found = Some((mtable, d));
        }
    }
    found
}

/// Resolves an external FFI static declaration across the local module and dependency modules.
pub(in crate::mir) fn find_extern_static_decl<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    sym: crate::core::SymbolId,
    sym_name: &str,
) -> Option<(&'a AstTable, &'a crate::core::ext_meta::ExternStaticDecl)> {
    let local_statics = ext_extern_statics(table);
    if !local_statics.is_empty() {
        if let Some(d) = local_statics
            .iter()
            .find(|d| d.local_name == sym || table.symbols.resolve(d.local_name) == sym_name)
        {
            return Some((table, d));
        }
    }
    if let Some((mod_name, item_name)) = sym_name.rsplit_once("::") {
        for (mname, mtable) in all_modules {
            if mname == mod_name {
                if let Some(d) = ext_extern_statics(mtable)
                    .iter()
                    .find(|d| mtable.symbols.resolve(d.local_name) == item_name)
                {
                    return Some((mtable, d));
                }
            }
        }
    }
    None
}
