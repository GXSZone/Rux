//! Read-only cross-module AST callee & aggregate layout resolution helpers for MIR lowering.
//!
//! Boundary invariant: depends solely on `crate::core` (never referencing `super::FnLowerer`).

mod layout;

pub(in crate::mir) use layout::{
    agg_type_slots, elem_stride, is_str_like_ty, resolve_composite_field_layout,
    resolve_composite_field_layout_d5, resolve_mir_type, resolve_struct_field_layout,
    resolve_struct_field_slot, resolve_tuple_layout, resolve_type_layout_mir, strip_mut_ref_target,
    subword_array_elem_bytes, ty_byte_width_and_signed, ty_is_agg, CompositeFieldLayout,
};

use self::layout::resolve_type_layout_mir_depth;
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef};
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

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
        ExprView::Deref(inner) => {
            let (slot, ty) = resolve_nested_agg_slot(table, all_modules, agg_vars, inner)?;
            if resolve_mir_type(table, ty).is_raw_ptr() {
                return None;
            }
            Some((slot, ty))
        }
        ExprView::UnsafeBlock(inner) => {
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
    matches!(
        name,
        "Option" | "std::option::Option" | "core::option::Option"
    ) || name.starts_with("__Option_")
}

#[inline]
pub(in crate::mir) fn is_result_enum_name(name: &str) -> bool {
    matches!(
        name,
        "Result" | "std::result::Result" | "core::result::Result"
    ) || name.starts_with("__Result_")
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

fn struct_field_has_borrow(
    table: &AstTable,
    parent_sty: TypeId,
    field: SymbolId,
) -> bool {
    let parent_sty = resolve_mir_type(table, parent_sty);
    let TypeKind::Struct(sidx) = parent_sty.classify() else {
        return false;
    };
    let Some(sdef) = table.structs.get(sidx) else {
        return false;
    };
    let fname = table.symbols.resolve(field);
    let Some(fi) = sdef
        .fields
        .iter()
        .position(|f| f.name == field || table.symbols.resolve(f.name) == fname)
    else {
        return false;
    };
    table
        .struct_field_borrows
        .get(sidx)
        .and_then(|v| v.get(fi))
        .copied()
        .flatten()
        .is_some()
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
                    if struct_field_has_borrow(table, parent_sty, field) {
                        return true;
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

#[inline]
fn module_prefix_for_name(mname: &str) -> Option<&str> {
    if mname == "__entry__" {
        None
    } else {
        Some(mname)
    }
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
            return Some((mtable, module_prefix_for_name(mname), f));
        }
    }
    None
}

fn resolve_self_prefix_callee<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    rest: &str,
    self_prefix: Option<&str>,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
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
            return Some((mtable, module_prefix_for_name(mname), f));
        }
    }
    None
}

fn resolve_ufcs_callee<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    inner: &str,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    let (ty_part, method_part) = inner.split_once(">::")?;
    let clean_ty = ty_part
        .split(" as ")
        .next()
        .unwrap_or(ty_part)
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim();
    let candidate = format!("{}::{}", clean_ty, method_part);
    find_fn_by_exact_str(table, module_prefix, all_modules, &candidate)
}

fn resolve_qualified_module_callee<'a>(
    all_modules: &'a [(String, AstTable)],
    qualified: &str,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    if let Some((mod_part, item_part)) = qualified.split_once("::") {
        for (mname, mtable) in all_modules {
            if mname == mod_part {
                if let Some(f) = mtable
                    .functions
                    .iter()
                    .find(|f| mtable.symbols.resolve(f.name) == item_part)
                {
                    return Some((mtable, module_prefix_for_name(mname), f));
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
            return Some((mtable, module_prefix_for_name(mname), f));
        }
    }
    None
}

fn resolve_scoped_callee_in_table<'a>(
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    all_modules: &'a [(String, AstTable)],
    raw: &str,
    qualified: &str,
    self_prefix: Option<&str>,
) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
    let mut stripped = qualified
        .strip_prefix("crate::")
        .or_else(|| qualified.strip_prefix("self::"))
        .unwrap_or(qualified);
    if stripped != raw {
        if let Some(found) = find_fn_by_exact_str(table, module_prefix, all_modules, stripped) {
            return Some(found);
        }
    }
    let mut super_hops = 0usize;
    while let Some(rest) = stripped.strip_prefix("super::") {
        super_hops += 1;
        stripped = rest;
    }
    let is_unqualified_extern = !raw.contains("::")
        && (table
            .cold
            .pools()
            .ext
            .view()
            .extern_fns
            .iter()
            .any(|ef| table.symbols.resolve(ef.local_name) == raw)
            || all_modules.iter().any(|(_, m)| {
                m.cold
                    .pools()
                    .ext
                    .view()
                    .extern_fns
                    .iter()
                    .any(|ef| m.symbols.resolve(ef.local_name) == raw)
            }));
    let eff_self = if is_unqualified_extern { None } else { self_prefix };
    for seed in [eff_self, module_prefix].into_iter().flatten() {
        let mut cur = seed;
        for _ in 0..super_hops {
            let Some((parent, _)) = cur.rsplit_once("::") else {
                cur = "";
                break;
            };
            cur = parent;
        }
        while !cur.is_empty() {
            let cand = format!("{cur}::{stripped}");
            if let Some(found) = find_fn_by_exact_str(table, module_prefix, all_modules, &cand) {
                return Some(found);
            }
            let Some((parent, _)) = cur.rsplit_once("::") else {
                break;
            };
            cur = parent;
        }
    }
    None
}

/// Formats the canonical symbol name of a resolved callee, prepending `cprefix` when non-empty.
#[inline]
pub(in crate::mir) fn format_resolved_callee_symbol(
    ctable: &AstTable,
    cprefix: Option<&str>,
    f: &FunctionDef,
    fallback: &str,
) -> String {
    let fname = ctable.symbols.resolve(f.name);
    if fname.is_empty() {
        return fallback.to_string();
    }
    if let Some(pfx) = cprefix.filter(|p| !p.is_empty() && !fname.starts_with(p)) {
        format!("{pfx}::{fname}")
    } else {
        fname.to_string()
    }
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
        if let Some(found) =
            resolve_self_prefix_callee(table, module_prefix, all_modules, rest, self_prefix)
        {
            return Some(found);
        }
    }
    if let Some(inner) = raw.strip_prefix('<') {
        if let Some(found) = resolve_ufcs_callee(table, module_prefix, all_modules, inner) {
            return Some(found);
        }
    }
    let qualified = import_aliases.get(raw).map(|s| s.as_str()).unwrap_or(raw);
    if let Some(found) = resolve_scoped_callee_in_table(
        table,
        module_prefix,
        all_modules,
        raw,
        qualified,
        self_prefix,
    ) {
        return Some(found);
    }
    if all_modules.is_empty() {
        return None;
    }
    resolve_qualified_module_callee(all_modules, qualified)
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

fn map_callee_ref_agg_type(
    local_table: &AstTable,
    ctable: &AstTable,
    cty: TypeId,
) -> Option<(TypeId, u16)> {
    let bk = cty.borrow_kind()?;
    if !cty.is_explicit_ref() {
        return None;
    }
    let bare = cty.strip_ref();
    let mapped_bare = map_callee_agg_type(local_table, ctable, bare)
        .map(|(t, _)| t)
        .unwrap_or(bare);
    if !ty_is_agg(local_table, mapped_bare) {
        return None;
    }
    let wrapped = TypeId::ref_of_elem(mapped_bare, bk);
    let slots = if bk == BorrowKind::Mutable
        || (bk == BorrowKind::Shared && ty_needs_ref_identity(local_table, mapped_bare, 0))
    {
        2
    } else {
        elem_stride(local_table, wrapped)
    };
    Some((wrapped, slots))
}

fn map_callee_future_sm_type(
    local_table: &AstTable,
    ctable: &AstTable,
    cty: TypeId,
    slots: u16,
) -> (TypeId, u16) {
    if let Some(midx) = cty.future_sm_idx() {
        if let Some((_, _, cdef)) = super::b2_meta::resolve_async_state_struct(ctable, &[], midx) {
            let cname = ctable.symbols.resolve(cdef.name);
            if let Some(local_idx) = local_table
                .structs
                .iter()
                .position(|s| local_table.symbols.resolve(s.name) == cname)
            {
                return (TypeId::struct_type(local_idx as u32), slots);
            }
        }
    }
    (cty, slots)
}

fn map_callee_union_type(
    local_table: &AstTable,
    ctable: &AstTable,
    cuidx: usize,
) -> Option<(TypeId, u16)> {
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
    Some((
        TypeId::union_type(local_idx as u32),
        cdef.total_slots.max(1) as u16,
    ))
}

fn map_callee_struct_type(
    local_table: &AstTable,
    ctable: &AstTable,
    csidx: usize,
) -> Option<(TypeId, u16)> {
    let cdef = ctable.structs.get(csidx)?;
    let cname = ctable.symbols.resolve(cdef.name);
    let local_idx = local_table
        .structs
        .iter()
        .position(|s| local_table.symbols.resolve(s.name) == cname)
        .unwrap_or(csidx);
    Some((
        TypeId::struct_type(local_idx as u32),
        cdef.total_slots as u16,
    ))
}

fn map_callee_enum_type(
    local_table: &AstTable,
    ctable: &AstTable,
    ceidx: usize,
) -> Option<(TypeId, u16)> {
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

fn map_callee_array_type(
    local_table: &AstTable,
    ctable: &AstTable,
    elem: TypeId,
    n: usize,
) -> Option<(TypeId, u16)> {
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
    if cty.borrow_kind().is_some() && cty.is_explicit_ref() {
        return map_callee_ref_agg_type(local_table, ctable, cty);
    }
    if is_str_like_ty(cty) {
        return Some((cty, 4));
    }
    if let Some(slots) = super::b2_meta::b2_type_slots_with(ctable, cty, &mut |t, ety, d| {
        resolve_type_layout_mir_depth(t, &[], ety, d)
    }) {
        return Some(map_callee_future_sm_type(local_table, ctable, cty, slots));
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
        TypeKind::Struct(csidx) => map_callee_struct_type(local_table, ctable, csidx),
        TypeKind::Enum(ceidx) => map_callee_enum_type(local_table, ctable, ceidx),
        TypeKind::ArrayI32(n) if n > 1 => Some((TypeId::array_i32(n as u32), n as u16)),
        TypeKind::Union(cuidx) => map_callee_union_type(local_table, ctable, cuidx),
        TypeKind::RawPtr { inner, mutable } => {
            let local_inner = map_callee_agg_type(local_table, ctable, inner)
                .map(|(t, _)| t)
                .unwrap_or(inner);
            Some((TypeId::raw_ptr_of(local_inner, mutable), 2))
        }
        TypeKind::Array(elem, n) => map_callee_array_type(local_table, ctable, elem, n),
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

fn extract_vec_elem_ty(table: &AstTable, ty: TypeId) -> TypeId {
    let bare = resolve_mir_type(table, ty).strip_ref();
    if let Some(elem) = bare.slice_elem_ty() {
        return resolve_mir_type(table, elem);
    }
    match bare.classify() {
        TypeKind::Vec(elem) | TypeKind::Array(elem, _) => resolve_mir_type(table, elem),
        _ => TypeId::I32,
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
            .map(|&(s, ty)| (s, extract_vec_elem_ty(table, ty)))
            .unwrap_or((0, TypeId::I32)),
        Some(ExprView::FieldAccess { .. }) => {
            if let Some((slot, ty)) =
                resolve_nested_agg_slot(table, all_modules, agg_vars, expr_id)
            {
                (slot, extract_vec_elem_ty(table, ty))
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

/// Returns true when `&T` / `&mut T` parameters must preserve the caller's address
/// rather than copying the struct into callee locals (atomics, OS locks, once/barrier/channel state).
pub(in crate::mir) fn ty_needs_ref_identity(
    table: &AstTable,
    ty: TypeId,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let res = resolve_mir_type(table, ty).strip_ref();
    if res.is_atomic() {
        return true;
    }
    if let Some(tidx) = res.tuple_idx() {
        return table
            .cold
            .tuple_meta(tidx)
            .is_some_and(|m| m.elem_types.iter().any(|&et| ty_needs_ref_identity(table, et, depth + 1)));
    }
    match res.classify() {
        TypeKind::Struct(sidx) => {
            let Some(sd) = table.structs.get(sidx) else {
                return false;
            };
            let raw_name = table.symbols.resolve(sd.name);
            let short = raw_name.rsplit("::").next().unwrap_or(raw_name);
            let trimmed = short.strip_prefix("__").unwrap_or(short);
            if matches!(
                trimmed,
                "Mutex" | "RwLock" | "Condvar" | "OnceLock" | "Barrier" | "ChannelState" | "UnsafeCell"
            ) || trimmed.starts_with("Mutex_")
                || trimmed.starts_with("RwLock_")
                || trimmed.starts_with("OnceLock_")
                || trimmed.starts_with("ChannelState_")
                || trimmed.starts_with("UnsafeCell_")
            {
                return true;
            }
            sd.fields.iter().any(|f| {
                let fname = table.symbols.resolve(f.name);
                fname == "lock_bytes"
                    || fname == "cond_bytes"
                    || ty_needs_ref_identity(table, f.ty, depth + 1)
            })
        }
        TypeKind::Array(elem, _) => ty_needs_ref_identity(table, elem, depth + 1),
        _ => false,
    }
}

/// Returns `true` when `ty` must be lowered/returned as a 2-slot pointer to preserve
/// pointee address (`&mut T`, or `&T` where `T` requires reference identity).
pub(in crate::mir) fn ty_is_ref_ptr_slot(table: &AstTable, ty: TypeId) -> bool {
    let ty = resolve_mir_type(table, ty);
    !ty.is_dyn_fat_ptr()
        && (ty.borrow_kind() == Some(BorrowKind::Mutable)
            || (ty.borrow_kind() == Some(BorrowKind::Shared)
                && ty_needs_ref_identity(table, ty, 0)))
}
