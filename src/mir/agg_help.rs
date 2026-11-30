//! Read-only cross-module AST callee & aggregate layout resolution helpers for MIR lowering.
//!
//! Boundary invariant: depends solely on `crate::core` (never referencing `super::FnLowerer`).

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, MatchArm};
use crate::core::{ExprId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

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

pub(super) fn resolve_struct_field_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> (u16, TypeId) {
    if let TypeKind::Struct(i) = sty.classify() {
        if let Some(fd) = table
            .structs
            .get(i)
            .and_then(|d| d.fields.iter().find(|f| f.name == field))
        {
            return (fd.slot_index as u16, fd.ty);
        }
        let fname = table.symbols.resolve(field);
        for (_, mtable) in all_modules {
            for sdef in &mtable.structs {
                if let Some(fd) = sdef
                    .fields
                    .iter()
                    .find(|f| mtable.symbols.resolve(f.name) == fname)
                {
                    return (fd.slot_index as u16, fd.ty);
                }
            }
        }
    }
    (0, TypeId::I32)
}

pub(super) fn resolve_nested_agg_slot(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    expr_id: ExprId,
) -> Option<(u16, TypeId)> {
    match table.pod.expr_node(expr_id).map(|(v, _)| v)? {
        ExprView::Var(sym) => agg_vars.get(&sym).copied(),
        ExprView::FieldAccess { base, field } => {
            let (bslot, sty) = resolve_nested_agg_slot(table, all_modules, agg_vars, base)?;
            let (fslot, fty) = resolve_struct_field_layout(table, all_modules, sty, field);
            Some((bslot + fslot, fty))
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
    if cty == TypeId::STRING {
        return Some((TypeId::STRING, 4));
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
        _ => None,
    }
}

pub(super) fn call_exprs_pass_agg(
    table: &AstTable,
    agg_vars: &HashMap<SymbolId, (u16, TypeId)>,
    exprs: &[ExprId],
) -> bool {
    exprs.iter().any(|&eid| {
        matches!(
            table.pod.expr_node(eid).map(|(v, _)| v),
            Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) if agg_vars.contains_key(&s)
        )
    })
}

pub(super) fn agg_type_slots(table: &AstTable, ty: TypeId) -> u16 {
    if matches!(ty.classify(), TypeKind::Vec(_)) || ty == TypeId::STRING {
        return 4;
    }
    if matches!(ty.classify(), TypeKind::Map(_, _)) {
        return 6;
    }
    match ty.classify() {
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)
            .map(|s| s.total_slots as u16)
            .unwrap_or(2),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| e.total_slots as u16)
            .unwrap_or(2),
        TypeKind::ArrayI32(n) => n.max(1) as u16,
        _ => 2,
    }
}

pub(super) fn elem_stride(table: &AstTable, elem_ty: TypeId) -> u16 {
    match elem_ty.classify() {
        TypeKind::Struct(_) | TypeKind::Enum(_) => agg_type_slots(table, elem_ty),
        TypeKind::ArrayI32(n) => (n as u16).max(1),
        TypeKind::Vec(_) => 4,
        TypeKind::Map(_, _) => 6,
        TypeKind::Primitive(_) if elem_ty == TypeId::STRING => 4,
        TypeKind::Primitive(_) => 1,
    }
}

pub(super) fn resolve_vec_slot_and_elem(
    table: &AstTable,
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
        Some(ExprView::Deref(inner)) => resolve_vec_slot_and_elem(table, agg_vars, inner),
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
