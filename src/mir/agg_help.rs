//! Read-only cross-module AST callee & aggregate layout resolution helpers for MIR lowering.
//!
//! Boundary invariant: depends solely on `crate::core` (never referencing `super::FnLowerer`).

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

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
        TypeKind::Array(elem, n) => {
            let local_elem = map_callee_agg_type(local_table, ctable, elem)
                .map(|(t, _)| t)
                .unwrap_or(elem);
            if n > 1 || ty_is_agg(local_table, local_elem) {
                let slots = (n.max(1) as u16).saturating_mul(elem_stride(local_table, local_elem));
                Some((TypeId::array_of(local_elem, n as u32), slots))
            } else {
                None
            }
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

pub(super) fn ty_is_agg(table: &AstTable, ty: TypeId) -> bool {
    if ty == TypeId::MUT_REF_I32 {
        return false;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) || is_str_like_ty(ty) {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) => true,
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| e.max_payload_slots > 0)
            .unwrap_or(false),
        TypeKind::ArrayI32(n) => n > 1,
        TypeKind::Array(elem, n) => {
            n > 1 || elem.borrow_kind() == Some(BorrowKind::Mutable) || ty_is_agg(table, elem)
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
            .map(|s| s.total_slots as u16)
            .unwrap_or(2),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| e.total_slots as u16)
            .unwrap_or(2),
        TypeKind::ArrayI32(n) => n.max(1) as u16,
        TypeKind::Array(elem, n) => (n.max(1) as u16).saturating_mul(elem_stride(table, elem)),
        _ => 2,
    }
}

pub(super) fn elem_stride(table: &AstTable, elem_ty: TypeId) -> u16 {
    if elem_ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return 2;
    }
    match elem_ty.classify() {
        TypeKind::Struct(_) | TypeKind::Enum(_) => agg_type_slots(table, elem_ty),
        TypeKind::ArrayI32(n) => (n as u16).max(1),
        TypeKind::Array(elem, n) => (n as u16).max(1).saturating_mul(elem_stride(table, elem)),
        TypeKind::Vec(_) => 4,
        TypeKind::Map(_, _) => 6,
        TypeKind::Primitive(_) if is_str_like_ty(elem_ty) => 4,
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

struct DynStrScanState {
    lets: Vec<(SymbolId, TypeId, ExprId)>,
    assigns: Vec<(SymbolId, ExprId)>,
    match_bindings: Vec<(SymbolId, ExprId)>,
    reassigned: HashSet<SymbolId>,
    let_types: HashMap<SymbolId, TypeId>,
}

fn scan_expr_for_dyn_str(
    table: &AstTable,
    expr_id: ExprId,
    state: &mut DynStrScanState,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 64 {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_for_dyn_str(table, stmt_start as usize, stmt_len as usize, state, depth + 1);
            scan_expr_for_dyn_str(table, tail, state, depth + 1);
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_for_dyn_str(table, cond, state, depth + 1);
            scan_expr_for_dyn_str(table, then_expr, state, depth + 1);
            if has_else {
                scan_expr_for_dyn_str(table, else_expr, state, depth + 1);
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_for_dyn_str(table, scrutinee, state, depth + 1);
            let arms = table.pod.match_arms(arm_start, arm_count).to_vec();
            for arm in arms {
                let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                for &bsym in &arm.bindings[..cnt] {
                    if bsym != SymbolId::NONE {
                        state.match_bindings.push((bsym, scrutinee));
                    }
                }
                scan_expr_for_dyn_str(table, arm.body, state, depth + 1);
            }
        }
        ExprView::Call {
            list_start,
            arg_count,
            ..
        }
        | ExprView::StructInit {
            list_start,
            list_len: arg_count,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len: arg_count,
        } => {
            let args = table.pod.expr_list(list_start, arg_count).to_vec();
            for a in args {
                scan_expr_for_dyn_str(table, a, state, depth + 1);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            let args = table.pod.expr_list(list_start, payload_len as u16).to_vec();
            for a in args {
                scan_expr_for_dyn_str(table, a, state, depth + 1);
            }
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr_for_dyn_str(table, lhs, state, depth + 1);
            scan_expr_for_dyn_str(table, rhs, state, depth + 1);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_for_dyn_str(table, base, state, depth + 1);
            scan_expr_for_dyn_str(table, start, state, depth + 1);
            scan_expr_for_dyn_str(table, end, state, depth + 1);
        }
        ExprView::SliceIndex { base, index } => {
            scan_expr_for_dyn_str(table, base, state, depth + 1);
            scan_expr_for_dyn_str(table, index, state, depth + 1);
        }
        ExprView::ArrayIndex { index, .. } => {
            scan_expr_for_dyn_str(table, index, state, depth + 1);
        }
        ExprView::FieldAccess { base, .. }
        | ExprView::Deref(base)
        | ExprView::SliceLen(base)
        | ExprView::Try(base) => {
            scan_expr_for_dyn_str(table, base, state, depth + 1);
        }
        _ => {}
    }
}

fn scan_stmts_for_dyn_str(
    table: &AstTable,
    start: usize,
    len: usize,
    state: &mut DynStrScanState,
    depth: usize,
) {
    if depth >= 64 {
        return;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, ty, init, .. } => {
                state.lets.push((name, ty, init));
                state.let_types.entry(name).or_insert(ty);
                scan_expr_for_dyn_str(table, init, state, depth + 1);
            }
            StmtView::Assign { target, value } => {
                state.reassigned.insert(target);
                state.assigns.push((target, value));
                scan_expr_for_dyn_str(table, value, state, depth + 1);
            }
            StmtView::FieldAssign { value, .. }
            | StmtView::PathFieldAssign { value, .. }
            | StmtView::DerefAssign { value, .. }
            | StmtView::Print { value, .. }
            | StmtView::Return(value)
            | StmtView::Expr(value) => {
                scan_expr_for_dyn_str(table, value, state, depth + 1);
            }
            StmtView::IndexAssign { index, value, .. } => {
                scan_expr_for_dyn_str(table, index, state, depth + 1);
                scan_expr_for_dyn_str(table, value, state, depth + 1);
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_for_dyn_str(table, cond, state, depth + 1);
                scan_stmts_for_dyn_str(
                    table,
                    then_start as usize,
                    then_len as usize,
                    state,
                    depth + 1,
                );
                if else_len > 0 {
                    scan_stmts_for_dyn_str(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        state,
                        depth + 1,
                    );
                }
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_for_dyn_str(table, cond, state, depth + 1);
                scan_stmts_for_dyn_str(
                    table,
                    body_start as usize,
                    body_len as usize,
                    state,
                    depth + 1,
                );
            }
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue => {}
        }
    }
}

fn infer_scan_expr_ty(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    expr_id: ExprId,
    let_types: &HashMap<SymbolId, TypeId>,
    depth: usize,
) -> Option<TypeId> {
    if expr_id == ExprId::NONE || depth >= 16 {
        return None;
    }
    let (view, _) = table.pod.expr_node(expr_id)?;
    match view {
        ExprView::Var(s) | ExprView::Borrow { target: s, .. } => let_types.get(&s).copied(),
        ExprView::Deref(inner) => {
            infer_scan_expr_ty(table, all_modules, inner, let_types, depth + 1)
        }
        ExprView::FieldAccess { base, field } => {
            let bty = infer_scan_expr_ty(table, all_modules, base, let_types, depth + 1)?;
            Some(resolve_struct_field_layout(table, all_modules, bty, field).1)
        }
        ExprView::ArrayIndex { base, .. } => {
            let bty = let_types.get(&base).copied()?;
            match bty.classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ => None,
            }
        }
        ExprView::SliceIndex { base, .. } => {
            let bty = infer_scan_expr_ty(table, all_modules, base, let_types, depth + 1)?;
            match bty.classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ => None,
            }
        }
        ExprView::BorrowField { base, field, .. } => {
            let bty = let_types.get(&base).copied()?;
            Some(resolve_struct_field_layout(table, all_modules, bty, field).1)
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            if cname == "__elem_borrow" {
                let args = table.pod.expr_list(list_start, arg_count);
                return args
                    .last()
                    .and_then(|&e| infer_scan_expr_ty(table, all_modules, e, let_types, depth + 1));
            }
            if matches!(cname, "String::new" | "String::from" | "to_string") {
                return Some(TypeId::STRING);
            }
            if cname == "String::as_str" {
                return Some(TypeId::STR);
            }
            if cname == "String::as_bytes" {
                return Some(TypeId::BYTES);
            }
            if matches!(cname, "HashMap::index" | "__rux_hashmap_slot_val") {
                let args = table.pod.expr_list(list_start, arg_count);
                if let Some(mty) = args
                    .first()
                    .and_then(|&e| infer_scan_expr_ty(table, all_modules, e, let_types, depth + 1))
                {
                    if let TypeKind::Map(_, vty) = mty.classify() {
                        return Some(vty);
                    }
                }
            }
            if cname == "__rux_hashmap_slot_key" {
                let args = table.pod.expr_list(list_start, arg_count);
                if let Some(mty) = args
                    .first()
                    .and_then(|&e| infer_scan_expr_ty(table, all_modules, e, let_types, depth + 1))
                {
                    if let TypeKind::Map(kty, _) = mty.classify() {
                        return Some(kty);
                    }
                }
            }
            table
                .functions
                .iter()
                .find(|f| f.name == callee)
                .map(|f| f.return_ty)
        }
        ExprView::StrLit(_) | ExprView::ByteStrLit(_) | ExprView::SubSlice { .. } => {
            Some(TypeId::STR)
        }
        _ => None,
    }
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
            StmtView::IndexAssign { index, value, .. } => {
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

fn expr_may_be_dyn_str(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    import_aliases: &HashMap<String, String>,
    expr_id: ExprId,
    string_syms: &HashSet<SymbolId>,
    dyn_syms: &HashSet<SymbolId>,
    let_types: &HashMap<SymbolId, TypeId>,
    depth: usize,
) -> bool {
    if expr_id == ExprId::NONE || depth >= 32 {
        return false;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return false;
    };
    match view {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
            string_syms.contains(&sym) || dyn_syms.contains(&sym)
        }
        ExprView::Deref(inner) => expr_may_be_dyn_str(
            table,
            all_modules,
            import_aliases,
            inner,
            string_syms,
            dyn_syms,
            let_types,
            depth + 1,
        ),
        ExprView::SubSlice { base, .. } => expr_may_be_dyn_str(
            table,
            all_modules,
            import_aliases,
            base,
            string_syms,
            dyn_syms,
            let_types,
            depth + 1,
        ),
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            if cname == "__rux_str_trim" {
                let args = table.pod.expr_list(list_start, arg_count);
                return args
                    .first()
                    .map(|&a| {
                        expr_may_be_dyn_str(
                            table,
                            all_modules,
                            import_aliases,
                            a,
                            string_syms,
                            dyn_syms,
                            let_types,
                            depth + 1,
                        )
                    })
                    .unwrap_or(false);
            }
            if cname == "__elem_borrow" {
                let args = table.pod.expr_list(list_start, arg_count);
                return args
                    .last()
                    .map(|&a| {
                        expr_may_be_dyn_str(
                            table,
                            all_modules,
                            import_aliases,
                            a,
                            string_syms,
                            dyn_syms,
                            let_types,
                            depth + 1,
                        )
                    })
                    .unwrap_or(false);
            }
            if matches!(
                cname,
                "String::new"
                    | "String::from"
                    | "to_string"
                    | "__rux_fs_read_to_string"
                    | "__rux_cli_arg"
            ) {
                return true;
            }
            if matches!(cname, "String::as_str" | "String::as_bytes") {
                let args = table.pod.expr_list(list_start, arg_count);
                return args
                    .first()
                    .map(|&a| {
                        expr_may_be_dyn_str(
                            table,
                            all_modules,
                            import_aliases,
                            a,
                            string_syms,
                            dyn_syms,
                            let_types,
                            depth + 1,
                        ) || infer_scan_expr_ty(table, all_modules, a, let_types, 0)
                            .is_some_and(is_str_like_ty)
                    })
                    .unwrap_or(false);
            }
            if matches!(
                cname,
                "HashMap::index" | "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val"
            ) {
                return infer_scan_expr_ty(table, all_modules, expr_id, let_types, 0)
                    .is_some_and(is_str_like_ty);
            }
            if let Some((ctable, _, f)) =
                resolve_ast_callee(table, None, all_modules, import_aliases, callee)
            {
                return f.return_ty == TypeId::STRING || fn_uses_str_sret(ctable, all_modules, f);
            }
            false
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            expr_may_be_dyn_str(
                table,
                all_modules,
                import_aliases,
                then_expr,
                string_syms,
                dyn_syms,
                let_types,
                depth + 1,
            ) || (has_else
                && expr_may_be_dyn_str(
                    table,
                    all_modules,
                    import_aliases,
                    else_expr,
                    string_syms,
                    dyn_syms,
                    let_types,
                    depth + 1,
                ))
        }
        ExprView::Match {
            arm_start,
            arm_count,
            ..
        } => {
            let arms = table.pod.match_arms(arm_start, arm_count);
            arms.iter().any(|arm| {
                expr_may_be_dyn_str(
                    table,
                    all_modules,
                    import_aliases,
                    arm.body,
                    string_syms,
                    dyn_syms,
                    let_types,
                    depth + 1,
                )
            })
        }
        ExprView::Block { tail, .. } => {
            tail != ExprId::NONE
                && expr_may_be_dyn_str(
                    table,
                    all_modules,
                    import_aliases,
                    tail,
                    string_syms,
                    dyn_syms,
                    let_types,
                    depth + 1,
                )
        }
        ExprView::FieldAccess { .. }
        | ExprView::ArrayIndex { .. }
        | ExprView::SliceIndex { .. }
        | ExprView::BorrowField { .. } => {
            infer_scan_expr_ty(table, all_modules, expr_id, let_types, 0)
                .is_some_and(is_str_like_ty)
        }
        _ => false,
    }
}

/// Fixed-point prescan collecting `&str`/`&[u8]` locals that are reassigned and may receive
/// dynamic string/subslice values so `StmtView::Let` can promote them on demand to `DynString`.
pub(super) fn collect_promoted_dyn_str_vars(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    params: &[(SymbolId, TypeId)],
    initial_dyn_syms: &HashSet<SymbolId>,
    stmt_start: usize,
    stmt_len: usize,
) -> HashSet<SymbolId> {
    let mut state = DynStrScanState {
        lets: Vec::new(),
        assigns: Vec::new(),
        match_bindings: Vec::new(),
        reassigned: HashSet::new(),
        let_types: HashMap::new(),
    };
    let import_aliases = build_import_aliases(table);
    let mut string_syms: HashSet<SymbolId> = HashSet::new();
    let mut dyn_syms: HashSet<SymbolId> = initial_dyn_syms.clone();
    for &(psym, pty) in params {
        state.let_types.insert(psym, pty);
        if pty == TypeId::STRING {
            string_syms.insert(psym);
        }
    }

    scan_stmts_for_dyn_str(table, stmt_start, stmt_len, &mut state, 0);
    if state.reassigned.is_empty() {
        return HashSet::new();
    }

    for &(name, ty, _) in &state.lets {
        if ty == TypeId::STRING {
            string_syms.insert(name);
        }
    }

    loop {
        let mut changed = false;
        for &(name, ty, init) in &state.lets {
            if !dyn_syms.contains(&name)
                && (ty == TypeId::STRING
                    || expr_may_be_dyn_str(
                        table,
                        all_modules,
                        &import_aliases,
                        init,
                        &string_syms,
                        &dyn_syms,
                        &state.let_types,
                        0,
                    ))
            {
                if dyn_syms.insert(name) {
                    changed = true;
                }
            }
        }
        for &(bsym, scrut) in &state.match_bindings {
            if dyn_syms.contains(&bsym) {
                continue;
            }
            let payload_ty = match table.pod.expr_node(scrut).map(|(v, _)| v) {
                Some(ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                }) => {
                    let cname = table.symbols.resolve(callee);
                    let args = table.pod.expr_list(list_start, arg_count);
                    if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
                        args.first()
                            .and_then(|&a| infer_scan_expr_ty(table, all_modules, a, &state.let_types, 0))
                            .and_then(|t| match t.classify() {
                                TypeKind::Map(_, vty) => Some(vty),
                                _ => None,
                            })
                    } else if cname == "Vec::pop" {
                        args.first()
                            .and_then(|&a| infer_scan_expr_ty(table, all_modules, a, &state.let_types, 0))
                            .and_then(|t| match t.classify() {
                                TypeKind::Vec(ety) => Some(ety),
                                _ => None,
                            })
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let is_dyn = payload_ty.is_some_and(is_str_like_ty)
                || expr_may_be_dyn_str(
                    table,
                    all_modules,
                    &import_aliases,
                    scrut,
                    &string_syms,
                    &dyn_syms,
                    &state.let_types,
                    0,
                );
            if is_dyn {
                if payload_ty == Some(TypeId::STRING) {
                    string_syms.insert(bsym);
                }
                if let Some(pty) = payload_ty {
                    state.let_types.entry(bsym).or_insert(pty);
                }
                if dyn_syms.insert(bsym) {
                    changed = true;
                }
            }
        }
        for &(target, value) in &state.assigns {
            if !dyn_syms.contains(&target)
                && expr_may_be_dyn_str(
                    table,
                    all_modules,
                    &import_aliases,
                    value,
                    &string_syms,
                    &dyn_syms,
                    &state.let_types,
                    0,
                )
            {
                if dyn_syms.insert(target) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut promoted = HashSet::new();
    for &(name, ty, _) in &state.lets {
        if matches!(ty, TypeId::STR | TypeId::BYTES | TypeId::UNKNOWN)
            && state.reassigned.contains(&name)
            && dyn_syms.contains(&name)
        {
            promoted.insert(name);
        }
    }
    promoted
}

fn scan_expr_non_scalar_slice_uses(
    table: &AstTable,
    expr_id: ExprId,
    in_slice_len_or_idx: bool,
    disqualified: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 64 {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Var(sym) => {
            if !in_slice_len_or_idx {
                disqualified.insert(sym);
            }
        }
        ExprView::SliceLen(inner) => {
            if let Some((ExprView::Var(_), _)) = table.pod.expr_node(inner) {
                return;
            }
            scan_expr_non_scalar_slice_uses(table, inner, false, disqualified, depth + 1);
        }
        ExprView::SliceIndex { base, index } => {
            if !matches!(table.pod.expr_node(base).map(|(v, _)| v), Some(ExprView::Var(_))) {
                scan_expr_non_scalar_slice_uses(table, base, false, disqualified, depth + 1);
            }
            scan_expr_non_scalar_slice_uses(table, index, false, disqualified, depth + 1);
        }
        ExprView::Borrow { target, .. } | ExprView::BorrowField { base: target, .. } => {
            disqualified.insert(target);
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr_non_scalar_slice_uses(table, lhs, false, disqualified, depth + 1);
            scan_expr_non_scalar_slice_uses(table, rhs, false, disqualified, depth + 1);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_non_scalar_slice_uses(table, base, false, disqualified, depth + 1);
            scan_expr_non_scalar_slice_uses(table, start, false, disqualified, depth + 1);
            scan_expr_non_scalar_slice_uses(table, end, false, disqualified, depth + 1);
        }
        ExprView::ArrayIndex { base, index } => {
            disqualified.insert(base);
            scan_expr_non_scalar_slice_uses(table, index, false, disqualified, depth + 1);
        }
        ExprView::FieldAccess { base, .. }
        | ExprView::Deref(base)
        | ExprView::Try(base) => {
            scan_expr_non_scalar_slice_uses(table, base, false, disqualified, depth + 1);
        }
        ExprView::Call {
            list_start,
            arg_count,
            ..
        }
        | ExprView::StructInit {
            list_start,
            list_len: arg_count,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len: arg_count,
        } => {
            let args = table.pod.expr_list(list_start, arg_count).to_vec();
            for a in args {
                scan_expr_non_scalar_slice_uses(table, a, false, disqualified, depth + 1);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            let args = table.pod.expr_list(list_start, payload_len as u16).to_vec();
            for a in args {
                scan_expr_non_scalar_slice_uses(table, a, false, disqualified, depth + 1);
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_non_scalar_slice_uses(table, cond, false, disqualified, depth + 1);
            scan_expr_non_scalar_slice_uses(table, then_expr, false, disqualified, depth + 1);
            if has_else {
                scan_expr_non_scalar_slice_uses(table, else_expr, false, disqualified, depth + 1);
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_non_scalar_slice_uses(table, scrutinee, false, disqualified, depth + 1);
            let arms = table.pod.match_arms(arm_start, arm_count).to_vec();
            for arm in arms {
                scan_expr_non_scalar_slice_uses(table, arm.body, false, disqualified, depth + 1);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_non_scalar_slice_uses(
                table,
                stmt_start as usize,
                stmt_len as usize,
                disqualified,
                depth + 1,
            );
            scan_expr_non_scalar_slice_uses(table, tail, false, disqualified, depth + 1);
        }
        _ => {}
    }
}

fn scan_stmts_non_scalar_slice_uses(
    table: &AstTable,
    start: usize,
    len: usize,
    disqualified: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if depth >= 64 {
        return;
    }
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. } => {
                scan_expr_non_scalar_slice_uses(table, init, false, disqualified, depth + 1);
            }
            StmtView::Assign { target, value } => {
                if !matches!(
                    table.pod.expr_node(value).map(|(v, _)| v),
                    Some(ExprView::StrLit(_) | ExprView::ByteStrLit(_))
                ) {
                    disqualified.insert(target);
                }
                scan_expr_non_scalar_slice_uses(table, value, false, disqualified, depth + 1);
            }
            StmtView::FieldAssign { base, value, .. } => {
                disqualified.insert(base);
                scan_expr_non_scalar_slice_uses(table, value, false, disqualified, depth + 1);
            }
            StmtView::PathFieldAssign {
                target_expr, value, ..
            } => {
                scan_expr_non_scalar_slice_uses(table, target_expr, false, disqualified, depth + 1);
                scan_expr_non_scalar_slice_uses(table, value, false, disqualified, depth + 1);
            }
            StmtView::DerefAssign { target, value } => {
                disqualified.insert(target);
                scan_expr_non_scalar_slice_uses(table, value, false, disqualified, depth + 1);
            }
            StmtView::IndexAssign { base, index, value } => {
                disqualified.insert(base);
                scan_expr_non_scalar_slice_uses(table, index, false, disqualified, depth + 1);
                scan_expr_non_scalar_slice_uses(table, value, false, disqualified, depth + 1);
            }
            StmtView::Move { source, dest } => {
                disqualified.insert(source);
                disqualified.insert(dest);
            }
            StmtView::Print { value, .. }
            | StmtView::Return(value)
            | StmtView::Expr(value) => {
                scan_expr_non_scalar_slice_uses(table, value, false, disqualified, depth + 1);
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_non_scalar_slice_uses(table, cond, false, disqualified, depth + 1);
                scan_stmts_non_scalar_slice_uses(
                    table,
                    then_start as usize,
                    then_len as usize,
                    disqualified,
                    depth + 1,
                );
                if else_len > 0 {
                    scan_stmts_non_scalar_slice_uses(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        disqualified,
                        depth + 1,
                    );
                }
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_non_scalar_slice_uses(table, cond, false, disqualified, depth + 1);
                scan_stmts_non_scalar_slice_uses(
                    table,
                    body_start as usize,
                    body_len as usize,
                    disqualified,
                    depth + 1,
                );
            }
            StmtView::Break | StmtView::Continue => {}
        }
    }
}

/// Identifies `&str`/`&[u8]` locals initialized and reassigned purely from string literals and
/// only inspected via `.len()` / byte indexing so pure-literal functions emit zero `VecOp`s.
pub(super) fn collect_pure_lit_slice_vars(
    table: &AstTable,
    promoted: &HashSet<SymbolId>,
    stmt_start: usize,
    stmt_len: usize,
) -> HashSet<SymbolId> {
    let mut state = DynStrScanState {
        lets: Vec::new(),
        assigns: Vec::new(),
        match_bindings: Vec::new(),
        reassigned: HashSet::new(),
        let_types: HashMap::new(),
    };
    scan_stmts_for_dyn_str(table, stmt_start, stmt_len, &mut state, 0);
    let mut disqualified = HashSet::new();
    scan_stmts_non_scalar_slice_uses(table, stmt_start, stmt_len, &mut disqualified, 0);
    let mut out = HashSet::new();
    for (name, ty, init) in state.lets {
        if matches!(ty, TypeId::STR | TypeId::BYTES | TypeId::UNKNOWN)
            && !promoted.contains(&name)
            && !disqualified.contains(&name)
            && matches!(
                table.pod.expr_node(init).map(|(v, _)| v),
                Some(ExprView::StrLit(_) | ExprView::ByteStrLit(_))
            )
        {
            out.insert(name);
        }
    }
    out
}
