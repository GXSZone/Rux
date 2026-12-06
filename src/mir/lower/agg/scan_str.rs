//! Static and dynamic string/slice variable prescan helpers for MIR lowering.

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{ExprId, StmtId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{
    build_import_aliases, is_str_like_ty, resolve_ast_callee, resolve_struct_field_layout,
};
use crate::mir::sret_scan::fn_uses_str_sret;
use std::collections::{HashMap, HashSet};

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
            StmtView::IndexAssign { index, value, .. }
            | StmtView::RawDerefAssign { ptr_expr: index, value } => {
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
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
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
            match bty.strip_ref().classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ => bty.strip_ref().slice_elem_ty(),
            }
        }
        ExprView::SliceIndex { base, .. } => {
            let bty = infer_scan_expr_ty(table, all_modules, base, let_types, depth + 1)?;
            match bty.strip_ref().classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ => bty.strip_ref().slice_elem_ty(),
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
            if matches!(
                cname,
                "String::new"
                    | "String::from"
                    | "String::clone"
                    | "to_string"
                    | "str::to_string"
                    | "String::to_string"
                    | "str::to_owned"
                    | "to_owned"
            ) {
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
                    | "String::clone"
                    | "to_string"
                    | "str::to_string"
                    | "String::to_string"
                    | "str::to_owned"
                    | "to_owned"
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
pub(in crate::mir::lower) fn collect_promoted_dyn_str_vars(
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
            }
            | StmtView::RawDerefAssign {
                ptr_expr: target_expr,
                value,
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
            StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
        }
    }
}

/// Identifies `&str`/`&[u8]` locals initialized and reassigned purely from string literals and
/// only inspected via `.len()` / byte indexing so pure-literal functions emit zero `VecOp`s.
pub(in crate::mir::lower) fn collect_pure_lit_slice_vars(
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
