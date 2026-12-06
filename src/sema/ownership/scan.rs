//! Last-use scanning, divergence detection, and iterator loop borrow detection
//! for `rux::sema::ownership`.
//!
//! Boundary invariant: strictly downward-only on `super::super::{borrow, types}` and `crate::core`.

use super::super::borrow::{BorrowChecker, FlowOp};
use super::super::types::{
    collect_match_pat_bindings, is_async_builtin_callee, is_atomic_builtin_callee,
    is_struct_non_copy, is_type_copy,
};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

#[inline]
pub(in crate::sema) fn is_builtin_callee(cname: &str) -> bool {
    cname.starts_with("__rux_")
        || cname.starts_with("intrinsic::")
        || cname.strip_prefix("__Option_").and_then(|s| s.split_once("::")).is_some_and(|(_, m)| {
            matches!(m, "unwrap" | "expect" | "unwrap_or" | "unwrap_or_else" | "is_some" | "is_none" | "map" | "and_then" | "or_else" | "filter" | "copied" | "cloned" | "as_ref" | "as_deref" | "ok_or" | "ok_or_else")
        })
        || cname.strip_prefix("__Result_").and_then(|s| s.split_once("::")).is_some_and(|(_, m)| {
            matches!(m, "unwrap" | "expect" | "unwrap_err" | "unwrap_or" | "unwrap_or_else" | "is_ok" | "is_err" | "ok" | "err" | "map" | "map_err" | "and_then" | "or_else" | "as_ref")
        })
        || cname.split_once("::").is_some_and(|(pfx, m)| {
            matches!(pfx, "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize")
                && matches!(m, "from" | "min" | "max" | "clamp" | "is_multiple_of" | "is_power_of_two" | "next_power_of_two" | "saturating_add" | "saturating_sub" | "saturating_mul" | "checked_add" | "checked_sub" | "checked_mul" | "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "rotate_left" | "rotate_right" | "to_le_bytes" | "to_be_bytes" | "from_le_bytes" | "from_be_bytes" | "leading_zeros" | "trailing_zeros" | "count_ones")
        })
        || matches!(
            cname,
            "fs_write"
                | "str::to_string"
                | "ImplTrait::into"
                | "Default::default"
                | "Vec::into_iter"
                | "HashMap::into_iter"
                | "Self::map"
                | "Self::collect"
                | "Self::min"
                | "Self::max"
                | "fs_size"
                | "fs_read_byte"
                | "os_alloc_page"
                | "process_exit"
                | "__elem_borrow"
                | "to_string"
                | "String::new"
                | "String::from"
                | "String::push_str"
                | "String::push_byte"
                | "String::push"
                | "String::len" | "String::is_empty" | "String::capacity" | "String::clear"
                | "String::as_bytes" | "String::as_str" | "String::as_ptr" | "String::byte_at"
                | "Vec::new" | "Vec::with_capacity" | "Vec::push" | "Vec::pop"
                | "Vec::extend_from_slice" | "Vec::extend" | "Vec::sort" | "Vec::sort_by" | "Vec::sort_by_key"
                | "Vec::retain" | "Vec::dedup" | "Vec::reverse" | "Vec::truncate" | "Vec::reserve" | "Vec::resize"
                | "Vec::len" | "Vec::is_empty" | "Vec::capacity" | "Vec::clear" | "Vec::set_len"
                | "Vec::as_ptr" | "Vec::as_mut_ptr" | "Vec::as_slice" | "Vec::as_mut_slice"
                | "Vec::iter" | "Vec::iter_mut" | "Vec::first" | "Vec::last" | "Vec::get" | "Vec::get_mut"
                | "u8::from" | "u16::from" | "u32::from" | "u64::from" | "usize::from"
                | "i8::from" | "i16::from" | "i32::from" | "i64::from" | "isize::from"
                | "__rux_range" | "__rux_range_inclusive" | "Range::contains"
                | "Array::as_ptr" | "Array::as_mut_ptr"
                | "str::as_ptr" | "str::as_mut_ptr"
                | "HashMap::new"
                | "HashMap::with_capacity"
                | "HashMap::insert"
                | "HashMap::get"
                | "HashMap::remove"
                | "HashMap::contains_key"
                | "HashMap::len"
                | "HashMap::is_empty"
                | "HashMap::clear"
                | "HashMap::index"
                | "Option::copied"
                | "Option::cloned"
                | "fs::write"
                | "fs::read"
                | "fs::read_to_string"
                | "fs::metadata_len"
                | "env::args"
                | "process::exit"
                | "f32::abs"
                | "f32::sqrt"
                | "f32::to_bits"
                | "f32::from_bits"
                | "f64::abs"
                | "f64::sqrt"
                | "f64::to_bits"
                | "f64::from_bits"
                | "ptr::null"
                | "ptr::null_mut"
                | "ptr::read"
                | "ptr::write"
                | "ptr::add"
                | "ptr::sub"
                | "ptr::offset"
                | "ptr::byte_add"
                | "ptr::byte_sub"
                | "ptr::is_null"
                | "ptr::cast"
                | "core::ptr::null"
                | "core::ptr::null_mut"
                | "core::ptr::read"
                | "core::ptr::write"
                | "core::ptr::add"
                | "core::ptr::sub"
                | "core::ptr::offset"
                | "core::ptr::byte_add"
                | "core::ptr::byte_sub"
                | "core::ptr::is_null"
                | "std::ptr::null"
                | "std::ptr::null_mut"
                | "std::ptr::read"
                | "std::ptr::write"
                | "std::ptr::add"
                | "std::ptr::sub"
                | "std::ptr::offset"
                | "std::ptr::byte_add"
                | "std::ptr::byte_sub"
                | "std::ptr::is_null"
                | "size_of"
                | "align_of"
                | "mem::size_of"
                | "mem::align_of"
                | "core::mem::size_of"
                | "core::mem::align_of"
                | "std::mem::size_of"
                | "std::mem::align_of"
        )
        || is_atomic_builtin_callee(cname)
        || is_async_builtin_callee(cname)
        || is_primitive_assoc_builtin_callee(cname)
}

#[inline]
fn is_primitive_assoc_builtin_callee(cname: &str) -> bool {
    if matches!(
        cname,
        "char::from_u32" | "core::char::from_u32" | "std::char::from_u32"
    ) {
        return true;
    }
    let Some((ty_pfx, method)) = cname.split_once("::") else {
        return false;
    };
    let is_int_ty = matches!(
        ty_pfx,
        "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize"
    );
    is_int_ty
        && matches!(
            method,
            "from_str_radix"
                | "from_le_bytes"
                | "from_be_bytes"
                | "from_ne_bytes"
                | "to_le_bytes"
                | "to_be_bytes"
                | "to_ne_bytes"
                | "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
                | "saturating_add"
                | "saturating_sub"
                | "saturating_mul"
                | "rotate_left"
                | "rotate_right"
                | "trailing_zeros"
                | "leading_zeros"
                | "count_ones"
        )
}

pub(in crate::sema) fn scan_last_uses(
    table: &AstTable,
    start: usize,
    len: usize,
    depth_anchors: &mut Vec<usize>,
    sym_depths: &mut HashMap<SymbolId, usize>,
    checker: &mut BorrowChecker,
) {
    let mut saved_depths: Vec<(SymbolId, Option<usize>)> = Vec::new();
    let cur_depth = depth_anchors.len();
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, init, .. } => {
                scan_expr(table, init, idx, depth_anchors, sym_depths, checker);
                let prev = sym_depths.insert(name, cur_depth);
                saved_depths.push((name, prev));
            }
            StmtView::Move { source, dest } => {
                let anchor = effective_anchor_for(source, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(source, idx, anchor));
                let prev = sym_depths.insert(dest, cur_depth);
                saved_depths.push((dest, prev));
            }
            StmtView::Assign { value, .. } => {
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::FieldAssign { base, value, .. } => {
                let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(base, idx, anchor));
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign {
                ptr_expr: target_expr,
                value,
            } => {
                scan_expr(table, target_expr, idx, depth_anchors, sym_depths, checker);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::IndexAssign { base, index, value } => {
                let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(base, idx, anchor));
                scan_expr(table, index, idx, depth_anchors, sym_depths, checker);
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::DerefAssign { target, value } => {
                let anchor = effective_anchor_for(target, depth_anchors, sym_depths);
                checker.flow(FlowOp::RecordUse(target, idx, anchor));
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                let w_anchor = idx.max(body_start as usize + body_len as usize);
                depth_anchors.push(w_anchor);
                scan_expr(table, cond, idx, depth_anchors, sym_depths, checker);
                scan_last_uses(
                    table,
                    body_start as usize,
                    body_len as usize,
                    depth_anchors,
                    sym_depths,
                    checker,
                );
                depth_anchors.pop();
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr(table, cond, idx, depth_anchors, sym_depths, checker);
                depth_anchors.push(idx);
                scan_last_uses(
                    table,
                    then_start as usize,
                    then_len as usize,
                    depth_anchors,
                    sym_depths,
                    checker,
                );
                if else_len > 0 {
                    scan_last_uses(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        depth_anchors,
                        sym_depths,
                        checker,
                    );
                }
                depth_anchors.pop();
            }
            StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                scan_expr(table, value, idx, depth_anchors, sym_depths, checker);
            }
            StmtView::Break | StmtView::Continue => {}
            StmtView::LetElse(le_idx) => {
                if let Some(meta) = table.cold.let_else(le_idx).cloned() {
                    scan_expr(table, meta.init, idx, depth_anchors, sym_depths, checker);
                    depth_anchors.push(idx);
                    scan_last_uses(
                        table,
                        meta.else_start as usize,
                        meta.else_len as usize,
                        depth_anchors,
                        sym_depths,
                        checker,
                    );
                    depth_anchors.pop();
                    let mut binds = Vec::new();
                    collect_match_pat_bindings(table, &meta.pat, TypeId::UNKNOWN, None, &mut binds);
                    for (bsym, _) in binds {
                        let prev = sym_depths.insert(bsym, cur_depth);
                        saved_depths.push((bsym, prev));
                    }
                }
            }
        }
    }
    for (sym, prev) in saved_depths.into_iter().rev() {
        if let Some(d) = prev {
            sym_depths.insert(sym, d);
        } else {
            sym_depths.remove(&sym);
        }
    }
}

#[inline]
fn effective_anchor_for(
    sym: SymbolId,
    depth_anchors: &[usize],
    sym_depths: &HashMap<SymbolId, usize>,
) -> Option<usize> {
    let decl_d = sym_depths.get(&sym).copied().unwrap_or(0);
    depth_anchors
        .get(decl_d..)
        .and_then(|s| s.iter().copied().max())
}

fn scan_expr(
    table: &AstTable,
    expr_id: ExprId,
    stmt_idx: usize,
    depth_anchors: &mut Vec<usize>,
    sym_depths: &mut HashMap<SymbolId, usize>,
    checker: &mut BorrowChecker,
) {
    if expr_id == ExprId::NONE {
        return;
    }
    let Some((expr, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match expr {
        ExprView::Var(s) | ExprView::Borrow { target: s, .. } => {
            let anchor = effective_anchor_for(s, depth_anchors, sym_depths);
            checker.flow(FlowOp::RecordUse(s, stmt_idx, anchor));
        }
        ExprView::BorrowField { base, .. } => {
            let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
            checker.flow(FlowOp::RecordUse(base, stmt_idx, anchor));
        }
        ExprView::Deref(t)
        | ExprView::UnaryNeg(t)
        | ExprView::UnsafeBlock(t)
        | ExprView::RawAddrOf { target: t, .. }
        | ExprView::UnionInit { value: t, .. }
        | ExprView::FieldAccess { base: t, .. }
        | ExprView::SliceLen(t)
        | ExprView::Try(t)
        | ExprView::Transmute { expr: t, .. }
        | ExprView::DynCoerce { expr: t, .. }
        | ExprView::Cast { expr: t, .. } => {
            scan_expr(table, t, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr(table, base, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, start, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, end, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::ArrayIndex { base, index } => {
            let anchor = effective_anchor_for(base, depth_anchors, sym_depths);
            checker.flow(FlowOp::RecordUse(base, stmt_idx, anchor));
            scan_expr(table, index, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::SliceIndex { base, index } => {
            scan_expr(table, base, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, index, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr(table, lhs, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(table, rhs, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::StructInit {
            list_start,
            list_len,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len,
        }
        | ExprView::TupleLit {
            list_start,
            list_len,
        }
        | ExprView::Call {
            list_start,
            arg_count: list_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                scan_expr(table, item, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::FnPtrCall {
            fn_expr,
            list_start,
            arg_count,
        }
        | ExprView::DynCall {
            receiver: fn_expr,
            list_start,
            arg_count,
            ..
        } => {
            scan_expr(table, fn_expr, stmt_idx, depth_anchors, sym_depths, checker);
            for &item in table.pod.expr_list(list_start, arg_count) {
                scan_expr(table, item, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::Closure {
            closure_idx,
            env_init,
            ..
        } => {
            if let Some(cmeta) = table.cold.closure_meta(closure_idx) {
                for cap in &cmeta.captures {
                    let anchor = effective_anchor_for(cap.name, depth_anchors, sym_depths);
                    checker.flow(FlowOp::RecordUse(cap.name, stmt_idx, anchor));
                }
            }
            if env_init != ExprId::NONE {
                scan_expr(table, env_init, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::AsyncBlock { env_init, .. } => {
            if env_init != ExprId::NONE {
                scan_expr(table, env_init, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::Await { future_expr, .. } => {
            scan_expr(table, future_expr, stmt_idx, depth_anchors, sym_depths, checker);
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr(table, item, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            depth_anchors.push(stmt_idx);
            scan_last_uses(
                table,
                stmt_start as usize,
                stmt_len as usize,
                depth_anchors,
                sym_depths,
                checker,
            );
            scan_expr(table, tail, stmt_idx, depth_anchors, sym_depths, checker);
            depth_anchors.pop();
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr(
                table,
                scrutinee,
                stmt_idx,
                depth_anchors,
                sym_depths,
                checker,
            );
            for arm in table.pod.match_arms(arm_start, arm_count) {
                if let Some(ext) = table.cold.match_arm_ext_by_span(arm.span) {
                    if let Some(guard_eid) = ext.guard {
                        scan_expr(table, guard_eid, stmt_idx, depth_anchors, sym_depths, checker);
                    }
                }
                scan_expr(table, arm.body, stmt_idx, depth_anchors, sym_depths, checker);
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr(table, cond, stmt_idx, depth_anchors, sym_depths, checker);
            scan_expr(
                table,
                then_expr,
                stmt_idx,
                depth_anchors,
                sym_depths,
                checker,
            );
            if has_else {
                scan_expr(
                    table,
                    else_expr,
                    stmt_idx,
                    depth_anchors,
                    sym_depths,
                    checker,
                );
            }
        }
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx) {
                for op in &spec.operands {
                    if op.expr != ExprId::NONE {
                        scan_expr(table, op.expr, stmt_idx, depth_anchors, sym_depths, checker);
                    }
                    if let Some(sym) = op.out_target {
                        let anchor = effective_anchor_for(sym, depth_anchors, sym_depths);
                        checker.flow(FlowOp::RecordUse(sym, stmt_idx, anchor));
                    }
                }
            }
        }
        _ => {}
    }
}

pub(in crate::sema) fn expr_diverges(table: &AstTable, expr_id: ExprId, depth: usize) -> bool {
    if expr_id == ExprId::NONE || depth >= 16 {
        return false;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return false;
    };
    match view {
        ExprView::Call { callee, .. } => {
            let cname = table.symbols.resolve(callee);
            matches!(
                cname,
                "intrinsic::abort"
                    | "process::exit"
                    | "std::process::exit"
                    | "process::abort"
                    | "std::process::abort"
                    | "process_exit"
                    | "__rux_panic_msg"
                    | "__rux_rt_panic_abort"
                    | "__rux_assert_fail"
                    | "panic"
            ) || table
                .functions
                .iter()
                .find(|f| f.name == callee)
                .is_some_and(|f| f.return_ty == TypeId::NEVER)
        }
        ExprView::Match {
            arm_start,
            arm_count,
            ..
        } => {
            let arms = table.pod.match_arms(arm_start, arm_count);
            !arms.is_empty()
                && arms
                    .iter()
                    .all(|arm| expr_diverges(table, arm.body, depth + 1))
        }
        ExprView::UnsafeBlock(inner) => expr_diverges(table, inner, depth + 1),
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            stmts_diverge(table, stmt_start as usize, stmt_len as usize)
                || expr_diverges(table, tail, depth + 1)
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            has_else
                && expr_diverges(table, then_expr, depth + 1)
                && expr_diverges(table, else_expr, depth + 1)
        }
        _ => false,
    }
}

pub(in crate::sema) fn stmts_diverge(table: &AstTable, start: usize, len: usize) -> bool {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Return(_) | StmtView::Break | StmtView::Continue => return true,
            StmtView::Expr(eid) if expr_diverges(table, eid, 0) => return true,
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                let then_div = stmts_diverge(table, then_start as usize, then_len as usize);
                if else_len > 0 {
                    let else_div = stmts_diverge(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                    );
                    if then_div && else_div {
                        return true;
                    }
                } else if matches!(
                    table.pod.expr_node(cond).map(|(v, _)| v),
                    Some(ExprView::BoolLit(true))
                ) && then_div
                {
                    return true;
                }
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                if matches!(
                    table.pod.expr_node(cond).map(|(v, _)| v),
                    Some(ExprView::BoolLit(true))
                ) && !stmts_contain_direct_break(table, body_start as usize, body_len as usize)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn stmts_contain_direct_break(table: &AstTable, start: usize, len: usize) -> bool {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Break => return true,
            StmtView::IfStmt {
                then_start,
                then_len,
                else_len,
                ..
            } => {
                if stmts_contain_direct_break(table, then_start as usize, then_len as usize)
                    || (else_len > 0
                        && stmts_contain_direct_break(
                            table,
                            then_start as usize + then_len as usize,
                            else_len as usize,
                        ))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(in crate::sema) fn detect_iter_borrowed_collection(
    table: &AstTable,
    body_start: usize,
    body_len: usize,
) -> Option<SymbolId> {
    for idx in body_start..(body_start + body_len.min(6)) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. } => {
                let Some((view, _)) = table.pod.expr_node(init) else {
                    continue;
                };
                match view {
                    ExprView::Call {
                        callee,
                        list_start,
                        arg_count,
                    } if table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 2 => {
                        let args = table.pod.expr_list(list_start, arg_count);
                        if let (
                            Some((
                                ExprView::Borrow {
                                    kind: BorrowKind::Shared,
                                    target,
                                },
                                _,
                            )),
                            Some((
                                ExprView::ArrayIndex { index, .. }
                                | ExprView::SliceIndex { index, .. },
                                _,
                            )),
                        ) = (table.pod.expr_node(args[0]), table.pod.expr_node(args[1]))
                        {
                            if let Some((ExprView::Var(isym), _)) = table.pod.expr_node(index) {
                                if table.symbols.resolve(isym).starts_with("__for_idx_") {
                                    return Some(target);
                                }
                            }
                        }
                    }
                    ExprView::ArrayIndex { base, index } => {
                        if let Some((ExprView::Var(isym), _)) = table.pod.expr_node(index) {
                            if table.symbols.resolve(isym).starts_with("__for_idx_") {
                                return Some(base);
                            }
                        }
                    }
                    ExprView::SliceIndex { base, index } => {
                        if let (Some((ExprView::Var(coll), _)), Some((ExprView::Var(isym), _))) =
                            (table.pod.expr_node(base), table.pod.expr_node(index))
                        {
                            if table.symbols.resolve(isym).starts_with("__for_idx_") {
                                return Some(coll);
                            }
                        }
                    }
                    _ => {}
                }
            }
            StmtView::IfStmt { cond, .. } => {
                if let Some((ExprView::Binary { lhs, .. }, _)) = table.pod.expr_node(cond) {
                    if let Some((
                        ExprView::Call {
                            callee,
                            list_start,
                            arg_count,
                        },
                        _,
                    )) = table.pod.expr_node(lhs)
                    {
                        if table.symbols.resolve(callee) == "__rux_hashmap_slot_occupied"
                            && arg_count >= 1
                        {
                            let arg0 = table.pod.expr_list(list_start, arg_count)[0];
                            if let Some((
                                ExprView::Borrow { target, .. } | ExprView::Var(target),
                                _,
                            )) = table.pod.expr_node(arg0)
                            {
                                return Some(target);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

#[inline]
pub(super) fn is_borrowed_or_copy_special(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
    )
}

fn find_extern_fn_decl_for_ownership<'a>(
    table: &'a AstTable,
    callee: SymbolId,
) -> Option<&'a crate::core::ext_meta::ExternFnDecl> {
    let externs = table.cold.pools().ext.view().extern_fns;
    if let Some(found) = externs.iter().find(|ef| ef.local_name == callee) {
        return Some(found);
    }
    let cname = table.symbols.resolve(callee);
    if !cname.contains("::") {
        for imp in &table.imports {
            if let Some(item_sym) = imp.item_name {
                if table.symbols.resolve(item_sym) == cname {
                    let qual = format!("{}::{}", table.symbols.resolve(imp.module_name), cname);
                    if let Some(found) = externs
                        .iter()
                        .find(|ef| table.symbols.resolve(ef.local_name) == qual)
                    {
                        return Some(found);
                    }
                }
            }
        }
    }
    None
}

/// Evaluates whether a callee parameter explicitly takes ownership of a non-Copy value:
/// `Some(true)` = owned non-Copy, `Some(false)` = borrowed/Copy/no move, `None` = unknown fallback.
pub(super) fn check_param_owned_non_copy(
    table: &AstTable,
    found_fn: Option<(usize, &FunctionDef)>,
    callee: SymbolId,
    arg_idx: usize,
) -> Option<bool> {
    let param_ty = if let Some((callee_idx, func)) = found_fn {
        if (arg_idx == 0 && func.receiver_struct.is_some() && func.receiver_borrow.is_some())
            || table.param_borrow(callee_idx, arg_idx).is_some()
        {
            return Some(false);
        }
        func.params.get(arg_idx)?.1
    } else if let Some(ext_fn) = find_extern_fn_decl_for_ownership(table, callee) {
        let &pty = ext_fn.params.get(arg_idx)?;
        if pty.is_explicit_ref() {
            return Some(false);
        }
        pty
    } else {
        if arg_idx == 0 {
            let cname = table.symbols.resolve(callee);
            if super::super::trait_sys::is_d4_shared_borrow_callee(cname)
                || super::super::trait_sys::is_d4_mutating_callee(cname)
                || cname.rsplit("::").next().is_some_and(|m| {
                    matches!(
                        m,
                        "clone"
                            | "len"
                            | "is_empty"
                            | "capacity"
                            | "contains"
                            | "contains_key"
                            | "get"
                            | "first"
                            | "last"
                            | "iter"
                            | "iter_mut"
                            | "keys"
                            | "values"
                            | "as_str"
                            | "as_bytes"
                            | "as_ptr"
                            | "as_mut_ptr"
                            | "as_slice"
                            | "as_mut_slice"
                            | "extend_from_slice"
                            | "extend"
                            | "sort"
                            | "sort_by"
                            | "sort_by_key"
                            | "retain"
                            | "dedup"
                            | "reverse"
                            | "truncate"
                            | "reserve"
                            | "resize"
                            | "get_or_init"
                            | "read"
                            | "write"
                            | "try_read"
                            | "try_write"
                            | "lock"
                            | "try_lock"
                            | "unwrap_or_else"
                            | "unwrap_or"
                            | "map_or"
                            | "map_or_else"
                            | "and_then"
                            | "or_else"
                            | "as_deref"
                            | "to_vec"
                            | "to_owned"
                            | "get_mut"
                            | "first_mut"
                            | "last_mut"
                            | "chunks"
                            | "windows"
                            | "position"
                            | "rposition"
                            | "binary_search"
                            | "min"
                            | "max"
                            | "clamp"
                            | "zip"
                            | "as_path"
                            | "exists"
                            | "is_file"
                            | "is_dir"
                            | "to_str"
                            | "to_string_lossy"
                            | "file_name"
                            | "extension"
                            | "parent"
                            | "join"
                            | "metadata"
                            | "path"
                            | "starts_with"
                            | "ends_with"
                            | "trim"
                            | "lines"
                            | "chars"
                            | "split"
                            | "replace"
                            | "strip_prefix"
                            | "strip_suffix"
                    )
                })
            {
                return Some(false);
            }
        }
        return None;
    };
    if is_borrowed_or_copy_special(param_ty) {
        return Some(false);
    }
    if param_ty != TypeId::UNKNOWN {
        let param_non_copy = match param_ty.classify() {
            TypeKind::Struct(sidx) => is_struct_non_copy(table, sidx),
            _ => !is_type_copy(table, param_ty),
        };
        return Some(param_non_copy);
    }
    None
}
