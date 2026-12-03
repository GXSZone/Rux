//! Unit and integration-style parser test suite for `rux::syntax`.

mod b1_traits;
mod b2_gat_hrtb_closure;
mod b3_dyn_trait;
mod b4_async;
mod phase_c;
mod r10_generics;
mod r10_inference;
mod r3_borrow;
mod r3_patterns;
mod unit_core;
mod wave_a1_float;
mod wave_a2_unsafe;
mod wave_a3_atomic_asm;
mod wave_a5_attrs_intrinsics;

use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{ExprId, StmtId};
use crate::core::pod_ast::StmtView;

pub(super) fn collect_stmt_calls_and_vars(table: &AstTable, start: usize, len: usize, callees: &mut Vec<String>, has_continue: &mut bool) {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. }
            | StmtView::Assign { value: init, .. }
            | StmtView::FieldAssign { value: init, .. }
            | StmtView::Print { value: init, .. }
            | StmtView::Return(init)
            | StmtView::Expr(init) => {
                collect_expr_calls(table, init, callees);
            }
            StmtView::IndexAssign { index, value, .. } => {
                collect_expr_calls(table, index, callees);
                collect_expr_calls(table, value, callees);
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign {
                ptr_expr: target_expr,
                value,
            } => {
                collect_expr_calls(table, target_expr, callees);
                collect_expr_calls(table, value, callees);
            }
            StmtView::DerefAssign { value, .. } => {
                collect_expr_calls(table, value, callees);
            }
            StmtView::While { cond, body_start, body_len } => {
                collect_expr_calls(table, cond, callees);
                collect_stmt_calls_and_vars(
                    table,
                    body_start as usize,
                    body_len as usize,
                    callees,
                    has_continue,
                );
            }
            StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                collect_expr_calls(table, cond, callees);
                collect_stmt_calls_and_vars(
                    table,
                    then_start as usize,
                    (then_len + else_len) as usize,
                    callees,
                    has_continue,
                );
            }
            StmtView::Continue => *has_continue = true,
            StmtView::Break | StmtView::Move { .. } => {}
        }
    }
}

fn collect_expr_calls(table: &AstTable, eid: ExprId, callees: &mut Vec<String>) {
    if eid == ExprId::NONE {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return;
    };
    match view {
        ExprView::Call { callee, list_start, arg_count } => {
            callees.push(table.symbols.resolve(callee).to_string());
            for &arg in table.pod.expr_list(list_start, arg_count) {
                collect_expr_calls(table, arg, callees);
            }
        }
        ExprView::Deref(inner)
        | ExprView::FieldAccess { base: inner, .. }
        | ExprView::SliceLen(inner)
        | ExprView::Try(inner)
        | ExprView::UnaryNeg(inner)
        | ExprView::UnsafeBlock(inner)
        | ExprView::RawAddrOf { target: inner, .. }
        | ExprView::UnionInit { value: inner, .. }
        | ExprView::Cast { expr: inner, .. }
        | ExprView::Transmute { expr: inner, .. } => collect_expr_calls(table, inner, callees),
        ExprView::Binary { lhs, rhs, .. }
        | ExprView::SliceIndex { base: lhs, index: rhs } => {
            collect_expr_calls(table, lhs, callees);
            collect_expr_calls(table, rhs, callees);
        }
        ExprView::ArrayIndex { index, .. } => collect_expr_calls(table, index, callees),
        ExprView::SubSlice { base, start, end } => {
            collect_expr_calls(table, base, callees);
            collect_expr_calls(table, start, callees);
            collect_expr_calls(table, end, callees);
        }
        ExprView::StructInit { list_start, list_len, .. }
        | ExprView::ArrayLit { list_start, list_len } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                collect_expr_calls(table, item, callees);
            }
        }
        ExprView::EnumInit { list_start, payload_len, .. } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                collect_expr_calls(table, item, callees);
            }
        }
        ExprView::Block { stmt_start, stmt_len, tail } => {
            let mut dummy_cont = false;
            collect_stmt_calls_and_vars(
                table,
                stmt_start as usize,
                stmt_len as usize,
                callees,
                &mut dummy_cont,
            );
            collect_expr_calls(table, tail, callees);
        }
        ExprView::Match { scrutinee, arm_start, arm_count } => {
            collect_expr_calls(table, scrutinee, callees);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                collect_expr_calls(table, arm.body, callees);
            }
        }
        ExprView::If { cond, then_expr, else_expr, has_else } => {
            collect_expr_calls(table, cond, callees);
            collect_expr_calls(table, then_expr, callees);
            if has_else {
                collect_expr_calls(table, else_expr, callees);
            }
        }
        _ => {}
    }
}

