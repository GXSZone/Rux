//! # DP3 `sema::view_mask` — Inter-Procedural Method Field-Access Summary Engine
//!
//! Solves `rustc`'s notorious whole-`&mut self` lock-out problem from first principles:
//! computes fixed-point `(read_field_mask, write_field_mask)` summaries for every `impl` method
//! so callers holding `&mut obj.field_a` can safely invoke `&self` or `&mut self` methods
//! whose transitive field footprint is disjoint from `field_a`.

use super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub(super) struct MethodViewSummary {
    pub struct_idx: usize,
    pub receiver_borrow: Option<BorrowKind>,
    pub read_mask: u16,
    pub write_mask: u16,
}

/// Computes transitive field read/write bitmasks for all `impl` receiver methods in `table`.
pub(super) fn compute_method_view_masks(table: &AstTable) -> HashMap<SymbolId, MethodViewSummary> {
    let mut map: HashMap<SymbolId, MethodViewSummary> = HashMap::new();
    let mut callee_edges: HashMap<SymbolId, Vec<SymbolId>> = HashMap::new();

    for func in &table.functions {
        let Some(sidx) = func.receiver_struct else {
            continue;
        };
        let Some(&(self_sym, _)) = func.params.first() else {
            continue;
        };
        let mut r_mask = 0u16;
        let mut w_mask = 0u16;
        let mut edges = Vec::new();

        scan_stmts_for_self_fields(
            table,
            sidx,
            self_sym,
            func.stmt_start as usize,
            func.stmt_len as usize,
            &mut r_mask,
            &mut w_mask,
            &mut edges,
        );

        map.insert(
            func.name,
            MethodViewSummary {
                struct_idx: sidx,
                receiver_borrow: func.receiver_borrow,
                read_mask: r_mask,
                write_mask: w_mask,
            },
        );
        callee_edges.insert(func.name, edges);
    }

    // Fixed-point propagation across `self.other_method(...)` chains.
    loop {
        let mut changed = false;
        let keys: Vec<SymbolId> = map.keys().copied().collect();
        for fn_sym in keys {
            let Some(edges) = callee_edges.get(&fn_sym) else {
                continue;
            };
            let mut add_r = 0u16;
            let mut add_w = 0u16;
            for &target_sym in edges {
                if let Some(sub) = map.get(&target_sym) {
                    add_r |= sub.read_mask;
                    add_w |= sub.write_mask;
                }
            }
            if let Some(entry) = map.get_mut(&fn_sym) {
                let nr = entry.read_mask | add_r;
                let nw = entry.write_mask | add_w;
                if nr != entry.read_mask || nw != entry.write_mask {
                    entry.read_mask = nr;
                    entry.write_mask = nw;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    map
}

/// Writes computed `(self_read_mask, self_write_mask)` summaries back into `AstTable` (64B signatures).
pub fn populate_ast_view_masks(table: &mut AstTable) {
    let summaries = compute_method_view_masks(table);
    for func in &mut table.functions {
        if let Some(sum) = summaries.get(&func.name) {
            func.self_read_mask = sum.read_mask;
            func.self_write_mask = sum.write_mask;
        }
    }
}

fn extract_top_self_field(
    table: &AstTable,
    mut expr_id: ExprId,
    self_sym: SymbolId,
) -> Option<SymbolId> {
    let mut top_field = None;
    for _ in 0..16 {
        let (view, _) = table.pod.expr_node(expr_id)?;
        match view {
            ExprView::FieldAccess { base, field } => {
                top_field = Some(field);
                expr_id = base;
            }
            ExprView::SliceIndex { base, .. } => {
                top_field = None;
                expr_id = base;
            }
            ExprView::Var(sym) if sym == self_sym => return top_field,
            _ => return None,
        }
    }
    None
}

fn scan_lvalue_indices_for_self(
    table: &AstTable,
    sidx: usize,
    self_sym: SymbolId,
    mut expr_id: ExprId,
    r_mask: &mut u16,
    w_mask: &mut u16,
    edges: &mut Vec<SymbolId>,
) {
    for _ in 0..16 {
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => expr_id = base,
            ExprView::SliceIndex { base, index } => {
                scan_expr_for_self(table, sidx, self_sym, index, r_mask, w_mask, edges);
                expr_id = base;
            }
            ExprView::ArrayIndex { index, .. } => {
                scan_expr_for_self(table, sidx, self_sym, index, r_mask, w_mask, edges);
                return;
            }
            _ => return,
        }
    }
}

fn field_bit_in_struct(table: &AstTable, sidx: usize, field: SymbolId) -> u16 {
    table
        .structs
        .get(sidx)
        .and_then(|sd| sd.fields.iter().position(|f| f.name == field))
        .map(|pos| 1u16 << pos.min(15))
        .unwrap_or(0xFFFF)
}

#[allow(clippy::too_many_arguments)]
fn scan_stmts_for_self_fields(
    table: &AstTable,
    sidx: usize,
    self_sym: SymbolId,
    start: usize,
    len: usize,
    r_mask: &mut u16,
    w_mask: &mut u16,
    edges: &mut Vec<SymbolId>,
) {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. } => {
                scan_expr_for_self(table, sidx, self_sym, init, r_mask, w_mask, edges);
            }
            StmtView::Move { source, .. } => {
                if source == self_sym {
                    *r_mask = 0xFFFF;
                    *w_mask = 0xFFFF;
                }
            }
            StmtView::Assign { target, value } => {
                if target == self_sym {
                    *w_mask = 0xFFFF;
                }
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::FieldAssign { base, field, value } => {
                if base == self_sym {
                    *w_mask |= field_bit_in_struct(table, sidx, field);
                }
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::IndexAssign { index, value, .. } => {
                scan_expr_for_self(table, sidx, self_sym, index, r_mask, w_mask, edges);
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::PathFieldAssign { target_expr, value } => {
                if let Some(top_field) = extract_top_self_field(table, target_expr, self_sym) {
                    *w_mask |= field_bit_in_struct(table, sidx, top_field);
                    scan_lvalue_indices_for_self(
                        table,
                        sidx,
                        self_sym,
                        target_expr,
                        r_mask,
                        w_mask,
                        edges,
                    );
                } else {
                    scan_expr_for_self(table, sidx, self_sym, target_expr, r_mask, w_mask, edges);
                }
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::DerefAssign { value, .. } => {
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::RawDerefAssign { ptr_expr, value } => {
                scan_expr_for_self(table, sidx, self_sym, ptr_expr, r_mask, w_mask, edges);
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_for_self(table, sidx, self_sym, cond, r_mask, w_mask, edges);
                scan_stmts_for_self_fields(
                    table,
                    sidx,
                    self_sym,
                    body_start as usize,
                    body_len as usize,
                    r_mask,
                    w_mask,
                    edges,
                );
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_for_self(table, sidx, self_sym, cond, r_mask, w_mask, edges);
                scan_stmts_for_self_fields(
                    table,
                    sidx,
                    self_sym,
                    then_start as usize,
                    (then_len + else_len) as usize,
                    r_mask,
                    w_mask,
                    edges,
                );
            }
            StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                scan_expr_for_self(table, sidx, self_sym, value, r_mask, w_mask, edges);
            }
            StmtView::Break | StmtView::Continue => {}
        }
    }
}

fn scan_expr_for_self(
    table: &AstTable,
    sidx: usize,
    self_sym: SymbolId,
    expr_id: ExprId,
    r_mask: &mut u16,
    w_mask: &mut u16,
    edges: &mut Vec<SymbolId>,
) {
    if expr_id == ExprId::NONE {
        return;
    }
    let Some((expr, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match expr {
        ExprView::Var(sym) => {
            if sym == self_sym {
                *r_mask = 0xFFFF;
            }
        }
        ExprView::Borrow { kind, target } => {
            if target == self_sym {
                match kind {
                    BorrowKind::Shared => *r_mask = 0xFFFF,
                    BorrowKind::Mutable => {
                        *r_mask = 0xFFFF;
                        *w_mask = 0xFFFF;
                    }
                }
            }
        }
        ExprView::BorrowField { kind, base, field } => {
            if base == self_sym {
                let bit = field_bit_in_struct(table, sidx, field);
                match kind {
                    BorrowKind::Shared => *r_mask |= bit,
                    BorrowKind::Mutable => {
                        *r_mask |= bit;
                        *w_mask |= bit;
                    }
                }
            }
        }
        ExprView::FieldAccess { base, field } => {
            if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                if bsym == self_sym {
                    *r_mask |= field_bit_in_struct(table, sidx, field);
                    return;
                }
            }
            scan_expr_for_self(table, sidx, self_sym, base, r_mask, w_mask, edges);
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let args = table.pod.expr_list(list_start, arg_count);
            let is_self_method_call = args
                .first()
                .and_then(|&a0| table.pod.expr_node(a0))
                .map(|(v, _)| v == ExprView::Var(self_sym))
                .unwrap_or(false)
                && table
                    .functions
                    .iter()
                    .any(|f: &FunctionDef| f.name == callee && f.receiver_struct == Some(sidx));

            if is_self_method_call {
                edges.push(callee);
                for &arg in args.iter().skip(1) {
                    scan_expr_for_self(table, sidx, self_sym, arg, r_mask, w_mask, edges);
                }
            } else {
                for &arg in args {
                    scan_expr_for_self(table, sidx, self_sym, arg, r_mask, w_mask, edges);
                }
            }
        }
        ExprView::Deref(t)
        | ExprView::UnaryNeg(t)
        | ExprView::UnsafeBlock(t)
        | ExprView::RawAddrOf { target: t, .. }
        | ExprView::UnionInit { value: t, .. }
        | ExprView::SliceLen(t)
        | ExprView::Try(t)
        | ExprView::Cast { expr: t, .. } => {
            scan_expr_for_self(table, sidx, self_sym, t, r_mask, w_mask, edges);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_for_self(table, sidx, self_sym, base, r_mask, w_mask, edges);
            scan_expr_for_self(table, sidx, self_sym, start, r_mask, w_mask, edges);
            scan_expr_for_self(table, sidx, self_sym, end, r_mask, w_mask, edges);
        }
        ExprView::ArrayIndex { index, .. } => {
            scan_expr_for_self(table, sidx, self_sym, index, r_mask, w_mask, edges);
        }
        ExprView::SliceIndex { base, index } | ExprView::Binary { lhs: base, rhs: index, .. } => {
            scan_expr_for_self(table, sidx, self_sym, base, r_mask, w_mask, edges);
            scan_expr_for_self(table, sidx, self_sym, index, r_mask, w_mask, edges);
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
            for &item in table.pod.expr_list(list_start, list_len) {
                scan_expr_for_self(table, sidx, self_sym, item, r_mask, w_mask, edges);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr_for_self(table, sidx, self_sym, item, r_mask, w_mask, edges);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_for_self_fields(
                table,
                sidx,
                self_sym,
                stmt_start as usize,
                stmt_len as usize,
                r_mask,
                w_mask,
                edges,
            );
            scan_expr_for_self(table, sidx, self_sym, tail, r_mask, w_mask, edges);
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_for_self(table, sidx, self_sym, scrutinee, r_mask, w_mask, edges);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr_for_self(table, sidx, self_sym, arm.body, r_mask, w_mask, edges);
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_for_self(table, sidx, self_sym, cond, r_mask, w_mask, edges);
            scan_expr_for_self(table, sidx, self_sym, then_expr, r_mask, w_mask, edges);
            if has_else {
                scan_expr_for_self(table, sidx, self_sym, else_expr, r_mask, w_mask, edges);
            }
        }
        _ => {}
    }
}

/// Verifies that every `impl Trait for Struct` block implements all required methods declared by `Trait` (`E0046`).
pub(super) fn verify_trait_impls(table: &AstTable) -> Vec<SemaDiagnostic> {
    let mut diags = Vec::new();
    for imp in &table.trait_impls {
        let Some(tdef) = table.traits.iter().find(|t| t.name == imp.trait_name) else {
            continue;
        };
        let missing: Vec<&str> = tdef
            .required_methods
            .iter()
            .filter(|&&req| !imp.implemented_methods.contains(&req))
            .map(|&req| table.symbols.resolve(req))
            .collect();
        if !missing.is_empty() {
            let tname = table.symbols.resolve(imp.trait_name);
            let sname = table.symbols.resolve(imp.struct_name);
            diags.push(SemaDiagnostic {
                code: "E0046",
                message: format!(
                    "Not all trait items implemented in `impl {} for {}`, missing: `{}`",
                    tname,
                    sname,
                    missing.join("`, `")
                ),
                span: imp.span,
                labels: vec![DiagnosticLabel {
                    span: tdef.name_span,
                    message: format!("trait `{}` requires `{}`", tname, missing.join("`, `")),
                }],
                help: Some(format!(
                    "implement missing method(s) `{}` inside `impl {} for {}`",
                    missing.join("`, `"),
                    tname,
                    sname
                )),
                fix: None,
            });
        }
    }
    diags
}
