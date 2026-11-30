//! # DP3 `sema` — Causal Polonius NLL Split-Borrow, Typo Suggestion, and Exhaustive Pattern Engine
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax` and `mir`,
//! operating purely on immutable `&AstTable`).
//! Submodule DAG: `diagnostic` -> `view_mask` -> `pattern` / `borrow` -> `mod`.

pub mod borrow;
pub mod diagnostic;
pub mod pattern;
pub mod view_mask;

pub use diagnostic::{
    edit_distance, suggest_closest, CodeFix, DiagnosticLabel, DiagnosticRenderer, SemaDiagnostic,
    SemaReport,
};
pub use view_mask::populate_ast_view_masks;

use borrow::{is_struct_non_copy, is_type_copy, BorrowChecker};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;
use view_mask::{compute_method_view_masks, verify_trait_impls, MethodViewSummary};

#[inline]
fn is_builtin_callee(cname: &str) -> bool {
    cname.contains("::")
        || cname.starts_with("__rux_")
        || matches!(
            cname,
            "fs_write"
                | "fs_size"
                | "fs_read_byte"
                | "os_alloc_page"
                | "process_exit"
                | "__elem_borrow"
        )
}

pub struct SemaAnalyzer;

impl SemaAnalyzer {
    /// Runs causal Polonius NLL split-field borrow verification, typo checks, and `match` exhaustiveness analysis.
    pub fn analyze(table: &AstTable) -> SemaReport {
        let mut report = SemaReport {
            checked_functions: table.functions.len(),
            ..Default::default()
        };
        report.diagnostics.extend(verify_trait_impls(table));
        let view_masks = compute_method_view_masks(table);

        for (fn_idx, func) in table.functions.iter().enumerate() {
            if table.fn_attrs.get(fn_idx).is_some_and(|a| a.is_test) && !func.params.is_empty() {
                report.push_simple(
                    "E0401",
                    format!(
                        "`#[test]` function `{}` cannot take arguments",
                        table.symbols.resolve(func.name)
                    ),
                    func.name_span,
                );
            }
            let mut checker = BorrowChecker::new();
            checker.enter_scope();
            for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
                let is_mut_param = if p_idx == 0 && func.receiver_struct.is_some() {
                    func.receiver_borrow != Some(BorrowKind::Shared)
                } else {
                    !pty.is_integer()
                        && (pty == TypeId::MUT_REF_I32
                            || matches!(pty.classify(), TypeKind::Vec(_))
                            || pty == TypeId::STRING)
                };
                checker.register_param(psym, pty, is_mut_param, func.name_span);
            }
            Self::scan_last_uses(
                table,
                func.stmt_start as usize,
                func.stmt_len as usize,
                None,
                &mut checker,
            );
            Self::check_stmts(
                table,
                &view_masks,
                func.stmt_start as usize,
                func.stmt_len as usize,
                false,
                &mut checker,
                &mut report,
            );
            checker.exit_scope();
        }
        report
    }

    fn scan_last_uses(
        table: &AstTable,
        start: usize,
        len: usize,
        loop_anchor: Option<usize>,
        checker: &mut BorrowChecker,
    ) {
        for idx in start..(start + len) {
            let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let { init, .. } => {
                    Self::scan_expr(table, init, idx, loop_anchor, checker);
                }
                StmtView::Move { source, .. } => checker.record_use(source, idx, loop_anchor),
                StmtView::Assign { value, .. } => {
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::FieldAssign { base, value, .. } => {
                    checker.record_use(base, idx, loop_anchor);
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.record_use(base, idx, loop_anchor);
                    Self::scan_expr(table, index, idx, loop_anchor, checker);
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.record_use(target, idx, loop_anchor);
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let anchor = Some(
                        loop_anchor
                            .unwrap_or(idx)
                            .max(body_start as usize + body_len as usize),
                    );
                    Self::scan_expr(table, cond, idx, anchor, checker);
                    Self::scan_last_uses(
                        table,
                        body_start as usize,
                        body_len as usize,
                        anchor,
                        checker,
                    );
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    Self::scan_expr(table, cond, idx, loop_anchor, checker);
                    Self::scan_last_uses(
                        table,
                        then_start as usize,
                        (then_len + else_len) as usize,
                        loop_anchor,
                        checker,
                    );
                }
                StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::Break | StmtView::Continue => {}
            }
        }
    }

    fn scan_expr(
        table: &AstTable,
        expr_id: ExprId,
        stmt_idx: usize,
        loop_anchor: Option<usize>,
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
                checker.record_use(s, stmt_idx, loop_anchor);
            }
            ExprView::BorrowField { base, .. } => {
                checker.record_use(base, stmt_idx, loop_anchor);
            }
            ExprView::Deref(t)
            | ExprView::FieldAccess { base: t, .. }
            | ExprView::SliceLen(t)
            | ExprView::Try(t) => {
                Self::scan_expr(table, t, stmt_idx, loop_anchor, checker);
            }
            ExprView::SubSlice { base, start, end } => {
                Self::scan_expr(table, base, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, start, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, end, stmt_idx, loop_anchor, checker);
            }
            ExprView::ArrayIndex { base, index } => {
                checker.record_use(base, stmt_idx, loop_anchor);
                Self::scan_expr(table, index, stmt_idx, loop_anchor, checker);
            }
            ExprView::SliceIndex { base, index } => {
                Self::scan_expr(table, base, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, index, stmt_idx, loop_anchor, checker);
            }
            ExprView::Binary { lhs, rhs, .. } => {
                Self::scan_expr(table, lhs, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, rhs, stmt_idx, loop_anchor, checker);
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
            | ExprView::Call {
                list_start,
                arg_count: list_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, list_len) {
                    Self::scan_expr(table, item, stmt_idx, loop_anchor, checker);
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, payload_len as u16) {
                    Self::scan_expr(table, item, stmt_idx, loop_anchor, checker);
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                Self::scan_expr(table, scrutinee, stmt_idx, loop_anchor, checker);
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    Self::scan_expr(table, arm.body, stmt_idx, loop_anchor, checker);
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                Self::scan_expr(table, cond, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, then_expr, stmt_idx, loop_anchor, checker);
                if has_else {
                    Self::scan_expr(table, else_expr, stmt_idx, loop_anchor, checker);
                }
            }
            _ => {}
        }
    }

    fn infer_init_types(table: &AstTable, init: ExprId) -> (Option<usize>, Option<usize>) {
        match table.pod.expr_node(init).map(|(v, _)| v) {
            Some(ExprView::EnumInit { enum_name, .. }) => {
                (table.enums.iter().position(|e| e.name == enum_name), None)
            }
            Some(ExprView::StructInit { struct_name, .. }) => (
                None,
                table.structs.iter().position(|s| s.name == struct_name),
            ),
            Some(ExprView::Call { callee, .. }) => {
                if table.symbols.resolve(callee) == "Vec::pop" {
                    let opt_idx = table
                        .enums
                        .iter()
                        .position(|e| table.symbols.resolve(e.name) == "Option");
                    return (opt_idx, None);
                }
                if let Some(f) = table.functions.iter().find(|f| f.name == callee) {
                    match f.return_ty.classify() {
                        TypeKind::Enum(idx) => return (Some(idx), None),
                        TypeKind::Struct(idx) => return (None, Some(idx)),
                        _ => {}
                    }
                }
                (None, None)
            }
            _ => (None, None),
        }
    }

    fn verify_call_target(table: &AstTable, callee: SymbolId, span: Span, report: &mut SemaReport) {
        let cname = table.symbols.resolve(callee);
        if is_builtin_callee(cname)
            || table.functions.iter().any(|f| f.name == callee)
            || table
                .imports
                .iter()
                .any(|imp| imp.item_name == Some(callee))
        {
            return;
        }

        let mut candidates: Vec<&str> = vec!["fs_write", "fs_size", "fs_read_byte", "os_alloc_page"];
        for f in &table.functions {
            candidates.push(table.symbols.resolve(f.name));
        }
        for imp in &table.imports {
            if let Some(it) = imp.item_name {
                candidates.push(table.symbols.resolve(it));
            }
        }
        let suggested = suggest_closest(cname, candidates.iter().copied());
        let help = suggested.map(|sug| format!("did you mean function `{}`?", sug));
        let callee_end = (span.start + cname.len() as u32).min(span.end);
        let fix = suggested.map(|sug| CodeFix {
            title: format!("Replace callee with `{}`", sug),
            span: Span::new(span.start, callee_end),
            replacement: sug.to_string(),
        });
        report.push_rich(
            "E0425",
            format!("Cannot find function `{}` in this scope", cname),
            span,
            Vec::new(),
            help,
            fix,
        );
    }

    fn should_move_var_for_let(
        table: &AstTable,
        ty: TypeId,
        init: ExprId,
        checker: &BorrowChecker,
    ) -> Option<SymbolId> {
        let Some((ExprView::Var(src_sym), _)) = table.pod.expr_node(init) else {
            return None;
        };
        if checker.var_is_non_copy_struct(table, src_sym) {
            return Some(src_sym);
        }
        if let TypeKind::Struct(sidx) = ty.classify() {
            if is_struct_non_copy(table, sidx) {
                return Some(src_sym);
            }
        }
        None
    }

    fn should_move_call_arg(
        table: &AstTable,
        callee: SymbolId,
        arg_idx: usize,
        arg_expr: ExprId,
        checker: &BorrowChecker,
    ) -> Option<SymbolId> {
        let Some((ExprView::Var(arg_sym), _)) = table.pod.expr_node(arg_expr) else {
            return None;
        };
        if let Some(func) = table.functions.iter().find(|f| f.name == callee) {
            if arg_idx == 0 && func.receiver_struct.is_some() && func.receiver_borrow.is_some() {
                return None;
            }
            if let Some(&(_, param_ty)) = func.params.get(arg_idx) {
                if matches!(
                    param_ty,
                    TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                ) {
                    return None;
                }
                if param_ty != TypeId::UNKNOWN {
                    if let TypeKind::Struct(sidx) = param_ty.classify() {
                        if is_struct_non_copy(table, sidx) && !checker.is_ref_var(arg_sym) {
                            return Some(arg_sym);
                        }
                        return None;
                    }
                    if !checker.is_param_or_ref(arg_sym) && !is_type_copy(table, param_ty) {
                        return Some(arg_sym);
                    }
                    return None;
                }
            }
        }
        if checker.var_is_non_copy(table, arg_sym) {
            return Some(arg_sym);
        }
        None
    }

    fn check_stmts(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        start: usize,
        len: usize,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        for idx in start..(start + len) {
            let Some((stmt, sp)) = table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let {
                    name,
                    mutable,
                    ty,
                    init,
                } => {
                    Self::check_expr(table, view_masks, init, Some(name), checker, report);
                    let move_src = Self::should_move_var_for_let(table, ty, init, checker);
                    let (inf_enum, inf_struct) = Self::infer_init_types(table, init);
                    checker.declare_let(name, mutable, ty, inf_enum, inf_struct, sp);
                    if let Some(src_sym) = move_src {
                        if src_sym != name {
                            checker.check_move(table, src_sym, name, sp, report);
                        }
                    }
                }
                StmtView::Move { source, dest } => {
                    checker.check_move(table, source, dest, sp, report);
                }
                StmtView::Assign { target, value } => {
                    checker.check_var_assign(table, target, sp, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                    if let Some((ExprView::Var(src_sym), _)) = table.pod.expr_node(value) {
                        if src_sym != target && checker.var_is_non_copy_struct(table, src_sym) {
                            checker.check_move(table, src_sym, target, sp, report);
                        }
                    }
                }
                StmtView::FieldAssign { base, field, value } => {
                    checker.check_field_assign(table, base, field, sp, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.check_index_assign(table, base, sp, report);
                    Self::check_expr(table, view_masks, index, None, checker, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.check_deref_assign(table, target, sp, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    Self::check_expr(table, view_masks, cond, None, checker, report);
                    checker.enter_scope();
                    Self::check_stmts(
                        table,
                        view_masks,
                        body_start as usize,
                        body_len as usize,
                        true,
                        checker,
                        report,
                    );
                    checker.exit_scope();
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    Self::check_expr(table, view_masks, cond, None, checker, report);
                    checker.enter_scope();
                    Self::check_stmts(
                        table,
                        view_masks,
                        then_start as usize,
                        then_len as usize,
                        in_loop,
                        checker,
                        report,
                    );
                    checker.exit_scope();
                    if else_len > 0 {
                        checker.enter_scope();
                        Self::check_stmts(
                            table,
                            view_masks,
                            then_start as usize + then_len as usize,
                            else_len as usize,
                            in_loop,
                            checker,
                            report,
                        );
                        checker.exit_scope();
                    }
                }
                StmtView::Break => {
                    if !in_loop {
                        report.push_rich(
                            "E0268",
                            "`break` outside of a loop".into(),
                            sp,
                            Vec::new(),
                            Some("`break` can only be used inside an enclosing loop body".into()),
                            None,
                        );
                    }
                }
                StmtView::Continue => {
                    if !in_loop {
                        report.push_rich(
                            "E0268",
                            "`continue` outside of a loop".into(),
                            sp,
                            Vec::new(),
                            Some("`continue` can only be used inside an enclosing loop body".into()),
                            None,
                        );
                    }
                }
                StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
            }
            checker.release_expired_nll(idx);
        }
    }

    fn check_expr(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        expr_id: ExprId,
        assigned_to: Option<SymbolId>,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        if expr_id == ExprId::NONE {
            return;
        }
        let Some((expr, sp)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match expr {
            ExprView::Var(sym) => {
                checker.check_var_read(table, sym, sp, report);
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                    checker.check_field_read(table, bsym, field, sp, report);
                } else {
                    Self::check_expr(table, view_masks, base, None, checker, report);
                }
            }
            ExprView::ArrayIndex { base, index } => {
                checker.check_index_read(table, base, sp, report);
                Self::check_expr(table, view_masks, index, None, checker, report);
            }
            ExprView::SliceLen(inner) | ExprView::Try(inner) => {
                Self::check_expr(table, view_masks, inner, None, checker, report);
            }
            ExprView::SubSlice { base, start, end } => {
                Self::check_expr(table, view_masks, base, None, checker, report);
                Self::check_expr(table, view_masks, start, None, checker, report);
                Self::check_expr(table, view_masks, end, None, checker, report);
            }
            ExprView::SliceIndex { base, index } => {
                Self::check_expr(table, view_masks, base, None, checker, report);
                Self::check_expr(table, view_masks, index, None, checker, report);
            }
            ExprView::Borrow { kind, target } => {
                checker.acquire_var_loan(table, kind, target, assigned_to, sp, report);
            }
            ExprView::BorrowField { kind, base, field } => {
                checker.acquire_field_loan(table, kind, base, field, assigned_to, sp, report);
            }
            ExprView::Deref(t) => Self::check_expr(table, view_masks, t, None, checker, report),
            ExprView::Binary { lhs, rhs, .. } => {
                Self::check_expr(table, view_masks, lhs, None, checker, report);
                Self::check_expr(table, view_masks, rhs, None, checker, report);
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
                    Self::check_expr(table, view_masks, item, None, checker, report);
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                Self::verify_call_target(table, callee, sp, report);
                let call_args = table.pod.expr_list(list_start, arg_count);
                let cname = table.symbols.resolve(callee);
                if cname == "__elem_borrow" && call_args.len() == 2 {
                    Self::check_expr(table, view_masks, call_args[0], assigned_to, checker, report);
                    if let Some((ExprView::ArrayIndex { index, .. }, _)) =
                        table.pod.expr_node(call_args[1])
                    {
                        Self::check_expr(table, view_masks, index, None, checker, report);
                    }
                    return;
                }
                if cname == "HashMap::get" {
                    if let Some(&first_arg) = call_args.first() {
                        if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                            for &item in &call_args[1..] {
                                Self::check_expr(table, view_masks, item, None, checker, report);
                            }
                            checker.acquire_var_loan(
                                table,
                                BorrowKind::Shared,
                                base_sym,
                                assigned_to,
                                sp,
                                report,
                            );
                            return;
                        }
                    }
                }
                if matches!(cname, "Option::copied" | "Option::cloned") {
                    for &item in call_args {
                        Self::check_expr(table, view_masks, item, None, checker, report);
                    }
                    return;
                }
                if matches!(
                    cname,
                    "Vec::push"
                        | "Vec::pop"
                        | "Vec::clear"
                        | "HashMap::insert"
                        | "HashMap::remove"
                        | "HashMap::clear"
                ) {
                    if let Some(&first_arg) = call_args.first() {
                        if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                            for &item in &call_args[1..] {
                                Self::check_expr(table, view_masks, item, None, checker, report);
                            }
                            checker.check_vec_mutate(table, cname, base_sym, sp, report);
                            return;
                        }
                    }
                }
                if let (Some(&summary), Some(&first_arg)) = (view_masks.get(&callee), call_args.first())
                {
                    if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                        for (off, &item) in call_args[1..].iter().enumerate() {
                            Self::check_expr(table, view_masks, item, None, checker, report);
                            if let Some(arg_sym) =
                                Self::should_move_call_arg(table, callee, off + 1, item, checker)
                            {
                                checker.mark_var_moved(table, arg_sym, sp, report);
                            }
                        }
                        if summary.receiver_borrow.is_some() {
                            checker.check_method_view_call(table, callee, base_sym, summary, sp, report);
                        } else {
                            Self::check_expr(table, view_masks, first_arg, None, checker, report);
                            if let Some(arg_sym) =
                                Self::should_move_call_arg(table, callee, 0, first_arg, checker)
                            {
                                checker.mark_var_moved(table, arg_sym, sp, report);
                            }
                        }
                        return;
                    }
                }
                let builtin = is_builtin_callee(cname);
                for (arg_idx, &item) in call_args.iter().enumerate() {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                    if !builtin {
                        if let Some(arg_sym) =
                            Self::should_move_call_arg(table, callee, arg_idx, item, checker)
                        {
                            checker.mark_var_moved(table, arg_sym, sp, report);
                        }
                    }
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, payload_len as u16) {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                Self::check_expr(table, view_masks, scrutinee, None, checker, report);
                let arms = table.pod.match_arms(arm_start, arm_count);
                checker.check_match(table, scrutinee, arms, sp, report);
                for arm in arms {
                    let newly_bound = checker.push_pattern_bindings(arm);
                    Self::check_expr(table, view_masks, arm.body, None, checker, report);
                    checker.pop_pattern_bindings(newly_bound);
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                Self::check_expr(table, view_masks, cond, None, checker, report);
                Self::check_expr(table, view_masks, then_expr, None, checker, report);
                if has_else {
                    Self::check_expr(table, view_masks, else_expr, None, checker, report);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::pod_ast::{FnAttrFlags, FunctionDef, StructDef, StructFieldDef};
    use crate::core::BinaryOp;

    fn make_fn(table: &mut AstTable, name: &str, stmts: Vec<(StmtView, Span)>) -> usize {
        let sym = table.symbols.intern(name);
        let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
        let idx = table.functions.len();
        table.functions.push(FunctionDef {
            name: sym,
            name_span: Span::new(0, 4),
            params: vec![],
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: Span::new(0, 10),
        });
        idx
    }

    #[test]
    fn test_sema_unsigned_copy_and_builtin_calls_pass() {
        let mut table = AstTable::default();
        let x = table.symbols.intern("x");
        let y = table.symbols.intern("y");
        let z = table.symbols.intern("z");
        let s = table.symbols.intern("s");

        let lit1 = table.pod.push_expr(ExprView::IntLit(10), Span::new(0, 2));
        let vx = table.pod.push_expr(ExprView::Var(x), Span::new(3, 4));
        let lit2 = table.pod.push_expr(ExprView::IntLit(2), Span::new(5, 6));
        let shl = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Shl, lhs: vx, rhs: lit2 },
            Span::new(3, 7),
        );
        let vx2 = table.pod.push_expr(ExprView::Var(x), Span::new(8, 9));
        let vy = table.pod.push_expr(ExprView::Var(y), Span::new(10, 11));
        let cmp = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Lt, lhs: vx2, rhs: vy },
            Span::new(8, 12),
        );

        let str_arg = table.pod.push_expr(ExprView::StrLit(s), Span::new(13, 16));
        let mut stmts = vec![
            (StmtView::Let { name: x, mutable: false, ty: TypeId::U32, init: lit1 }, Span::new(0, 2)),
            (StmtView::Let { name: y, mutable: false, ty: TypeId::U64, init: shl }, Span::new(3, 7)),
            (StmtView::Let { name: z, mutable: false, ty: TypeId::USIZE, init: cmp }, Span::new(8, 12)),
        ];
        for bname in [
            "__rux_str_trim",
            "__rux_fs_read_to_string",
            "__rux_cli_argc",
            "__rux_push_int",
            "__rux_assert_fail",
            "__rux_hashmap_cap",
        ] {
            let callee = table.symbols.intern(bname);
            let (ls, lc) = table.pod.push_expr_list(&[str_arg]);
            let call = table.pod.push_expr(
                ExprView::Call { callee, list_start: ls, arg_count: lc },
                Span::new(14, 20),
            );
            stmts.push((StmtView::Expr(call), Span::new(14, 20)));
        }

        let fn_idx = make_fn(&mut table, "test_unsigned", stmts);
        table.set_fn_attrs(fn_idx, FnAttrFlags { is_test: true, is_cfg_test: true });
        assert!(table.fn_attrs.get(fn_idx).is_some_and(|a| a.is_test && a.is_cfg_test));
        let report = SemaAnalyzer::analyze(&table);
        assert!(report.is_ok(), "Unexpected diagnostics: {:?}", report.diagnostics);
    }

    #[test]
    fn test_sema_has_drop_struct_enforces_move_and_scope() {
        let mut table = AstTable::default();
        let s_name = table.symbols.intern("Guard");
        let f_name = table.symbols.intern("fd");
        table.structs.push(StructDef {
            name: s_name,
            name_span: Span::new(0, 5),
            fields: vec![StructFieldDef {
                name: f_name,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(6, 8),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: Span::new(0, 10),
        });
        table.set_struct_has_drop(0, true);

        let a = table.symbols.intern("a");
        let b = table.symbols.intern("b");
        let init_val = table.pod.push_expr(ExprView::IntLit(1), Span::new(10, 11));
        let (ls, ll) = table.pod.push_expr_list(&[init_val]);
        let sinit = table.pod.push_expr(
            ExprView::StructInit { struct_name: s_name, list_start: ls, list_len: ll },
            Span::new(10, 20),
        );
        let va = table.pod.push_expr(ExprView::Var(a), Span::new(21, 22));
        let va_after = table.pod.push_expr(ExprView::Var(a), Span::new(23, 24));
        let stmts = vec![
            (StmtView::Let { name: a, mutable: false, ty: TypeId::struct_type(0), init: sinit }, Span::new(10, 20)),
            (StmtView::Let { name: b, mutable: false, ty: TypeId::struct_type(0), init: va }, Span::new(21, 22)),
            (StmtView::Expr(va_after), Span::new(23, 24)),
        ];
        make_fn(&mut table, "drop_move_fn", stmts);

        let report = SemaAnalyzer::analyze(&table);
        assert!(
            report.diagnostics.iter().any(|d| d.code == "E0382"),
            "Expected E0382 move error for has_drop struct, got: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn test_sema_lexical_scope_rejects_inner_var_leak() {
        let mut table = AstTable::default();
        let inner = table.symbols.intern("inner_v");
        let cond = table.pod.push_expr(ExprView::BoolLit(true), Span::new(0, 4));
        let lit = table.pod.push_expr(ExprView::IntLit(5), Span::new(5, 6));
        let (then_start, then_len) = table.pod.push_stmts(&[(
            StmtView::Let { name: inner, mutable: false, ty: TypeId::I32, init: lit },
            Span::new(5, 10),
        )]);
        let read_inner = table.pod.push_expr(ExprView::Var(inner), Span::new(15, 22));
        let stmts = vec![
            (
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len: then_len as u16,
                    else_len: 0,
                },
                Span::new(0, 12),
            ),
            (StmtView::Expr(read_inner), Span::new(15, 22)),
        ];
        make_fn(&mut table, "scope_test", stmts);

        let report = SemaAnalyzer::analyze(&table);
        assert!(
            report.diagnostics.iter().any(|d| d.code == "E0425"),
            "Expected E0425 for inner variable used outside block, got: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn test_sema_over_130_symbols_no_bitmask_collision() {
        let mut table = AstTable::default();
        let s_name = table.symbols.intern("Owned");
        let f_name = table.symbols.intern("val");
        table.structs.push(StructDef {
            name: s_name,
            name_span: Span::new(0, 5),
            fields: vec![StructFieldDef {
                name: f_name,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(6, 9),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: false,
            span: Span::new(0, 10),
        });
        table.set_struct_has_drop(0, true);

        let mut vars = Vec::with_capacity(140);
        for i in 0..140 {
            vars.push(table.symbols.intern(&format!("v_{}", i)));
        }
        // Guarantee symbol IDs span well past 128 (`v_0` and `v_128` collide under `& 127`).
        assert!(vars[139].0 >= 139);

        let mut stmts = Vec::new();
        let zero_lit = table.pod.push_expr(ExprView::IntLit(42), Span::new(0, 2));
        for (i, &vsym) in vars.iter().enumerate() {
            let (ls, ll) = table.pod.push_expr_list(&[zero_lit]);
            let init = if i == 0 || i == 135 {
                table.pod.push_expr(
                    ExprView::StructInit {
                        struct_name: s_name,
                        list_start: ls,
                        list_len: ll,
                    },
                    Span::new(10, 20),
                )
            } else {
                zero_lit
            };
            let ty = if i == 0 || i == 135 {
                TypeId::struct_type(0)
            } else {
                TypeId::I32
            };
            stmts.push((
                StmtView::Let {
                    name: vsym,
                    mutable: i >= 128,
                    ty,
                    init,
                },
                Span::new(10, 20),
            ));
        }

        // Move v_0 (whose sym.0 % 128 collides with v_128), then read v_128 and mutate v_128: must NOT false-positive.
        let moved_dest = table.symbols.intern("moved_dest");
        stmts.push((
            StmtView::Move {
                source: vars[0],
                dest: moved_dest,
            },
            Span::new(30, 40),
        ));
        let read_v128 = table.pod.push_expr(ExprView::Var(vars[128]), Span::new(41, 45));
        stmts.push((StmtView::Expr(read_v128), Span::new(41, 45)));
        stmts.push((
            StmtView::Assign {
                target: vars[128],
                value: zero_lit,
            },
            Span::new(46, 55),
        ));

        // Also read v_7 (whose sym.0 % 128 collides with v_135) after moving v_135.
        let moved_hi = table.symbols.intern("moved_hi");
        stmts.push((
            StmtView::Move {
                source: vars[135],
                dest: moved_hi,
            },
            Span::new(56, 65),
        ));
        let read_v7 = table.pod.push_expr(ExprView::Var(vars[7]), Span::new(66, 70));
        stmts.push((StmtView::Expr(read_v7), Span::new(66, 70)));

        make_fn(&mut table, "many_syms_fn", stmts);
        let report = SemaAnalyzer::analyze(&table);
        assert!(
            report.is_ok(),
            "Expected zero false-positive borrow/move errors for >130 symbols, got: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn test_sema_call_by_value_move_enforces_e0382_and_allows_borrow() {
        let mut table = AstTable::default();
        let guard_sym = table.symbols.intern("Guard");
        let copy_sym = table.symbols.intern("Point");
        let f_sym = table.symbols.intern("fd");
        table.structs.push(StructDef {
            name: guard_sym,
            name_span: Span::new(0, 5),
            fields: vec![StructFieldDef {
                name: f_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(6, 8),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: false,
            span: Span::new(0, 10),
        });
        table.set_struct_has_drop(0, true);
        table.structs.push(StructDef {
            name: copy_sym,
            name_span: Span::new(11, 16),
            fields: vec![StructFieldDef {
                name: f_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: Span::new(17, 19),
            }],
            size_bytes: 4,
            align_bytes: 4,
            total_slots: 1,
            is_copy: true,
            span: Span::new(11, 20),
        });

        let p_sym = table.symbols.intern("g");
        let consume_sym = table.symbols.intern("consume");
        table.functions.push(FunctionDef {
            name: consume_sym,
            name_span: Span::new(20, 27),
            params: vec![(p_sym, TypeId::struct_type(0))],
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: 0,
            stmt_len: 0,
            span: Span::new(20, 30),
        });
        let borrow_sym = table.symbols.intern("borrow_guard");
        table.functions.push(FunctionDef {
            name: borrow_sym,
            name_span: Span::new(31, 43),
            params: vec![(p_sym, TypeId::struct_type(0))],
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: 0,
            stmt_len: 0,
            span: Span::new(31, 45),
        });
        let consume_copy_sym = table.symbols.intern("consume_copy");
        table.functions.push(FunctionDef {
            name: consume_copy_sym,
            name_span: Span::new(46, 58),
            params: vec![(p_sym, TypeId::struct_type(1))],
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: 0,
            stmt_len: 0,
            span: Span::new(46, 60),
        });

        let a = table.symbols.intern("a");
        let b = table.symbols.intern("b");
        let pt = table.symbols.intern("pt");
        let lit1 = table.pod.push_expr(ExprView::IntLit(1), Span::new(61, 62));
        let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1]);
        let init_a = table.pod.push_expr(
            ExprView::StructInit {
                struct_name: guard_sym,
                list_start: ls_g,
                list_len: ll_g,
            },
            Span::new(61, 70),
        );
        let init_b = table.pod.push_expr(
            ExprView::StructInit {
                struct_name: guard_sym,
                list_start: ls_g,
                list_len: ll_g,
            },
            Span::new(71, 80),
        );
        let init_pt = table.pod.push_expr(
            ExprView::StructInit {
                struct_name: copy_sym,
                list_start: ls_g,
                list_len: ll_g,
            },
            Span::new(81, 90),
        );

        // Case 1: borrow_guard(&b); borrow_guard(&b); consume(b); => valid (0 diagnostics)
        let borrow_b1 = table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: b,
            },
            Span::new(91, 93),
        );
        let (bl1_s, bl1_l) = table.pod.push_expr_list(&[borrow_b1]);
        let call_borrow1 = table.pod.push_expr(
            ExprView::Call {
                callee: borrow_sym,
                list_start: bl1_s,
                arg_count: bl1_l,
            },
            Span::new(91, 105),
        );
        let borrow_b2 = table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: b,
            },
            Span::new(106, 108),
        );
        let (bl2_s, bl2_l) = table.pod.push_expr_list(&[borrow_b2]);
        let call_borrow2 = table.pod.push_expr(
            ExprView::Call {
                callee: borrow_sym,
                list_start: bl2_s,
                arg_count: bl2_l,
            },
            Span::new(106, 120),
        );
        let vb = table.pod.push_expr(ExprView::Var(b), Span::new(121, 122));
        let (vb_s, vb_l) = table.pod.push_expr_list(&[vb]);
        let call_consume_b = table.pod.push_expr(
            ExprView::Call {
                callee: consume_sym,
                list_start: vb_s,
                arg_count: vb_l,
            },
            Span::new(121, 130),
        );

        // Case 2: consume_copy(pt); consume_copy(pt); => valid (Copy struct)
        let vpt1 = table.pod.push_expr(ExprView::Var(pt), Span::new(131, 133));
        let (vp1_s, vp1_l) = table.pod.push_expr_list(&[vpt1]);
        let call_pt1 = table.pod.push_expr(
            ExprView::Call {
                callee: consume_copy_sym,
                list_start: vp1_s,
                arg_count: vp1_l,
            },
            Span::new(131, 145),
        );
        let vpt2 = table.pod.push_expr(ExprView::Var(pt), Span::new(146, 148));
        let (vp2_s, vp2_l) = table.pod.push_expr_list(&[vpt2]);
        let call_pt2 = table.pod.push_expr(
            ExprView::Call {
                callee: consume_copy_sym,
                list_start: vp2_s,
                arg_count: vp2_l,
            },
            Span::new(146, 160),
        );

        make_fn(
            &mut table,
            "borrow_and_copy_ok",
            vec![
                (StmtView::Let { name: b, mutable: false, ty: TypeId::struct_type(0), init: init_b }, Span::new(71, 80)),
                (StmtView::Let { name: pt, mutable: false, ty: TypeId::struct_type(1), init: init_pt }, Span::new(81, 90)),
                (StmtView::Expr(call_borrow1), Span::new(91, 105)),
                (StmtView::Expr(call_borrow2), Span::new(106, 120)),
                (StmtView::Expr(call_consume_b), Span::new(121, 130)),
                (StmtView::Expr(call_pt1), Span::new(131, 145)),
                (StmtView::Expr(call_pt2), Span::new(146, 160)),
            ],
        );
        let ok_report = SemaAnalyzer::analyze(&table);
        assert!(
            ok_report.is_ok(),
            "Expected borrow + final move and Copy calls to succeed, got: {:?}",
            ok_report.diagnostics
        );

        // Case 3: consume(a); consume(a); => must emit E0382 on second call
        let va1 = table.pod.push_expr(ExprView::Var(a), Span::new(161, 162));
        let (va1_s, va1_l) = table.pod.push_expr_list(&[va1]);
        let call_consume1 = table.pod.push_expr(
            ExprView::Call {
                callee: consume_sym,
                list_start: va1_s,
                arg_count: va1_l,
            },
            Span::new(161, 172),
        );
        let va2 = table.pod.push_expr(ExprView::Var(a), Span::new(173, 174));
        let (va2_s, va2_l) = table.pod.push_expr_list(&[va2]);
        let call_consume2 = table.pod.push_expr(
            ExprView::Call {
                callee: consume_sym,
                list_start: va2_s,
                arg_count: va2_l,
            },
            Span::new(173, 184),
        );
        make_fn(
            &mut table,
            "double_consume_err",
            vec![
                (StmtView::Let { name: a, mutable: false, ty: TypeId::struct_type(0), init: init_a }, Span::new(61, 70)),
                (StmtView::Expr(call_consume1), Span::new(161, 172)),
                (StmtView::Expr(call_consume2), Span::new(173, 184)),
            ],
        );

        let err_report = SemaAnalyzer::analyze(&table);
        let e0382_count = err_report.diagnostics.iter().filter(|d| d.code == "E0382").count();
        assert_eq!(
            e0382_count, 1,
            "Expected exactly 1 E0382 for `consume(a); consume(a);`, got: {:?}",
            err_report.diagnostics
        );
    }
}
