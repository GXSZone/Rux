//! # DP3 `sema` — Causal Polonius NLL Split-Borrow, Typo Suggestion, and Exhaustive Pattern Engine
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax` and `mir`,
//! operating purely on immutable `&AstTable`).
//! Submodule DAG: `diagnostic` -> `type_info` -> `borrow` -> `ownership` -> `expr_check` -> `mod`.

pub mod borrow;
pub mod diagnostic;
mod expr_check;
mod float_check;
mod mut_origins;
mod ownership;
pub mod pattern;
mod type_info;
mod unsafe_check;
pub mod view_mask;

#[cfg(test)]
mod tests;

pub use diagnostic::{
    edit_distance, suggest_closest, CodeFix, DiagnosticLabel, DiagnosticRenderer, SemaDiagnostic,
    SemaReport,
};
pub use view_mask::populate_ast_view_masks;

use borrow::{BorrowCheckOp, BorrowCheckResult, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp, FlowResult};
use crate::core::pod_ast::{AstTable, ExprView, FunctionSignature, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashSet;
use unsafe_check::{
    check_raw_deref_assign, check_raw_ptr_expr_assign, infer_ty as infer_unsafe_ty,
    set_ext_unsafe_hashes, validate_repr_and_unions,
};
use expr_check::{
    array_elem_types_compatible, check_expr_ctx, check_expr_in, check_mut_receiver_path,
    fn_needs_agg_sret_guard, ExprCheckCtx,
};
use float_check::{
    check_float_expr_assign, check_float_field_assign, check_float_index_assign,
    check_float_pair_strict, check_float_var_assign, infer_concrete_ty,
};
use std::cell::Cell;

thread_local! {
    static CURRENT_FN_RET_TY: Cell<TypeId> = const { Cell::new(TypeId::UNKNOWN) };
}
use mut_origins::{
    check_and_merge_direct_assign_origins, check_and_merge_path_assign_origins,
    check_mut_escape_return, check_mut_escape_store, merge_deref_mut_origins,
    record_let_mut_origins, update_assign_mut_origins,
};
use ownership::{
    check_owned_rvalue_move, detect_iter_borrowed_collection, emit_borrow_move_error,
    emit_borrow_type_mismatch, emit_index_move_error, extract_index_root, infer_init_types,
    scan_last_uses, should_move_var_for_let, stmts_diverge, CallArgOwnership,
};
use std::collections::HashMap;
use type_info::is_type_copy;
use view_mask::{compute_method_view_masks, verify_trait_impls, MethodViewSummary};

pub struct SemaAnalyzer;

impl SemaAnalyzer {
    /// Runs causal Polonius NLL split-field borrow verification, typo checks, `unsafe` boundary checks, and `match` exhaustiveness analysis.
    pub fn analyze(table: &AstTable) -> SemaReport {
        Self::analyze_with_external_sigs(table, &[])
    }

    /// Runs semantic analysis with external module function signatures (enforcing cross-module `FN_FLAG_UNSAFE` boundaries).
    pub fn analyze_with_external_sigs(table: &AstTable, ext_sigs: &[FunctionSignature]) -> SemaReport {
        let mut report = SemaReport {
            checked_functions: table.functions.len(),
            ..Default::default()
        };
        let ext_hashes: HashSet<u64> = ext_sigs
            .iter()
            .filter(|s| s.is_unsafe_fn())
            .map(|s| s.name_hash)
            .collect();
        let prev_ext = set_ext_unsafe_hashes(ext_hashes);
        validate_repr_and_unions(table, &mut report);
        report.diagnostics.extend(verify_trait_impls(table));
        let view_masks = compute_method_view_masks(table);

        for (fn_idx, func) in table.functions.iter().enumerate() {
            if func.is_generic {
                continue;
            }
            if func.params.len() > 16 {
                report.push_simple(
                    "E0401",
                    format!(
                        "Function `{}` has {} parameters; maximum supported is 16",
                        table.symbols.resolve(func.name),
                        func.params.len()
                    ),
                    func.name_span,
                );
            } else if func.params.len() == 16 && fn_needs_agg_sret_guard(table, func) {
                report.push_simple(
                    "E0401",
                    format!(
                        "Function `{}` returns an aggregate type requiring an implicit return slot and has {} explicit parameters; maximum supported is 15",
                        table.symbols.resolve(func.name),
                        func.params.len()
                    ),
                    func.name_span,
                );
            }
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
            checker.flow(FlowOp::EnterScope);
            for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
                let recorded_borrow = table
                    .fn_param_borrows
                    .get(fn_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .flatten();
                let p_borrow = recorded_borrow.or_else(|| {
                    if p_idx == 0 && func.receiver_struct.is_some() {
                        func.receiver_borrow
                    } else {
                        pty.borrow_kind()
                    }
                });
                let recorded_mut = table
                    .fn_param_muts
                    .get(fn_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied();
                let is_mut_param = if let Some(bk) = p_borrow {
                    bk == BorrowKind::Mutable
                } else if let Some(explicit_mut) = recorded_mut {
                    explicit_mut
                } else {
                    !pty.is_integer()
                        && !pty.is_float()
                        && (pty == TypeId::MUT_REF_I32
                            || matches!(pty.classify(), TypeKind::Vec(_))
                            || pty.strip_ref() == TypeId::STRING)
                };
                checker.flow(FlowOp::RegisterParam(psym, pty, p_borrow, is_mut_param, func.name_span));
            }
            let mut sym_depths: HashMap<SymbolId, usize> = HashMap::new();
            for &(psym, _) in &func.params {
                sym_depths.insert(psym, 0);
            }
            let mut depth_anchors: Vec<usize> = Vec::new();
            scan_last_uses(
                table,
                func.stmt_start as usize,
                func.stmt_len as usize,
                &mut depth_anchors,
                &mut sym_depths,
                &mut checker,
            );
            let prev_ret_ty = CURRENT_FN_RET_TY.with(|c| c.replace(func.return_ty));
            let fn_is_unsafe = table.cold.fn_is_unsafe(fn_idx);
            if fn_is_unsafe {
                checker.flow(FlowOp::EnterUnsafe);
            }
            Self::check_stmts(
                table,
                &view_masks,
                func.stmt_start as usize,
                func.stmt_len as usize,
                false,
                &mut checker,
                &mut report,
            );
            if fn_is_unsafe {
                checker.flow(FlowOp::ExitUnsafe);
            }
            CURRENT_FN_RET_TY.with(|c| c.set(prev_ret_ty));
            checker.flow(FlowOp::ExitScope);
        }
        let _ = set_ext_unsafe_hashes(prev_ext);
        report
    }

    fn merge_reports(dst: &mut SemaReport, src: SemaReport) {
        dst.diagnostics.extend(src.diagnostics);
        dst.total_loans += src.total_loans;
        dst.split_field_loans += src.split_field_loans;
        dst.interproc_view_borrows += src.interproc_view_borrows;
    }

    fn check_while_body_once(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        cond: ExprId,
        body_start: usize,
        body_len: usize,
        sp: Span,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        check_expr_ctx(
            table,
            view_masks,
            cond,
            ExprCheckCtx::new(None, false, Self::check_stmts),
            checker,
            report,
        );
        let iter_loan_bit = detect_iter_borrowed_collection(table, body_start, body_len)
            .map(|coll_sym| match checker.check(table, BorrowCheckOp::AcquireScopedIterLoan { target: coll_sym, span: sp }, report) { BorrowCheckResult::Bit(b) => b, _ => unreachable!() });
        checker.flow(FlowOp::EnterScope);
        Self::check_stmts(table, view_masks, body_start, body_len, true, checker, report);
        checker.flow(FlowOp::ExitScope);
        if let Some(bit) = iter_loan_bit {
            checker.flow(FlowOp::ReleaseScopedIterLoan(bit));
        }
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
                    checker.flow(FlowOp::BeginLetInit(name));
                    check_expr_ctx(
                        table,
                        view_masks,
                        init,
                        ExprCheckCtx::new(Some(name), in_loop, Self::check_stmts),
                        checker,
                        report,
                    );
                    let let_own = should_move_var_for_let(table, ty, init, checker);
                    if let Some((decl_elem, decl_len)) = match ty.classify() {
                        TypeKind::ArrayI32(n) => Some((TypeId::I32, n)),
                        TypeKind::Array(e, n) => Some((e, n)),
                        _ => None,
                    } {
                        if let Some((ExprView::ArrayLit { list_start, list_len }, _)) =
                            table.pod.expr_node(init)
                        {
                            if decl_len != list_len as usize {
                                report.push_simple(
                                    "E0308",
                                    format!(
                                        "Mismatched array length: expected `[_; {}]`, found `[_; {}]`",
                                        decl_len, list_len
                                    ),
                                    sp,
                                );
                            }
                            for &item in table.pod.expr_list(list_start, list_len) {
                                if let Some(item_ty) = match checker.query(table, BorrowQuery::InferExprType(item)) { BorrowQueryResult::Type(t) => t, _ => None } {
                                    if !array_elem_types_compatible(
                                        table,
                                        checker,
                                        decl_elem,
                                        item_ty,
                                        ExprId::NONE,
                                        item,
                                    ) {
                                        report.push_simple(
                                            "E0308",
                                            format!(
                                                "Mismatched array element type: expected `{}`, found `{}`",
                                                type_info::describe_type(table, decl_elem),
                                                type_info::describe_type(table, item_ty)
                                            ),
                                            sp,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let (inf_enum, inf_struct) = infer_init_types(table, init);
                    if ty != TypeId::UNKNOWN {
                        if let Some(init_ty) = infer_concrete_ty(table, checker, init) {
                            check_float_pair_strict(table, ty, init_ty, sp, "let binding", report);
                        }
                        check_raw_ptr_expr_assign(table, checker, ty, init, sp, "let binding", report);
                    }
                    let effective_ty = if ty == TypeId::UNKNOWN {
                        match checker.query(table, BorrowQuery::InferExprType(init)) { BorrowQueryResult::Type(t) => t, _ => None }.unwrap_or(ty)
                    } else {
                        ty
                    };
                    checker.check(
                        table,
                        BorrowCheckOp::CommitLet {
                            name,
                            mutable,
                            effective_ty,
                            init,
                            inf_enum,
                            inf_struct,
                            span: sp,
                        },
                        report,
                    );
                    record_let_mut_origins(table, name, init, checker);
                    if ty == TypeId::UNKNOWN {
                        if let Some(
                            ExprView::Var(src_sym) | ExprView::Borrow { target: src_sym, .. },
                        ) = table.pod.expr_node(init).map(|(v, _)| v)
                        {
                            checker.check(table, BorrowCheckOp::PropagateBorrowedAlias(src_sym, name), report);
                        }
                    }
                    match let_own {
                        CallArgOwnership::None => {}
                        CallArgOwnership::Move(src_sym) => {
                            if src_sym != name {
                                checker.check(table, BorrowCheckOp::CheckMoveSource { source: src_sym, span: sp }, report);
                                checker.check(table, BorrowCheckOp::CopySrcTypeHintsIfMissing(src_sym, name), report);
                            }
                        }
                        CallArgOwnership::MoveField(base_sym, fields) => {
                            checker.check(table, BorrowCheckOp::MarkFieldPathMoved { base: base_sym, fields: &fields, span: sp }, report);
                        }
                        CallArgOwnership::MoveIndex(idx_root) => {
                            emit_index_move_error(table, idx_root, sp, report);
                        }
                        CallArgOwnership::BorrowToOwned(src_sym) => {
                            emit_borrow_move_error(table, src_sym, None, sp, checker, report);
                        }
                        CallArgOwnership::BorrowExprToOwned => {
                            emit_borrow_type_mismatch(table, None, sp, report);
                        }
                    }
                }
                StmtView::Move { source, dest } => {
                    let origs = (match checker.query(table, BorrowQuery::MutOriginsOf(source)) { BorrowQueryResult::Origins(o) => o, _ => &[] }).to_vec();
                    checker.check(table, BorrowCheckOp::CheckMove { source: source, dest: dest, span: sp }, report);
                    checker.flow(FlowOp::SetMutOrigins(dest, origs));
                }
                StmtView::Assign { target, value } => {
                    checker.check(table, BorrowCheckOp::CheckVarAssignWritable { target: target, span: sp }, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_float_var_assign(table, checker, target, value, sp, report);
                    if let BorrowQueryResult::Type(Some(tty)) =
                        checker.query(table, BorrowQuery::LookupVarType(target))
                    {
                        check_raw_ptr_expr_assign(table, checker, tty, value, sp, "assignment", report);
                    }
                    check_mut_escape_store(table, target, value, sp, checker, report, false);
                    update_assign_mut_origins(table, target, value, checker);
                    check_owned_rvalue_move(table, value, Some(target), sp, checker, report);
                    checker.check(table, BorrowCheckOp::ClearVarMovedOnAssign(target), report);
                    checker.check(table, BorrowCheckOp::RefreshAssignBorrows { target: target, value: value }, report);
                }
                StmtView::FieldAssign { base, field, value } => {
                    checker.check(table, BorrowCheckOp::CheckFieldAssign { base: base, field: field, span: sp }, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_float_field_assign(table, checker, base, field, value, sp, report);
                    if let BorrowQueryResult::Type(Some(bty)) =
                        checker.query(table, BorrowQuery::LookupVarType(base))
                    {
                        let fty_opt = match bty.strip_ref().classify() {
                            TypeKind::Struct(sidx) => table
                                .structs
                                .get(sidx)
                                .and_then(|s| s.fields.iter().find(|f| f.name == field))
                                .map(|f| f.ty),
                            TypeKind::Union(uidx) => table
                                .cold
                                .union_def(uidx)
                                .and_then(|u| u.fields.iter().find(|f| f.name == field))
                                .map(|f| f.ty),
                            _ => None,
                        };
                        if let Some(fty) = fty_opt {
                            if let Some(act_ty) = infer_concrete_ty(table, checker, value) {
                                if matches!(bty.strip_ref().classify(), TypeKind::Union(_)) {
                                    check_float_pair_strict(table, fty, act_ty, sp, "field assignment", report);
                                }
                            }
                            check_raw_ptr_expr_assign(table, checker, fty, value, sp, "field assignment", report);
                        }
                    }
                    check_and_merge_direct_assign_origins(table, base, value, sp, checker, report);
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.check(table, BorrowCheckOp::ClearFieldMovedOnAssign { base: base, field: field }, report);
                    checker.check(table, BorrowCheckOp::RefreshFieldAssignBorrows { base: base, field: field, value: value }, report);
                }
                StmtView::PathFieldAssign { target_expr, value } => {
                    Self::check_lvalue_indices(
                        table,
                        view_masks,
                        target_expr,
                        in_loop,
                        checker,
                        report,
                    );
                    if let Some((ExprView::Deref(inner), _)) = table.pod.expr_node(target_expr) {
                        check_mut_receiver_path(
                            table,
                            view_masks,
                            inner,
                            "deref_assign",
                            sp,
                            in_loop,
                            Self::check_stmts,
                            checker,
                            report,
                            0,
                        );
                        if match checker.query(table, BorrowQuery::InferExprType(inner)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
                            t.borrow_kind() == Some(BorrowKind::Shared)
                        }) || match checker.query(table, BorrowQuery::ExprBorrowedKind(inner, 0)) { BorrowQueryResult::Borrow(b) => b, _ => None }
                            == Some(BorrowKind::Shared)
                        {
                            report.push_simple(
                                "E0596",
                                "Cannot assign through `&` shared reference".into(),
                                sp,
                            );
                        }
                    } else {
                        checker.check(table, BorrowCheckOp::CheckPathFieldAssign { target_expr: target_expr, span: sp }, report);
                    }
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_float_expr_assign(table, checker, target_expr, value, sp, report);
                    if let Some(tgt_ty) = infer_unsafe_ty(table, checker, target_expr) {
                        check_raw_ptr_expr_assign(table, checker, tgt_ty, value, sp, "assignment", report);
                    }
                    check_and_merge_path_assign_origins(table, target_expr, value, sp, checker, report);
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.check(table, BorrowCheckOp::ClearPathFieldMoved(target_expr), report);
                    checker.check(table, BorrowCheckOp::RefreshPathFieldAssignBorrows { target_expr: target_expr, value: value }, report);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.check(table, BorrowCheckOp::CheckIndexAssign { base: base, span: sp }, report);
                    check_expr_in(table, view_masks, index, in_loop, Self::check_stmts, checker, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_float_index_assign(table, checker, base, value, sp, report);
                    check_and_merge_direct_assign_origins(table, base, value, sp, checker, report);
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.check(table, BorrowCheckOp::RefreshIndexAssignBorrows { base: base, value: value }, report);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.check(table, BorrowCheckOp::CheckDerefAssign { target: target, span: sp }, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_float_var_assign(table, checker, target, value, sp, report);
                    check_mut_escape_store(table, target, value, sp, checker, report, true);
                    merge_deref_mut_origins(table, target, value, checker);
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let bstart = body_start as usize;
                    let blen = body_len as usize;
                    let snap_before = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
                    let mut pass1_report = SemaReport::default();
                    checker.flow(FlowOp::PushLoopFrames);
                    Self::check_while_body_once(
                        table,
                        view_masks,
                        cond,
                        bstart,
                        blen,
                        sp,
                        checker,
                        &mut pass1_report,
                    );
                    let (cont_snaps, brk_snaps) = match checker.flow(FlowOp::PopLoopFrames) { FlowResult::LoopFrames(f) => f, _ => unreachable!() };
                    let body_diverges = stmts_diverge(table, bstart, blen);
                    let body_end_snap = (!body_diverges).then(|| match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() });
                    let mut backedges = cont_snaps;
                    if let Some(ref end_s) = body_end_snap {
                        backedges.push(end_s.clone());
                    }
                    if matches!(checker.flow(FlowOp::SnapsAddNewMoves(&snap_before, &backedges)), FlowResult::Bool(true)) {
                        let snap_loop_head =
                            match checker.flow(FlowOp::MergeLoopBackedgeMoves(&snap_before, &backedges)) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
                        checker.flow(FlowOp::RestoreBranch(&snap_loop_head));
                        checker.flow(FlowOp::PushLoopFrames);
                        Self::check_while_body_once(
                            table,
                            view_masks,
                            cond,
                            bstart,
                            blen,
                            sp,
                            checker,
                            report,
                        );
                        let (_cont2, brk_snaps2) = match checker.flow(FlowOp::PopLoopFrames) { FlowResult::LoopFrames(f) => f, _ => unreachable!() };
                        let end_s2 = (!body_diverges).then(|| match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() });
                        let mut exit_snaps = vec![snap_loop_head];
                        exit_snaps.extend(brk_snaps2);
                        let exit_state =
                            match checker.flow(FlowOp::MergeLoopBackedgeMoves(&snap_before, &exit_snaps)) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
                        checker.flow(FlowOp::RestoreBranch(&exit_state));
                        if let Some(ref s2) = end_s2 {
                            checker.flow(FlowOp::MergeBorrowFromSnap(s2));
                        }
                    } else {
                        Self::merge_reports(report, pass1_report);
                        let mut exit_snaps = vec![snap_before.clone()];
                        exit_snaps.extend(brk_snaps);
                        let exit_state =
                            match checker.flow(FlowOp::MergeLoopBackedgeMoves(&snap_before, &exit_snaps)) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
                        checker.flow(FlowOp::RestoreBranch(&exit_state));
                        if let Some(ref s1) = body_end_snap {
                            checker.flow(FlowOp::MergeBorrowFromSnap(s1));
                        }
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    check_expr_in(table, view_masks, cond, in_loop, Self::check_stmts, checker, report);
                    let snap_before = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
                    checker.flow(FlowOp::EnterScope);
                    Self::check_stmts(
                        table,
                        view_masks,
                        then_start as usize,
                        then_len as usize,
                        in_loop,
                        checker,
                        report,
                    );
                    checker.flow(FlowOp::ExitScope);
                    let snap_then = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
                    checker.flow(FlowOp::RestoreBranch(&snap_before));
                    let snap_else = if else_len > 0 {
                        checker.flow(FlowOp::EnterScope);
                        Self::check_stmts(
                            table,
                            view_masks,
                            then_start as usize + then_len as usize,
                            else_len as usize,
                            in_loop,
                            checker,
                            report,
                        );
                        checker.flow(FlowOp::ExitScope);
                        match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() }
                    } else {
                        snap_before.clone()
                    };
                    let then_diverges = stmts_diverge(table, then_start as usize, then_len as usize);
                    let cond_always_true = else_len == 0
                        && matches!(
                            table.pod.expr_node(cond).map(|(v, _)| v),
                            Some(ExprView::BoolLit(true))
                        );
                    let else_diverges = else_len > 0
                        && stmts_diverge(
                            table,
                            then_start as usize + then_len as usize,
                            else_len as usize,
                        );
                    let mut live_snaps = Vec::with_capacity(2);
                    if !then_diverges {
                        live_snaps.push(snap_then);
                    }
                    if !cond_always_true && !else_diverges {
                        live_snaps.push(snap_else);
                    }
                    if !live_snaps.is_empty() {
                        checker.flow(FlowOp::MergeBranches(&live_snaps));
                    } else {
                        checker.flow(FlowOp::RestoreBranch(&snap_before));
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
                    } else {
                        checker.flow(FlowOp::RecordBreakSnap);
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
                    } else {
                        checker.flow(FlowOp::RecordContinueSnap);
                    }
                }
                StmtView::Return(value) => {
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    let ret_ty = CURRENT_FN_RET_TY.with(|c| c.get());
                    if let Some(val_ty) = infer_concrete_ty(table, checker, value) {
                        check_float_pair_strict(table, ret_ty, val_ty, sp, "return statement", report);
                    }
                    check_raw_ptr_expr_assign(table, checker, ret_ty, value, sp, "return statement", report);
                    check_mut_escape_return(table, value, sp, checker, report);
                    if let Some(idx_root) = extract_index_root(table, value) {
                        if match checker.query(table, BorrowQuery::InferExprType(value)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
                            !matches!(
                                t,
                                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                            ) && !is_type_copy(table, t)
                        }) {
                            emit_index_move_error(table, idx_root, sp, report);
                        }
                    }
                }
                StmtView::Print { value, .. } | StmtView::Expr(value) => {
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                }
                StmtView::RawDerefAssign { ptr_expr, value } => {
                    check_expr_in(table, view_masks, ptr_expr, in_loop, Self::check_stmts, checker, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_raw_deref_assign(table, checker, ptr_expr, value, sp, report);
                }
            }
            checker.flow(FlowOp::ReleaseExpiredNll(idx));
        }
    }

    fn check_lvalue_indices(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        mut target_expr: ExprId,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        for _ in 0..16 {
            let Some((view, _)) = table.pod.expr_node(target_expr) else {
                return;
            };
            match view {
                ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => target_expr = base,
                ExprView::SliceIndex { base, index } => {
                    check_expr_in(table, view_masks, index, in_loop, Self::check_stmts, checker, report);
                    target_expr = base;
                }
                ExprView::ArrayIndex { index, .. } => {
                    check_expr_in(table, view_masks, index, in_loop, Self::check_stmts, checker, report);
                    return;
                }
                _ => return,
            }
        }
    }

}
