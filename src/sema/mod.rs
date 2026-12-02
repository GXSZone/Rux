//! # DP3 `sema` — Causal Polonius NLL Split-Borrow, Typo Suggestion, and Exhaustive Pattern Engine
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax` and `mir`,
//! operating purely on immutable `&AstTable`).
//! Submodule DAG: `diagnostic` -> `type_info` -> `borrow_scope` -> `borrow` -> `ownership` -> `mod`.

pub mod borrow;
mod borrow_cast;
mod borrow_path;
mod borrow_scope;
pub mod diagnostic;
mod ownership;
pub mod pattern;
mod type_info;
pub mod view_mask;

#[cfg(test)]
#[path = "tests/tests.rs"]
mod tests;
#[cfg(test)]
#[path = "tests/tests_r3.rs"]
mod tests_r3;
#[cfg(test)]
#[path = "tests/tests_r7.rs"]
mod tests_r7;
#[cfg(test)]
#[path = "tests/tests_r10.rs"]
mod tests_r10;
#[cfg(test)]
#[path = "tests/tests_r16.rs"]
mod tests_r16;
#[cfg(test)]
#[path = "tests/m2b.rs"]
mod tests_m2b;

pub use diagnostic::{
    edit_distance, suggest_closest, CodeFix, DiagnosticLabel, DiagnosticRenderer, SemaDiagnostic,
    SemaReport,
};
pub use view_mask::populate_ast_view_masks;

use borrow::BorrowChecker;
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use ownership::{
    apply_call_arg_ownership, bind_match_arm_mut_origins, check_and_merge_direct_assign_origins,
    check_and_merge_path_assign_origins, check_mut_escape_return, check_mut_escape_store,
    check_owned_rvalue_move, consume_collection_value_arg, detect_iter_borrowed_collection,
    emit_borrow_move_error, emit_borrow_type_mismatch, emit_index_move_error, extract_field_path,
    extract_index_root, extract_store_root_sym, infer_init_types, is_builtin_callee,
    merge_deref_mut_origins, record_block_mut_origins, record_let_mut_origins, record_match_arm_mut_origins, scan_last_uses,
    should_move_var_for_let, stmts_diverge, update_assign_mut_origins, verify_call_target,
    CallArgOwnership,
};
use std::collections::HashMap;
use type_info::is_type_copy;
use view_mask::{compute_method_view_masks, verify_trait_impls, MethodViewSummary};

#[derive(Clone, Copy)]
struct ExprCheckCtx {
    assigned_to: Option<SymbolId>,
    allow_partial_base: bool,
    in_loop: bool,
}

fn ty_needs_agg_sret(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth >= 16 {
        return false;
    }
    if ty.borrow_kind() == Some(BorrowKind::Mutable) {
        return true;
    }
    if ty.strip_ref() == TypeId::STRING {
        return true;
    }
    match ty.classify() {
        TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) => true,
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .is_some_and(|e| e.max_payload_slots > 0),
        TypeKind::ArrayI32(n) => n > 1,
        TypeKind::Array(elem, n) => {
            n > 1
                || elem.borrow_kind() == Some(BorrowKind::Mutable)
                || ty_needs_agg_sret(table, elem, depth + 1)
        }
        _ => false,
    }
}

fn fn_needs_agg_sret_guard(table: &AstTable, func: &FunctionDef) -> bool {
    let fn_idx = table.functions.iter().position(|f| std::ptr::eq(f, func));
    let ret_mut = func.return_ty.borrow_kind() == Some(BorrowKind::Mutable)
        || fn_idx.and_then(|idx| table.ret_borrow(idx)) == Some(BorrowKind::Mutable);
    if ret_mut {
        return true;
    }
    if matches!(func.return_ty.strip_ref(), TypeId::STR | TypeId::BYTES) {
        return func.params.iter().any(|&(_, pty)| {
            (pty.borrow_kind() != Some(BorrowKind::Mutable)
                && matches!(pty.strip_ref(), TypeId::STRING | TypeId::STR | TypeId::BYTES))
                || matches!(
                    pty.classify(),
                    TypeKind::Struct(_)
                        | TypeKind::Enum(_)
                        | TypeKind::Vec(_)
                        | TypeKind::Map(_, _)
                        | TypeKind::Array(_, _)
                )
        });
    }
    ty_needs_agg_sret(table, func.return_ty, 0)
}

fn is_placeholder_enum_name(name: &str) -> bool {
    matches!(name, "Option" | "Result")
}

fn enum_family_name(name: &str) -> Option<&'static str> {
    if name == "Option" || name.starts_with("__Option_") {
        Some("Option")
    } else if name == "Result" || name.starts_with("__Result_") {
        Some("Result")
    } else {
        None
    }
}

fn placeholder_enum_payload_compatible(
    table: &AstTable,
    checker: &BorrowChecker,
    ph_eid: ExprId,
    concrete_eidx: usize,
) -> bool {
    if ph_eid == ExprId::NONE {
        return true;
    }
    let Some((
        ExprView::EnumInit {
            variant,
            list_start,
            payload_len,
            ..
        },
        _,
    )) = table.pod.expr_node(ph_eid)
    else {
        return true;
    };
    if payload_len != 1 {
        return true;
    }
    let arg0 = table.pod.expr_list(list_start, 1)[0];
    let Some(arg_ty) = checker.infer_expr_type(table, arg0) else {
        return true;
    };
    if matches!(arg_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
        return true;
    }
    let Some(edef) = table.enums.get(concrete_eidx) else {
        return true;
    };
    let vname = table.symbols.resolve(variant);
    if let Some(vdef) = edef
        .variants
        .iter()
        .find(|v| v.name == variant || table.symbols.resolve(v.name) == vname)
    {
        if let Some(&exp_pty) = vdef.payload_types.first() {
            if !matches!(exp_pty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                return exp_pty == arg_ty;
            }
        }
    }
    true
}

fn array_elem_types_compatible(
    table: &AstTable,
    checker: &BorrowChecker,
    expected: TypeId,
    actual: TypeId,
    exp_eid: ExprId,
    act_eid: ExprId,
) -> bool {
    if expected == actual
        || matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T)
        || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T)
    {
        return true;
    }
    if let (TypeKind::Array(ee, en), TypeKind::Array(ae, an)) =
        (expected.classify(), actual.classify())
    {
        if en != an {
            return false;
        }
        if let Some((ExprView::ArrayLit { list_start, list_len }, _)) = table.pod.expr_node(act_eid)
        {
            return table.pod.expr_list(list_start, list_len).iter().all(|&sub_eid| {
                let sub_ty = checker.infer_expr_type(table, sub_eid).unwrap_or(ae);
                array_elem_types_compatible(table, checker, ee, sub_ty, ExprId::NONE, sub_eid)
            });
        }
        return array_elem_types_compatible(table, checker, ee, ae, ExprId::NONE, ExprId::NONE);
    }
    if expected.is_explicit_ref() {
        let exp_stripped = match expected {
            TypeId::REF_I32 | TypeId::MUT_REF_I32 => TypeId::I32,
            _ => expected.strip_ref(),
        };
        let act_stripped = match actual {
            TypeId::REF_I32 | TypeId::MUT_REF_I32 => TypeId::I32,
            _ => actual.strip_ref(),
        };
        if act_stripped == exp_stripped
            || ((exp_stripped != expected || act_stripped != actual)
                && array_elem_types_compatible(
                    table,
                    checker,
                    exp_stripped,
                    act_stripped,
                    exp_eid,
                    act_eid,
                ))
        {
            if expected.borrow_kind() == Some(BorrowKind::Mutable)
                && checker.expr_borrowed_kind(table, act_eid, 0) == Some(BorrowKind::Shared)
            {
                return false;
            }
            return expected.borrow_kind().is_some()
                && (actual.is_explicit_ref()
                    || checker.expr_borrowed_kind(table, act_eid, 0).is_some());
        }
    }
    let view = table.pod.expr_node(act_eid).map(|(v, _)| v);
    if expected.is_integer()
        && actual.is_integer()
        && matches!(view, Some(ExprView::IntLit(_)))
    {
        return true;
    }
    if let (TypeKind::Enum(e1), TypeKind::Enum(e2)) = (expected.classify(), actual.classify()) {
        if let (Some(ed1), Some(ed2)) = (table.enums.get(e1), table.enums.get(e2)) {
            let n1 = table.symbols.resolve(ed1.name);
            let n2 = table.symbols.resolve(ed2.name);
            if let (Some(f1), Some(f2)) = (enum_family_name(n1), enum_family_name(n2)) {
                let p1 = is_placeholder_enum_name(n1);
                let p2 = is_placeholder_enum_name(n2);
                if f1 == f2 && (p1 || p2) {
                    if p1 && !p2 {
                        return placeholder_enum_payload_compatible(table, checker, exp_eid, e2);
                    }
                    if p2 && !p1 {
                        return placeholder_enum_payload_compatible(table, checker, act_eid, e1);
                    }
                    return true;
                }
            }
        }
    }
    false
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
            checker.enter_scope();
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
                        && (pty == TypeId::MUT_REF_I32
                            || matches!(pty.classify(), TypeKind::Vec(_))
                            || pty.strip_ref() == TypeId::STRING)
                };
                checker.register_param(psym, pty, p_borrow, is_mut_param, func.name_span);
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
        Self::check_expr_ctx(
            table,
            view_masks,
            cond,
            ExprCheckCtx {
                assigned_to: None,
                allow_partial_base: false,
                in_loop: false,
            },
            checker,
            report,
        );
        let iter_loan_bit = detect_iter_borrowed_collection(table, body_start, body_len)
            .map(|coll_sym| checker.acquire_scoped_iter_loan(table, coll_sym, sp, report));
        checker.enter_scope();
        Self::check_stmts(table, view_masks, body_start, body_len, true, checker, report);
        checker.exit_scope();
        if let Some(bit) = iter_loan_bit {
            checker.release_scoped_iter_loan(bit);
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
                    checker.begin_let_init(name);
                    Self::check_expr_ctx(
                        table,
                        view_masks,
                        init,
                        ExprCheckCtx {
                            assigned_to: Some(name),
                            allow_partial_base: false,
                            in_loop,
                        },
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
                                if let Some(item_ty) = checker.infer_expr_type(table, item) {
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
                    let effective_ty = if ty == TypeId::UNKNOWN {
                        checker.infer_expr_type(table, init).unwrap_or(ty)
                    } else {
                        ty
                    };
                    checker.declare_let(name, mutable, effective_ty, inf_enum, inf_struct, sp);
                    checker.commit_let_init(table, name, effective_ty, init, sp);
                    record_let_mut_origins(table, name, init, checker);
                    if ty == TypeId::UNKNOWN {
                        if let Some(
                            ExprView::Var(src_sym) | ExprView::Borrow { target: src_sym, .. },
                        ) = table.pod.expr_node(init).map(|(v, _)| v)
                        {
                            checker.propagate_borrowed_alias(src_sym, name);
                        }
                    }
                    match let_own {
                        CallArgOwnership::None => {}
                        CallArgOwnership::Move(src_sym) => {
                            if src_sym != name {
                                checker.check_move_source(table, src_sym, sp, report);
                                checker.copy_src_type_hints_if_missing(src_sym, name);
                            }
                        }
                        CallArgOwnership::MoveField(base_sym, fields) => {
                            checker.mark_field_path_moved(table, base_sym, &fields, sp, report);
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
                    let origs = checker.mut_origins_of(source).to_vec();
                    checker.check_move(table, source, dest, sp, report);
                    checker.set_mut_origins(dest, origs);
                }
                StmtView::Assign { target, value } => {
                    checker.check_var_assign_writable(table, target, sp, report);
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
                    check_mut_escape_store(table, target, value, sp, checker, report, false);
                    update_assign_mut_origins(table, target, value, checker);
                    check_owned_rvalue_move(table, value, Some(target), sp, checker, report);
                    checker.clear_var_moved_on_assign(target);
                    checker.refresh_assign_borrows(table, target, value);
                }
                StmtView::FieldAssign { base, field, value } => {
                    checker.check_field_assign(table, base, field, sp, report);
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
                    check_and_merge_direct_assign_origins(table, base, value, sp, checker, report);
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.clear_field_moved_on_assign(base, field);
                    checker.refresh_field_assign_borrows(table, base, field, value);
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
                        Self::check_mut_receiver_path(
                            table,
                            view_masks,
                            inner,
                            "deref_assign",
                            sp,
                            in_loop,
                            checker,
                            report,
                            0,
                        );
                        if checker.infer_expr_type(table, inner).is_some_and(|t| {
                            t.borrow_kind() == Some(BorrowKind::Shared)
                        }) || checker.expr_borrowed_kind(table, inner, 0)
                            == Some(BorrowKind::Shared)
                        {
                            report.push_simple(
                                "E0596",
                                "Cannot assign through `&` shared reference".into(),
                                sp,
                            );
                        }
                    } else {
                        checker.check_path_field_assign(table, target_expr, sp, report);
                    }
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
                    check_and_merge_path_assign_origins(table, target_expr, value, sp, checker, report);
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.clear_path_field_moved(table, target_expr);
                    checker.refresh_path_field_assign_borrows(table, target_expr, value);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.check_index_assign(table, base, sp, report);
                    Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
                    check_and_merge_direct_assign_origins(table, base, value, sp, checker, report);
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.refresh_index_assign_borrows(table, base, value);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.check_deref_assign(table, target, sp, report);
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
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
                    let snap_before = checker.snapshot_branch_state();
                    let mut pass1_report = SemaReport::default();
                    checker.push_loop_frames();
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
                    let (cont_snaps, brk_snaps) = checker.pop_loop_frames();
                    let body_diverges = stmts_diverge(table, bstart, blen);
                    let body_end_snap = (!body_diverges).then(|| checker.snapshot_branch_state());
                    let mut backedges = cont_snaps;
                    if let Some(ref end_s) = body_end_snap {
                        backedges.push(end_s.clone());
                    }
                    if BorrowChecker::snaps_add_new_moves(&snap_before, &backedges) {
                        let snap_loop_head =
                            BorrowChecker::merge_loop_backedge_moves(&snap_before, &backedges);
                        checker.restore_branch_state(&snap_loop_head);
                        checker.push_loop_frames();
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
                        let (_cont2, brk_snaps2) = checker.pop_loop_frames();
                        let end_s2 = (!body_diverges).then(|| checker.snapshot_branch_state());
                        let mut exit_snaps = vec![snap_loop_head];
                        exit_snaps.extend(brk_snaps2);
                        let exit_state =
                            BorrowChecker::merge_loop_backedge_moves(&snap_before, &exit_snaps);
                        checker.restore_branch_state(&exit_state);
                        if let Some(ref s2) = end_s2 {
                            checker.merge_borrow_from_snap(s2);
                        }
                    } else {
                        Self::merge_reports(report, pass1_report);
                        let mut exit_snaps = vec![snap_before.clone()];
                        exit_snaps.extend(brk_snaps);
                        let exit_state =
                            BorrowChecker::merge_loop_backedge_moves(&snap_before, &exit_snaps);
                        checker.restore_branch_state(&exit_state);
                        if let Some(ref s1) = body_end_snap {
                            checker.merge_borrow_from_snap(s1);
                        }
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    Self::check_expr_in(table, view_masks, cond, in_loop, checker, report);
                    let snap_before = checker.snapshot_branch_state();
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
                    let snap_then = checker.snapshot_branch_state();
                    checker.restore_branch_state(&snap_before);
                    let snap_else = if else_len > 0 {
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
                        checker.snapshot_branch_state()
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
                        checker.merge_branch_states(&live_snaps);
                    } else {
                        checker.restore_branch_state(&snap_before);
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
                        checker.record_break_snap();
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
                        checker.record_continue_snap();
                    }
                }
                StmtView::Return(value) => {
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
                    check_mut_escape_return(table, value, sp, checker, report);
                    if let Some(idx_root) = extract_index_root(table, value) {
                        if checker.infer_expr_type(table, value).is_some_and(|t| {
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
                    Self::check_expr_in(table, view_masks, value, in_loop, checker, report);
                }
            }
            checker.release_expired_nll(idx);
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
                    Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                    target_expr = base;
                }
                ExprView::ArrayIndex { index, .. } => {
                    Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                    return;
                }
                _ => return,
            }
        }
    }

    fn check_elem_borrow_path_indices_and_fields(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        loan_arg: ExprId,
        path_expr: ExprId,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        let mut cur = path_expr;
        let mut outer_fields: Vec<(ExprId, SymbolId, Span)> = Vec::new();
        for _ in 0..32 {
            let Some((view, sp)) = table.pod.expr_node(cur) else {
                break;
            };
            match view {
                ExprView::FieldAccess { base, field } => {
                    let covered_by_loan = matches!(
                        (
                            table.pod.expr_node(loan_arg).map(|(v, _)| v),
                            table.pod.expr_node(base).map(|(v, _)| v),
                        ),
                        (
                            Some(ExprView::BorrowField { base: b0, field: f0, .. }),
                            Some(ExprView::Var(b1)),
                        ) if b0 == b1 && f0 == field
                    );
                    if !covered_by_loan {
                        outer_fields.push((base, field, sp));
                    }
                    cur = base;
                }
                ExprView::SliceIndex { base, index } => {
                    Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                    cur = base;
                }
                ExprView::ArrayIndex { index, .. } => {
                    Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                    break;
                }
                ExprView::Deref(inner) => {
                    cur = inner;
                }
                _ => break,
            }
        }
        for (base_eid, field, sp) in outer_fields.into_iter().rev() {
            if let Some(base_ty) = checker.infer_expr_type(table, base_eid) {
                checker.verify_type_has_field(table, base_ty, None, field, sp, report);
            }
        }
    }

    #[inline]
    fn check_expr_in(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        expr_id: ExprId,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        Self::check_expr_ctx(
            table,
            view_masks,
            expr_id,
            ExprCheckCtx {
                assigned_to: None,
                allow_partial_base: false,
                in_loop,
            },
            checker,
            report,
        );
    }

    fn check_expr(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        expr_id: ExprId,
        assigned_to: Option<SymbolId>,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        Self::check_expr_ctx(
            table,
            view_masks,
            expr_id,
            ExprCheckCtx {
                assigned_to,
                allow_partial_base: false,
                in_loop: false,
            },
            checker,
            report,
        );
    }

    fn check_expr_ctx(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        expr_id: ExprId,
        ctx: ExprCheckCtx,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        if expr_id == ExprId::NONE {
            return;
        }
        let Some((expr, sp)) = table.pod.expr_node(expr_id) else {
            return;
        };
        let ExprCheckCtx {
            assigned_to,
            allow_partial_base,
            in_loop,
        } = ctx;
        match expr {
            ExprView::Var(sym) => {
                checker.check_var_read(table, sym, sp, report);
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                    checker.check_field_read(table, bsym, field, allow_partial_base, sp, report);
                } else {
                    Self::check_expr_ctx(
                        table,
                        view_masks,
                        base,
                        ExprCheckCtx {
                            assigned_to,
                            allow_partial_base: true,
                            in_loop,
                        },
                        checker,
                        report,
                    );
                    if let Some(base_ty) = checker.infer_expr_type(table, base) {
                        checker.verify_type_has_field(table, base_ty, None, field, sp, report);
                    }
                    if let Some((root_sym, fields)) = extract_field_path(table, expr_id) {
                        let _ = checker.check_nested_field_path_read(
                            table,
                            root_sym,
                            &fields,
                            allow_partial_base,
                            sp,
                            report,
                        );
                    }
                }
            }
            ExprView::ArrayIndex { base, index } => {
                checker.check_index_read(table, base, sp, report);
                Self::check_expr(table, view_masks, index, None, checker, report);
            }
            ExprView::SliceLen(inner) | ExprView::Cast { expr: inner, .. } => {
                Self::check_expr(table, view_masks, inner, None, checker, report);
            }
            ExprView::Try(inner) => {
                Self::check_expr(table, view_masks, inner, None, checker, report);
                checker.check_try_borrowed_non_copy(table, inner, sp, report);
            }
            ExprView::SubSlice { base, start, end } => {
                Self::check_expr(table, view_masks, base, None, checker, report);
                Self::check_expr(table, view_masks, start, None, checker, report);
                Self::check_expr(table, view_masks, end, None, checker, report);
            }
            ExprView::SliceIndex { base, index } => {
                Self::check_expr_ctx(
                    table,
                    view_masks,
                    base,
                    ExprCheckCtx {
                        assigned_to,
                        allow_partial_base,
                        in_loop,
                    },
                    checker,
                    report,
                );
                Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
            }
            ExprView::Borrow { kind, target } => {
                checker.acquire_var_loan(table, kind, target, assigned_to, sp, report);
            }
            ExprView::BorrowField { kind, base, field } => {
                checker.acquire_field_loan(table, kind, base, field, assigned_to, sp, report);
            }
            ExprView::Deref(t) => Self::check_expr_ctx(
                table,
                view_masks,
                t,
                ExprCheckCtx {
                    assigned_to,
                    allow_partial_base,
                    in_loop,
                },
                checker,
                report,
            ),
            ExprView::Binary { lhs, rhs, .. } => {
                Self::check_expr(table, view_masks, lhs, None, checker, report);
                Self::check_expr(table, view_masks, rhs, None, checker, report);
            }
            ExprView::StructInit {
                list_start,
                list_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, list_len) {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                    if let Some(idx_root) = extract_index_root(table, item) {
                        if checker.infer_expr_type(table, item).is_some_and(|t| {
                            !matches!(
                                t,
                                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                            ) && !is_type_copy(table, t)
                        }) {
                            emit_index_move_error(table, idx_root, sp, report);
                        }
                    }
                }
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let mut expected_elem: Option<(TypeId, ExprId)> = None;
                for &item in table.pod.expr_list(list_start, list_len) {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                    let item_view = table.pod.expr_node(item).map(|(v, _)| v);
                    if let Some(item_ty) = checker.infer_expr_type(table, item) {
                        if !matches!(item_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                            if let Some((exp, exp_eid)) = expected_elem {
                                if !array_elem_types_compatible(table, checker, exp, item_ty, exp_eid, item)
                                    && !array_elem_types_compatible(table, checker, item_ty, exp, item, exp_eid)
                                {
                                    report.push_simple(
                                        "E0308",
                                        format!(
                                            "Mismatched array element types: expected `{}`, found `{}`",
                                            type_info::describe_type(table, exp),
                                            type_info::describe_type(table, item_ty)
                                        ),
                                        sp,
                                    );
                                } else if let (TypeKind::Enum(e_exp), TypeKind::Enum(e_act)) =
                                    (exp.classify(), item_ty.classify())
                                {
                                    let exp_is_ph = table.enums.get(e_exp).is_some_and(|e| {
                                        is_placeholder_enum_name(table.symbols.resolve(e.name))
                                    });
                                    let act_is_ph = table.enums.get(e_act).is_some_and(|e| {
                                        is_placeholder_enum_name(table.symbols.resolve(e.name))
                                    });
                                    if exp_is_ph && !act_is_ph {
                                        expected_elem = Some((item_ty, item));
                                    }
                                }
                            } else if !matches!(item_view, Some(ExprView::IntLit(_))) {
                                expected_elem = Some((item_ty, item));
                            }
                        }
                        if !matches!(
                            item_ty,
                            TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                        ) && !is_type_copy(table, item_ty)
                        {
                            if let Some(idx_root) = extract_index_root(table, item) {
                                emit_index_move_error(table, idx_root, sp, report);
                            } else if let Some(ExprView::Var(sym)) = item_view {
                                if !checker.is_ref_var(sym) {
                                    checker.check_move_source(table, sym, sp, report);
                                }
                            } else if let Some(ExprView::FieldAccess { .. }) = item_view {
                                if let Some((base_sym, fields)) = extract_field_path(table, item) {
                                    checker.mark_field_path_moved(
                                        table, base_sym, &fields, sp, report,
                                    );
                                }
                            }
                        }
                    } else if let Some(idx_root) = extract_index_root(table, item) {
                        if checker.infer_expr_type(table, item).is_some_and(|t| {
                            !matches!(
                                t,
                                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                            ) && !is_type_copy(table, t)
                        }) {
                            emit_index_move_error(table, idx_root, sp, report);
                        }
                    }
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                verify_call_target(table, callee, sp, report);
                let call_args = table.pod.expr_list(list_start, arg_count);
                let cname = table.symbols.resolve(callee);
                let builtin = is_builtin_callee(cname);
                if !builtin && call_args.len() > 16 {
                    report.push_simple(
                        "E0401",
                        format!(
                            "Call to `{}` passes {} arguments; maximum supported is 16",
                            cname,
                            call_args.len()
                        ),
                        sp,
                    );
                } else if !builtin
                    && call_args.len() == 16
                    && table
                        .functions
                        .iter()
                        .find(|f| f.name == callee)
                        .is_some_and(|f| fn_needs_agg_sret_guard(table, f))
                {
                    report.push_simple(
                        "E0401",
                        format!(
                            "Call to `{}` passes {} arguments to a function requiring an implicit aggregate return slot; maximum supported is 15",
                            cname,
                            call_args.len()
                        ),
                        sp,
                    );
                }
                if cname == "__elem_borrow" {
                    if call_args.len() == 2 {
                        Self::check_elem_borrow_path_indices_and_fields(
                            table,
                            view_masks,
                            call_args[0],
                            call_args[1],
                            in_loop,
                            checker,
                            report,
                        );
                        Self::check_expr(
                            table,
                            view_masks,
                            call_args[0],
                            assigned_to,
                            checker,
                            report,
                        );
                        return;
                    }
                    if call_args.len() == 1 {
                        Self::check_expr(table, view_masks, call_args[0], None, checker, report);
                        return;
                    }
                }
                if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val")
                    && call_args.len() >= 2
                {
                    Self::check_expr(
                        table,
                        view_masks,
                        call_args[0],
                        assigned_to,
                        checker,
                        report,
                    );
                    Self::check_expr(table, view_masks, call_args[1], None, checker, report);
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
                        | "String::push_str"
                        | "String::push_byte"
                        | "String::push"
                        | "String::clear"
                ) || (matches!(
                    cname,
                    "Self::push_str"
                        | "Self::push"
                        | "Self::pop"
                        | "Self::clear"
                        | "Self::insert"
                        | "Self::remove"
                ) && !table.functions.iter().any(|f| f.name == callee))
                {
                    if let Some(&first_arg) = call_args.first() {
                        for &item in &call_args[1..] {
                            Self::check_expr(table, view_masks, item, None, checker, report);
                        }
                        let recv_ty = checker.infer_expr_type(table, first_arg);
                        let store_root = extract_store_root_sym(table, first_arg);
                        if cname == "Vec::push" && call_args.len() >= 2 {
                            let elem_ty = recv_ty.and_then(|t| match t.classify() {
                                TypeKind::Vec(e) => Some(e),
                                _ => None,
                            });
                            check_and_merge_path_assign_origins(
                                table, first_arg, call_args[1], sp, checker, report,
                            );
                            consume_collection_value_arg(
                                table,
                                callee,
                                store_root,
                                elem_ty,
                                call_args[1],
                                sp,
                                checker,
                                report,
                            );
                        } else if cname == "HashMap::insert" && call_args.len() >= 3 {
                            let (k_ty, v_ty) = match recv_ty.map(|t| t.classify()) {
                                Some(TypeKind::Map(k, v)) => (Some(k), Some(v)),
                                _ => (None, None),
                            };
                            check_and_merge_path_assign_origins(
                                table, first_arg, call_args[1], sp, checker, report,
                            );
                            check_and_merge_path_assign_origins(
                                table, first_arg, call_args[2], sp, checker, report,
                            );
                            consume_collection_value_arg(
                                table,
                                callee,
                                store_root,
                                k_ty,
                                call_args[1],
                                sp,
                                checker,
                                report,
                            );
                            consume_collection_value_arg(
                                table,
                                callee,
                                store_root,
                                v_ty,
                                call_args[2],
                                sp,
                                checker,
                                report,
                            );
                        }
                        Self::check_mut_receiver_path(
                            table,
                            view_masks,
                            first_arg,
                            cname,
                            sp,
                            in_loop,
                            checker,
                            report,
                            0,
                        );
                        return;
                    }
                }
                if let (Some(&summary), Some(&first_arg)) = (view_masks.get(&callee), call_args.first())
                {
                    if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                        for (off, &item) in call_args[1..].iter().enumerate() {
                            Self::check_expr(table, view_masks, item, None, checker, report);
                            apply_call_arg_ownership(
                                table,
                                callee,
                                off + 1,
                                item,
                                sp,
                                checker,
                                report,
                            );
                        }
                        if summary.receiver_borrow.is_some() {
                            checker.check_method_view_call(
                                table, callee, base_sym, summary, sp, report,
                            );
                        } else {
                            Self::check_expr(table, view_masks, first_arg, None, checker, report);
                            apply_call_arg_ownership(
                                table,
                                callee,
                                0,
                                first_arg,
                                sp,
                                checker,
                                report,
                            );
                        }
                        return;
                    } else if summary.receiver_borrow == Some(BorrowKind::Mutable) {
                        for (off, &item) in call_args[1..].iter().enumerate() {
                            Self::check_expr(table, view_masks, item, None, checker, report);
                            apply_call_arg_ownership(
                                table,
                                callee,
                                off + 1,
                                item,
                                sp,
                                checker,
                                report,
                            );
                        }
                        Self::check_mut_receiver_path(
                            table,
                            view_masks,
                            first_arg,
                            cname,
                            sp,
                            in_loop,
                            checker,
                            report,
                            0,
                        );
                        return;
                    }
                }
                for (arg_idx, &item) in call_args.iter().enumerate() {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                    if !builtin {
                        apply_call_arg_ownership(
                            table,
                            callee,
                            arg_idx,
                            item,
                            sp,
                            checker,
                            report,
                        );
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
                    if let Some(idx_root) = extract_index_root(table, item) {
                        if checker.infer_expr_type(table, item).is_some_and(|t| {
                            !matches!(
                                t,
                                TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                            ) && !is_type_copy(table, t)
                        }) {
                            emit_index_move_error(table, idx_root, sp, report);
                        }
                    }
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                checker.enter_scope();
                Self::check_stmts(
                    table,
                    view_masks,
                    stmt_start as usize,
                    stmt_len as usize,
                    in_loop,
                    checker,
                    report,
                );
                if tail != ExprId::NONE {
                    Self::check_expr_ctx(
                        table,
                        view_masks,
                        tail,
                        ExprCheckCtx {
                            assigned_to,
                            allow_partial_base,
                            in_loop,
                        },
                        checker,
                        report,
                    );
                }
                record_block_mut_origins(table, expr_id, tail, checker);
                checker.exit_scope();
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                Self::check_expr_in(table, view_masks, scrutinee, in_loop, checker, report);
                let arms = table.pod.match_arms(arm_start, arm_count);
                let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
                let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
                let scrut_ty = checker.infer_expr_type(table, scrutinee);
                checker.check_match(table, scrutinee, scrut_ty, arms, sp, report);
                let payload_info = checker.infer_match_payload_info(table, scrutinee);
                let scrut_is_ref = checker.expr_is_borrowed_place_impl(table, scrutinee);
                let scrut_is_deref = matches!(
                    table.pod.expr_node(scrutinee).map(|(v, _)| v),
                    Some(ExprView::Deref(_))
                );
                let scrut_borrowed = scrut_is_ref || matches!(payload_info, Some((_, true)));
                let scrut_owned_var = match table.pod.expr_node(scrutinee).map(|(v, _)| v) {
                    Some(ExprView::Var(s)) if !checker.is_ref_var(s) && !scrut_borrowed => Some(s),
                    _ => None,
                };
                let scrut_owned_field = if scrut_owned_var.is_none() && !scrut_borrowed {
                    extract_field_path(table, scrutinee)
                        .filter(|(root, _)| !checker.is_ref_var(*root))
                } else {
                    None
                };
                let is_tag_probe_match = arms.iter().all(|a| {
                    matches!(
                        table.pod.expr_node(a.body).map(|(v, _)| v),
                        Some(ExprView::IntLit(_) | ExprView::BoolLit(_))
                    )
                });
                checker.clear_expr_mut_origins(expr_id);
                let snap_before = checker.snapshot_branch_state();
                let mut arm_snaps = Vec::with_capacity(arms.len());
                for (arm_idx, arm) in arms.iter().enumerate() {
                    let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                    let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                    checker.restore_branch_state(&snap_before);
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    let arm_has_ref_mut = (0..bind_cnt).any(|bi| {
                        arm.bindings[bi] != SymbolId::NONE
                            && (ref_mask & (1u8 << bi)) != 0
                            && (mut_mask & (1u8 << bi)) != 0
                    });
                    if arm_has_ref_mut {
                        checker.check_pattern_ref_mut_scrutinee(
                            table,
                            scrutinee,
                            payload_info,
                            arm.span,
                            report,
                        );
                    }
                    checker.enter_scope();
                    let non_copy_flags = checker.bind_pattern_arm(
                        table,
                        arm,
                        mut_mask,
                        ref_mask,
                        scrut_ty,
                        payload_info,
                        scrut_is_ref,
                    );
                    bind_match_arm_mut_origins(table, scrutinee, arm, mut_mask, ref_mask, checker);
                    if scrut_is_deref && scrut_is_ref && !is_tag_probe_match {
                        for bi in 0..bind_cnt {
                            let bsym = arm.bindings[bi];
                            if bsym != SymbolId::NONE
                                && (ref_mask & (1u8 << bi)) == 0
                                && (mut_mask & (1u8 << bi)) == 0
                                && checker
                                    .lookup_var_type(bsym)
                                    .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t))
                            {
                                report.push_rich(
                                    "E0507",
                                    "Cannot move out of borrowed value in `match`".to_string(),
                                    arm.span,
                                    Vec::new(),
                                    Some("borrowed pattern contains non-Copy payload; use `ref` or avoid dereferencing".to_string()),
                                    None,
                                );
                            }
                        }
                    }
                    Self::check_expr_in(table, view_masks, arm.body, in_loop, checker, report);
                    let arm_moved_payload = !is_tag_probe_match
                        && (scrut_owned_var.is_some() || scrut_owned_field.is_some())
                            && (0..(arm.binding_count as usize).min(arm.bindings.len())).any(
                                |bi| {
                                    let bsym = arm.bindings[bi];
                                    let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                                    bsym != SymbolId::NONE
                                        && !is_ref_bind
                                        && !checker.is_ref_var(bsym)
                                        && (non_copy_flags[bi]
                                            || checker.var_was_moved_in_scope(bsym))
                                },
                            );
                    record_match_arm_mut_origins(table, expr_id, arm.body, checker);
                    checker.exit_scope();
                    if arm_moved_payload {
                        if let Some(ssym) = scrut_owned_var {
                            checker.mark_var_moved(table, ssym, sp, report);
                        } else if let Some((root_sym, ref fields)) = scrut_owned_field {
                            checker.mark_field_path_moved(table, root_sym, fields, sp, report);
                        }
                    }
                    arm_snaps.push(checker.snapshot_branch_state());
                }
                if !arm_snaps.is_empty() {
                    checker.merge_branch_states(&arm_snaps);
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                Self::check_expr_in(table, view_masks, cond, in_loop, checker, report);
                let snap_before = checker.snapshot_branch_state();
                Self::check_expr_in(table, view_masks, then_expr, in_loop, checker, report);
                let snap_then = checker.snapshot_branch_state();
                checker.restore_branch_state(&snap_before);
                let snap_else = if has_else {
                    Self::check_expr_in(table, view_masks, else_expr, in_loop, checker, report);
                    checker.snapshot_branch_state()
                } else {
                    snap_before
                };
                checker.merge_branch_states(&[snap_then, snap_else]);
            }
            _ => {}
        }
    }

    fn check_mut_receiver_path(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        expr_id: ExprId,
        cname: &str,
        sp: Span,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
        depth: usize,
    ) {
        if expr_id == ExprId::NONE || depth >= 16 {
            return;
        }
        if let Some((base_sym, fields)) = extract_field_path(table, expr_id) {
            checker.check_vec_mutate_field(table, cname, base_sym, &fields, sp, report);
            return;
        }
        if matches!(
            table.pod.expr_node(expr_id).map(|(v, _)| v),
            Some(ExprView::FieldAccess { .. })
        ) {
            match checker.expr_field_chain_borrow_kind(table, expr_id) {
                Some(BorrowKind::Shared) => {
                    report.push_simple(
                        "E0596",
                        format!(
                            "Cannot borrow field path as mutable for `{}` behind `&` shared reference",
                            cname
                        ),
                        sp,
                    );
                    return;
                }
                Some(BorrowKind::Mutable) => {
                    let mut root = expr_id;
                    for _ in 0..32 {
                        match table.pod.expr_node(root).map(|(v, _)| v) {
                            Some(ExprView::FieldAccess { base, .. } | ExprView::Deref(base)) => {
                                root = base;
                            }
                            _ => break,
                        }
                    }
                    if let Some((ExprView::ArrayIndex { base, index }, _)) =
                        table.pod.expr_node(root)
                    {
                        Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                        let _ = checker.check_not_moved_whole(
                            table,
                            base,
                            sp,
                            "cannot mutate through moved container",
                            report,
                        );
                    }
                    return;
                }
                None => {}
            }
        }
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::Var(base_sym) => {
                checker.check_vec_mutate(table, cname, base_sym, sp, report);
            }
            ExprView::Deref(inner) | ExprView::FieldAccess { base: inner, .. } => {
                Self::check_mut_receiver_path(
                    table,
                    view_masks,
                    inner,
                    cname,
                    sp,
                    in_loop,
                    checker,
                    report,
                    depth + 1,
                );
            }
            ExprView::ArrayIndex { base, index } => {
                Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                if checker.array_elem_ref_kind(base) == Some(BorrowKind::Shared) {
                    let bname = table.symbols.resolve(base);
                    let msg = format!(
                        "Cannot borrow indexed element of `{}` as mutable for `{}` behind `&` shared reference",
                        bname, cname
                    );
                    checker.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        bname,
                        sp,
                        msg,
                        "cannot mutate behind shared reference",
                    );
                } else {
                    checker.check_vec_mutate(table, cname, base, sp, report);
                }
            }
            ExprView::SliceIndex { base, index } => {
                Self::check_expr_in(table, view_masks, index, in_loop, checker, report);
                let base_is_branch = matches!(
                    table.pod.expr_node(base).map(|(v, _)| v),
                    Some(ExprView::If { .. } | ExprView::Match { .. })
                );
                if !base_is_branch
                    && (checker.infer_expr_type(table, base).is_some_and(|t| {
                        t.borrow_kind() == Some(BorrowKind::Shared)
                            || matches!(t.classify(), TypeKind::Vec(e) | TypeKind::Array(e, _) if e.borrow_kind() == Some(BorrowKind::Shared))
                    }) || checker.expr_borrowed_kind(table, expr_id, 0) == Some(BorrowKind::Shared))
                {
                    report.push_simple(
                        "E0596",
                        format!(
                            "Cannot borrow indexed element as mutable for `{}` behind `&` shared reference",
                            cname
                        ),
                        sp,
                    );
                    return;
                }
                Self::check_mut_receiver_path(
                    table,
                    view_masks,
                    base,
                    cname,
                    sp,
                    in_loop,
                    checker,
                    report,
                    depth + 1,
                );
            }
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target,
            } => {
                let tname = table.symbols.resolve(target);
                let msg = format!(
                    "Cannot borrow `{}` as mutable for `{}` behind `&` shared reference",
                    tname, cname
                );
                checker.report_immutable_error(
                    report,
                    "E0596",
                    target,
                    tname,
                    sp,
                    msg,
                    "cannot mutate behind shared reference",
                );
            }
            ExprView::Borrow {
                kind: BorrowKind::Mutable,
                target,
            } => {
                checker.check_vec_mutate(table, cname, target, sp, report);
            }
            ExprView::BorrowField {
                kind: BorrowKind::Shared,
                base,
                ..
            } => {
                let bname = table.symbols.resolve(base);
                let msg = format!(
                    "Cannot borrow `{}` as mutable for `{}` behind `&` shared reference",
                    bname, cname
                );
                checker.report_immutable_error(
                    report,
                    "E0596",
                    base,
                    bname,
                    sp,
                    msg,
                    "cannot mutate behind shared reference",
                );
            }
            ExprView::BorrowField {
                kind: BorrowKind::Mutable,
                base,
                field,
            } => {
                checker.check_vec_mutate_field(table, cname, base, &[field], sp, report);
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let sub_name = table.symbols.resolve(callee);
                if sub_name == "__elem_borrow" {
                    let args = table.pod.expr_list(list_start, arg_count);
                    if let Some(&arg0) = args.first() {
                        match table.pod.expr_node(arg0).map(|(v, _)| v) {
                            Some(ExprView::Borrow {
                                kind: BorrowKind::Shared,
                                target,
                            })
                            | Some(ExprView::BorrowField {
                                kind: BorrowKind::Shared,
                                base: target,
                                ..
                            }) => {
                                let tname = table.symbols.resolve(target);
                                let msg = format!(
                                    "Cannot borrow `{}` as mutable for `{}` behind `&` shared reference",
                                    tname, cname
                                );
                                checker.report_immutable_error(
                                    report,
                                    "E0596",
                                    target,
                                    tname,
                                    sp,
                                    msg,
                                    "cannot mutate behind shared reference",
                                );
                            }
                            _ => {}
                        }
                    }
                    if let Some(&last_arg) = args.last() {
                        Self::check_mut_receiver_path(
                            table,
                            view_masks,
                            last_arg,
                            cname,
                            sp,
                            in_loop,
                            checker,
                            report,
                            depth + 1,
                        );
                    }
                    return;
                }
                if sub_name == "HashMap::index" {
                    report.push_simple(
                        "E0596",
                        format!("Cannot borrow indexed `HashMap` entry as mutable for `{}`", cname),
                        sp,
                    );
                } else if matches!(
                    sub_name,
                    "HashMap::get"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "String::as_str"
                        | "String::as_bytes"
                ) || table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| table.ret_borrow(idx))
                    == Some(BorrowKind::Shared)
                {
                    report.push_simple(
                        "E0596",
                        format!(
                            "Cannot borrow return value of `{}` as mutable for `{}` behind `&` shared reference",
                            sub_name, cname
                        ),
                        sp,
                    );
                }
                Self::check_expr_in(table, view_masks, expr_id, in_loop, checker, report);
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                Self::check_expr_in(table, view_masks, cond, in_loop, checker, report);
                let snap_before = checker.snapshot_branch_state();
                Self::check_mut_receiver_path(
                    table,
                    view_masks,
                    then_expr,
                    cname,
                    sp,
                    in_loop,
                    checker,
                    report,
                    depth + 1,
                );
                let snap_then = checker.snapshot_branch_state();
                checker.restore_branch_state(&snap_before);
                let snap_else = if has_else && else_expr != ExprId::NONE {
                    Self::check_mut_receiver_path(
                        table,
                        view_masks,
                        else_expr,
                        cname,
                        sp,
                        in_loop,
                        checker,
                        report,
                        depth + 1,
                    );
                    checker.snapshot_branch_state()
                } else {
                    snap_before
                };
                checker.merge_branch_states(&[snap_then, snap_else]);
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                Self::check_expr_in(table, view_masks, scrutinee, in_loop, checker, report);
                let arms = table.pod.match_arms(arm_start, arm_count);
                let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
                let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
                let scrut_ty = checker.infer_expr_type(table, scrutinee);
                checker.check_match(table, scrutinee, scrut_ty, arms, sp, report);
                let payload_info = checker.infer_match_payload_info(table, scrutinee);
                let scrut_is_ref = checker.expr_is_borrowed_place_impl(table, scrutinee);
                let snap_before = checker.snapshot_branch_state();
                let mut arm_snaps = Vec::with_capacity(arms.len());
                for (arm_idx, arm) in arms.iter().enumerate() {
                    let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                    let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                    checker.restore_branch_state(&snap_before);
                    checker.enter_scope();
                    let _ = checker.bind_pattern_arm(
                        table,
                        arm,
                        mut_mask,
                        ref_mask,
                        scrut_ty,
                        payload_info,
                        scrut_is_ref,
                    );
                    Self::check_mut_receiver_path(
                        table,
                        view_masks,
                        arm.body,
                        cname,
                        sp,
                        in_loop,
                        checker,
                        report,
                        depth + 1,
                    );
                    checker.exit_scope();
                    arm_snaps.push(checker.snapshot_branch_state());
                }
                if !arm_snaps.is_empty() {
                    checker.merge_branch_states(&arm_snaps);
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                checker.enter_scope();
                Self::check_stmts(
                    table,
                    view_masks,
                    stmt_start as usize,
                    stmt_len as usize,
                    in_loop,
                    checker,
                    report,
                );
                if tail != ExprId::NONE {
                    Self::check_mut_receiver_path(
                        table,
                        view_masks,
                        tail,
                        cname,
                        sp,
                        in_loop,
                        checker,
                        report,
                        depth + 1,
                    );
                }
                checker.exit_scope();
            }
            _ => {
                Self::check_expr_in(table, view_masks, expr_id, in_loop, checker, report);
            }
        }
    }
}
