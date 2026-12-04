//! # DP3 `sema` — Causal Polonius NLL Split-Borrow, Typo Suggestion, Trait Solver, and Exhaustive Pattern Engine
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax` and `mir`,
//! operating purely on immutable `&AstTable`).
//! Submodule DAG: `diagnostic -> trait_sys -> types -> {borrow, view_mask} -> ownership -> call_check -> expr_check -> mod`.

pub mod borrow;
mod call_check;
pub mod crate_resolve;
pub mod diag;
pub use diag as diagnostic;
pub use diag::json_diag;
mod expr_check;
mod extern_check;
mod ownership;
use ownership::async_check;
pub mod trait_sys;
mod types;
pub use types::pattern;
pub mod view_mask;

#[cfg(test)]
mod tests;

pub use diag::{
    edit_distance, run_lints, suggest_closest, CodeFix, DiagSeverity, DiagnosticLabel,
    DiagnosticRenderer, LintConfig, LintLevel, SemaDiagnostic, SemaReport,
};
pub use diag::json_diag::{
    format_json_artifact_notice, format_json_diagnostic, format_json_message,
    format_json_syntax_diagnostic,
};
pub use view_mask::{
    populate_ast_view_masks, populate_signature_view_mask, signature_has_view_mask_overflow,
    VIEW_MASK_OVERFLOW_BIT,
};

use borrow::{BorrowCheckOp, BorrowCheckResult, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp, FlowResult};
use crate::core::pod_ast::{AstTable, ExprView, FunctionSignature, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use expr_check::{check_expr_ctx, check_expr_in, check_mut_receiver_path, ExprCheckCtx};
use ownership::{
    apply_let_ownership, check_mut_origins, check_owned_rvalue_move, check_rvalue_index_move,
    detect_iter_borrowed_collection, infer_init_types, scan_last_uses, stmts_diverge, MutOriginOp,
};
use types::{
    array_elem_types_compatible, check_let_else_meta, check_type_op, describe_type, is_type_copy,
    resolve_tuple_field_ty, set_ext_unsafe_hashes, validate_repr_and_unions, SemaBorrowEnv,
    TypeCheckOp,
};
use view_mask::{verify_trait_impls, ViewMaskIndex};

thread_local! {
    static CURRENT_FN_RET_TY: Cell<TypeId> = const { Cell::new(TypeId::UNKNOWN) };
}

/// Configuration options passed to [`SemaAnalyzer`] entrypoints.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SemaOptions {
    pub lint_config: LintConfig,
}

impl SemaOptions {
    /// Creates default semantic analysis options (`LintConfig::default()`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the active [`LintConfig`] and returns `self` for chaining.
    #[inline]
    pub fn with_lint_config(mut self, lint_config: LintConfig) -> Self {
        self.lint_config = lint_config;
        self
    }

    /// Returns a shared reference to the configured [`LintConfig`].
    #[inline]
    pub fn lint_config(&self) -> &LintConfig {
        &self.lint_config
    }
}

pub struct SemaAnalyzer;

impl SemaAnalyzer {
    /// Runs causal Polonius NLL split-field borrow verification, typo checks, `unsafe` boundary checks, and `match` exhaustiveness analysis.
    pub fn analyze(table: &AstTable) -> SemaReport {
        Self::analyze_core(table, &[], &SemaOptions::default(), false)
    }

    /// Runs semantic analysis with explicit [`SemaOptions`] (e.g. CLI lint flags and `--cap-lints`).
    pub fn analyze_with_options(table: &AstTable, options: &SemaOptions) -> SemaReport {
        Self::analyze_core(table, &[], options, true)
    }

    /// Runs semantic analysis together with cross-crate SVH, visibility, coherence, and signature checks.
    pub fn analyze_with_extern_crates(
        table: &AstTable,
        blobs: &[crate::core::rmeta::CrateMetadataBlob],
    ) -> SemaReport {
        let mut report = Self::analyze(table);
        let cross = crate_resolve::analyze_cross_crate(table, blobs);
        Self::merge_reports(&mut report, cross);
        diag::enrich_report_diagnostics(table, &mut report);
        report
    }

    /// Runs cross-crate semantic analysis with explicit [`SemaOptions`].
    pub fn analyze_with_extern_crates_options(
        table: &AstTable,
        blobs: &[crate::core::rmeta::CrateMetadataBlob],
        options: &SemaOptions,
    ) -> SemaReport {
        let mut report = Self::analyze_with_options(table, options);
        let cross = crate_resolve::analyze_cross_crate(table, blobs);
        Self::merge_reports(&mut report, cross);
        diag::enrich_report_diagnostics(table, &mut report);
        report
    }

    /// Runs semantic analysis with external module function signatures (enforcing cross-module `FN_FLAG_UNSAFE` boundaries).
    pub fn analyze_with_external_sigs(table: &AstTable, ext_sigs: &[FunctionSignature]) -> SemaReport {
        Self::analyze_core(table, ext_sigs, &SemaOptions::default(), false)
    }

    /// Runs semantic analysis with external signatures and explicit [`SemaOptions`].
    pub fn analyze_with_external_sigs_options(
        table: &AstTable,
        ext_sigs: &[FunctionSignature],
        options: &SemaOptions,
    ) -> SemaReport {
        Self::analyze_core(table, ext_sigs, options, true)
    }

    fn analyze_core(
        table: &AstTable,
        ext_sigs: &[FunctionSignature],
        options: &SemaOptions,
        run_lint_pass: bool,
    ) -> SemaReport {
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
        extern_check::validate_extern_and_ffi(table, &mut report);
        report.diagnostics.extend(verify_trait_impls(table));
        let view_masks = ViewMaskIndex::from_table_and_external_sigs(table, ext_sigs);

        for (fn_idx, func) in table.functions.iter().enumerate() {
            if func.is_generic {
                continue;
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
            let async_ctx = async_check::resolve_async_fn_context(table, fn_idx, func.name);
            async_check::seed_async_fn_bindings(table, &async_ctx, fn_idx, &mut checker);
            let prev_async_ctx = async_check::replace_async_fn_ctx(async_ctx);
            let prev_ret_ty = CURRENT_FN_RET_TY.with(|c| c.replace(func.return_ty));
            let fn_is_unsafe = table.cold.fn_attrs(fn_idx).is_unsafe;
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
            let _ = async_check::replace_async_fn_ctx(prev_async_ctx);
            checker.flow(FlowOp::ExitScope);
        }
        let _ = set_ext_unsafe_hashes(prev_ext);
        if run_lint_pass {
            diag::run_lints(table, options.lint_config(), &mut report);
        }
        diag::enrich_report_diagnostics(table, &mut report);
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
        view_masks: &ViewMaskIndex,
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
        view_masks: &ViewMaskIndex,
        start: usize,
        len: usize,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        let prev_stmt_idx = async_check::replace_cur_stmt_idx(start);
        for idx in start..(start + len) {
            let Some((stmt, sp)) = table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            let _ = async_check::replace_cur_stmt_idx(idx);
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
                                                describe_type(table, decl_elem),
                                                describe_type(table, item_ty)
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
                        check_type_op(
                            table,
                            checker,
                            TypeCheckOp::FloatPairExpr {
                                expected: ty,
                                actual_expr: init,
                                span: sp,
                                context: "let binding",
                            },
                            report,
                        );
                        check_type_op(
                            table,
                            checker,
                            TypeCheckOp::RawPtrExprAssign {
                                expected: ty,
                                value: init,
                                span: sp,
                                context: "let binding",
                            },
                            report,
                        );
                        check_type_op(
                            table,
                            checker,
                            TypeCheckOp::FnPtrOrTupleAssign {
                                expected: ty,
                                value: init,
                                span: sp,
                                context: "let binding",
                            },
                            report,
                        );
                        borrow::fn_mut::check_callable_trait_assign_compat(
                            table,
                            checker,
                            ty,
                            init,
                            sp,
                            "let binding",
                            report,
                        );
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
                    check_mut_origins(
                        table,
                        MutOriginOp::RecordLet { name, init },
                        checker,
                        report,
                    );
                    if ty == TypeId::UNKNOWN {
                        if let Some(
                            ExprView::Var(src_sym) | ExprView::Borrow { target: src_sym, .. },
                        ) = table.pod.expr_node(init).map(|(v, _)| v)
                        {
                            checker.check(table, BorrowCheckOp::PropagateBorrowedAlias(src_sym, name), report);
                        }
                    }
                    apply_let_ownership(table, ty, init, name, sp, checker, report);
                }
                StmtView::Move { source, dest } => {
                    let origs = (match checker.query(table, BorrowQuery::MutOriginsOf(source)) { BorrowQueryResult::Origins(o) => o, _ => &[] }).to_vec();
                    checker.check(table, BorrowCheckOp::CheckMove { source: source, dest: dest, span: sp }, report);
                    checker.flow(FlowOp::SetMutOrigins(dest, origs));
                }
                StmtView::Assign { target, value } => {
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    if extern_check::check_extern_static_assign(table, target, value, sp, checker, report) {
                        continue;
                    }
                    checker.check(table, BorrowCheckOp::CheckVarAssignWritable { target: target, span: sp }, report);
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FloatVarAssign {
                            target,
                            value,
                            span: sp,
                        },
                        report,
                    );
                    if let BorrowQueryResult::Type(Some(tty)) =
                        checker.query(table, BorrowQuery::LookupVarType(target))
                    {
                        check_type_op(
                            table,
                            checker,
                            TypeCheckOp::RawPtrExprAssign {
                                expected: tty,
                                value,
                                span: sp,
                                context: "assignment",
                            },
                            report,
                        );
                        check_type_op(
                            table,
                            checker,
                            TypeCheckOp::FnPtrOrTupleAssign {
                                expected: tty,
                                value,
                                span: sp,
                                context: "assignment",
                            },
                            report,
                        );
                    }
                    check_mut_origins(
                        table,
                        MutOriginOp::DirectAssign {
                            base: target,
                            value,
                            span: sp,
                        },
                        checker,
                        report,
                    );
                    check_mut_origins(
                        table,
                        MutOriginOp::UpdateAssign { target, value },
                        checker,
                        report,
                    );
                    check_owned_rvalue_move(table, value, Some(target), sp, checker, report);
                    checker.check(table, BorrowCheckOp::ClearVarMovedOnAssign(target), report);
                    checker.check(table, BorrowCheckOp::RefreshAssignBorrows { target: target, value: value }, report);
                }
                StmtView::FieldAssign { base, field, value } => {
                    checker.check(table, BorrowCheckOp::CheckFieldAssign { base: base, field: field, span: sp }, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FloatFieldAssign {
                            base,
                            field,
                            value,
                            span: sp,
                        },
                        report,
                    );
                    if let BorrowQueryResult::Type(Some(bty)) =
                        checker.query(table, BorrowQuery::LookupVarType(base))
                    {
                        let fty_opt = if let Some(elem_ty) =
                            resolve_tuple_field_ty(table, bty, table.symbols.resolve(field))
                        {
                            Some(elem_ty)
                        } else {
                            match bty.strip_ref().classify() {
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
                            }
                        };
                        if let Some(fty) = fty_opt {
                            if matches!(bty.strip_ref().classify(), TypeKind::Union(_)) {
                                check_type_op(
                                    table,
                                    checker,
                                    TypeCheckOp::FloatPairExpr {
                                        expected: fty,
                                        actual_expr: value,
                                        span: sp,
                                        context: "field assignment",
                                    },
                                    report,
                                );
                            }
                            check_type_op(
                                table,
                                checker,
                                TypeCheckOp::RawPtrExprAssign {
                                    expected: fty,
                                    value,
                                    span: sp,
                                    context: "field assignment",
                                },
                                report,
                            );
                        }
                    }
                    check_mut_origins(
                        table,
                        MutOriginOp::DirectAssign {
                            base,
                            value,
                            span: sp,
                        },
                        checker,
                        report,
                    );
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
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FloatExprAssign {
                            target_expr,
                            value,
                            span: sp,
                        },
                        report,
                    );
                    if let Some(tgt_ty) = SemaBorrowEnv::infer_expr_ty(checker, table, target_expr)
                        .filter(|&t| !matches!(t, TypeId::UNKNOWN | TypeId::GENERIC_T))
                    {
                        check_type_op(
                            table,
                            checker,
                            TypeCheckOp::RawPtrExprAssign {
                                expected: tgt_ty,
                                value,
                                span: sp,
                                context: "assignment",
                            },
                            report,
                        );
                    }
                    check_mut_origins(
                        table,
                        MutOriginOp::PathAssign {
                            target_expr,
                            value,
                            span: sp,
                        },
                        checker,
                        report,
                    );
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.check(table, BorrowCheckOp::ClearPathFieldMoved(target_expr), report);
                    checker.check(table, BorrowCheckOp::RefreshPathFieldAssignBorrows { target_expr: target_expr, value: value }, report);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.check(table, BorrowCheckOp::CheckIndexAssign { base: base, span: sp }, report);
                    check_expr_in(table, view_masks, index, in_loop, Self::check_stmts, checker, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FloatIndexAssign {
                            base,
                            value,
                            span: sp,
                        },
                        report,
                    );
                    check_mut_origins(
                        table,
                        MutOriginOp::DirectAssign {
                            base,
                            value,
                            span: sp,
                        },
                        checker,
                        report,
                    );
                    check_owned_rvalue_move(table, value, None, sp, checker, report);
                    checker.check(table, BorrowCheckOp::RefreshIndexAssignBorrows { base: base, value: value }, report);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.check(table, BorrowCheckOp::CheckDerefAssign { target: target, span: sp }, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FloatVarAssign {
                            target,
                            value,
                            span: sp,
                        },
                        report,
                    );
                    check_mut_origins(
                        table,
                        MutOriginOp::DerefAssign {
                            target,
                            value,
                            span: sp,
                        },
                        checker,
                        report,
                    );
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
                    let mut ret_ty = CURRENT_FN_RET_TY.with(|c| c.get());
                    let async_ctx = async_check::current_async_fn_ctx();
                    if async_ctx.is_poll_fn {
                        if let Some(out_ty) = async_ctx.logical_output_ty {
                            let val_is_poll_enum = matches!(
                                checker.query(table, BorrowQuery::InferExprType(value)),
                                BorrowQueryResult::Type(Some(vt)) if vt == ret_ty
                            );
                            if !val_is_poll_enum {
                                ret_ty = out_ty;
                            }
                        }
                    }
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FloatPairExpr {
                            expected: ret_ty,
                            actual_expr: value,
                            span: sp,
                            context: "return statement",
                        },
                        report,
                    );
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::RawPtrExprAssign {
                            expected: ret_ty,
                            value,
                            span: sp,
                            context: "return statement",
                        },
                        report,
                    );
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::FnPtrOrTupleAssign {
                            expected: ret_ty,
                            value,
                            span: sp,
                            context: "return statement",
                        },
                        report,
                    );
                    check_mut_origins(
                        table,
                        MutOriginOp::CheckEscapeReturn {
                            expr_id: value,
                            span: sp,
                        },
                        checker,
                        report,
                    );
                    check_rvalue_index_move(table, value, sp, checker, report);
                }
                StmtView::Print { value, .. } | StmtView::Expr(value) => {
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                }
                StmtView::RawDerefAssign { ptr_expr, value } => {
                    check_expr_in(table, view_masks, ptr_expr, in_loop, Self::check_stmts, checker, report);
                    check_expr_in(table, view_masks, value, in_loop, Self::check_stmts, checker, report);
                    check_type_op(
                        table,
                        checker,
                        TypeCheckOp::RawDerefAssign {
                            ptr_expr,
                            value,
                            span: sp,
                        },
                        report,
                    );
                }
                StmtView::LetElse(le_idx) => {
                    if let Some(meta) = table.cold.let_else(le_idx).cloned() {
                        check_expr_in(
                            table,
                            view_masks,
                            meta.init,
                            in_loop,
                            Self::check_stmts,
                            checker,
                            report,
                        );
                        let init_ty = match checker.query(table, BorrowQuery::InferExprType(meta.init)) {
                            BorrowQueryResult::Type(Some(t)) => t,
                            _ => TypeId::UNKNOWN,
                        };
                        let snap_before = match checker.flow(FlowOp::SnapshotBranch) {
                            FlowResult::Snapshot(s) => s,
                            _ => unreachable!(),
                        };
                        checker.flow(FlowOp::EnterScope);
                        Self::check_stmts(
                            table,
                            view_masks,
                            meta.else_start as usize,
                            meta.else_len as usize,
                            in_loop,
                            checker,
                            report,
                        );
                        checker.flow(FlowOp::ExitScope);
                        checker.flow(FlowOp::RestoreBranch(&snap_before));
                        let else_div = stmts_diverge(
                            table,
                            meta.else_start as usize,
                            meta.else_len as usize,
                        );
                        let bindings = check_let_else_meta(table, &meta, init_ty, else_div, report);
                        checker.check(
                            table,
                            BorrowCheckOp::BindExtendedBindings {
                                bindings: &bindings,
                                mutable: false,
                                span: meta.span,
                            },
                            report,
                        );
                        let moves_non_copy = bindings.iter().any(|&(_, bty)| {
                            !bty.is_explicit_ref()
                                && bty != TypeId::UNKNOWN
                                && !is_type_copy(table, bty)
                        });
                        if moves_non_copy {
                            if let Some((ExprView::Var(src_sym), _)) = table.pod.expr_node(meta.init) {
                                if !matches!(
                                    checker.query(table, BorrowQuery::IsRefVar(src_sym)),
                                    BorrowQueryResult::Bool(true)
                                ) {
                                    checker.check(
                                        table,
                                        BorrowCheckOp::CheckMoveSource {
                                            source: src_sym,
                                            span: meta.span,
                                        },
                                        report,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            checker.flow(FlowOp::ReleaseExpiredNll(idx));
        }
        let _ = async_check::replace_cur_stmt_idx(prev_stmt_idx);
    }

    fn check_lvalue_indices(
        table: &AstTable,
        view_masks: &ViewMaskIndex,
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
