//! Asynchronous semantic verification for Wave B4 (`async fn`, `async {}`, `.await`,
//! across-`.await` self-referential borrow safety, and outer capture loans).
//!
//! Boundary invariant: strictly downward-only on
//! `super::{borrow, call_check, diagnostic, ownership, trait_sys, types, view_mask}`
//! and `crate::core`.

use super::super::borrow::{
    ActiveLoanEntry, BorrowCheckOp, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp,
};
use super::super::diag::{DiagnosticLabel, SemaReport};
use super::super::trait_sys::verify_future_trait_and_output;
use super::super::types::{describe_type, is_type_copy};
use super::super::view_mask::ViewMaskIndex;
use super::{check_rvalue_index_move, extract_field_path};

pub(in crate::sema) type StmtCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    usize,
    usize,
    bool,
    &mut BorrowChecker,
    &mut SemaReport,
);

pub(in crate::sema) type ExprCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    ExprId,
    Option<SymbolId>,
    StmtCheckerFn,
    &mut BorrowChecker,
    &mut SemaReport,
);

pub(in crate::sema) type ExprInLoopCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    ExprId,
    bool,
    StmtCheckerFn,
    &mut BorrowChecker,
    &mut SemaReport,
);

#[derive(Clone, Copy)]
pub(in crate::sema) struct ExprCheckCallbacks {
    pub(in crate::sema) check_expr: ExprCheckerFn,
    pub(in crate::sema) check_expr_in: ExprInLoopCheckerFn,
    pub(in crate::sema) check_stmts: StmtCheckerFn,
}
use crate::core::cold_meta::AsyncMachineMeta;
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;

thread_local! {
    static PENDING_BLOCK_TAILS: RefCell<Vec<ExprId>> = const { RefCell::new(Vec::new()) };
    static CURRENT_ASYNC_CTX: Cell<AsyncFnContext> = const {
        Cell::new(AsyncFnContext {
            is_async: false,
            machine_idx: None,
            is_poll_fn: false,
            logical_output_ty: None,
        })
    };
    static CURRENT_STMT_IDX: Cell<usize> = const { Cell::new(0) };
}

/// Async context metadata for the function currently analyzed by `SemaAnalyzer`.
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::sema) struct AsyncFnContext {
    pub(in crate::sema) is_async: bool,
    pub(in crate::sema) machine_idx: Option<u32>,
    pub(in crate::sema) is_poll_fn: bool,
    pub(in crate::sema) logical_output_ty: Option<TypeId>,
}

/// Replaces the active function async context and returns the previous value.
pub(in crate::sema) fn replace_async_fn_ctx(ctx: AsyncFnContext) -> AsyncFnContext {
    CURRENT_ASYNC_CTX.with(|c| c.replace(ctx))
}

/// Returns the active function async context.
pub(in crate::sema) fn current_async_fn_ctx() -> AsyncFnContext {
    CURRENT_ASYNC_CTX.with(|c| c.get())
}

/// Replaces the active statement index for nested `.await` checks and returns the previous index.
pub(in crate::sema) fn replace_cur_stmt_idx(idx: usize) -> usize {
    CURRENT_STMT_IDX.with(|c| c.replace(idx))
}

/// Pushes an enclosing block tail expression so inner `.await` checks observe tail uses.
pub(in crate::sema) fn push_pending_tail(tail: ExprId) {
    if tail != ExprId::NONE {
        PENDING_BLOCK_TAILS.with(|s| s.borrow_mut().push(tail));
    }
}

/// Pops the most recently pushed enclosing block tail expression.
pub(in crate::sema) fn pop_pending_tail(tail: ExprId) {
    if tail != ExprId::NONE {
        PENDING_BLOCK_TAILS.with(|s| {
            let _ = s.borrow_mut().pop();
        });
    }
}

/// Resolves whether `fn_idx` / `fn_name` is an `async fn` or synthesized `poll` body.
pub(in crate::sema) fn resolve_async_fn_context(
    table: &AstTable,
    fn_idx: usize,
    fn_name: SymbolId,
) -> AsyncFnContext {
    let pools = table.cold.pools();
    if let Some(meta) = pools.async_machines.iter().find(|m| {
        m.poll_fn_idx == Some(fn_idx as u32)
            || (m.poll_fn_name != SymbolId::NONE && m.poll_fn_name == fn_name)
    }) {
        return AsyncFnContext {
            is_async: true,
            machine_idx: Some(meta.machine_idx),
            is_poll_fn: true,
            logical_output_ty: Some(meta.output_ty),
        };
    }
    if let Some(meta) = pools
        .async_machines
        .iter()
        .find(|m| m.fn_idx == Some(fn_idx as u32))
    {
        return AsyncFnContext {
            is_async: true,
            machine_idx: Some(meta.machine_idx),
            is_poll_fn: false,
            logical_output_ty: None,
        };
    }
    AsyncFnContext::default()
}

/// Seeds external reference parameters and captured state-struct bindings for an async or `poll` body.
pub(in crate::sema) fn seed_async_fn_bindings(
    table: &AstTable,
    ctx: &AsyncFnContext,
    fn_idx: usize,
    checker: &mut BorrowChecker,
) {
    if !ctx.is_async {
        return;
    }
    if let Some(func) = table.functions.get(fn_idx) {
        for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
            let pbk = table
                .fn_param_borrows
                .get(fn_idx)
                .and_then(|v| v.get(p_idx))
                .copied()
                .flatten()
                .or_else(|| pty.borrow_kind())
                .or_else(|| pty.pin_inner_ty().and_then(|inner| inner.borrow_kind()));
            if let Some(bk) = pbk {
                checker.flow(FlowOp::RegisterExternalRefVar(
                    psym,
                    pty,
                    bk,
                    func.name_span,
                ));
            }
        }
    }
    if !ctx.is_poll_fn {
        return;
    }
    let Some(m_idx) = ctx.machine_idx else {
        return;
    };
    let Some(meta) = table
        .cold
        .pools()
        .async_machines
        .get(m_idx as usize)
        .cloned()
    else {
        return;
    };

    if let Some(orig_idx) = meta.fn_idx.map(|i| i as usize) {
        if orig_idx != fn_idx {
            if let Some(orig_fn) = table.functions.get(orig_idx) {
                for (p_idx, &(psym, pty)) in orig_fn.params.iter().enumerate() {
                    if matches!(
                        checker.query(table, BorrowQuery::IsDeclaredVar(psym)),
                        BorrowQueryResult::Bool(true)
                    ) {
                        continue;
                    }
                    let pbk = table
                        .fn_param_borrows
                        .get(orig_idx)
                        .and_then(|v| v.get(p_idx))
                        .copied()
                        .flatten()
                        .or_else(|| pty.borrow_kind());
                    if let Some(bk) = pbk {
                        checker.flow(FlowOp::RegisterExternalRefVar(
                            psym,
                            pty,
                            bk,
                            orig_fn.name_span,
                        ));
                    } else {
                        let is_mut = table
                            .fn_param_muts
                            .get(orig_idx)
                            .and_then(|v| v.get(p_idx))
                            .copied()
                            .unwrap_or(false);
                        checker.flow(FlowOp::RegisterAsyncLocal(
                            psym,
                            pty,
                            is_mut,
                            orig_fn.name_span,
                        ));
                    }
                }
            }
        }
    }

    if let Some(sidx) = meta.state_struct_idx {
        if let Some(sdef) = table.structs.get(sidx) {
            for field in &sdef.fields {
                let fname = table.symbols.resolve(field.name);
                if fname == "__state"
                    || fname.starts_with("__await_fut_")
                    || fname.starts_with("__live_slot_")
                {
                    continue;
                }
                if matches!(
                    checker.query(table, BorrowQuery::IsDeclaredVar(field.name)),
                    BorrowQueryResult::Bool(true)
                ) {
                    continue;
                }
                if !meta.is_move {
                    if let Some(bk) = field.ty.borrow_kind() {
                        checker.flow(FlowOp::RegisterExternalRefVar(
                            field.name,
                            field.ty,
                            bk,
                            field.span,
                        ));
                        continue;
                    }
                }
                checker.flow(FlowOp::RegisterAsyncLocal(
                    field.name,
                    field.ty,
                    false,
                    field.span,
                ));
            }
        }
    }
}

/// Validates `ExprView::AsyncBlock { machine_idx, env_init, is_move }` outer capture loans
/// (`ByRef`, `ByMutRef`, `ByMove` -> `E0382`, `E0499`, `E0502`, `E0596`).
#[allow(clippy::too_many_arguments)]
pub(in crate::sema) fn check_async_block(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    machine_idx: u32,
    env_init: ExprId,
    is_move: bool,
    assigned_to: Option<SymbolId>,
    in_loop: bool,
    sp: Span,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let meta_opt = table
        .cold
        .pools()
        .async_machines
        .get(machine_idx as usize)
        .cloned();
    if env_init == ExprId::NONE {
        if let Some(ref meta) = meta_opt {
            check_async_state_struct_fallback(table, meta, is_move, assigned_to, sp, checker, report);
        }
        return;
    }

    if let Some((
        ExprView::StructInit {
            struct_name,
            list_start,
            list_len,
        },
        _,
    )) = table.pod.expr_node(env_init)
    {
        let sdef_opt = meta_opt
            .as_ref()
            .and_then(|m| m.state_struct_idx)
            .and_then(|idx| table.structs.get(idx))
            .or_else(|| table.structs.iter().find(|s| s.name == struct_name));
        let items = table.pod.expr_list(list_start, list_len);
        for (idx, &item) in items.iter().enumerate() {
            let field_name = sdef_opt
                .and_then(|s| s.fields.get(idx))
                .map(|f| table.symbols.resolve(f.name));
            if let Some(fname) = field_name {
                if fname == "__state"
                    || fname.starts_with("__await_fut_")
                    || fname.starts_with("__live_slot_")
                {
                    continue;
                }
            }
            check_async_capture_item(
                table,
                view_masks,
                item,
                is_move,
                assigned_to,
                in_loop,
                sp,
                cb,
                checker,
                report,
            );
        }
        return;
    }

    (cb.check_expr_in)(
        table,
        view_masks,
        env_init,
        in_loop,
        cb.check_stmts,
        checker,
        report,
    );
}

#[allow(clippy::too_many_arguments)]
fn check_async_capture_item(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    item: ExprId,
    is_move: bool,
    assigned_to: Option<SymbolId>,
    in_loop: bool,
    fallback_sp: Span,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some((view, item_sp)) = table.pod.expr_node(item) else {
        return;
    };
    let cap_sp = if item_sp.start < item_sp.end {
        item_sp
    } else {
        fallback_sp
    };
    match view {
        ExprView::Borrow { kind, target } => {
            checker.check(
                table,
                BorrowCheckOp::AcquireVarLoan {
                    kind,
                    target,
                    holder: assigned_to,
                    span: cap_sp,
                },
                report,
            );
        }
        ExprView::BorrowField { kind, base, field } => {
            checker.check(
                table,
                BorrowCheckOp::AcquireFieldLoan {
                    kind,
                    base,
                    field,
                    holder: assigned_to,
                    span: cap_sp,
                },
                report,
            );
        }
        ExprView::Var(sym) => {
            check_async_var_capture(table, sym, is_move, assigned_to, cap_sp, checker, report);
        }
        ExprView::FieldAccess { .. } => {
            (cb.check_expr_in)(
                table,
                view_masks,
                item,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
            let item_ty = match checker.query(table, BorrowQuery::InferExprType(item)) {
                BorrowQueryResult::Type(t) => t,
                _ => None,
            };
            if item_ty.is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t)) {
                if let Some((base_sym, fields)) = extract_field_path(table, item) {
                    checker.check(
                        table,
                        BorrowCheckOp::MarkFieldPathMoved {
                            base: base_sym,
                            fields: &fields,
                            span: cap_sp,
                        },
                        report,
                    );
                }
            }
        }
        ExprView::IntLit(_) | ExprView::BoolLit(_) => {}
        _ => {
            (cb.check_expr_in)(
                table,
                view_masks,
                item,
                in_loop,
                cb.check_stmts,
                checker,
                report,
            );
            check_rvalue_index_move(table, item, cap_sp, checker, report);
        }
    }
}

fn check_async_var_capture(
    table: &AstTable,
    sym: SymbolId,
    is_move: bool,
    assigned_to: Option<SymbolId>,
    cap_sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let is_mut_ref_var = matches!(
        checker.query(table, BorrowQuery::IsRefVar(sym)),
        BorrowQueryResult::Bool(true)
    ) && matches!(
        checker.query(table, BorrowQuery::RefKind(sym)),
        BorrowQueryResult::Borrow(Some(BorrowKind::Mutable))
    );
    let is_non_copy = matches!(
        checker.query(table, BorrowQuery::VarIsNonCopy(sym)),
        BorrowQueryResult::Bool(true)
    );
    if is_non_copy || is_mut_ref_var || (is_move && is_non_copy) {
        checker.check(
            table,
            BorrowCheckOp::CheckMoveSource {
                source: sym,
                span: cap_sp,
            },
            report,
        );
    } else {
        checker.check(
            table,
            BorrowCheckOp::CheckVarRead {
                sym,
                span: cap_sp,
            },
            report,
        );
        if let Some(holder) = assigned_to {
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(sym)),
                BorrowQueryResult::Bool(true)
            ) {
                checker.check(
                    table,
                    BorrowCheckOp::InheritHolderLoans(sym, holder),
                    report,
                );
            }
        }
    }
}

fn check_async_state_struct_fallback(
    table: &AstTable,
    meta: &AsyncMachineMeta,
    is_move: bool,
    assigned_to: Option<SymbolId>,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let Some(sidx) = meta.state_struct_idx else {
        return;
    };
    let Some(sdef) = table.structs.get(sidx) else {
        return;
    };
    for field in &sdef.fields {
        let fname = table.symbols.resolve(field.name);
        if fname == "__state"
            || fname.starts_with("__await_fut_")
            || fname.starts_with("__live_slot_")
        {
            continue;
        }
        if !matches!(
            checker.query(table, BorrowQuery::IsDeclaredVar(field.name)),
            BorrowQueryResult::Bool(true)
        ) {
            continue;
        }
        if !is_move {
            if let Some(bk) = field.ty.borrow_kind() {
                checker.check(
                    table,
                    BorrowCheckOp::AcquireVarLoan {
                        kind: bk,
                        target: field.name,
                        holder: assigned_to,
                        span: sp,
                    },
                    report,
                );
                continue;
            }
        }
        check_async_var_capture(
            table,
            field.name,
            is_move || meta.is_move,
            assigned_to,
            sp,
            checker,
            report,
        );
    }
}

/// Validates `ExprView::Await { future_expr, suspend_id }`:
/// - `E0728` when used outside `async fn` / `async {}`
/// - `E0277` when operand does not implement `Future`
/// - `E0597` when a borrow of an async-local variable is held across `.await`
#[allow(clippy::too_many_arguments)]
pub(in crate::sema) fn check_await_expr(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    await_expr_id: ExprId,
    future_expr: ExprId,
    _suspend_id: u16,
    in_loop: bool,
    sp: Span,
    cb: ExprCheckCallbacks,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    let in_async = CURRENT_ASYNC_CTX.with(|c| c.get().is_async);
    let cur_stmt_idx = CURRENT_STMT_IDX.with(|c| c.get());
    if !in_async {
        report.push_rich(
            "E0728",
            "`await` is only allowed inside `async` functions and blocks".to_string(),
            sp,
            Vec::new(),
            Some(
                "mark the enclosing function with `async fn` or move the `.await` into an `async { ... }` block"
                    .to_string(),
            ),
            None,
        );
    }

    let temp_len_before = match checker.query(table, BorrowQuery::StmtTempLoansLen) {
        BorrowQueryResult::Usize(n) => n,
        _ => 0,
    };

    (cb.check_expr_in)(
        table,
        view_masks,
        future_expr,
        in_loop,
        cb.check_stmts,
        checker,
        report,
    );

    if let Some(fut_ty) = match checker.query(table, BorrowQuery::InferExprType(future_expr)) {
        BorrowQueryResult::Type(t) => t,
        _ => None,
    } {
        if let Err(reason) = verify_future_trait_and_output(table, fut_ty) {
            report.push_rich(
                "E0277",
                format!(
                    "`{}` is not a future (`Future` trait bound not satisfied)",
                    describe_type(table, fut_ty)
                ),
                sp,
                Vec::new(),
                Some(reason),
                None,
            );
        }
    }

    if in_async {
        check_across_await_local_borrows(
            table,
            await_expr_id,
            cur_stmt_idx,
            temp_len_before,
            sp,
            checker,
            report,
        );
    }
}

fn check_across_await_local_borrows(
    table: &AstTable,
    await_expr_id: ExprId,
    cur_stmt_idx: usize,
    temp_len_before: usize,
    await_sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    let loans = match checker.query(table, BorrowQuery::ActiveAsyncLoans) {
        BorrowQueryResult::AsyncLoans(v) => v,
        _ => return,
    };
    if loans.is_empty() {
        return;
    }

    let mut tail_syms = HashSet::new();
    PENDING_BLOCK_TAILS.with(|s| {
        for &tail in s.borrow().iter() {
            collect_expr_syms(table, tail, ExprId::NONE, &mut tail_syms, 0);
        }
    });

    let mut outside_stmt_syms = HashSet::new();
    if let Some((stmt, _)) = table.pod.stmt_node(StmtId(cur_stmt_idx as u32)) {
        collect_stmt_syms_excluding(table, stmt, await_expr_id, &mut outside_stmt_syms);
    }

    let mut reported: HashSet<(u32, Option<SymbolId>)> = HashSet::new();
    for entry in loans {
        if entry.target_is_external_ref {
            continue;
        }
        if !is_loan_live_across_await(&entry, cur_stmt_idx, temp_len_before, &tail_syms, &outside_stmt_syms) {
            continue;
        }
        if !reported.insert((entry.bit, entry.holder)) {
            continue;
        }
        emit_borrow_across_await_e0597(table, &entry, await_sp, report);
    }
}

fn is_loan_live_across_await(
    entry: &ActiveLoanEntry,
    cur_stmt_idx: usize,
    temp_len_before: usize,
    tail_syms: &HashSet<SymbolId>,
    outside_stmt_syms: &HashSet<SymbolId>,
) -> bool {
    if entry.is_temp {
        return entry
            .temp_index
            .is_some_and(|tidx| tidx < temp_len_before);
    }
    let Some(holder) = entry.holder else {
        return true;
    };
    if entry.holder_last_use.is_some_and(|last| last > cur_stmt_idx) {
        return true;
    }
    tail_syms.contains(&holder) || outside_stmt_syms.contains(&holder)
}

fn emit_borrow_across_await_e0597(
    table: &AstTable,
    entry: &ActiveLoanEntry,
    await_sp: Span,
    report: &mut SemaReport,
) {
    let tname = table.symbols.resolve(entry.target);
    let kind_str = match entry.kind {
        BorrowKind::Shared => "immutable (`&`)",
        BorrowKind::Mutable => "mutable (`&mut`)",
    };
    let mut labels = Vec::new();
    if entry.loan_span.start < entry.loan_span.end {
        labels.push(DiagnosticLabel {
            span: entry.loan_span,
            message: format!("[1] {} borrow of local `{}` originates here", kind_str, tname),
        });
    }
    let holder_desc = entry
        .holder
        .map(|h| format!(" (held by `{}`)", table.symbols.resolve(h)))
        .unwrap_or_default();
    labels.push(DiagnosticLabel {
        span: await_sp,
        message: format!(
            "[2] await suspension point occurs while borrow of `{}` is still live{}",
            tname, holder_desc
        ),
    });
    report.push_rich(
        "E0597",
        format!(
            "Cannot hold borrow of local variable `{}` across `.await`",
            tname
        ),
        await_sp,
        labels,
        Some(format!(
            "holding a reference to async-local `{}` across `.await` creates an unpinned self-referential future; drop or finish using the borrow before `.await`",
            tname
        )),
        None,
    );
}

fn collect_stmt_syms_excluding(
    table: &AstTable,
    stmt: StmtView,
    exclude: ExprId,
    out: &mut HashSet<SymbolId>,
) {
    match stmt {
        StmtView::Let { init, .. } | StmtView::Return(init) | StmtView::Expr(init) | StmtView::Print { value: init, .. } => {
            collect_expr_syms(table, init, exclude, out, 0);
        }
        StmtView::Move { source, .. } => {
            out.insert(source);
        }
        StmtView::Assign { value, .. } | StmtView::FieldAssign { value, .. } | StmtView::DerefAssign { value, .. } => {
            collect_expr_syms(table, value, exclude, out, 0);
        }
        StmtView::PathFieldAssign { target_expr, value }
        | StmtView::RawDerefAssign { ptr_expr: target_expr, value } => {
            collect_expr_syms(table, target_expr, exclude, out, 0);
            collect_expr_syms(table, value, exclude, out, 0);
        }
        StmtView::IndexAssign { index, value, .. } => {
            collect_expr_syms(table, index, exclude, out, 0);
            collect_expr_syms(table, value, exclude, out, 0);
        }
        StmtView::While { cond, .. } | StmtView::IfStmt { cond, .. } => {
            collect_expr_syms(table, cond, exclude, out, 0);
        }
        StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
    }
}

fn collect_expr_syms(
    table: &AstTable,
    expr_id: ExprId,
    exclude: ExprId,
    out: &mut HashSet<SymbolId>,
    depth: usize,
) {
    if expr_id == ExprId::NONE || expr_id == exclude || depth >= 24 {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match view {
        ExprView::Var(s) | ExprView::Borrow { target: s, .. } => {
            out.insert(s);
        }
        ExprView::BorrowField { base, .. } => {
            out.insert(base);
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
        | ExprView::Cast { expr: t, .. }
        | ExprView::Await { future_expr: t, .. } => {
            collect_expr_syms(table, t, exclude, out, depth + 1);
        }
        ExprView::SubSlice { base, start, end } => {
            collect_expr_syms(table, base, exclude, out, depth + 1);
            collect_expr_syms(table, start, exclude, out, depth + 1);
            collect_expr_syms(table, end, exclude, out, depth + 1);
        }
        ExprView::ArrayIndex { base, index } => {
            out.insert(base);
            collect_expr_syms(table, index, exclude, out, depth + 1);
        }
        ExprView::SliceIndex { base, index } | ExprView::Binary { lhs: base, rhs: index, .. } => {
            collect_expr_syms(table, base, exclude, out, depth + 1);
            collect_expr_syms(table, index, exclude, out, depth + 1);
        }
        ExprView::StructInit { list_start, list_len, .. }
        | ExprView::ArrayLit { list_start, list_len }
        | ExprView::TupleLit { list_start, list_len }
        | ExprView::Call { list_start, arg_count: list_len, .. } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                collect_expr_syms(table, item, exclude, out, depth + 1);
            }
        }
        ExprView::FnPtrCall { fn_expr, list_start, arg_count }
        | ExprView::DynCall { receiver: fn_expr, list_start, arg_count, .. } => {
            collect_expr_syms(table, fn_expr, exclude, out, depth + 1);
            for &item in table.pod.expr_list(list_start, arg_count) {
                collect_expr_syms(table, item, exclude, out, depth + 1);
            }
        }
        ExprView::Closure { env_init, .. } | ExprView::AsyncBlock { env_init, .. } => {
            collect_expr_syms(table, env_init, exclude, out, depth + 1);
        }
        ExprView::EnumInit { list_start, payload_len, .. } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                collect_expr_syms(table, item, exclude, out, depth + 1);
            }
        }
        ExprView::Block { stmt_start, stmt_len, tail } => {
            for off in 0..stmt_len as usize {
                if let Some((st, _)) = table.pod.stmt_node(StmtId(stmt_start + off as u32)) {
                    collect_stmt_syms_excluding(table, st, exclude, out);
                }
            }
            collect_expr_syms(table, tail, exclude, out, depth + 1);
        }
        ExprView::Match { scrutinee, arm_start, arm_count } => {
            collect_expr_syms(table, scrutinee, exclude, out, depth + 1);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                collect_expr_syms(table, arm.body, exclude, out, depth + 1);
            }
        }
        ExprView::If { cond, then_expr, else_expr, has_else } => {
            collect_expr_syms(table, cond, exclude, out, depth + 1);
            collect_expr_syms(table, then_expr, exclude, out, depth + 1);
            if has_else {
                collect_expr_syms(table, else_expr, exclude, out, depth + 1);
            }
        }
        _ => {}
    }
}
