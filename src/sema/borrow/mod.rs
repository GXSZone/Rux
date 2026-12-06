//! # DP3 `sema::borrow` — Causal Polonius NLL Split-Borrow and Ownership Engine
//!
//! Boundary invariant: strictly downward-only on `super::{diagnostic, types, view_mask}`
//! and `crate::core`. Submodules form an acyclic DAG:
//! `scope -> scope_nll -> {path, cast} -> env -> refresh -> place -> views -> mod`.

mod cast;
mod env;
pub(in crate::sema) mod fn_mut;
mod path;
mod place;
mod refresh;
mod scope;
mod scope_nll;
mod views;

pub(in crate::sema) use scope::{
    ActiveLoanEntry, BorrowChecker, BranchStateSnapshot, MutBorrowOrigin,
};

use super::diagnostic::SemaReport;
use super::types::SemaBorrowEnv;
use super::view_mask::MethodViewSummary;
use crate::core::pod_ast::{AstTable, MatchArm, MAX_MATCH_BINDINGS};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId};

/// Control-flow, lexical scope, NLL release, and mutable-origin update operations
/// executed against `BorrowChecker`.
pub(in crate::sema) enum FlowOp<'a> {
    EnterScope,
    ExitScope,
    ReleaseExpiredNll(usize),
    BeginLetInit(SymbolId),
    RecordUse(SymbolId, usize, Option<usize>),
    RegisterParam(SymbolId, TypeId, Option<BorrowKind>, bool, Span),
    RegisterExternalRefVar(SymbolId, TypeId, BorrowKind, Span),
    RegisterAsyncLocal(SymbolId, TypeId, bool, Span),
    SnapshotBranch,
    RestoreBranch(&'a BranchStateSnapshot),
    MergeBranches(&'a [BranchStateSnapshot]),
    MergeBorrowFromSnap(&'a BranchStateSnapshot),
    PushLoopFrames,
    PopLoopFrames,
    RecordContinueSnap,
    RecordBreakSnap,
    SnapsAddNewMoves(&'a BranchStateSnapshot, &'a [BranchStateSnapshot]),
    MergeLoopBackedgeMoves(&'a BranchStateSnapshot, &'a [BranchStateSnapshot]),
    ReleaseScopedIterLoan(u32),
    SetMutOrigins(SymbolId, Vec<MutBorrowOrigin>),
    MergeMutOrigins(SymbolId, &'a [MutBorrowOrigin]),
    ClearExprMutOrigins(ExprId),
    SetExprMutOrigins(ExprId, Vec<MutBorrowOrigin>),
    ExtendExprMutOrigins(ExprId, &'a [MutBorrowOrigin]),
    EnterUnsafe,
    ExitUnsafe,
}

/// Output produced by [`BorrowChecker::flow`].
pub(in crate::sema) enum FlowResult {
    None,
    Bool(bool),
    Snapshot(BranchStateSnapshot),
    LoopFrames((Vec<BranchStateSnapshot>, Vec<BranchStateSnapshot>)),
}

/// Statement- and place-level borrow/move verification operations on `BorrowChecker`.
pub(in crate::sema) enum BorrowCheckOp<'a> {
    CommitLet {
        name: SymbolId,
        mutable: bool,
        effective_ty: TypeId,
        init: ExprId,
        inf_enum: Option<usize>,
        inf_struct: Option<usize>,
        span: Span,
    },
    PropagateBorrowedAlias(SymbolId, SymbolId),
    InheritHolderLoans(SymbolId, SymbolId),
    CopySrcTypeHintsIfMissing(SymbolId, SymbolId),
    CheckMove {
        source: SymbolId,
        dest: SymbolId,
        span: Span,
    },
    CheckMoveSource {
        source: SymbolId,
        span: Span,
    },
    MarkVarMoved {
        source: SymbolId,
        span: Span,
    },
    MarkFieldPathMoved {
        base: SymbolId,
        fields: &'a [SymbolId],
        span: Span,
    },
    CheckVarAssignWritable {
        target: SymbolId,
        span: Span,
    },
    ClearVarMovedOnAssign(SymbolId),
    RefreshAssignBorrows {
        target: SymbolId,
        value: ExprId,
    },
    CheckFieldAssign {
        base: SymbolId,
        field: SymbolId,
        span: Span,
    },
    ClearFieldMovedOnAssign {
        base: SymbolId,
        field: SymbolId,
    },
    RefreshFieldAssignBorrows {
        base: SymbolId,
        field: SymbolId,
        value: ExprId,
    },
    CheckPathFieldAssign {
        target_expr: ExprId,
        span: Span,
    },
    ClearPathFieldMoved(ExprId),
    RefreshPathFieldAssignBorrows {
        target_expr: ExprId,
        value: ExprId,
    },
    CheckIndexAssign {
        base: SymbolId,
        span: Span,
    },
    RefreshIndexAssignBorrows {
        base: SymbolId,
        value: ExprId,
    },
    CheckDerefAssign {
        target: SymbolId,
        span: Span,
    },
    CheckVarRead {
        sym: SymbolId,
        span: Span,
    },
    CheckFieldRead {
        base: SymbolId,
        field: SymbolId,
        allow_partial_base: bool,
        span: Span,
    },
    CheckIndexRead {
        base: SymbolId,
        span: Span,
    },
    CheckNestedFieldPathRead {
        base: SymbolId,
        fields: &'a [SymbolId],
        allow_partial_base: bool,
        span: Span,
    },
    CheckNotMovedWhole {
        sym: SymbolId,
        span: Span,
        action_desc: &'a str,
    },
    AcquireVarLoan {
        kind: BorrowKind,
        target: SymbolId,
        holder: Option<SymbolId>,
        span: Span,
    },
    AcquireFieldLoan {
        kind: BorrowKind,
        base: SymbolId,
        field: SymbolId,
        holder: Option<SymbolId>,
        span: Span,
    },
    AcquireScopedIterLoan {
        target: SymbolId,
        span: Span,
    },
    AcquireContainerMutHandleLoan {
        container_sym: Option<SymbolId>,
        arg_sym: SymbolId,
        span: Span,
    },
    CheckMatch {
        scrutinee: ExprId,
        scrut_ty: Option<TypeId>,
        arms: &'a [MatchArm],
        span: Span,
    },
    BindPatternArm {
        arm: &'a MatchArm,
        mut_mask: u8,
        ref_mask: u8,
        scrut_ty: Option<TypeId>,
        payload_info: Option<(TypeId, bool)>,
        is_borrowed_scrut: bool,
        scrut_is_mut: bool,
    },
    BindExtendedBindings {
        bindings: &'a [(SymbolId, TypeId)],
        mutable: bool,
        span: Span,
    },
    CheckPatternRefMutScrutinee {
        scrutinee: ExprId,
        payload_info: Option<(TypeId, bool)>,
        span: Span,
    },
    CheckTryBorrowedNonCopy {
        inner: ExprId,
        span: Span,
    },
    CheckMethodViewCall {
        callee: SymbolId,
        base: SymbolId,
        summary: &'a MethodViewSummary,
        call_borrow: Option<BorrowKind>,
        span: Span,
    },
    CheckVecMutate {
        method: &'a str,
        base: SymbolId,
        span: Span,
    },
    CheckVecMutateField {
        method: &'a str,
        base: SymbolId,
        fields: &'a [SymbolId],
        span: Span,
    },
    CheckClosureCallAccess {
        sym: SymbolId,
        requires_mut: bool,
        span: Span,
    },
    VerifyTypeHasField {
        ty: TypeId,
        base_sym: Option<SymbolId>,
        field: SymbolId,
        span: Span,
    },
    ReportImmutableError {
        code: &'static str,
        sym: SymbolId,
        name: &'a str,
        span: Span,
        message: String,
        label_msg: &'a str,
    },
}

/// Output produced by [`BorrowChecker::check`].
pub(in crate::sema) enum BorrowCheckResult {
    None,
    Bit(u32),
    MatchBindings([bool; MAX_MATCH_BINDINGS]),
}

/// Read-only type, borrow-kind, move-status, and origin queries on `BorrowChecker`.
pub(in crate::sema) enum BorrowQuery<'a> {
    InferExprType(ExprId),
    InferMatchPayload(ExprId),
    LookupVarType(SymbolId),
    ExprBorrowedKind(ExprId, usize),
    ExprFieldChainBorrowKind(ExprId),
    ExprIsBorrowedPlace(ExprId),
    FieldRefKindAlongPath(SymbolId, &'a [SymbolId]),
    ArrayElemRefKind(SymbolId),
    IsRefVar(SymbolId),
    RefKind(SymbolId),
    DeclSpan(SymbolId),
    VarWasMovedInScope(SymbolId),
    UnderlyingTypeIsNonCopy(SymbolId),
    VarIsNonCopy(SymbolId),
    IsDeclaredVar(SymbolId),
    IsNonRefDeclaredLocal(SymbolId),
    VarScopeDepth(SymbolId),
    MinEffectiveStoreDepth(SymbolId, bool),
    MutOriginsOf(SymbolId),
    GetExprMutOrigins(ExprId),
    MakeMutOrigin(SymbolId),
    ActiveAsyncLoans,
    StmtTempLoansLen,
}

/// Output produced by [`BorrowChecker::query`].
pub(in crate::sema) enum BorrowQueryResult<'a> {
    Type(Option<TypeId>),
    Payload(Option<(TypeId, bool)>),
    Borrow(Option<BorrowKind>),
    Bool(bool),
    Span(Option<Span>),
    Usize(usize),
    Origins(&'a [MutBorrowOrigin]),
    Origin(MutBorrowOrigin),
    AsyncLoans(Vec<ActiveLoanEntry>),
}

impl BorrowChecker {
    /// Creates an empty causal Polonius NLL borrow checker for one function body.
    pub(in crate::sema) fn new() -> Self {
        Self::new_checker()
    }

    /// Executes control-flow, lexical-scope, NLL-release, or origin state updates.
    pub(in crate::sema) fn flow(&mut self, op: FlowOp<'_>) -> FlowResult {
        match op {
            FlowOp::EnterScope => {
                self.enter_scope();
                FlowResult::None
            }
            FlowOp::ExitScope => {
                self.exit_scope();
                FlowResult::None
            }
            FlowOp::ReleaseExpiredNll(idx) => {
                self.release_expired_nll(idx);
                FlowResult::None
            }
            FlowOp::BeginLetInit(sym) => {
                self.begin_let_init(sym);
                FlowResult::None
            }
            FlowOp::RecordUse(sym, stmt_idx, anchor) => {
                self.record_use(sym, stmt_idx, anchor);
                FlowResult::None
            }
            FlowOp::RegisterParam(sym, ty, bk, is_mut, sp) => {
                self.register_param(sym, ty, bk, is_mut, sp);
                FlowResult::None
            }
            FlowOp::RegisterExternalRefVar(sym, ty, bk, sp) => {
                self.register_external_ref_var(sym, ty, bk, sp);
                FlowResult::None
            }
            FlowOp::RegisterAsyncLocal(sym, ty, is_mut, sp) => {
                self.declare_let(sym, is_mut, ty, None, None, sp);
                FlowResult::None
            }
            FlowOp::SnapshotBranch => FlowResult::Snapshot(self.snapshot_branch_state()),
            FlowOp::RestoreBranch(snap) => {
                self.restore_branch_state(snap);
                FlowResult::None
            }
            FlowOp::MergeBranches(snaps) => {
                self.merge_branch_states(snaps);
                FlowResult::None
            }
            FlowOp::MergeBorrowFromSnap(snap) => {
                self.merge_borrow_from_snap(snap);
                FlowResult::None
            }
            FlowOp::PushLoopFrames => {
                self.push_loop_frames();
                FlowResult::None
            }
            FlowOp::PopLoopFrames => FlowResult::LoopFrames(self.pop_loop_frames()),
            FlowOp::RecordContinueSnap => {
                self.record_continue_snap();
                FlowResult::None
            }
            FlowOp::RecordBreakSnap => {
                self.record_break_snap();
                FlowResult::None
            }
            FlowOp::SnapsAddNewMoves(before, backedges) => {
                FlowResult::Bool(Self::snaps_add_new_moves(before, backedges))
            }
            FlowOp::MergeLoopBackedgeMoves(before, snaps) => {
                FlowResult::Snapshot(Self::merge_loop_backedge_moves(before, snaps))
            }
            FlowOp::ReleaseScopedIterLoan(bit) => {
                self.release_scoped_iter_loan(bit);
                FlowResult::None
            }
            FlowOp::SetMutOrigins(sym, origins) => {
                self.set_mut_origins(sym, origins);
                FlowResult::None
            }
            FlowOp::MergeMutOrigins(sym, origins) => {
                self.merge_mut_origins(sym, origins);
                FlowResult::None
            }
            FlowOp::ClearExprMutOrigins(eid) => {
                self.clear_expr_mut_origins(eid);
                FlowResult::None
            }
            FlowOp::SetExprMutOrigins(eid, origins) => {
                self.set_expr_mut_origins(eid, origins);
                FlowResult::None
            }
            FlowOp::ExtendExprMutOrigins(eid, origins) => {
                self.extend_expr_mut_origins(eid, origins);
                FlowResult::None
            }
            FlowOp::EnterUnsafe => {
                self.enter_unsafe();
                FlowResult::None
            }
            FlowOp::ExitUnsafe => {
                self.exit_unsafe();
                FlowResult::None
            }
        }
    }

    /// Executes a statement, place, loan, or pattern-level borrow check.
    pub(in crate::sema) fn check(
        &mut self,
        table: &AstTable,
        op: BorrowCheckOp<'_>,
        report: &mut SemaReport,
    ) -> BorrowCheckResult {
        match op {
            BorrowCheckOp::CommitLet {
                name,
                mutable,
                effective_ty,
                init,
                inf_enum,
                inf_struct,
                span,
            } => {
                self.declare_let(name, mutable, effective_ty, inf_enum, inf_struct, span);
                self.commit_let_init(table, name, effective_ty, init, span);
                BorrowCheckResult::None
            }
            BorrowCheckOp::PropagateBorrowedAlias(src, dst) => {
                self.propagate_borrowed_alias(src, dst);
                BorrowCheckResult::None
            }
            BorrowCheckOp::InheritHolderLoans(src, dst) => {
                self.inherit_holder_loans(src, dst);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CopySrcTypeHintsIfMissing(src, dst) => {
                self.copy_src_type_hints_if_missing(src, dst);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckMove { source, dest, span } => {
                self.check_move(table, source, dest, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckMoveSource { source, span } => {
                self.check_move_source(table, source, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::MarkVarMoved { source, span } => {
                self.mark_var_moved(table, source, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::MarkFieldPathMoved { base, fields, span } => {
                self.mark_field_path_moved(table, base, fields, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckVarAssignWritable { target, span } => {
                self.check_var_assign_writable(table, target, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::ClearVarMovedOnAssign(target) => {
                self.clear_var_moved_on_assign(target);
                BorrowCheckResult::None
            }
            BorrowCheckOp::RefreshAssignBorrows { target, value } => {
                self.refresh_assign_borrows(table, target, value);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckFieldAssign { base, field, span } => {
                self.check_field_assign(table, base, field, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::ClearFieldMovedOnAssign { base, field } => {
                self.clear_field_moved_on_assign(base, field);
                BorrowCheckResult::None
            }
            BorrowCheckOp::RefreshFieldAssignBorrows { base, field, value } => {
                self.refresh_field_assign_borrows(table, base, field, value);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckPathFieldAssign { target_expr, span } => {
                self.check_path_field_assign(table, target_expr, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::ClearPathFieldMoved(target_expr) => {
                self.clear_path_field_moved(table, target_expr);
                BorrowCheckResult::None
            }
            BorrowCheckOp::RefreshPathFieldAssignBorrows { target_expr, value } => {
                self.refresh_path_field_assign_borrows(table, target_expr, value);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckIndexAssign { base, span } => {
                self.check_index_assign(table, base, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::RefreshIndexAssignBorrows { base, value } => {
                self.refresh_index_assign_borrows(table, base, value);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckDerefAssign { target, span } => {
                self.check_deref_assign(table, target, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckVarRead { sym, span } => {
                self.check_var_read(table, sym, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckFieldRead {
                base,
                field,
                allow_partial_base,
                span,
            } => {
                self.check_field_read(table, base, field, allow_partial_base, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckIndexRead { base, span } => {
                self.check_index_read(table, base, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckNestedFieldPathRead {
                base,
                fields,
                allow_partial_base,
                span,
            } => {
                let _ = self.check_nested_field_path_read(
                    table,
                    base,
                    fields,
                    allow_partial_base,
                    span,
                    report,
                );
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckNotMovedWhole {
                sym,
                span,
                action_desc,
            } => {
                let _ = self.check_not_moved_whole(table, sym, span, action_desc, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::AcquireVarLoan {
                kind,
                target,
                holder,
                span,
            } => {
                self.acquire_var_loan(table, kind, target, holder, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::AcquireFieldLoan {
                kind,
                base,
                field,
                holder,
                span,
            } => {
                self.acquire_field_loan(table, kind, base, field, holder, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::AcquireScopedIterLoan { target, span } => {
                BorrowCheckResult::Bit(self.acquire_scoped_iter_loan(table, target, span, report))
            }
            BorrowCheckOp::AcquireContainerMutHandleLoan {
                container_sym,
                arg_sym,
                span,
            } => {
                self.acquire_container_mut_handle_loan(table, container_sym, arg_sym, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckMatch {
                scrutinee,
                scrut_ty,
                arms,
                span,
            } => {
                self.check_match(table, scrutinee, scrut_ty, arms, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::BindPatternArm {
                arm,
                mut_mask,
                ref_mask,
                scrut_ty,
                payload_info,
                is_borrowed_scrut,
                scrut_is_mut,
            } => BorrowCheckResult::MatchBindings(self.bind_pattern_arm(
                table,
                arm,
                mut_mask,
                ref_mask,
                scrut_ty,
                payload_info,
                is_borrowed_scrut,
                scrut_is_mut,
            )),
            BorrowCheckOp::BindExtendedBindings {
                bindings,
                mutable,
                span,
            } => {
                self.bind_extended_bindings(bindings, mutable, span);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckPatternRefMutScrutinee {
                scrutinee,
                payload_info,
                span,
            } => {
                self.check_pattern_ref_mut_scrutinee(table, scrutinee, payload_info, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckTryBorrowedNonCopy { inner, span } => {
                self.check_try_borrowed_non_copy(table, inner, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckMethodViewCall {
                callee,
                base,
                summary,
                call_borrow,
                span,
            } => {
                self.check_method_view_call(table, callee, base, summary, call_borrow, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckVecMutate { method, base, span } => {
                self.check_vec_mutate(table, method, base, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckVecMutateField {
                method,
                base,
                fields,
                span,
            } => {
                self.check_vec_mutate_field(table, method, base, fields, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::CheckClosureCallAccess {
                sym,
                requires_mut,
                span,
            } => {
                self.check_closure_call_access(table, sym, requires_mut, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::VerifyTypeHasField {
                ty,
                base_sym,
                field,
                span,
            } => {
                self.verify_type_has_field(table, ty, base_sym, field, span, report);
                BorrowCheckResult::None
            }
            BorrowCheckOp::ReportImmutableError {
                code,
                sym,
                name,
                span,
                message,
                label_msg,
            } => {
                self.report_immutable_error(report, code, sym, name, span, message, label_msg);
                BorrowCheckResult::None
            }
        }
    }

    /// Evaluates a read-only type, borrow-kind, move-state, or origin query.
    pub(in crate::sema) fn query<'a>(
        &'a self,
        table: &AstTable,
        q: BorrowQuery<'a>,
    ) -> BorrowQueryResult<'a> {
        match q {
            BorrowQuery::InferExprType(eid) => {
                BorrowQueryResult::Type(self.infer_expr_type(table, eid))
            }
            BorrowQuery::InferMatchPayload(eid) => {
                BorrowQueryResult::Payload(self.infer_match_payload_info(table, eid))
            }
            BorrowQuery::LookupVarType(sym) => BorrowQueryResult::Type(self.lookup_var_type(sym)),
            BorrowQuery::ExprBorrowedKind(eid, depth) => {
                BorrowQueryResult::Borrow(self.expr_borrowed_kind(table, eid, depth))
            }
            BorrowQuery::ExprFieldChainBorrowKind(eid) => {
                BorrowQueryResult::Borrow(self.expr_field_chain_borrow_kind(table, eid))
            }
            BorrowQuery::ExprIsBorrowedPlace(eid) => {
                BorrowQueryResult::Bool(self.expr_is_borrowed_place_impl(table, eid))
            }
            BorrowQuery::FieldRefKindAlongPath(base, fields) => {
                BorrowQueryResult::Borrow(self.field_ref_kind_along_path(table, base, fields))
            }
            BorrowQuery::ArrayElemRefKind(base) => {
                BorrowQueryResult::Borrow(self.array_elem_ref_kind(base))
            }
            BorrowQuery::IsRefVar(sym) => BorrowQueryResult::Bool(self.is_ref_var(sym)),
            BorrowQuery::RefKind(sym) => BorrowQueryResult::Borrow(self.ref_kind(sym)),
            BorrowQuery::DeclSpan(sym) => BorrowQueryResult::Span(self.decl_span(sym)),
            BorrowQuery::VarWasMovedInScope(sym) => {
                BorrowQueryResult::Bool(self.var_was_moved_in_scope(sym))
            }
            BorrowQuery::UnderlyingTypeIsNonCopy(sym) => {
                BorrowQueryResult::Bool(self.underlying_type_is_non_copy(table, sym))
            }
            BorrowQuery::VarIsNonCopy(sym) => {
                BorrowQueryResult::Bool(self.var_is_non_copy(table, sym))
            }
            BorrowQuery::IsDeclaredVar(sym) => BorrowQueryResult::Bool(self.is_declared_var(sym)),
            BorrowQuery::IsNonRefDeclaredLocal(sym) => {
                BorrowQueryResult::Bool(self.is_non_ref_declared_local(sym))
            }
            BorrowQuery::VarScopeDepth(sym) => BorrowQueryResult::Usize(self.var_scope_depth(sym)),
            BorrowQuery::MinEffectiveStoreDepth(sym, deref) => {
                BorrowQueryResult::Usize(self.min_effective_store_depth(sym, deref))
            }
            BorrowQuery::MutOriginsOf(sym) => BorrowQueryResult::Origins(self.mut_origins_of(sym)),
            BorrowQuery::GetExprMutOrigins(eid) => {
                BorrowQueryResult::Origins(self.get_expr_mut_origins(eid))
            }
            BorrowQuery::MakeMutOrigin(sym) => BorrowQueryResult::Origin(self.make_mut_origin(sym)),
            BorrowQuery::ActiveAsyncLoans => {
                BorrowQueryResult::AsyncLoans(self.collect_active_async_loans())
            }
            BorrowQuery::StmtTempLoansLen => {
                BorrowQueryResult::Usize(self.stmt_temp_loans.len())
            }
        }
    }
}

impl SemaBorrowEnv for BorrowChecker {
    fn infer_expr_ty(&self, table: &AstTable, expr_id: ExprId) -> Option<TypeId> {
        self.infer_expr_type(table, expr_id)
    }

    fn expr_borrowed_kind(&self, table: &AstTable, expr_id: ExprId) -> Option<BorrowKind> {
        self.expr_borrowed_kind(table, expr_id, 0)
    }

    fn lookup_var_ty(&self, sym: SymbolId) -> Option<TypeId> {
        self.lookup_var_type(sym)
    }

    fn is_in_unsafe(&self) -> bool {
        self.is_in_unsafe()
    }

    fn is_ref_var(&self, sym: SymbolId) -> bool {
        self.is_ref_var(sym)
    }

    fn is_var_mutable(&self, sym: SymbolId) -> bool {
        self.lookup_var_bit(sym)
            .is_some_and(|b| self.is_binding_mutably_accessible(sym, b))
    }

    fn ref_kind(&self, sym: SymbolId) -> Option<BorrowKind> {
        self.ref_kind(sym)
    }

    fn is_declared_var(&self, sym: SymbolId) -> bool {
        self.is_declared_var(sym)
    }

    fn env_check_var_read(
        &mut self,
        table: &AstTable,
        sym: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.check_var_read(table, sym, span, report);
    }

    fn env_verify_type_has_field(
        &mut self,
        table: &AstTable,
        ty: TypeId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_type_has_field(table, ty, None, field, span, report);
    }

    fn env_check_var_assign_writable(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.check_var_assign_writable(table, target, span, report);
    }
}
