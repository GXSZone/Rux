//! # DP3 `sema::borrow` — Causal Polonius NLL Split-Borrow and Ownership Engine
//!
//! Boundary invariant: strictly downward-only on `super::{diagnostic, pattern, type_info, view_mask}`
//! and `crate::core`. Submodules form an acyclic DAG:
//! `scope -> {path, cast} -> env -> place -> mod`.

mod cast;
mod env;
mod path;
mod place;
mod scope;

pub(in crate::sema) use scope::{BorrowChecker, BranchStateSnapshot, MutBorrowOrigin};

use super::diagnostic::SemaReport;
use super::pattern::check_match_exhaustiveness;
use super::type_info::is_type_copy;
use super::view_mask::MethodViewSummary;
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, MAX_MATCH_BINDINGS};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

/// Control-flow, lexical scope, NLL release, and mutable-origin update operations
/// executed against `BorrowChecker`.
pub(in crate::sema) enum FlowOp<'a> {
    EnterScope,
    ExitScope,
    ReleaseExpiredNll(usize),
    BeginLetInit(SymbolId),
    RecordUse(SymbolId, usize, Option<usize>),
    RegisterParam(SymbolId, TypeId, Option<BorrowKind>, bool, Span),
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
    IsInUnsafe,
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
            } => BorrowCheckResult::MatchBindings(self.bind_pattern_arm(
                table,
                arm,
                mut_mask,
                ref_mask,
                scrut_ty,
                payload_info,
                is_borrowed_scrut,
            )),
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
            BorrowQuery::IsInUnsafe => BorrowQueryResult::Bool(self.is_in_unsafe()),
        }
    }

    fn check_match(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
        scrut_ty: Option<TypeId>,
        arms: &[MatchArm],
        span: Span,
        report: &mut SemaReport,
    ) {
        check_match_exhaustiveness(
            table,
            &self.var_enums,
            scrutinee,
            scrut_ty,
            arms,
            span,
            report,
        );
    }

    fn bind_pattern_arm(
        &mut self,
        table: &AstTable,
        arm: &MatchArm,
        mut_mask: u8,
        ref_mask: u8,
        scrut_ty: Option<TypeId>,
        payload_info: Option<(TypeId, bool)>,
        is_borrowed_scrut: bool,
    ) -> [bool; MAX_MATCH_BINDINGS] {
        let mut non_copy_flags = [false; MAX_MATCH_BINDINGS];
        let edef_opt = scrut_ty
            .and_then(|t| match t.classify() {
                TypeKind::Enum(eidx) => table.enums.get(eidx),
                _ => None,
            })
            .or_else(|| {
                if arm.enum_name != SymbolId::NONE {
                    table.enums.iter().find(|e| e.name == arm.enum_name)
                } else {
                    None
                }
            });
        let generic_dyn_override = edef_opt.is_some_and(|ed| {
            let en = table.symbols.resolve(ed.name);
            en == "Option" || en == "Result"
        }) && payload_info
            .is_some_and(|(t, bor)| t != TypeId::I32 || bor);
        let vdef_opt = edef_opt.and_then(|ed| ed.variants.iter().find(|v| v.name == arm.variant_name));

        for i in 0..(arm.binding_count as usize).min(arm.bindings.len()) {
            let bsym = arm.bindings[i];
            if bsym != SymbolId::NONE {
                let (pty, is_bor) = if generic_dyn_override && i == 0 {
                    let (t, b) = payload_info.unwrap();
                    (Some(t), b || is_borrowed_scrut)
                } else if let Some(vdef) = vdef_opt {
                    let vty = vdef
                        .payload_types
                        .get(i)
                        .copied()
                        .filter(|&t| t != TypeId::UNKNOWN)
                        .or_else(|| if i == 0 { payload_info.map(|(t, _)| t) } else { None });
                    let bor = is_borrowed_scrut || (i == 0 && payload_info.is_some_and(|(_, b)| b));
                    (vty, bor)
                } else {
                    let vty = if i == 0 { payload_info.map(|(t, _)| t) } else { None };
                    let bor = is_borrowed_scrut || (i == 0 && payload_info.is_some_and(|(_, b)| b));
                    (vty, bor)
                };
                let eff_ty = pty.unwrap_or(TypeId::UNKNOWN);
                let is_mut = (mut_mask & (1u8 << i)) != 0;
                let is_ref_bind = (ref_mask & (1u8 << i)) != 0;
                let eff_bk = eff_ty.borrow_kind();
                let is_bor_eff = is_bor || is_ref_bind || eff_bk.is_some();
                self.declare_let(bsym, is_mut, eff_ty, None, None, arm.span);
                if is_ref_bind || eff_bk.is_some() || (is_bor_eff && !is_type_copy(table, eff_ty)) {
                    let rk = eff_bk.unwrap_or(if is_ref_bind && is_mut {
                        BorrowKind::Mutable
                    } else {
                        BorrowKind::Shared
                    });
                    self.ref_kinds.insert(bsym, rk);
                }
                non_copy_flags[i] =
                    !is_bor_eff && eff_ty != TypeId::UNKNOWN && !is_type_copy(table, eff_ty);
            }
        }
        non_copy_flags
    }

    fn check_pattern_ref_mut_scrutinee(
        &mut self,
        table: &AstTable,
        scrutinee: ExprId,
        payload_info: Option<(TypeId, bool)>,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.check_pattern_ref_mut_expr(table, scrutinee, payload_info, span, report);
    }

    fn check_pattern_ref_mut_expr(
        &mut self,
        table: &AstTable,
        expr_id: ExprId,
        payload_info: Option<(TypeId, bool)>,
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::Var(sym) => {
                let bit = self.ensure_var_bit(sym);
                let name = table.symbols.resolve(sym);
                if !self.is_binding_mutably_accessible(sym, bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable, as it is not declared as mutable",
                        name
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        sym,
                        name,
                        span,
                        msg,
                        "cannot borrow as mutable in `ref mut` pattern",
                    );
                } else if self.mutable_loans.contains(bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable more than once at a time",
                        name
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0499",
                        bit,
                        span,
                        msg,
                        "second mutable borrow in `ref mut` pattern",
                    );
                } else if self.shared_loans.contains(bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable because it is also borrowed as immutable",
                        name
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0502",
                        bit,
                        span,
                        msg,
                        "mutable borrow in `ref mut` pattern conflicts with active shared loan",
                    );
                }
            }
            ExprView::Deref(inner) => {
                self.check_pattern_ref_mut_expr(table, inner, payload_info, span, report);
            }
            ExprView::Borrow { kind, target } => {
                if kind == BorrowKind::Shared {
                    let tname = table.symbols.resolve(target);
                    let msg = format!(
                        "Cannot borrow `{}` as mutable behind `&` shared reference",
                        tname
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        target,
                        tname,
                        span,
                        msg,
                        "cannot borrow as mutable behind shared reference",
                    );
                }
            }
            ExprView::BorrowField { kind, base, .. } => {
                if kind == BorrowKind::Shared {
                    let bname = table.symbols.resolve(base);
                    let msg = format!(
                        "Cannot borrow field of `{}` as mutable behind `&` shared reference",
                        bname
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        bname,
                        span,
                        msg,
                        "cannot borrow as mutable behind shared reference",
                    );
                }
            }
            ExprView::FieldAccess { base, .. } => {
                self.check_pattern_ref_mut_expr(table, base, None, span, report);
            }
            ExprView::ArrayIndex { base, .. } => {
                let bit = self.ensure_var_bit(base);
                let name = table.symbols.resolve(base);
                if !self.is_binding_mutably_accessible(base, bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable, as it is not declared as mutable",
                        name
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        name,
                        span,
                        msg,
                        "cannot borrow indexed element as mutable",
                    );
                }
            }
            ExprView::SliceIndex { base, .. } => {
                self.check_pattern_ref_mut_expr(table, base, None, span, report);
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = table.symbols.resolve(callee);
                let args = table.pod.expr_list(list_start, arg_count);
                if cname == "__elem_borrow" {
                    if let Some(&arg0) = args.first() {
                        self.check_pattern_ref_mut_expr(table, arg0, None, span, report);
                    }
                } else if cname == "HashMap::get" || payload_info.is_some_and(|(_, bor)| bor) {
                    report.push_simple(
                        "E0596",
                        "Cannot borrow shared reference as mutable in `ref mut` pattern".to_string(),
                        span,
                    );
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn expr_is_borrowed_place(&self, table: &AstTable, expr_id: ExprId) -> bool {
        self.expr_is_borrowed_place_impl(table, expr_id)
    }

    fn check_try_borrowed_non_copy(
        &self,
        table: &AstTable,
        inner: ExprId,
        span: Span,
        report: &mut SemaReport,
    ) {
        if !self.expr_is_borrowed_place(table, inner) {
            return;
        }
        let inner_ty = self.infer_expr_type(table, inner).map(|t| t.strip_ref());
        let payload_info = self.infer_match_payload_info(table, inner);
        let non_copy_enum =
            inner_ty.is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t));
        let non_copy_payload = payload_info
            .is_some_and(|(pty, _)| pty != TypeId::UNKNOWN && !is_type_copy(table, pty));
        if non_copy_enum || non_copy_payload {
            report.push_rich(
                "E0507",
                "Cannot move out of borrowed value with `?` operator".to_string(),
                span,
                Vec::new(),
                Some("borrowed `Result`/`Option` contains non-Copy payload".to_string()),
                None,
            );
        }
    }


    #[allow(clippy::too_many_arguments)]
    fn report_field_view_conflict(
        &self,
        table: &AstTable,
        report: &mut SemaReport,
        mname: &str,
        bname: &str,
        fname: &str,
        fbit: u32,
        reads: bool,
        writes: bool,
        span: Span,
    ) -> bool {
        if writes && self.mutable_loans.contains(fbit) {
            let msg = format!(
                "Cannot call `{}`: mutates `{}.{}` while already mutably borrowed",
                mname, bname, fname
            );
            let desc = format!(
                "method `{}` mutates `{}.{}` which is already mutably borrowed",
                mname, bname, fname
            );
            self.report_loan_conflict(table, report, "E0499", fbit, span, msg, &desc);
            return true;
        }
        if writes && self.shared_loans.contains(fbit) {
            let msg = format!(
                "Cannot call `{}`: mutates `{}.{}` while immutably borrowed",
                mname, bname, fname
            );
            let desc = format!(
                "method `{}` mutates `{}.{}` while immutably borrowed",
                mname, bname, fname
            );
            self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
            return true;
        }
        if reads && self.mutable_loans.contains(fbit) {
            let msg = format!(
                "Cannot call `{}`: reads `{}.{}` while mutably borrowed",
                mname, bname, fname
            );
            let desc = format!(
                "method `{}` reads `{}.{}` while mutably borrowed",
                mname, bname, fname
            );
            self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn check_method_view_call(
        &mut self,
        table: &AstTable,
        callee: SymbolId,
        base: SymbolId,
        summary: &MethodViewSummary,
        call_borrow: Option<BorrowKind>,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = self.ensure_var_bit(base);
        let bname = table.symbols.resolve(base);
        let mname = table.symbols.resolve(callee);

        if !self.check_not_moved(table, base, span, "method called here after move", report) {
            return;
        }
        if (summary.receiver_borrow == Some(BorrowKind::Mutable)
            && !self.is_binding_mutably_accessible(base, bbit))
            || (call_borrow == Some(BorrowKind::Shared)
                && (summary.receiver_borrow == Some(BorrowKind::Mutable) || summary.any_write()))
        {
            let msg = format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, mname);
            self.report_immutable_error(
                report,
                "E0596",
                base,
                bname,
                span,
                msg,
                "cannot invoke `&mut self` method on immutable receiver",
            );
        }
        if self.mutable_loans.contains(bbit)
            || (summary.any_write() && self.shared_loans.contains(bbit))
        {
            let msg = format!(
                "Cannot invoke `{}` on `{}` while whole struct is borrowed",
                mname, bname
            );
            self.report_loan_conflict(
                table,
                report,
                "E0502",
                bbit,
                span,
                msg,
                "conflicting method receiver borrow",
            );
            return;
        }

        let resolved_sidx = summary
            .struct_idx
            .or_else(|| self.var_structs.get(&base).copied())
            .or_else(|| {
                self.var_types.get(&base).and_then(|ty| match ty.classify() {
                    TypeKind::Struct(idx) => Some(idx),
                    _ => None,
                })
            });

        let mut had_conflict = false;
        if let Some(sdef) = resolved_sidx.and_then(|idx| table.structs.get(idx)) {
            for (ord, fdef) in sdef.fields.iter().enumerate() {
                let (reads, writes) = summary.accesses_field_pos(ord);
                if !writes && !reads {
                    continue;
                }
                let Some(&fbit) = self.field_bits.get(&(base, fdef.name)) else {
                    continue;
                };
                let fname = table.symbols.resolve(fdef.name);
                if self.report_field_view_conflict(
                    table, report, mname, bname, fname, fbit, reads, writes, span,
                ) {
                    had_conflict = true;
                }
            }
        } else if summary.is_external_sig {
            let writes = summary.any_write();
            let reads = summary.any_read();
            if writes || reads {
                let mut active_fields: Vec<(SymbolId, u32)> = self
                    .field_bits
                    .iter()
                    .filter_map(|(&(b, f), &bit)| (b == base).then_some((f, bit)))
                    .collect();
                active_fields.sort_by_key(|&(_, bit)| bit);
                for (fsym, fbit) in active_fields {
                    let fname = table.symbols.resolve(fsym);
                    if self.report_field_view_conflict(
                        table, report, mname, bname, fname, fbit, reads, writes, span,
                    ) {
                        had_conflict = true;
                    }
                }
            }
        }
        if !had_conflict && self.any_field_loaned(base, true, true).is_some() {
            report.interproc_view_borrows += 1;
        }
    }

    fn check_vec_mutate(
        &mut self,
        table: &AstTable,
        method: &str,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = self.ensure_var_bit(base);
        let bname = table.symbols.resolve(base);
        if !self.check_not_moved(table, base, span, "value mutated here after move", report) {
            return;
        }
        if !self.is_binding_mutably_accessible(base, bbit) {
            let msg = format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, method);
            self.report_immutable_error(
                report,
                "E0596",
                base,
                bname,
                span,
                msg,
                "cannot mutate immutable receiver",
            );
        }
        if self.mutable_loans.contains(bbit) {
            let msg = format!(
                "Cannot borrow `{}` as mutable more than once at a time (`{}`)",
                bname, method
            );
            let desc = format!(
                "`{}` mutates/reallocates `{}` while already mutably borrowed",
                method, bname
            );
            self.report_loan_conflict(table, report, "E0499", bbit, span, msg, &desc);
        } else if self.shared_loans.contains(bbit) {
            let msg = format!(
                "Cannot borrow `{}` as mutable (`{}`) because it is also borrowed as immutable",
                bname, method
            );
            let desc = format!(
                "`{}` may reallocate `{}` while an element reference is still live",
                method, bname
            );
            self.report_loan_conflict(table, report, "E0502", bbit, span, msg, &desc);
        }
    }

    fn check_vec_mutate_field(
        &mut self,
        table: &AstTable,
        method: &str,
        base: SymbolId,
        fields: &[SymbolId],
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some(&first_field) = fields.first() else {
            return;
        };
        let bbit = self.ensure_var_bit(base);
        if !self.check_not_moved_whole(table, base, span, "field mutated here after move", report) {
            return;
        }
        let fbit = self.field_bit(base, first_field);
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(first_field);
        if self.moved_vars.contains(fbit) {
            let msp = self.move_origins.get(&fbit).copied();
            self.emit_e0382_moved_at(
                table,
                base,
                msp,
                span,
                true,
                "moved field mutated here",
                report,
            );
            return;
        }
        if fields.len() >= 2 {
            if let Some(msp) = self.nested_ancestor_moved(base, fields) {
                self.emit_e0382_moved_at(
                    table,
                    base,
                    Some(msp),
                    span,
                    true,
                    "moved field mutated here",
                    report,
                );
                return;
            }
        }
        match self.field_ref_kind_along_path(table, base, fields) {
            Some(BorrowKind::Shared) => {
                let msg = format!(
                    "Cannot borrow `{}.{}` as mutable for `{}` behind `&` shared reference",
                    bname, fname, method
                );
                self.report_immutable_error(
                    report,
                    "E0596",
                    base,
                    bname,
                    span,
                    msg,
                    "cannot mutate behind shared reference",
                );
            }
            Some(BorrowKind::Mutable) => {}
            None => {
                if !self.is_binding_mutably_accessible(base, bbit) {
                    let msg = format!(
                        "Cannot borrow immutable `{}.{}` as mutable for `{}`",
                        bname, fname, method
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        bname,
                        span,
                        msg,
                        "cannot mutate field of immutable struct",
                    );
                }
            }
        }
        let mut_conflict = if self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = mut_conflict {
            let msg = format!(
                "Cannot borrow `{}.{}` as mutable more than once (`{}`)",
                bname, fname, method
            );
            self.report_loan_conflict(
                table,
                report,
                "E0499",
                cbit,
                span,
                msg,
                "field mutation conflicts with mutable borrow",
            );
            return;
        }
        let shr_conflict = if self.shared_loans.contains(fbit) {
            Some(fbit)
        } else if self.shared_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = shr_conflict {
            let msg = format!(
                "Cannot borrow `{}.{}` as mutable (`{}`) while immutably borrowed",
                bname, fname, method
            );
            self.report_loan_conflict(
                table,
                report,
                "E0502",
                cbit,
                span,
                msg,
                "collection mutation conflicts with active element borrow",
            );
        }
    }

}
