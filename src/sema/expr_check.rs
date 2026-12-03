//! Expression, pattern-arm, call, and mutable-receiver path type/borrow checking
//! for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on `super::{borrow, diagnostic, ownership, type_info, view_mask}`
//! and `crate::core` (never imports `super::SemaAnalyzer`).

use super::borrow::{BorrowCheckOp, BorrowCheckResult, BorrowChecker, BorrowQuery, BorrowQueryResult, FlowOp, FlowResult};
use super::diagnostic::SemaReport;
use super::float_check::{
    check_float_binary, check_float_call, check_float_cast, check_float_struct_init,
    check_float_unary_neg, check_int64_binary, check_int64_cast,
};
use super::mut_origins::{
    bind_match_arm_mut_origins, check_and_merge_path_assign_origins, extract_store_root_sym,
    record_block_mut_origins, record_match_arm_mut_origins,
};
use super::ownership::{
    apply_call_arg_ownership, consume_collection_value_arg, emit_index_move_error,
    extract_field_path, extract_index_root, is_builtin_callee, verify_call_target,
};
use super::type_info::{describe_type, is_type_copy};
use super::unsafe_check::{
    check_atomic_call, check_inline_asm, check_intrinsic_call, check_raw_addr_of,
    check_raw_ptr_binary, check_raw_ptr_cast, check_raw_ptr_pair_compat, check_transmute,
    check_union_borrow_field, check_union_field_read, check_union_init, check_unsafe_and_ptr_call,
    check_unsafe_deref, effective_expr_ty_with_ref, is_atomic_builtin_callee,
};
use super::view_mask::ViewMaskIndex;
use crate::core::cold_meta::AsmDir;
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

pub(super) type StmtCheckerFn = fn(
    &AstTable,
    &ViewMaskIndex,
    usize,
    usize,
    bool,
    &mut BorrowChecker,
    &mut SemaReport,
);

#[derive(Clone, Copy)]
pub(super) struct ExprCheckCtx {
    assigned_to: Option<SymbolId>,
    allow_partial_base: bool,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
}

impl ExprCheckCtx {
    pub(super) fn new(
        assigned_to: Option<SymbolId>,
        in_loop: bool,
        check_stmts: StmtCheckerFn,
    ) -> Self {
        Self {
            assigned_to,
            allow_partial_base: false,
            in_loop,
            check_stmts,
        }
    }

    fn with_partial(self, allow_partial_base: bool) -> Self {
        Self {
            allow_partial_base,
            ..self
        }
    }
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
    let Some(arg_ty) = (match checker.query(table, BorrowQuery::InferExprType(arg0)) { BorrowQueryResult::Type(t) => t, _ => None }) else {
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

pub(super) fn array_elem_types_compatible(
    table: &AstTable,
    checker: &BorrowChecker,
    expected: TypeId,
    actual: TypeId,
    exp_eid: ExprId,
    act_eid: ExprId,
) -> bool {
    if expected == actual
        || matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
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
                let sub_ty = match checker.query(table, BorrowQuery::InferExprType(sub_eid)) { BorrowQueryResult::Type(t) => t, _ => None }.unwrap_or(ae);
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
                && match checker.query(table, BorrowQuery::ExprBorrowedKind(act_eid, 0)) { BorrowQueryResult::Borrow(b) => b, _ => None } == Some(BorrowKind::Shared)
            {
                return false;
            }
            return expected.borrow_kind().is_some()
                && (actual.is_explicit_ref()
                    || match checker.query(table, BorrowQuery::ExprBorrowedKind(act_eid, 0)) { BorrowQueryResult::Borrow(b) => b, _ => None }.is_some());
        }
    }
    let view = table.pod.expr_node(act_eid).map(|(v, _)| v);
    if expected.is_integer()
        && actual.is_integer()
        && (matches!(view, Some(ExprView::IntLit(_)))
            || (expected.is_64bit_int() && matches!(view, Some(ExprView::Int64Lit { .. }))))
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

fn check_elem_borrow_path_indices_and_fields(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    loan_arg: ExprId,
    path_expr: ExprId,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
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
                check_expr_in(table, view_masks, index, in_loop, check_stmts, checker, report);
                cur = base;
            }
            ExprView::ArrayIndex { index, .. } => {
                check_expr_in(table, view_masks, index, in_loop, check_stmts, checker, report);
                break;
            }
            ExprView::Deref(inner) => {
                cur = inner;
            }
            _ => break,
        }
    }
    for (base_eid, field, sp) in outer_fields.into_iter().rev() {
        if let Some(base_ty) = match checker.query(table, BorrowQuery::InferExprType(base_eid)) { BorrowQueryResult::Type(t) => t, _ => None } {
            checker.check(table, BorrowCheckOp::VerifyTypeHasField { ty: base_ty, base_sym: None, field: field, span: sp }, report);
        }
    }
}

#[inline]
pub(super) fn check_expr_in(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    check_expr_ctx(
        table,
        view_masks,
        expr_id,
        ExprCheckCtx::new(None, in_loop, check_stmts),
        checker,
        report,
    );
}

fn check_expr(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    assigned_to: Option<SymbolId>,
    check_stmts: StmtCheckerFn,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) {
    check_expr_ctx(
        table,
        view_masks,
        expr_id,
        ExprCheckCtx::new(assigned_to, false, check_stmts),
        checker,
        report,
    );
}

pub(super) fn check_expr_ctx(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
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
        check_stmts,
    } = ctx;
    match expr {
        ExprView::Var(sym) => {
            checker.check(table, BorrowCheckOp::CheckVarRead { sym: sym, span: sp }, report);
        }
        ExprView::FieldAccess { base, field } => {
            if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                checker.check(table, BorrowCheckOp::CheckFieldRead { base: bsym, field: field, allow_partial_base: allow_partial_base, span: sp }, report);
            } else {
                check_expr_ctx(
                    table,
                    view_masks,
                    base,
                    ctx.with_partial(true),
                    checker,
                    report,
                );
                if let Some(base_ty) = match checker.query(table, BorrowQuery::InferExprType(base)) { BorrowQueryResult::Type(t) => t, _ => None } {
                    checker.check(table, BorrowCheckOp::VerifyTypeHasField { ty: base_ty, base_sym: None, field: field, span: sp }, report);
                }
                if let Some((root_sym, fields)) = extract_field_path(table, expr_id) {
                    let _ = checker.check(table, BorrowCheckOp::CheckNestedFieldPathRead { base: root_sym, fields: &fields, allow_partial_base: allow_partial_base, span: sp }, report);
                }
            }
            check_union_field_read(table, checker, base, field, sp, report);
        }
        ExprView::ArrayIndex { base, index } => {
            checker.check(table, BorrowCheckOp::CheckIndexRead { base: base, span: sp }, report);
            check_expr(table, view_masks, index, None, check_stmts, checker, report);
        }
        ExprView::SliceLen(inner) => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
        }
        ExprView::Cast { expr: inner, ty } => {
            let inner_assigned = if ty.is_raw_ptr() { None } else { assigned_to };
            check_expr(table, view_masks, inner, inner_assigned, check_stmts, checker, report);
            check_float_cast(table, checker, inner, ty, sp, report);
            check_raw_ptr_cast(table, checker, inner, ty, sp, report);
            check_int64_cast(table, checker, inner, ty, sp, report);
        }
        ExprView::Transmute { expr: inner, target_ty } => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
            check_transmute(table, checker, inner, target_ty, sp, report);
        }
        ExprView::FloatLit { .. } => {}
        ExprView::UnaryNeg(inner) => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
            check_float_unary_neg(table, checker, inner, sp, report);
        }
        ExprView::Try(inner) => {
            check_expr(table, view_masks, inner, None, check_stmts, checker, report);
            checker.check(table, BorrowCheckOp::CheckTryBorrowedNonCopy { inner: inner, span: sp }, report);
        }
        ExprView::SubSlice { base, start, end } => {
            check_expr(table, view_masks, base, None, check_stmts, checker, report);
            check_expr(table, view_masks, start, None, check_stmts, checker, report);
            check_expr(table, view_masks, end, None, check_stmts, checker, report);
        }
        ExprView::SliceIndex { base, index } => {
            check_expr_ctx(
                table,
                view_masks,
                base,
                ctx,
                checker,
                report,
            );
            check_expr_in(table, view_masks, index, in_loop, check_stmts, checker, report);
        }
        ExprView::Borrow { kind, target } => {
            checker.check(table, BorrowCheckOp::AcquireVarLoan { kind: kind, target: target, holder: assigned_to, span: sp }, report);
        }
        ExprView::BorrowField { kind, base, field } => {
            check_union_borrow_field(table, checker, base, field, sp, report);
            checker.check(table, BorrowCheckOp::AcquireFieldLoan { kind: kind, base: base, field: field, holder: assigned_to, span: sp }, report);
        }
        ExprView::Deref(t) => {
            check_expr_ctx(
                table,
                view_masks,
                t,
                ctx,
                checker,
                report,
            );
            check_unsafe_deref(table, checker, t, sp, report);
        }
        ExprView::UnsafeBlock(inner) => {
            checker.flow(FlowOp::EnterUnsafe);
            check_expr_ctx(table, view_masks, inner, ctx, checker, report);
            checker.flow(FlowOp::ExitUnsafe);
        }
        ExprView::RawAddrOf { is_mut, target } => {
            check_raw_addr_of(table, checker, is_mut, target, sp, report);
        }
        ExprView::UnionInit {
            union_name,
            field,
            value,
        } => {
            check_expr(table, view_masks, value, None, check_stmts, checker, report);
            check_union_init(table, checker, union_name, field, value, sp, report);
        }
        ExprView::SizeOf(_) | ExprView::AlignOf(_) => {}
        ExprView::Binary { op, lhs, rhs } => {
            check_expr(table, view_masks, lhs, None, check_stmts, checker, report);
            check_expr(table, view_masks, rhs, None, check_stmts, checker, report);
            check_float_binary(table, checker, op, lhs, rhs, sp, report);
            check_raw_ptr_binary(table, checker, op, lhs, rhs, sp, report);
            check_int64_binary(table, checker, op, lhs, rhs, sp, report);
        }
        ExprView::StructInit {
            struct_name,
            list_start,
            list_len,
        } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                if let Some(idx_root) = extract_index_root(table, item) {
                    if match checker.query(table, BorrowQuery::InferExprType(item)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
                        !matches!(
                            t,
                            TypeId::REF_I32 | TypeId::MUT_REF_I32 | TypeId::STR | TypeId::BYTES
                        ) && !is_type_copy(table, t)
                    }) {
                        emit_index_move_error(table, idx_root, sp, report);
                    }
                }
            }
            check_float_struct_init(table, checker, struct_name, list_start, list_len, sp, report);
            if let Some(sdef) = table.structs.iter().find(|s| s.name == struct_name) {
                let sname = table.symbols.resolve(struct_name);
                for (fdef, &item) in sdef
                    .fields
                    .iter()
                    .zip(table.pod.expr_list(list_start, list_len).iter())
                {
                    if let Some(item_ty) = effective_expr_ty_with_ref(table, checker, item) {
                        check_raw_ptr_pair_compat(table, fdef.ty, item_ty, sp, sname, report);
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
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                let item_view = table.pod.expr_node(item).map(|(v, _)| v);
                if let Some(item_ty) = match checker.query(table, BorrowQuery::InferExprType(item)) { BorrowQueryResult::Type(t) => t, _ => None } {
                    if !matches!(item_ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                        if let Some((exp, exp_eid)) = expected_elem {
                            if !array_elem_types_compatible(table, checker, exp, item_ty, exp_eid, item)
                                && !array_elem_types_compatible(table, checker, item_ty, exp, item, exp_eid)
                            {
                                report.push_simple(
                                    "E0308",
                                    format!(
                                        "Mismatched array element types: expected `{}`, found `{}`",
                                        describe_type(table, exp),
                                        describe_type(table, item_ty)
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
                            if !matches!(checker.query(table, BorrowQuery::IsRefVar(sym)), BorrowQueryResult::Bool(true)) {
                                checker.check(table, BorrowCheckOp::CheckMoveSource { source: sym, span: sp }, report);
                            }
                        } else if let Some(ExprView::FieldAccess { .. }) = item_view {
                            if let Some((base_sym, fields)) = extract_field_path(table, item) {
                                checker.check(table, BorrowCheckOp::MarkFieldPathMoved { base: base_sym, fields: &fields, span: sp }, report);
                            }
                        }
                    }
                } else if let Some(idx_root) = extract_index_root(table, item) {
                    if match checker.query(table, BorrowQuery::InferExprType(item)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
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
            if !view_masks.has_external_sig(table, callee) {
                verify_call_target(table, callee, sp, report);
            }
            let call_args = table.pod.expr_list(list_start, arg_count);
            let cname = table.symbols.resolve(callee);
            let builtin = is_builtin_callee(cname);
            if !builtin {
                if let Some(f) = table.functions.iter().find(|f| f.name == callee) {
                    if !f.is_generic && call_args.len() != f.params.len() {
                        report.push_simple(
                            "E0401",
                            format!(
                                "Function `{}` expects {} argument(s), but {} were supplied",
                                cname,
                                f.params.len(),
                                call_args.len()
                            ),
                            sp,
                        );
                    }
                }
            }
            if cname == "__elem_borrow" {
                if call_args.len() == 2 {
                    check_elem_borrow_path_indices_and_fields(
                        table,
                        view_masks,
                        call_args[0],
                        call_args[1],
                        in_loop,
                        check_stmts,
                        checker,
                        report,
                    );
                    check_expr(
                        table,
                        view_masks,
                        call_args[0],
                        assigned_to,
                        check_stmts,
                        checker,
                        report,
                    );
                    return;
                }
                if call_args.len() == 1 {
                    check_expr(table, view_masks, call_args[0], None, check_stmts, checker, report);
                    return;
                }
            }
            if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val")
                && call_args.len() >= 2
            {
                check_expr(
                    table,
                    view_masks,
                    call_args[0],
                    assigned_to,
                    check_stmts,
                    checker,
                    report,
                );
                check_expr(table, view_masks, call_args[1], None, check_stmts, checker, report);
                return;
            }
            if cname == "HashMap::get" {
                if let Some(&first_arg) = call_args.first() {
                    if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                        for &item in &call_args[1..] {
                            check_expr(table, view_masks, item, None, check_stmts, checker, report);
                        }
                        checker.check(table, BorrowCheckOp::AcquireVarLoan { kind: BorrowKind::Shared, target: base_sym, holder: assigned_to, span: sp }, report);
                        return;
                    }
                }
            }
            if matches!(cname, "Option::copied" | "Option::cloned") {
                for &item in call_args {
                    check_expr(table, view_masks, item, None, check_stmts, checker, report);
                }
                return;
            }
            if is_atomic_builtin_callee(cname)
                && !table.functions.iter().any(|f| f.name == callee)
            {
                for &item in call_args {
                    check_expr(table, view_masks, item, None, check_stmts, checker, report);
                }
                check_atomic_call(table, checker, callee, cname, call_args, sp, report);
                return;
            }
            if cname.starts_with("intrinsic::")
                && !table.functions.iter().any(|f| f.name == callee)
            {
                if cname != "intrinsic::needs_drop" {
                    for &item in call_args {
                        check_expr(table, view_masks, item, None, check_stmts, checker, report);
                    }
                }
                check_intrinsic_call(table, checker, cname, call_args, sp, report);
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
                        check_expr(table, view_masks, item, None, check_stmts, checker, report);
                    }
                    let recv_ty = match checker.query(table, BorrowQuery::InferExprType(first_arg)) { BorrowQueryResult::Type(t) => t, _ => None };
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
                    check_mut_receiver_path(
                        table,
                        view_masks,
                        first_arg,
                        cname,
                        sp,
                        in_loop,
                        check_stmts, checker, report, 0);
                    check_float_call(table, checker, callee, cname, call_args, sp, report);
                    return;
                }
            }
            if let Some(&first_arg) = call_args.first() {
                let recv_extract = match table.pod.expr_node(first_arg).map(|(v, _)| v) {
                    Some(ExprView::Var(base_sym)) => Some((base_sym, None)),
                    Some(ExprView::Borrow { kind, target }) => Some((target, Some(kind))),
                    _ => None,
                };
                let base_sidx = recv_extract.and_then(|(base_sym, _)| {
                    match checker.query(table, BorrowQuery::LookupVarType(base_sym)) {
                        BorrowQueryResult::Type(Some(ty)) => match ty.strip_ref().classify() {
                            TypeKind::Struct(idx) => Some(idx),
                            _ => None,
                        },
                        _ => None,
                    }
                });
                if let Some(summary) = view_masks.resolve_call_summary(
                    table,
                    callee,
                    base_sidx,
                    recv_extract.and_then(|(_, bk)| bk),
                ) {
                    if let Some((base_sym, call_borrow)) = recv_extract {
                        for (off, &item) in call_args[1..].iter().enumerate() {
                            check_expr(table, view_masks, item, None, check_stmts, checker, report);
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
                            checker.check(
                                table,
                                BorrowCheckOp::CheckMethodViewCall {
                                    callee,
                                    base: base_sym,
                                    summary: summary.as_ref(),
                                    call_borrow,
                                    span: sp,
                                },
                                report,
                            );
                        } else {
                            check_expr(table, view_masks, first_arg, None, check_stmts, checker, report);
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
                        check_float_call(table, checker, callee, cname, call_args, sp, report);
                        check_unsafe_and_ptr_call(table, checker, callee, cname, call_args, sp, report);
                        return;
                    } else if summary.receiver_borrow == Some(BorrowKind::Mutable) {
                        for (off, &item) in call_args[1..].iter().enumerate() {
                            check_expr(table, view_masks, item, None, check_stmts, checker, report);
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
                        check_mut_receiver_path(
                            table,
                            view_masks,
                            first_arg,
                            cname,
                            sp,
                            in_loop,
                            check_stmts,
                            checker,
                            report,
                            0,
                        );
                        check_float_call(table, checker, callee, cname, call_args, sp, report);
                        check_unsafe_and_ptr_call(table, checker, callee, cname, call_args, sp, report);
                        return;
                    }
                }
            }
            for (arg_idx, &item) in call_args.iter().enumerate() {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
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
            check_float_call(table, checker, callee, cname, call_args, sp, report);
            check_unsafe_and_ptr_call(table, checker, callee, cname, call_args, sp, report);
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                check_expr(table, view_masks, item, None, check_stmts, checker, report);
                if let Some(idx_root) = extract_index_root(table, item) {
                    if match checker.query(table, BorrowQuery::InferExprType(item)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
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
            checker.flow(FlowOp::EnterScope);
            (check_stmts)(
                table,
                view_masks,
                stmt_start as usize,
                stmt_len as usize,
                in_loop,
                checker,
                report,
            );
            if tail != ExprId::NONE {
                check_expr_ctx(
                    table,
                    view_masks,
                    tail,
                    ctx,
                    checker,
                    report,
                );
            }
            record_block_mut_origins(table, expr_id, tail, checker);
            checker.flow(FlowOp::ExitScope);
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            check_expr_in(table, view_masks, scrutinee, in_loop, check_stmts, checker, report);
            let arms = table.pod.match_arms(arm_start, arm_count);
            let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
            let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
            let scrut_ty = match checker.query(table, BorrowQuery::InferExprType(scrutinee)) { BorrowQueryResult::Type(t) => t, _ => None };
            checker.check(table, BorrowCheckOp::CheckMatch { scrutinee: scrutinee, scrut_ty: scrut_ty, arms: arms, span: sp }, report);
            let payload_info = match checker.query(table, BorrowQuery::InferMatchPayload(scrutinee)) { BorrowQueryResult::Payload(p) => p, _ => None };
            let scrut_is_ref = matches!(checker.query(table, BorrowQuery::ExprIsBorrowedPlace(scrutinee)), BorrowQueryResult::Bool(true));
            let scrut_is_deref = matches!(
                table.pod.expr_node(scrutinee).map(|(v, _)| v),
                Some(ExprView::Deref(_))
            );
            let scrut_borrowed = scrut_is_ref || matches!(payload_info, Some((_, true)));
            let scrut_owned_var = match table.pod.expr_node(scrutinee).map(|(v, _)| v) {
                Some(ExprView::Var(s)) if !matches!(checker.query(table, BorrowQuery::IsRefVar(s)), BorrowQueryResult::Bool(true)) && !scrut_borrowed => Some(s),
                _ => None,
            };
            let scrut_owned_field = if scrut_owned_var.is_none() && !scrut_borrowed {
                extract_field_path(table, scrutinee)
                    .filter(|(root, _)| !matches!(checker.query(table, BorrowQuery::IsRefVar(*root)), BorrowQueryResult::Bool(true)))
            } else {
                None
            };
            let is_tag_probe_match = arms.iter().all(|a| {
                matches!(
                    table.pod.expr_node(a.body).map(|(v, _)| v),
                    Some(ExprView::IntLit(_) | ExprView::BoolLit(_))
                )
            });
            checker.flow(FlowOp::ClearExprMutOrigins(expr_id));
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
            let mut arm_snaps = Vec::with_capacity(arms.len());
            for (arm_idx, arm) in arms.iter().enumerate() {
                let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                checker.flow(FlowOp::RestoreBranch(&snap_before));
                let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                let arm_has_ref_mut = (0..bind_cnt).any(|bi| {
                    arm.bindings[bi] != SymbolId::NONE
                        && (ref_mask & (1u8 << bi)) != 0
                        && (mut_mask & (1u8 << bi)) != 0
                });
                if arm_has_ref_mut {
                    checker.check(table, BorrowCheckOp::CheckPatternRefMutScrutinee { scrutinee: scrutinee, payload_info: payload_info, span: arm.span }, report);
                }
                checker.flow(FlowOp::EnterScope);
                let non_copy_flags = match checker.check(table, BorrowCheckOp::BindPatternArm { arm: arm, mut_mask: mut_mask, ref_mask: ref_mask, scrut_ty: scrut_ty, payload_info: payload_info, is_borrowed_scrut: scrut_is_ref }, report) { BorrowCheckResult::MatchBindings(b) => b, _ => [false; crate::core::pod_ast::MAX_MATCH_BINDINGS] };
                bind_match_arm_mut_origins(table, scrutinee, arm, mut_mask, ref_mask, checker);
                if scrut_is_deref && scrut_is_ref && !is_tag_probe_match {
                    for bi in 0..bind_cnt {
                        let bsym = arm.bindings[bi];
                        if bsym != SymbolId::NONE
                            && (ref_mask & (1u8 << bi)) == 0
                            && (mut_mask & (1u8 << bi)) == 0
                            && match checker.query(table, BorrowQuery::LookupVarType(bsym)) { BorrowQueryResult::Type(t) => t, _ => None }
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
                check_expr_in(table, view_masks, arm.body, in_loop, check_stmts, checker, report);
                let arm_moved_payload = !is_tag_probe_match
                    && (scrut_owned_var.is_some() || scrut_owned_field.is_some())
                        && (0..(arm.binding_count as usize).min(arm.bindings.len())).any(
                            |bi| {
                                let bsym = arm.bindings[bi];
                                let is_ref_bind = (ref_mask & (1u8 << bi)) != 0;
                                bsym != SymbolId::NONE
                                    && !is_ref_bind
                                    && !matches!(checker.query(table, BorrowQuery::IsRefVar(bsym)), BorrowQueryResult::Bool(true))
                                    && (non_copy_flags[bi]
                                        || matches!(checker.query(table, BorrowQuery::VarWasMovedInScope(bsym)), BorrowQueryResult::Bool(true)))
                            },
                        );
                record_match_arm_mut_origins(table, expr_id, arm.body, checker);
                checker.flow(FlowOp::ExitScope);
                if arm_moved_payload {
                    if let Some(ssym) = scrut_owned_var {
                        checker.check(table, BorrowCheckOp::MarkVarMoved { source: ssym, span: sp }, report);
                    } else if let Some((root_sym, ref fields)) = scrut_owned_field {
                        checker.check(table, BorrowCheckOp::MarkFieldPathMoved { base: root_sym, fields: fields, span: sp }, report);
                    }
                }
                arm_snaps.push(match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() });
            }
            if !arm_snaps.is_empty() {
                checker.flow(FlowOp::MergeBranches(&arm_snaps));
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            check_expr_in(table, view_masks, cond, in_loop, check_stmts, checker, report);
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
            check_expr_in(table, view_masks, then_expr, in_loop, check_stmts, checker, report);
            let snap_then = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
            checker.flow(FlowOp::RestoreBranch(&snap_before));
            let snap_else = if has_else {
                check_expr_in(table, view_masks, else_expr, in_loop, check_stmts, checker, report);
                match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() }
            } else {
                snap_before
            };
            checker.flow(FlowOp::MergeBranches(&[snap_then, snap_else]));
        }
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx).cloned() {
                for op in &spec.operands {
                    if matches!(op.dir, AsmDir::In | AsmDir::InOut) && op.expr != ExprId::NONE {
                        check_expr(table, view_masks, op.expr, None, check_stmts, checker, report);
                    }
                }
            }
            check_inline_asm(table, checker, asm_idx, sp, report);
        }
        _ => {}
    }
}

pub(super) fn check_mut_receiver_path(
    table: &AstTable,
    view_masks: &ViewMaskIndex,
    expr_id: ExprId,
    cname: &str,
    sp: Span,
    in_loop: bool,
    check_stmts: StmtCheckerFn,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
    depth: usize,
) {
    if expr_id == ExprId::NONE || depth >= 16 {
        return;
    }
    if let Some((base_sym, fields)) = extract_field_path(table, expr_id) {
        checker.check(table, BorrowCheckOp::CheckVecMutateField { method: cname, base: base_sym, fields: &fields, span: sp }, report);
        return;
    }
    if matches!(
        table.pod.expr_node(expr_id).map(|(v, _)| v),
        Some(ExprView::FieldAccess { .. })
    ) {
        match match checker.query(table, BorrowQuery::ExprFieldChainBorrowKind(expr_id)) { BorrowQueryResult::Borrow(b) => b, _ => None } {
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
                    check_expr_in(table, view_masks, index, in_loop, check_stmts, checker, report);
                    let _ = checker.check(table, BorrowCheckOp::CheckNotMovedWhole { sym: base, span: sp, action_desc: "cannot mutate through moved container" }, report);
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
            checker.check(table, BorrowCheckOp::CheckVecMutate { method: cname, base: base_sym, span: sp }, report);
        }
        ExprView::Deref(inner) | ExprView::FieldAccess { base: inner, .. } => {
            check_mut_receiver_path(
                table,
                view_masks,
                inner,
                cname,
                sp,
                in_loop,
                check_stmts, checker, report, depth + 1);
        }
        ExprView::ArrayIndex { base, index } => {
            check_expr_in(table, view_masks, index, in_loop, check_stmts, checker, report);
            if match checker.query(table, BorrowQuery::ArrayElemRefKind(base)) { BorrowQueryResult::Borrow(b) => b, _ => None } == Some(BorrowKind::Shared) {
                let bname = table.symbols.resolve(base);
                let msg = format!(
                    "Cannot borrow indexed element of `{}` as mutable for `{}` behind `&` shared reference",
                    bname, cname
                );
                checker.check(table, BorrowCheckOp::ReportImmutableError { code: "E0596", sym: base, name: bname, span: sp, message: msg, label_msg: "cannot mutate behind shared reference" }, report);
            } else {
                checker.check(table, BorrowCheckOp::CheckVecMutate { method: cname, base: base, span: sp }, report);
            }
        }
        ExprView::SliceIndex { base, index } => {
            check_expr_in(table, view_masks, index, in_loop, check_stmts, checker, report);
            let base_is_branch = matches!(
                table.pod.expr_node(base).map(|(v, _)| v),
                Some(ExprView::If { .. } | ExprView::Match { .. })
            );
            if !base_is_branch
                && (match checker.query(table, BorrowQuery::InferExprType(base)) { BorrowQueryResult::Type(t) => t, _ => None }.is_some_and(|t| {
                    t.borrow_kind() == Some(BorrowKind::Shared)
                        || matches!(t.classify(), TypeKind::Vec(e) | TypeKind::Array(e, _) if e.borrow_kind() == Some(BorrowKind::Shared))
                }) || match checker.query(table, BorrowQuery::ExprBorrowedKind(expr_id, 0)) { BorrowQueryResult::Borrow(b) => b, _ => None } == Some(BorrowKind::Shared))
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
            check_mut_receiver_path(
                table,
                view_masks,
                base,
                cname,
                sp,
                in_loop,
                check_stmts, checker, report, depth + 1);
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
            checker.check(table, BorrowCheckOp::ReportImmutableError { code: "E0596", sym: target, name: tname, span: sp, message: msg, label_msg: "cannot mutate behind shared reference" }, report);
        }
        ExprView::Borrow {
            kind: BorrowKind::Mutable,
            target,
        } => {
            checker.check(table, BorrowCheckOp::CheckVecMutate { method: cname, base: target, span: sp }, report);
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
            checker.check(table, BorrowCheckOp::ReportImmutableError { code: "E0596", sym: base, name: bname, span: sp, message: msg, label_msg: "cannot mutate behind shared reference" }, report);
        }
        ExprView::BorrowField {
            kind: BorrowKind::Mutable,
            base,
            field,
        } => {
            checker.check(table, BorrowCheckOp::CheckVecMutateField { method: cname, base: base, fields: &[field], span: sp }, report);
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
                            checker.check(table, BorrowCheckOp::ReportImmutableError { code: "E0596", sym: target, name: tname, span: sp, message: msg, label_msg: "cannot mutate behind shared reference" }, report);
                        }
                        _ => {}
                    }
                }
                if let Some(&last_arg) = args.last() {
                    check_mut_receiver_path(
                        table,
                        view_masks,
                        last_arg,
                        cname,
                        sp,
                        in_loop,
                        check_stmts, checker, report, depth + 1);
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
            check_expr_in(table, view_masks, expr_id, in_loop, check_stmts, checker, report);
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            check_expr_in(table, view_masks, cond, in_loop, check_stmts, checker, report);
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
            check_mut_receiver_path(
                table,
                view_masks,
                then_expr,
                cname,
                sp,
                in_loop,
                check_stmts, checker, report, depth + 1);
            let snap_then = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
            checker.flow(FlowOp::RestoreBranch(&snap_before));
            let snap_else = if has_else && else_expr != ExprId::NONE {
                check_mut_receiver_path(
                    table,
                    view_masks,
                    else_expr,
                    cname,
                    sp,
                    in_loop,
                    check_stmts, checker, report, depth + 1);
                match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() }
            } else {
                snap_before
            };
            checker.flow(FlowOp::MergeBranches(&[snap_then, snap_else]));
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            check_expr_in(table, view_masks, scrutinee, in_loop, check_stmts, checker, report);
            let arms = table.pod.match_arms(arm_start, arm_count);
            let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
            let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
            let scrut_ty = match checker.query(table, BorrowQuery::InferExprType(scrutinee)) { BorrowQueryResult::Type(t) => t, _ => None };
            checker.check(table, BorrowCheckOp::CheckMatch { scrutinee: scrutinee, scrut_ty: scrut_ty, arms: arms, span: sp }, report);
            let payload_info = match checker.query(table, BorrowQuery::InferMatchPayload(scrutinee)) { BorrowQueryResult::Payload(p) => p, _ => None };
            let scrut_is_ref = matches!(checker.query(table, BorrowQuery::ExprIsBorrowedPlace(scrutinee)), BorrowQueryResult::Bool(true));
            let snap_before = match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() };
            let mut arm_snaps = Vec::with_capacity(arms.len());
            for (arm_idx, arm) in arms.iter().enumerate() {
                let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                checker.flow(FlowOp::RestoreBranch(&snap_before));
                checker.flow(FlowOp::EnterScope);
                let _ = match checker.check(table, BorrowCheckOp::BindPatternArm { arm: arm, mut_mask: mut_mask, ref_mask: ref_mask, scrut_ty: scrut_ty, payload_info: payload_info, is_borrowed_scrut: scrut_is_ref }, report) { BorrowCheckResult::MatchBindings(b) => b, _ => [false; crate::core::pod_ast::MAX_MATCH_BINDINGS] };
                check_mut_receiver_path(
                    table,
                    view_masks,
                    arm.body,
                    cname,
                    sp,
                    in_loop,
                    check_stmts, checker, report, depth + 1);
                checker.flow(FlowOp::ExitScope);
                arm_snaps.push(match checker.flow(FlowOp::SnapshotBranch) { FlowResult::Snapshot(s) => s, _ => unreachable!() });
            }
            if !arm_snaps.is_empty() {
                checker.flow(FlowOp::MergeBranches(&arm_snaps));
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            checker.flow(FlowOp::EnterScope);
            (check_stmts)(
                table,
                view_masks,
                stmt_start as usize,
                stmt_len as usize,
                in_loop,
                checker,
                report,
            );
            if tail != ExprId::NONE {
                check_mut_receiver_path(
                    table,
                    view_masks,
                    tail,
                    cname,
                    sp,
                    in_loop,
                    check_stmts, checker, report, depth + 1);
            }
            checker.flow(FlowOp::ExitScope);
        }
        _ => {
            check_expr_in(table, view_masks, expr_id, in_loop, check_stmts, checker, report);
        }
    }
}
