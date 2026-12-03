//! Strict IEEE-754 floating-point type checking and unary negation checks.

use super::borrow::{BorrowChecker, BorrowQuery, BorrowQueryResult};
use super::diagnostic::SemaReport;
use super::type_info::describe_type;
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BinaryOp, ExprId, Span, SymbolId, TypeId, TypeKind};

#[inline]
pub(super) fn infer_concrete_ty(
    table: &AstTable,
    checker: &BorrowChecker,
    expr_id: ExprId,
) -> Option<TypeId> {
    if expr_id == ExprId::NONE {
        return None;
    }
    let ty = match checker.query(table, BorrowQuery::InferExprType(expr_id)) {
        BorrowQueryResult::Type(t) => t?,
        _ => return None,
    };
    if matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
        None
    } else {
        Some(ty)
    }
}

pub(super) fn check_float_pair_strict(
    table: &AstTable,
    expected: TypeId,
    actual: TypeId,
    sp: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
    {
        return;
    }
    let exp_base = expected.strip_ref();
    let act_base = actual.strip_ref();
    if (exp_base.is_float() || act_base.is_float()) && exp_base != act_base {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched types in {}: expected `{}`, found `{}`",
                context,
                describe_type(table, exp_base),
                describe_type(table, act_base)
            ),
            sp,
        );
    }
}

pub(super) fn check_float_unary_neg(
    table: &AstTable,
    checker: &BorrowChecker,
    inner: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(ty) = infer_concrete_ty(table, checker, inner) else {
        return;
    };
    let base = ty.strip_ref();
    let allowed = base.is_float()
        || matches!(
            base,
            TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::ISIZE
        );
    if !allowed {
        report.push_simple(
            "E0600",
            format!(
                "Cannot apply unary operator `-` to type `{}`",
                describe_type(table, ty)
            ),
            sp,
        );
    }
}

pub(super) fn check_float_binary(
    table: &AstTable,
    checker: &BorrowChecker,
    op: BinaryOp,
    lhs: ExprId,
    rhs: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let lty = infer_concrete_ty(table, checker, lhs);
    let rty = infer_concrete_ty(table, checker, rhs);
    let l_float = lty.is_some_and(|t| t.strip_ref().is_float());
    let r_float = rty.is_some_and(|t| t.strip_ref().is_float());
    if !l_float && !r_float {
        return;
    }
    if let (Some(lt), Some(rt)) = (lty, rty) {
        check_float_pair_strict(table, lt, rt, sp, "binary expression", report);
    }
    let valid_op = matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
    );
    if !valid_op {
        let ty_for_msg = lty.or(rty).unwrap_or(TypeId::F64).strip_ref();
        report.push_simple(
            "E0369",
            format!(
                "Binary operation `{:?}` cannot be applied to floating-point type `{}`",
                op,
                describe_type(table, ty_for_msg)
            ),
            sp,
        );
    }
}

pub(super) fn check_float_cast(
    table: &AstTable,
    checker: &BorrowChecker,
    inner: ExprId,
    target_ty: TypeId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(src_ty) = infer_concrete_ty(table, checker, inner) else {
        return;
    };
    if !target_ty.is_float() && !src_ty.strip_ref().is_float() {
        return;
    }
    let src_scalar = src_ty.is_float() || src_ty.is_integer();
    let dst_scalar = target_ty.is_float() || target_ty.is_integer();
    if !src_scalar || !dst_scalar {
        report.push_simple(
            "E0605",
            format!(
                "Non-primitive cast: `{}` as `{}`",
                describe_type(table, src_ty),
                describe_type(table, target_ty)
            ),
            sp,
        );
    }
}

pub(super) fn check_float_call(
    table: &AstTable,
    checker: &BorrowChecker,
    callee: SymbolId,
    cname: &str,
    args: &[ExprId],
    sp: Span,
    report: &mut SemaReport,
) {
    if matches!(
        cname,
        "f32::abs"
            | "f32::sqrt"
            | "f32::to_bits"
            | "f32::from_bits"
            | "f64::abs"
            | "f64::sqrt"
            | "f64::to_bits"
            | "f64::from_bits"
    ) {
        if args.len() != 1 {
            report.push_simple(
                "E0061",
                format!(
                    "`{}` takes 1 argument, but {} were supplied",
                    cname,
                    args.len()
                ),
                sp,
            );
            return;
        }
        let arg0 = args[0];
        let act_ty = infer_concrete_ty(table, checker, arg0);
        match cname {
            "f32::abs" | "f32::sqrt" | "f32::to_bits" => {
                if let Some(at) = act_ty {
                    check_float_pair_strict(table, TypeId::F32, at, sp, cname, report);
                }
            }
            "f64::abs" | "f64::sqrt" | "f64::to_bits" => {
                if let Some(at) = act_ty {
                    check_float_pair_strict(table, TypeId::F64, at, sp, cname, report);
                }
            }
            "f32::from_bits" => {
                if let Some(at) = act_ty {
                    let is_lit = matches!(table.pod.expr_node(arg0).map(|(v, _)| v), Some(ExprView::IntLit(_)));
                    let base = at.strip_ref();
                    if base != TypeId::U32 && !(is_lit && base == TypeId::I32) {
                        report.push_simple(
                            "E0308",
                            format!(
                                "Mismatched types in `{}`: expected `u32`, found `{}`",
                                cname,
                                describe_type(table, base)
                            ),
                            sp,
                        );
                    }
                }
            }
            "f64::from_bits" => {
                if let Some(at) = act_ty {
                    let is_lit = matches!(table.pod.expr_node(arg0).map(|(v, _)| v), Some(ExprView::IntLit(_)));
                    let base = at.strip_ref();
                    if base != TypeId::U64 && !(is_lit && base == TypeId::I32) {
                        report.push_simple(
                            "E0308",
                            format!(
                                "Mismatched types in `{}`: expected `u64`, found `{}`",
                                cname,
                                describe_type(table, base)
                            ),
                            sp,
                        );
                    }
                }
            }
            _ => {}
        }
        return;
    }

    if cname == "Vec::push" && args.len() >= 2 {
        if let Some(recv_ty) = infer_concrete_ty(table, checker, args[0]) {
            if let TypeKind::Vec(elem_ty) = recv_ty.strip_ref().classify() {
                if let Some(arg_ty) = infer_concrete_ty(table, checker, args[1]) {
                    check_float_pair_strict(table, elem_ty, arg_ty, sp, "`Vec::push`", report);
                }
            }
        }
        return;
    }

    if let Some(func) = table.functions.iter().find(|f| f.name == callee) {
        for (&(_, pty), &arg_expr) in func.params.iter().zip(args.iter()) {
            if let Some(arg_ty) = infer_concrete_ty(table, checker, arg_expr) {
                check_float_pair_strict(table, pty, arg_ty, sp, cname, report);
            }
        }
    }
}

pub(super) fn check_float_struct_init(
    table: &AstTable,
    checker: &BorrowChecker,
    struct_name: SymbolId,
    list_start: u32,
    list_len: u16,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(sdef) = table.structs.iter().find(|s| s.name == struct_name) else {
        return;
    };
    let sname = table.symbols.resolve(struct_name);
    for (field_def, &item_expr) in sdef
        .fields
        .iter()
        .zip(table.pod.expr_list(list_start, list_len).iter())
    {
        if let Some(item_ty) = infer_concrete_ty(table, checker, item_expr) {
            check_float_pair_strict(table, field_def.ty, item_ty, sp, sname, report);
        }
    }
}

pub(super) fn lookup_var_ty(
    table: &AstTable,
    checker: &BorrowChecker,
    sym: SymbolId,
) -> Option<TypeId> {
    match checker.query(table, BorrowQuery::LookupVarType(sym)) {
        BorrowQueryResult::Type(t) => t,
        _ => None,
    }
}

pub(super) fn check_float_var_assign(
    table: &AstTable,
    checker: &BorrowChecker,
    target: SymbolId,
    value: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    if let (Some(exp), Some(act)) = (
        lookup_var_ty(table, checker, target),
        infer_concrete_ty(table, checker, value),
    ) {
        check_float_pair_strict(table, exp, act, sp, "assignment", report);
    }
}

pub(super) fn check_float_field_assign(
    table: &AstTable,
    checker: &BorrowChecker,
    base: SymbolId,
    field: SymbolId,
    value: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(bty) = lookup_var_ty(table, checker, base) else {
        return;
    };
    let TypeKind::Struct(sidx) = bty.strip_ref().classify() else {
        return;
    };
    let Some(fdef) = table
        .structs
        .get(sidx)
        .and_then(|s| s.fields.iter().find(|f| f.name == field))
    else {
        return;
    };
    if let Some(act) = infer_concrete_ty(table, checker, value) {
        check_float_pair_strict(table, fdef.ty, act, sp, "field assignment", report);
    }
}

pub(super) fn check_float_index_assign(
    table: &AstTable,
    checker: &BorrowChecker,
    base: SymbolId,
    value: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(bty) = lookup_var_ty(table, checker, base) else {
        return;
    };
    let elem_ty = match bty.strip_ref().classify() {
        TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
        TypeKind::ArrayI32(_) => TypeId::I32,
        _ => return,
    };
    if let Some(act) = infer_concrete_ty(table, checker, value) {
        check_float_pair_strict(table, elem_ty, act, sp, "index assignment", report);
    }
}

pub(super) fn check_float_expr_assign(
    table: &AstTable,
    checker: &BorrowChecker,
    target_expr: ExprId,
    value: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    if let (Some(exp), Some(act)) = (
        infer_concrete_ty(table, checker, target_expr),
        infer_concrete_ty(table, checker, value),
    ) {
        check_float_pair_strict(table, exp, act, sp, "assignment", report);
    }
}

pub(super) fn check_int64_cast(
    table: &AstTable,
    checker: &BorrowChecker,
    inner: ExprId,
    target_ty: TypeId,
    sp: Span,
    report: &mut SemaReport,
) {
    if target_ty == TypeId::ORDERING {
        return;
    }
    let Some(src_ty) = infer_concrete_ty(table, checker, inner) else {
        return;
    };
    let src_base = src_ty.strip_ref();
    let dst_base = target_ty;
    if src_base.is_raw_ptr() || dst_base.is_raw_ptr() || src_base.is_float() || dst_base.is_float() {
        return;
    }
    if !src_base.is_64bit_int() && !dst_base.is_64bit_int() {
        return;
    }
    let src_scalar = src_base.is_integer() || matches!(src_base, TypeId::BOOL | TypeId::CHAR);
    let dst_scalar = dst_base.is_integer() || matches!(dst_base, TypeId::BOOL | TypeId::CHAR);
    if !src_scalar || !dst_scalar {
        report.push_simple(
            "E0605",
            format!(
                "Non-primitive cast: `{}` as `{}`",
                describe_type(table, src_ty),
                describe_type(table, target_ty)
            ),
            sp,
        );
    }
}

pub(super) fn check_int64_binary(
    table: &AstTable,
    checker: &BorrowChecker,
    op: BinaryOp,
    lhs: ExprId,
    rhs: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(lt) = infer_concrete_ty(table, checker, lhs).map(|t| t.strip_ref()) else {
        return;
    };
    let Some(rt) = infer_concrete_ty(table, checker, rhs).map(|t| t.strip_ref()) else {
        return;
    };
    if lt.is_float() || rt.is_float() || lt.is_raw_ptr() || rt.is_raw_ptr() {
        return;
    }
    if !lt.is_64bit_int() && !rt.is_64bit_int() {
        return;
    }
    if !lt.is_integer() || !rt.is_integer() {
        report.push_simple(
            "E0308",
            format!(
                "Mismatched types in binary operation `{:?}`: `{}` vs `{}`",
                op,
                describe_type(table, lt),
                describe_type(table, rt)
            ),
            sp,
        );
    }
}
