//! Atomic builtin type inference, memory-ordering validation, and atomic call
//! verification for `rux::sema::types`.

use crate::core::cold_meta::{Const64Kind};
use super::super::diagnostic::SemaReport;
use super::compat::{describe_type, infer_concrete_ty, SemaBorrowEnv};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{ExprId, Span, SymbolId, TypeId};

pub(super) fn parse_atomic_callee(cname: &str) -> Option<(Option<TypeId>, &str)> {
    let mut had_atomic_ns = false;
    let rest = if let Some(r) = cname
        .strip_prefix("core::sync::atomic::")
        .or_else(|| cname.strip_prefix("std::sync::atomic::"))
        .or_else(|| cname.strip_prefix("sync::atomic::"))
        .or_else(|| cname.strip_prefix("atomic::"))
    {
        had_atomic_ns = true;
        r
    } else {
        cname
    };
    for (pfx, ty) in [
        ("AtomicBool::", TypeId::ATOMIC_BOOL),
        ("AtomicI32::", TypeId::ATOMIC_I32),
        ("AtomicU32::", TypeId::ATOMIC_U32),
        ("AtomicI64::", TypeId::ATOMIC_I64),
        ("AtomicU64::", TypeId::ATOMIC_U64),
        ("AtomicIsize::", TypeId::ATOMIC_ISIZE),
        ("AtomicUsize::", TypeId::ATOMIC_USIZE),
        ("AtomicPtr::", TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
    ] {
        if let Some(m) = rest.strip_prefix(pfx) {
            return Some((Some(ty), m));
        }
    }
    if had_atomic_ns {
        if let Some(ty_name) = rest.strip_prefix("new::") {
            let explicit = match ty_name {
                "AtomicBool" => Some(TypeId::ATOMIC_BOOL),
                "AtomicI32" => Some(TypeId::ATOMIC_I32),
                "AtomicU32" => Some(TypeId::ATOMIC_U32),
                "AtomicI64" => Some(TypeId::ATOMIC_I64),
                "AtomicU64" => Some(TypeId::ATOMIC_U64),
                "AtomicIsize" => Some(TypeId::ATOMIC_ISIZE),
                "AtomicUsize" => Some(TypeId::ATOMIC_USIZE),
                "AtomicPtr" => Some(TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
                _ => None,
            };
            if explicit.is_some() {
                return Some((explicit, "new"));
            }
        }
        let implied = match rest {
            "new_bool" => Some(TypeId::ATOMIC_BOOL),
            "new_i32" => Some(TypeId::ATOMIC_I32),
            "new_u32" => Some(TypeId::ATOMIC_U32),
            "new_i64" => Some(TypeId::ATOMIC_I64),
            "new_u64" => Some(TypeId::ATOMIC_U64),
            "new_isize" => Some(TypeId::ATOMIC_ISIZE),
            "new_usize" => Some(TypeId::ATOMIC_USIZE),
            "new_ptr" => Some(TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
            _ => None,
        };
        if implied.is_some()
            || matches!(
                rest,
                "new"
                    | "load"
                    | "store"
                    | "swap"
                    | "fetch_add"
                    | "fetch_sub"
                    | "fetch_and"
                    | "fetch_or"
                    | "fetch_xor"
                    | "compare_exchange"
                    | "compare_exchange_weak"
                    | "fence"
                    | "compiler_fence"
            )
        {
            return Some((implied, rest));
        }
    }
    None
}

#[inline]
pub(in crate::sema) fn is_atomic_builtin_callee(cname: &str) -> bool {
    parse_atomic_callee(cname).is_some()
}

fn find_cas_result_enum_ty(table: &AstTable, inner_ty: TypeId) -> Option<TypeId> {
    let inner_name = describe_type(table, inner_ty).replace('*', "ptr_");
    let specific = format!("__Result_{}_{}", inner_name, inner_name);
    table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == specific)
        .or_else(|| {
            table.enums.iter().position(|e| {
                table.symbols.resolve(e.name).starts_with("__Result_")
                    && e.variants.iter().any(|v| {
                        table.symbols.resolve(v.name) == "Ok"
                            && v.payload_types.first() == Some(&inner_ty)
                    })
                    && e.variants.iter().any(|v| {
                        table.symbols.resolve(v.name) == "Err"
                            && v.payload_types.first() == Some(&inner_ty)
                    })
            })
        })
        .or_else(|| {
            table
                .enums
                .iter()
                .position(|e| table.symbols.resolve(e.name) == "Result")
        })
        .map(|idx| TypeId::enum_type(idx as u32))
}

pub(super) fn infer_atomic_call_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<TypeId> {
    let (explicit_ty, method) = parse_atomic_callee(cname)?;
    match method {
        "fence" | "compiler_fence" | "store" => Some(TypeId::UNIT),
        "new" | "new_bool" | "new_i32" | "new_u32" | "new_i64" | "new_u64" | "new_isize"
        | "new_usize" | "new_ptr" => {
            if let Some(ty) = explicit_ty {
                if ty == TypeId::atomic_ptr_of(TypeId::UNKNOWN) {
                    if let Some((inner, _)) = args
                        .first()
                        .and_then(|&a| infer_arg(a))
                        .and_then(|t| t.strip_one_raw_ptr())
                    {
                        return Some(TypeId::atomic_ptr_of(inner));
                    }
                }
                return Some(ty);
            }
            match infer_arg(*args.first()?)?.strip_ref() {
                TypeId::BOOL => Some(TypeId::ATOMIC_BOOL),
                TypeId::I32 => Some(TypeId::ATOMIC_I32),
                TypeId::U32 => Some(TypeId::ATOMIC_U32),
                TypeId::I64 => Some(TypeId::ATOMIC_I64),
                TypeId::U64 => Some(TypeId::ATOMIC_U64),
                TypeId::ISIZE => Some(TypeId::ATOMIC_ISIZE),
                TypeId::USIZE => Some(TypeId::ATOMIC_USIZE),
                t if t.is_raw_ptr() => t
                    .strip_one_raw_ptr()
                    .map(|(inner, _)| TypeId::atomic_ptr_of(inner)),
                _ => None,
            }
        }
        "load" | "swap" | "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_or" | "fetch_xor" => {
            let rty = args
                .first()
                .and_then(|&a| infer_arg(a))
                .map(|t| t.strip_ref())
                .filter(|t| t.is_atomic())
                .or(explicit_ty)?;
            rty.atomic_info().map(|(inner, _)| inner)
        }
        "compare_exchange" | "compare_exchange_weak" => {
            let rty = args
                .first()
                .and_then(|&a| infer_arg(a))
                .map(|t| t.strip_ref())
                .filter(|t| t.is_atomic())
                .or(explicit_ty)?;
            let (inner, _) = rty.atomic_info()?;
            find_cas_result_enum_ty(table, inner)
        }
        _ => None,
    }
}

fn extract_ordering_code(table: &AstTable, eid: ExprId) -> Option<u8> {
    let (view, _) = table.pod.expr_node(eid)?;
    match view {
        ExprView::Cast { expr, ty } if ty == TypeId::ORDERING => {
            extract_ordering_code(table, expr)
        }
        ExprView::IntLit(v) if (0..=4).contains(&v) => Some(v as u8),
        ExprView::IntLit(v) => Some((v as u64).min(255) as u8),
        ExprView::Int64Lit { pool_idx, .. } => {
            table.cold.const64_bits(Const64Kind::Int, pool_idx).map(|v| v.min(255) as u8)
        }
        ExprView::Var(sym) => match table.symbols.resolve(sym) {
            "Ordering::Relaxed"
            | "core::sync::atomic::Ordering::Relaxed"
            | "std::sync::atomic::Ordering::Relaxed" => Some(0),
            "Ordering::Acquire"
            | "core::sync::atomic::Ordering::Acquire"
            | "std::sync::atomic::Ordering::Acquire" => Some(1),
            "Ordering::Release"
            | "core::sync::atomic::Ordering::Release"
            | "std::sync::atomic::Ordering::Release" => Some(2),
            "Ordering::AcqRel"
            | "core::sync::atomic::Ordering::AcqRel"
            | "std::sync::atomic::Ordering::AcqRel" => Some(3),
            "Ordering::SeqCst"
            | "core::sync::atomic::Ordering::SeqCst"
            | "std::sync::atomic::Ordering::SeqCst" => Some(4),
            _ => None,
        },
        _ => None,
    }
}

fn check_ordering_arg(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    arg: ExprId,
    role: &str,
    method: &str,
    sp: Span,
    report: &mut SemaReport,
) {
    if let Some(ty) = infer_concrete_ty(table, env, arg) {
        if !matches!(
            ty.strip_ref(),
            TypeId::ORDERING | TypeId::UNKNOWN | TypeId::GENERIC_T
        ) {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in `{}`: expected `Ordering` for {}, found `{}`",
                    method,
                    role,
                    describe_type(table, ty)
                ),
                sp,
            );
            return;
        }
    }
    if let Some(code) = extract_ordering_code(table, arg) {
        if code > 4 {
            report.push_simple(
                "E0308",
                format!(
                    "Invalid atomic `Ordering` discriminant `{}` in `{}`",
                    code, method
                ),
                sp,
            );
            return;
        }
        if matches!(method, "load") && matches!(code, 2 | 3) {
            report.push_simple(
                "E0308",
                "Atomic `load` cannot use `Ordering::Release` or `Ordering::AcqRel`".to_string(),
                sp,
            );
        } else if matches!(method, "store") && matches!(code, 1 | 3) {
            report.push_simple(
                "E0308",
                "Atomic `store` cannot use `Ordering::Acquire` or `Ordering::AcqRel`".to_string(),
                sp,
            );
        } else if matches!(method, "compare_exchange" | "compare_exchange_weak")
            && role == "failure ordering"
            && matches!(code, 2 | 3)
        {
            report.push_simple(
                "E0308",
                "Atomic CAS failure ordering cannot be `Ordering::Release` or `Ordering::AcqRel`"
                    .to_string(),
                sp,
            );
        }
    }
}

fn check_atomic_value_compat(
    table: &AstTable,
    expected_inner: TypeId,
    arg_expr: ExprId,
    actual_ty: TypeId,
    context: &str,
    sp: Span,
    report: &mut SemaReport,
) {
    let exp = expected_inner.strip_ref();
    let act = actual_ty.strip_ref();
    if matches!(exp, TypeId::UNKNOWN | TypeId::GENERIC_T)
        || matches!(act, TypeId::UNKNOWN | TypeId::GENERIC_T)
    {
        return;
    }
    if exp.is_raw_ptr() {
        if !act.is_raw_ptr() {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in {}: expected `{}`, found `{}`",
                    context,
                    describe_type(table, exp),
                    describe_type(table, act)
                ),
                sp,
            );
        }
        return;
    }
    if exp != act {
        let is_unsuffixed_int_lit = matches!(
            table.pod.expr_node(arg_expr).map(|(v, _)| v),
            Some(ExprView::IntLit(_))
        );
        if exp.is_integer() && act.is_integer() && is_unsuffixed_int_lit {
            return;
        }
        report.push_simple(
            "E0308",
            format!(
                "Mismatched types in {}: expected `{}`, found `{}`",
                context,
                describe_type(table, exp),
                describe_type(table, act)
            ),
            sp,
        );
    }
}

pub(super) fn check_atomic_call(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    callee: SymbolId,
    cname: &str,
    args: &[ExprId],
    sp: Span,
    report: &mut SemaReport,
) -> bool {
    if table.functions.iter().any(|f| f.name == callee) {
        return false;
    }
    let Some((explicit_ty, method)) = parse_atomic_callee(cname) else {
        return false;
    };

    if matches!(method, "fence" | "compiler_fence") {
        if args.len() != 1 {
            report.push_simple(
                "E0061",
                format!(
                    "`{}` takes 1 `Ordering` argument, supplied {}",
                    cname,
                    args.len()
                ),
                sp,
            );
        } else {
            check_ordering_arg(table, env, args[0], "ordering", method, sp, report);
        }
        return true;
    }

    if method == "new" || method.starts_with("new_") {
        if args.len() != 1 {
            report.push_simple(
                "E0061",
                format!(
                    "`{}` takes 1 initial value argument, supplied {}",
                    cname,
                    args.len()
                ),
                sp,
            );
        } else if let Some(ety) = explicit_ty {
            if let Some((inner, _)) = ety.atomic_info() {
                if let Some(vty) = infer_concrete_ty(table, env, args[0]) {
                    check_atomic_value_compat(table, inner, args[0], vty, cname, sp, report);
                }
            }
        }
        return true;
    }

    let Some(&recv_expr) = args.first() else {
        report.push_simple(
            "E0061",
            format!("Atomic method `{}` requires a receiver argument", cname),
            sp,
        );
        return true;
    };
    let recv_ty = infer_concrete_ty(table, env, recv_expr)
        .map(|t| t.strip_ref())
        .filter(|t| t.is_atomic())
        .or(explicit_ty);
    let Some(atomic_ty) = recv_ty else {
        report.push_simple(
            "E0308",
            format!("Method `{}` can only be called on an `Atomic*` type", cname),
            sp,
        );
        return true;
    };
    let is_atomic_ptr_ty = |t: TypeId| {
        t.atomic_info()
            .is_some_and(|(inner, _)| inner.is_raw_ptr())
    };
    if let (Some(exp_t), Some(act_t)) = (
        explicit_ty,
        infer_concrete_ty(table, env, recv_expr).map(|t| t.strip_ref()),
    ) {
        if act_t.is_atomic()
            && exp_t != act_t
            && !(is_atomic_ptr_ty(exp_t) && is_atomic_ptr_ty(act_t))
        {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched atomic receiver in `{}`: expected `{}`, found `{}`",
                    cname,
                    describe_type(table, exp_t),
                    describe_type(table, act_t)
                ),
                sp,
            );
        }
    }
    let Some((inner_ty, _)) = atomic_ty.atomic_info() else {
        return true;
    };

    match method {
        "load" => {
            if args.len() != 2 {
                report.push_simple(
                    "E0061",
                    format!(
                        "`{}` takes 2 arguments (self, order), supplied {}",
                        cname,
                        args.len()
                    ),
                    sp,
                );
            } else {
                check_ordering_arg(table, env, args[1], "ordering", "load", sp, report);
            }
        }
        "store" | "swap" => {
            if args.len() != 3 {
                report.push_simple(
                    "E0061",
                    format!(
                        "`{}` takes 3 arguments (self, val, order), supplied {}",
                        cname,
                        args.len()
                    ),
                    sp,
                );
            } else {
                if let Some(vty) = infer_concrete_ty(table, env, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], vty, cname, sp, report);
                }
                check_ordering_arg(table, env, args[2], "ordering", method, sp, report);
            }
        }
        "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_or" | "fetch_xor" => {
            if inner_ty.is_raw_ptr() {
                report.push_simple(
                    "E0599",
                    format!("No method named `{}` found for `AtomicPtr`", method),
                    sp,
                );
                return true;
            }
            if inner_ty == TypeId::BOOL && matches!(method, "fetch_add" | "fetch_sub") {
                report.push_simple(
                    "E0599",
                    format!("No method named `{}` found for `AtomicBool`", method),
                    sp,
                );
                return true;
            }
            if args.len() != 3 {
                report.push_simple(
                    "E0061",
                    format!(
                        "`{}` takes 3 arguments (self, val, order), supplied {}",
                        cname,
                        args.len()
                    ),
                    sp,
                );
            } else {
                if let Some(vty) = infer_concrete_ty(table, env, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], vty, cname, sp, report);
                }
                check_ordering_arg(table, env, args[2], "ordering", method, sp, report);
            }
        }
        "compare_exchange" | "compare_exchange_weak" => {
            if args.len() != 5 {
                report.push_simple(
                    "E0061",
                    format!(
                        "`{}` takes 5 arguments (self, current, new, success, failure), supplied {}",
                        cname,
                        args.len()
                    ),
                    sp,
                );
            } else {
                if let Some(cty) = infer_concrete_ty(table, env, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], cty, cname, sp, report);
                }
                if let Some(nty) = infer_concrete_ty(table, env, args[2]) {
                    check_atomic_value_compat(table, inner_ty, args[2], nty, cname, sp, report);
                }
                check_ordering_arg(
                    table,
                    env,
                    args[3],
                    "success ordering",
                    method,
                    sp,
                    report,
                );
                check_ordering_arg(
                    table,
                    env,
                    args[4],
                    "failure ordering",
                    method,
                    sp,
                    report,
                );
            }
        }
        _ => {
            report.push_simple(
                "E0599",
                format!("Unknown atomic method `{}`", cname),
                sp,
            );
        }
    }
    true
}
