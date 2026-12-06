//! Element compatibility, placeholder enum matching, and call-argument type queries
//! for `rux::sema::types`.
//!
//! Boundary invariant: depends solely on `super::compat` and `crate::core`
//! (never imports `sema::borrow`).

use super::super::diag::SemaReport;
use super::compat::{describe_type, infer_concrete_ty, strip_async_path, SemaBorrowEnv};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

/// Returns `true` if `name` is an unmonomorphized placeholder enum (`Option` or `Result`).
pub(in crate::sema) fn is_placeholder_enum_name(name: &str) -> bool {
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
    env: &dyn SemaBorrowEnv,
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
    let Some(arg_ty) = env.infer_expr_ty(table, arg0) else {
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

/// Checks whether array literal elements or nested array types are type- and borrow-compatible.
pub(in crate::sema) fn array_elem_types_compatible(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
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
                let sub_ty = env.infer_expr_ty(table, sub_eid).unwrap_or(ae);
                array_elem_types_compatible(table, env, ee, sub_ty, ExprId::NONE, sub_eid)
            });
        }
        return array_elem_types_compatible(table, env, ee, ae, ExprId::NONE, ExprId::NONE);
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
                    env,
                    exp_stripped,
                    act_stripped,
                    exp_eid,
                    act_eid,
                ))
        {
            if expected.borrow_kind() == Some(BorrowKind::Mutable)
                && env.expr_borrowed_kind(table, act_eid) == Some(BorrowKind::Shared)
            {
                return false;
            }
            return expected.borrow_kind().is_some()
                && (actual.is_explicit_ref()
                    || env.expr_borrowed_kind(table, act_eid).is_some());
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
                        return placeholder_enum_payload_compatible(table, env, exp_eid, e2);
                    }
                    if p2 && !p1 {
                        return placeholder_enum_payload_compatible(table, env, act_eid, e1);
                    }
                    return true;
                }
            }
        }
    }
    false
}

/// Computes the effective call-argument type, preserving explicit `&` / `&mut` borrow tags.
pub(in crate::sema) fn effective_call_arg_ty(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expr_id: ExprId,
) -> Option<TypeId> {
    let base_ty = env.infer_expr_ty(table, expr_id)?;
    if base_ty.is_raw_ptr() || base_ty.is_explicit_ref() {
        return Some(base_ty);
    }
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, .. }) | Some(ExprView::BorrowField { kind, .. }) => {
            Some(TypeId::ref_of_elem(base_ty, kind))
        }
        Some(ExprView::Var(sym)) => {
            if env.is_ref_var(sym) {
                if let Some(rk) = env.ref_kind(sym) {
                    return Some(TypeId::ref_of_elem(base_ty, rk));
                }
            }
            Some(base_ty)
        }
        _ => Some(base_ty),
    }
}

/// Returns `true` when `cname` is a built-in mutating container/string method.
pub(in crate::sema) fn is_mutating_collection_callee(
    table: &AstTable,
    callee: SymbolId,
    cname: &str,
) -> bool {
    matches!(
        cname,
        "Vec::push"
            | "Vec::pop"
            | "Vec::clear"
            | "Vec::set_len"
            | "Vec::extend_from_slice"
            | "Vec::extend"
            | "Vec::sort"
            | "Vec::sort_by"
            | "Vec::sort_by_key"
            | "Vec::retain"
            | "Vec::dedup"
            | "Vec::reverse"
            | "Vec::truncate"
            | "Vec::reserve"
            | "Vec::resize"
            | "HashMap::insert"
            | "HashMap::remove"
            | "HashMap::clear"
            | "String::push_str"
            | "String::push_byte"
            | "String::push"
            | "String::clear"
    ) || super::super::trait_sys::is_d4_mutating_callee(cname)
        || (matches!(
        cname,
        "Self::push_str"
            | "Self::push"
            | "Self::pop"
            | "Self::clear"
            | "Self::insert"
            | "Self::remove"
    ) && !table.functions.iter().any(|f| f.name == callee))
}

/// Returns `true` when calling `callee` yields an immutable `&`-borrowed view.
pub(in crate::sema) fn is_shared_borrow_returning_callee(
    table: &AstTable,
    callee: SymbolId,
    sub_name: &str,
) -> bool {
    matches!(
        sub_name,
        "HashMap::get"
            | "__rux_hashmap_slot_key"
            | "__rux_hashmap_slot_val"
            | "String::as_str"
            | "String::as_bytes"
    ) || super::super::trait_sys::is_d4_shared_borrow_callee(sub_name)
        || table
        .functions
        .iter()
        .position(|f| f.name == callee)
        .and_then(|idx| table.ret_borrow(idx))
        == Some(BorrowKind::Shared)
}

pub(super) fn check_async_builtin_call(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    cname: &str,
    args: &[ExprId],
    span: Span,
    report: &mut SemaReport,
) {
    let short = strip_async_path(cname);
    if matches!(
        short,
        "Pin::new_unchecked" | "Pin::get_unchecked_mut" | "Pin::into_inner_unchecked"
    ) && !env.is_in_unsafe()
    {
        report.push_simple(
            "E0133",
            format!("Call to unsafe function `{}` requires an `unsafe` function or block", short),
            span,
        );
    }
    if matches!(short, "Pin::new" | "Pin::new_unchecked") {
        if let Some(&arg0) = args.first() {
            let is_borrow_expr = matches!(
                table.pod.expr_node(arg0).map(|(v, _)| v),
                Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. } | ExprView::RawAddrOf { .. })
            );
            if !is_borrow_expr {
                if let Some(aty) = infer_concrete_ty(table, env, arg0) {
                    if !aty.is_explicit_ref() && !aty.is_raw_ptr() && !aty.is_pin() {
                        report.push_simple(
                            "E0308",
                            format!(
                                "Mismatched types in `{}`: expected pointer or reference, found `{}`",
                                short,
                                describe_type(table, aty)
                            ),
                            span,
                        );
                    }
                }
            }
        }
    } else if matches!(short, "Pin::get_mut" | "Pin::get_unchecked_mut") {
        if let Some(&arg0) = args.first() {
            if let Some(aty) = infer_concrete_ty(table, env, arg0) {
                if let Some(inner) = aty.strip_ref().pin_inner_ty() {
                    if inner.borrow_kind() == Some(BorrowKind::Shared) {
                        report.push_simple(
                            "E0308",
                            format!(
                                "Mismatched types in `{}`: expected `Pin<&mut _>`, found `{}`",
                                short,
                                describe_type(table, aty)
                            ),
                            span,
                        );
                    }
                }
            }
        }
    } else if short == "block_on" {
        if let Some(&arg0) = args.first() {
            if let Some(fty) = infer_concrete_ty(table, env, arg0) {
                if let Err(reason) = super::super::trait_sys::verify_future_trait_and_output(table, fty) {
                    report.push_rich(
                        "E0277",
                        format!(
                            "The trait bound `{}: Future` is not satisfied",
                            describe_type(table, fty)
                        ),
                        span,
                        Vec::new(),
                        Some(reason),
                        None,
                    );
                }
            }
        }
    }
}
