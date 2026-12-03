//! Pure Wave A3 metadata helpers for `core::sync::atomic` parsing, `Ordering` decoding,
//! and atomic call type inference without upward dependencies on `infer` or `lower`.

use crate::core::cold_meta::{Const64Kind};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{ExprId, TypeId};
use crate::mir::AtomicOrdering;

/// Parses `core::sync::atomic` / `Atomic*` callee paths into `(explicit_atomic_ty, method_name)`.
pub(in crate::mir) fn parse_atomic_callee_mir(cname: &str) -> Option<(Option<TypeId>, &str)> {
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

    let type_prefixes: [(&str, TypeId); 8] = [
        ("AtomicBool::", TypeId::ATOMIC_BOOL),
        ("AtomicI32::", TypeId::ATOMIC_I32),
        ("AtomicU32::", TypeId::ATOMIC_U32),
        ("AtomicI64::", TypeId::ATOMIC_I64),
        ("AtomicU64::", TypeId::ATOMIC_U64),
        ("AtomicIsize::", TypeId::ATOMIC_ISIZE),
        ("AtomicUsize::", TypeId::ATOMIC_USIZE),
        ("AtomicPtr::", TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
    ];
    for (pfx, ty) in type_prefixes {
        if let Some(method) = rest.strip_prefix(pfx) {
            return Some((Some(ty), method));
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

pub(in crate::mir) fn find_cas_result_enum_mir(table: &AstTable, inner_ty: TypeId) -> u32 {
    if let Some(idx) = table.enums.iter().position(|e| {
        let n = table.symbols.resolve(e.name);
        n.starts_with("__Result_")
            && e.variants.iter().any(|v| {
                table.symbols.resolve(v.name) == "Ok" && v.payload_types.first() == Some(&inner_ty)
            })
            && e.variants.iter().any(|v| {
                table.symbols.resolve(v.name) == "Err" && v.payload_types.first() == Some(&inner_ty)
            })
    }) {
        return idx as u32;
    }
    table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == "Result")
        .unwrap_or(0) as u32
}

pub(in crate::mir) fn extract_ordering_mir(table: &AstTable, eid: ExprId) -> AtomicOrdering {
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return AtomicOrdering::SeqCst;
    };
    match view {
        ExprView::Cast { expr, ty } if ty == TypeId::ORDERING => extract_ordering_mir(table, expr),
        ExprView::IntLit(v) => match v {
            0 => AtomicOrdering::Relaxed,
            1 => AtomicOrdering::Acquire,
            2 => AtomicOrdering::Release,
            3 => AtomicOrdering::AcqRel,
            _ => AtomicOrdering::SeqCst,
        },
        ExprView::Int64Lit { pool_idx, .. } => {
            match table.cold.const64_bits(Const64Kind::Int, pool_idx).unwrap_or(4) {
                0 => AtomicOrdering::Relaxed,
                1 => AtomicOrdering::Acquire,
                2 => AtomicOrdering::Release,
                3 => AtomicOrdering::AcqRel,
                _ => AtomicOrdering::SeqCst,
            }
        }
        ExprView::Var(sym) => match table.symbols.resolve(sym) {
            "Ordering::Relaxed"
            | "core::sync::atomic::Ordering::Relaxed"
            | "std::sync::atomic::Ordering::Relaxed" => AtomicOrdering::Relaxed,
            "Ordering::Acquire"
            | "core::sync::atomic::Ordering::Acquire"
            | "std::sync::atomic::Ordering::Acquire" => AtomicOrdering::Acquire,
            "Ordering::Release"
            | "core::sync::atomic::Ordering::Release"
            | "std::sync::atomic::Ordering::Release" => AtomicOrdering::Release,
            "Ordering::AcqRel"
            | "core::sync::atomic::Ordering::AcqRel"
            | "std::sync::atomic::Ordering::AcqRel" => AtomicOrdering::AcqRel,
            _ => AtomicOrdering::SeqCst,
        },
        _ => AtomicOrdering::SeqCst,
    }
}

pub(super) fn infer_atomic_agg_info(
    table: &AstTable,
    cname: &str,
    list_start: u32,
    arg_count: u16,
    infer_agg: &mut dyn FnMut(ExprId) -> Option<(TypeId, u16)>,
    infer_scalar: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<(TypeId, u16)> {
    let (explicit_ty, method) = parse_atomic_callee_mir(cname)?;
    let exprs = table.pod.expr_list(list_start, arg_count);
    if method == "new" || method.starts_with("new_") {
        let aty = explicit_ty.unwrap_or_else(|| {
            exprs
                .first()
                .and_then(|&a| {
                    infer_agg(a)
                        .and_then(|(pt, _)| pt.strip_one_raw_ptr())
                        .map(|(inner, _)| TypeId::atomic_ptr_of(inner))
                        .or_else(|| {
                            infer_scalar(a).map(|t| match t.strip_ref() {
                                TypeId::BOOL => TypeId::ATOMIC_BOOL,
                                TypeId::U32 => TypeId::ATOMIC_U32,
                                TypeId::I64 => TypeId::ATOMIC_I64,
                                TypeId::U64 => TypeId::ATOMIC_U64,
                                TypeId::ISIZE => TypeId::ATOMIC_ISIZE,
                                TypeId::USIZE => TypeId::ATOMIC_USIZE,
                                _ => TypeId::ATOMIC_I32,
                            })
                        })
                })
                .unwrap_or(TypeId::ATOMIC_I32)
        });
        let final_ty = if aty == TypeId::atomic_ptr_of(TypeId::UNKNOWN) {
            exprs
                .first()
                .and_then(|&a| infer_agg(a))
                .and_then(|(pt, _)| pt.strip_one_raw_ptr())
                .map(|(inner, _)| TypeId::atomic_ptr_of(inner))
                .unwrap_or(aty)
        } else {
            aty
        };
        let slots = final_ty
            .atomic_info()
            .map(|(_, w)| if w == 8 { 2 } else { 1 })
            .unwrap_or(1);
        return Some((final_ty, slots));
    }
    let recv_ty = exprs
        .first()
        .and_then(|&a| infer_agg(a))
        .map(|(t, _)| t.strip_ref())
        .filter(|t| t.is_atomic())
        .or(explicit_ty)?;
    let (inner_ty, w) = recv_ty.atomic_info()?;
    if matches!(method, "load" | "swap") && inner_ty.is_raw_ptr() {
        return Some((inner_ty, 2));
    }
    if matches!(method, "compare_exchange" | "compare_exchange_weak") {
        let eidx = find_cas_result_enum_mir(table, inner_ty);
        let slots = 1 + if w == 8 { 2 } else { 1 };
        return Some((TypeId::enum_type(eidx), slots));
    }
    None
}

pub(super) fn infer_atomic_scalar_ty(
    table: &AstTable,
    cname: &str,
    list_start: u32,
    infer_agg: &mut dyn FnMut(ExprId) -> Option<(TypeId, u16)>,
    infer_scalar: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<TypeId> {
    let (explicit_ty, method) = parse_atomic_callee_mir(cname)?;
    match method {
        "fence" | "compiler_fence" | "store" => Some(TypeId::UNIT),
        "load" | "swap" | "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_or"
        | "fetch_xor" => {
            let exprs = table.pod.expr_list(list_start, 1);
            let recv_ty = exprs
                .first()
                .and_then(|&a| infer_agg(a).map(|(t, _)| t).or_else(|| infer_scalar(a)))
                .map(|t| t.strip_ref())
                .filter(|t| t.is_atomic())
                .or(explicit_ty)?;
            recv_ty.atomic_info().map(|(inner, _)| inner)
        }
        _ => None,
    }
}
