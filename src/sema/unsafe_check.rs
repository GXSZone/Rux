//! Unsafe boundary tracking (`E0133`), raw-pointer type/cast verification,
//! `union` field checks, and `#[repr(...)]` layout validation for `rux::sema`.
//!
//! Boundary invariant: depends solely on `super::{borrow, diagnostic, type_info}`
//! and `crate::core` (never imports `super::SemaAnalyzer`).

use super::borrow::{BorrowCheckOp, BorrowChecker, BorrowQuery, BorrowQueryResult};
use super::diagnostic::SemaReport;
use super::type_info::{describe_type, is_type_copy, parse_atomic_callee};
pub(super) use super::type_info::is_atomic_builtin_callee;
use crate::core::cold_meta::AsmDir;
use crate::core::layout::{
    primitive_size_align, FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind, ReprTarget,
};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use std::cell::RefCell;
use std::collections::HashSet;

thread_local! {
    static EXT_UNSAFE_HASHES: RefCell<HashSet<u64>> = RefCell::new(HashSet::new());
}

pub(super) fn set_ext_unsafe_hashes(hashes: HashSet<u64>) -> HashSet<u64> {
    EXT_UNSAFE_HASHES.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), hashes))
}

pub(super) fn is_ext_unsafe_callee(cname: &str) -> bool {
    let h = fnv1a_64_str(cname);
    EXT_UNSAFE_HASHES.with(|cell| cell.borrow().contains(&h))
}

#[inline]
pub(super) fn is_in_unsafe(checker: &BorrowChecker, table: &AstTable) -> bool {
    matches!(
        checker.query(table, BorrowQuery::IsInUnsafe),
        BorrowQueryResult::Bool(true)
    )
}

#[inline]
pub(super) fn infer_ty(
    table: &AstTable,
    checker: &BorrowChecker,
    expr_id: ExprId,
) -> Option<TypeId> {
    if expr_id == ExprId::NONE {
        return None;
    }
    match checker.query(table, BorrowQuery::InferExprType(expr_id)) {
        BorrowQueryResult::Type(Some(t)) if !matches!(t, TypeId::UNKNOWN | TypeId::GENERIC_T) => {
            Some(t)
        }
        _ => None,
    }
}

/// Resolves an expression's type while preserving safe `&T` / `&mut T` wrappers on
/// `Borrow`, `BorrowField`, and borrowed reference variables (whereas `InferExprType`
/// strips implicit reference wrappers).
pub(super) fn effective_expr_ty_with_ref(
    table: &AstTable,
    checker: &BorrowChecker,
    expr_id: ExprId,
) -> Option<TypeId> {
    let base_ty = infer_ty(table, checker, expr_id)?;
    if base_ty.is_raw_ptr() || base_ty.is_explicit_ref() {
        return Some(base_ty);
    }
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, .. }) | Some(ExprView::BorrowField { kind, .. }) => {
            Some(TypeId::ref_of_elem(base_ty, kind))
        }
        Some(ExprView::Var(sym)) => {
            if matches!(
                checker.query(table, BorrowQuery::IsRefVar(sym)),
                BorrowQueryResult::Bool(true)
            ) {
                if let BorrowQueryResult::Borrow(Some(rk)) =
                    checker.query(table, BorrowQuery::RefKind(sym))
                {
                    return Some(TypeId::ref_of_elem(base_ty, rk));
                }
            }
            Some(base_ty)
        }
        _ => Some(base_ty),
    }
}

#[inline]
pub(super) fn fnv1a_64_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Validates `#[repr(...)]` attributes on structs/enums/unions and ensures
/// every `union` field implements `Copy`.
pub(super) fn validate_repr_and_unions(table: &AstTable, report: &mut SemaReport) {
    for (sidx, sdef) in table.structs.iter().enumerate() {
        let repr = table.cold.struct_repr(sidx);
        if let Err(msg) = repr.validate_for(ReprTarget::Struct) {
            report.push_simple("E0517", msg, sdef.span);
            continue;
        }
        if repr.kind == ReprKind::Transparent {
            let inputs: Vec<FieldLayoutInput> = sdef
                .fields
                .iter()
                .map(|f| {
                    let (sz, al) = resolve_layout_for_sema(table, f.ty, 0).unwrap_or((4, 4));
                    FieldLayoutInput::new(f.ty, sz, al)
                })
                .collect();
            if let Err(msg) =
                LayoutEngine::compute_struct_layout(repr, &inputs, LayoutOptions::default())
            {
                report.push_simple("E0690", msg, sdef.span);
            }
        }
    }

    for (eidx, edef) in table.enums.iter().enumerate() {
        let repr = table.cold.enum_repr(eidx);
        if let Err(msg) = repr.validate_for(ReprTarget::Enum) {
            report.push_simple("E0517", msg, edef.span);
            continue;
        }
        if repr.kind == ReprKind::Transparent {
            if edef.variants.len() != 1 {
                report.push_simple(
                    "E0690",
                    "transparent enum must have exactly one variant".to_string(),
                    edef.span,
                );
            } else {
                let inputs: Vec<FieldLayoutInput> = edef.variants[0]
                    .payload_types
                    .iter()
                    .map(|&ty| {
                        let (sz, al) = resolve_layout_for_sema(table, ty, 0).unwrap_or((4, 4));
                        FieldLayoutInput::new(ty, sz, al)
                    })
                    .collect();
                if let Err(msg) =
                LayoutEngine::compute_struct_layout(repr, &inputs, LayoutOptions::default())
            {
                    report.push_simple("E0690", msg, edef.span);
                }
            }
        }
    }

    let mut uidx = 0usize;
    while let Some(udef) = table.cold.union_def(uidx) {
        uidx += 1;
        if let Err(msg) = udef.repr.validate_for(ReprTarget::Union) {
            report.push_simple("E0517", msg, udef.span);
        }
        if udef.fields.is_empty() {
            report.push_simple(
                "E0517",
                format!(
                    "Union `{}` must declare at least one field",
                    table.symbols.resolve(udef.name)
                ),
                udef.span,
            );
        }
        for field in &udef.fields {
            if field.ty != TypeId::UNKNOWN
                && field.ty != TypeId::GENERIC_T
                && !is_type_copy(table, field.ty)
            {
                report.push_simple(
                    "E0740",
                    format!(
                        "Field `{}` of union `{}` has non-Copy type `{}`; union fields must implement `Copy`",
                        table.symbols.resolve(field.name),
                        table.symbols.resolve(udef.name),
                        describe_type(table, field.ty)
                    ),
                    field.span,
                );
            }
        }
    }
}

pub(super) fn resolve_layout_for_sema(
    table: &AstTable,
    ty: TypeId,
    depth: usize,
) -> Option<(u32, u32)> {
    if depth >= 32 || matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
        return None;
    }
    if let Some(pair) = primitive_size_align(ty) {
        return Some(pair);
    }
    if ty.strip_ref() == TypeId::ORDERING {
        return Some((4, 4));
    }
    if let Some((_, w)) = ty.strip_ref().atomic_info() {
        return Some((w as u32, w as u32));
    }
    match ty.classify() {
        TypeKind::Array(elem, len) => {
            let (esz, eal) = resolve_layout_for_sema(table, elem, depth + 1)?;
            let cnt = u32::try_from(len).ok()?;
            Some((esz.checked_mul(cnt)?, eal))
        }
        TypeKind::Struct(sidx) => {
            let sdef = table.structs.get(sidx)?;
            if sdef.fields.is_empty() {
                return Some((sdef.size_bytes, sdef.align_bytes.max(1)));
            }
            let mut inputs = Vec::with_capacity(sdef.fields.len());
            for f in &sdef.fields {
                let (sz, al) = resolve_layout_for_sema(table, f.ty, depth + 1)?;
                inputs.push(FieldLayoutInput::new(f.ty, sz, al));
            }
            if sdef.size_bytes > 0 {
                return Some((sdef.size_bytes, sdef.align_bytes.max(1)));
            }
            let repr = table.cold.struct_repr(sidx);
            let opts = LayoutOptions {
                preserve_decl_order: repr.kind == ReprKind::C,
            };
            let layout = LayoutEngine::compute_struct_layout(repr, &inputs, opts).ok()?;
            Some((layout.size_bytes, layout.align_bytes))
        }
        TypeKind::Union(uidx) => {
            let udef = table.cold.union_def(uidx)?;
            let mut inputs = Vec::with_capacity(udef.fields.len());
            for f in &udef.fields {
                let (sz, al) = resolve_layout_for_sema(table, f.ty, depth + 1)?;
                inputs.push(FieldLayoutInput::new(f.ty, sz, al));
            }
            if udef.size_bytes > 0 {
                return Some((udef.size_bytes, udef.align_bytes.max(1)));
            }
            let layout = LayoutEngine::compute_union_layout(udef.repr, &inputs).ok()?;
            Some((layout.size_bytes, layout.align_bytes))
        }
        TypeKind::Enum(eidx) => {
            let edef = table.enums.get(eidx)?;
            let mut v_inputs = Vec::with_capacity(edef.variants.len());
            for v in &edef.variants {
                let mut f_inputs = Vec::with_capacity(v.payload_types.len());
                for &pty in &v.payload_types {
                    let (sz, al) = resolve_layout_for_sema(table, pty, depth + 1)?;
                    f_inputs.push(FieldLayoutInput::new(pty, sz, al));
                }
                v_inputs.push(f_inputs);
            }
            let refs: Vec<&[FieldLayoutInput]> = v_inputs.iter().map(|v| v.as_slice()).collect();
            let layout =
                LayoutEngine::compute_enum_layout(table.cold.enum_repr(eidx), &refs).ok()?;
            Some((layout.size_bytes, layout.align_bytes))
        }
        _ => None,
    }
}

fn emit_e0133(report: &mut SemaReport, action: &str, sp: Span) {
    report.push_simple(
        "E0133",
        format!("E0133: {} is unsafe and requires unsafe function or block", action),
        sp,
    );
}

pub(super) fn check_unsafe_deref(
    table: &AstTable,
    checker: &BorrowChecker,
    inner: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    if let Some(ty) = infer_ty(table, checker, inner) {
        if ty.is_raw_ptr() && !is_in_unsafe(checker, table) {
            emit_e0133(report, "dereference of raw pointer", sp);
        }
    }
}

pub(super) fn check_raw_deref_assign(
    table: &AstTable,
    checker: &BorrowChecker,
    ptr_expr: ExprId,
    value: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let mut cur = ptr_expr;
    let mut saw_deref = false;
    let mut root_ptr_ty: Option<TypeId> = None;
    for _ in 0..16 {
        match table.pod.expr_node(cur).map(|(v, _)| v) {
            Some(ExprView::Deref(inner)) => {
                saw_deref = true;
                if let Some(ity) = infer_ty(table, checker, inner) {
                    if ity.is_raw_ptr() {
                        root_ptr_ty = Some(ity);
                        break;
                    }
                }
                cur = inner;
            }
            Some(ExprView::FieldAccess { base, .. }) => {
                cur = base;
            }
            _ => break,
        }
    }
    if !saw_deref {
        if let Some(pty) = infer_ty(table, checker, ptr_expr) {
            if pty.is_raw_ptr() {
                root_ptr_ty = Some(pty);
                if !is_in_unsafe(checker, table) {
                    emit_e0133(report, "dereference of raw pointer", sp);
                }
            }
        }
    }
    if let Some(pty) = root_ptr_ty {
        if !matches!(pty.strip_one_raw_ptr(), Some((_, true))) {
            report.push_simple(
                "E0594",
                format!(
                    "Cannot assign to data in a `*const` pointer of type `{}`",
                    describe_type(table, pty)
                ),
                sp,
            );
        }
    }
    if let (Some(lhs_ty), Some(rhs_ty)) = (
        infer_ty(table, checker, ptr_expr).map(|t| {
            if saw_deref {
                t
            } else {
                t.strip_one_raw_ptr().map(|(inner, _)| inner).unwrap_or(t)
            }
        }),
        infer_ty(table, checker, value),
    ) {
        check_raw_ptr_pair_compat(table, lhs_ty, rhs_ty, sp, "raw pointer assignment", report);
    }
}

pub(super) fn check_union_field_read(
    table: &AstTable,
    checker: &BorrowChecker,
    base: ExprId,
    field: SymbolId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(base_ty) = infer_ty(table, checker, base) else {
        return;
    };
    if let TypeKind::Union(uidx) = base_ty.strip_ref().classify() {
        if !is_in_unsafe(checker, table) {
            emit_e0133(
                report,
                &format!("access to union field `{}`", table.symbols.resolve(field)),
                sp,
            );
        }
        let _ = uidx;
    }
}

pub(super) fn check_union_borrow_field(
    table: &AstTable,
    checker: &BorrowChecker,
    base: SymbolId,
    field: SymbolId,
    sp: Span,
    report: &mut SemaReport,
) {
    let base_ty = match checker.query(table, BorrowQuery::LookupVarType(base)) {
        BorrowQueryResult::Type(Some(t)) => t,
        _ => return,
    };
    if matches!(base_ty.strip_ref().classify(), TypeKind::Union(_))
        && !is_in_unsafe(checker, table)
    {
        emit_e0133(
            report,
            &format!("access to union field `{}`", table.symbols.resolve(field)),
            sp,
        );
    }
}

pub(super) fn check_union_init(
    table: &AstTable,
    checker: &BorrowChecker,
    union_name: SymbolId,
    field: SymbolId,
    value: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(uidx) = table.cold.find_union_index(union_name) else {
        report.push_simple(
            "E0422",
            format!(
                "Cannot find union `{}` in this scope",
                table.symbols.resolve(union_name)
            ),
            sp,
        );
        return;
    };
    let Some(udef) = table.cold.union_def(uidx) else {
        return;
    };
    let Some(fdef) = udef.fields.iter().find(|f| f.name == field) else {
        report.push_simple(
            "E0560",
            format!(
                "Union `{}` has no field named `{}`",
                table.symbols.resolve(union_name),
                table.symbols.resolve(field)
            ),
            sp,
        );
        return;
    };
    if let Some(val_ty) = infer_ty(table, checker, value) {
        super::float_check::check_float_pair_strict(
            table,
            fdef.ty,
            val_ty,
            sp,
            "union initializer",
            report,
        );
        check_raw_ptr_pair_compat(table, fdef.ty, val_ty, sp, "union initializer", report);
    }
}

pub(super) fn check_raw_addr_of(
    table: &AstTable,
    checker: &mut BorrowChecker,
    _is_mut: bool,
    target: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    if target == ExprId::NONE {
        return;
    }
    match table.pod.expr_node(target).map(|(v, _)| v) {
        Some(ExprView::Var(sym)) => {
            // Only validate declaration and unmoved status without creating any NLL borrow lock.
            checker.check(table, BorrowCheckOp::CheckVarRead { sym, span: sp }, report);
        }
        Some(ExprView::FieldAccess { base, field }) => {
            check_raw_addr_of(table, checker, _is_mut, base, sp, report);
            if let Some(bty) = infer_ty(table, checker, base) {
                checker.check(
                    table,
                    BorrowCheckOp::VerifyTypeHasField {
                        ty: bty,
                        base_sym: None,
                        field,
                        span: sp,
                    },
                    report,
                );
            }
        }
        Some(ExprView::Deref(inner)) => {
            check_raw_addr_of(table, checker, _is_mut, inner, sp, report);
        }
        _ => {}
    }
}

#[inline]
pub(super) fn strip_ptr_prefix(cname: &str) -> Option<&str> {
    cname
        .strip_prefix("core::ptr::")
        .or_else(|| cname.strip_prefix("std::ptr::"))
        .or_else(|| cname.strip_prefix("ptr::"))
}

#[inline]
pub(super) fn is_raw_ptr_unsafe_method(cname: &str) -> bool {
    matches!(
        strip_ptr_prefix(cname),
        Some("read" | "write" | "add" | "sub" | "offset" | "byte_add" | "byte_sub")
    )
}

pub(super) fn check_unsafe_and_ptr_call(
    table: &AstTable,
    checker: &BorrowChecker,
    callee: SymbolId,
    cname: &str,
    args: &[ExprId],
    sp: Span,
    report: &mut SemaReport,
) {
    let fn_is_unsafe = table
        .functions
        .iter()
        .position(|f| f.name == callee)
        .is_some_and(|idx| table.cold.fn_is_unsafe(idx))
        || is_ext_unsafe_callee(cname);
    if fn_is_unsafe && !is_in_unsafe(checker, table) {
        emit_e0133(
            report,
            &format!("call to unsafe function `{}`", cname),
            sp,
        );
    }

    if let Some(ptr_op) = strip_ptr_prefix(cname) {
        if is_raw_ptr_unsafe_method(cname) && !is_in_unsafe(checker, table) {
            emit_e0133(
                report,
                &format!("call to unsafe pointer method `{}`", cname),
                sp,
            );
        }
        if ptr_op == "write" {
            if let Some(&ptr_arg) = args.first() {
                if let Some(pty) = infer_ty(table, checker, ptr_arg) {
                    if matches!(pty.strip_one_raw_ptr(), Some((_, false))) {
                        report.push_simple(
                            "E0594",
                            format!(
                                "Cannot call `write` on `*const` pointer of type `{}`",
                                describe_type(table, pty)
                            ),
                            sp,
                        );
                    }
                    if let (Some((pointee, _)), Some(&val_arg)) =
                        (pty.strip_one_raw_ptr(), args.get(1))
                    {
                        if let Some(vty) = infer_ty(table, checker, val_arg) {
                            super::float_check::check_float_pair_strict(
                                table, pointee, vty, sp, cname, report,
                            );
                            check_raw_ptr_pair_compat(
                                table, pointee, vty, sp, cname, report,
                            );
                        }
                    }
                }
            }
        }
        return;
    }

    if let Some(func) = table.functions.iter().find(|f| f.name == callee) {
        for (&(_, pty), &arg_expr) in func.params.iter().zip(args.iter()) {
            if let Some(arg_ty) = effective_expr_ty_with_ref(table, checker, arg_expr) {
                check_raw_ptr_pair_compat(table, pty, arg_ty, sp, cname, report);
            }
        }
    }
}

pub(super) fn check_raw_ptr_expr_assign(
    table: &AstTable,
    checker: &BorrowChecker,
    expected: TypeId,
    value: ExprId,
    sp: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if let Some(act_ty) = effective_expr_ty_with_ref(table, checker, value) {
        check_raw_ptr_pair_compat(table, expected, act_ty, sp, context, report);
    }
}

pub(super) fn check_raw_ptr_pair_compat(
    table: &AstTable,
    expected: TypeId,
    actual: TypeId,
    sp: Span,
    context: &str,
    report: &mut SemaReport,
) {
    if matches!(expected, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || matches!(actual, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER)
        || expected == actual
    {
        return;
    }
    let exp_ptr = expected.strip_one_raw_ptr();
    let act_ptr = actual.strip_one_raw_ptr();
    if exp_ptr.is_none() && act_ptr.is_none() {
        return;
    }
    match (exp_ptr, act_ptr) {
        (Some((exp_inner, exp_mut)), Some((act_inner, act_mut))) => {
            // Allow `*mut T` -> `*const T`, forbid `*const T` -> `*mut T`.
            let mut_ok = !exp_mut || act_mut;
            let inner_ok = exp_inner == act_inner
                || matches!(exp_inner, TypeId::UNKNOWN | TypeId::GENERIC_T)
                || matches!(act_inner, TypeId::UNKNOWN | TypeId::GENERIC_T);
            if !mut_ok || !inner_ok {
                report.push_simple(
                    "E0308",
                    format!(
                        "Mismatched pointer types in {}: expected `{}`, found `{}`",
                        context,
                        describe_type(table, expected),
                        describe_type(table, actual)
                    ),
                    sp,
                );
            }
        }
        _ => {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in {}: expected `{}`, found `{}` (implicit conversion between raw pointers and safe references/scalars is forbidden)",
                    context,
                    describe_type(table, expected),
                    describe_type(table, actual)
                ),
                sp,
            );
        }
    }
}

pub(super) fn check_raw_ptr_cast(
    table: &AstTable,
    checker: &BorrowChecker,
    inner: ExprId,
    target_ty: TypeId,
    sp: Span,
    report: &mut SemaReport,
) {
    let Some(src_ty) = effective_expr_ty_with_ref(table, checker, inner) else {
        return;
    };
    if src_ty == TypeId::NEVER {
        return;
    }
    let src_is_ptr = src_ty.is_raw_ptr();
    let dst_is_ptr = target_ty.is_raw_ptr();
    if !src_is_ptr && !dst_is_ptr {
        return;
    }
    if src_is_ptr && dst_is_ptr {
        return;
    }
    if src_is_ptr {
        let valid_int_dst = matches!(
            target_ty,
            TypeId::USIZE | TypeId::ISIZE | TypeId::U64 | TypeId::I64
        );
        if !valid_int_dst {
            report.push_simple(
                "E0606",
                format!(
                    "Casting raw pointer `{}` to `{}` is invalid; cast to `usize`, `isize`, `u64`, or `i64`",
                    describe_type(table, src_ty),
                    describe_type(table, target_ty)
                ),
                sp,
            );
        }
        return;
    }
    // `dst_is_ptr` is true and `src_ty` is not a raw pointer.
    let dst_mut = matches!(target_ty.strip_one_raw_ptr(), Some((_, true)));
    if let Some(bk) = src_ty.borrow_kind() {
        let src_stripped = src_ty.strip_one_ref();
        let dst_inner = target_ty
            .strip_one_raw_ptr()
            .map(|(t, _)| t)
            .unwrap_or(TypeId::UNKNOWN);
        if bk == BorrowKind::Shared && dst_mut {
            report.push_simple(
                "E0606",
                format!(
                    "Casting shared reference `{}` to mutable raw pointer `{}` is invalid",
                    describe_type(table, src_ty),
                    describe_type(table, target_ty)
                ),
                sp,
            );
            return;
        }
        if dst_inner != TypeId::UNKNOWN
            && src_stripped != TypeId::UNKNOWN
            && src_stripped != dst_inner
        {
            report.push_simple(
                "E0606",
                format!(
                    "Casting `{}` to `{}` changes pointee type; cast to `{}` first",
                    describe_type(table, src_ty),
                    describe_type(table, target_ty),
                    describe_type(table, TypeId::raw_ptr_of(src_stripped, dst_mut))
                ),
                sp,
            );
        }
        return;
    }
    let is_int_lit = matches!(
        table.pod.expr_node(inner).map(|(v, _)| v),
        Some(ExprView::IntLit(_) | ExprView::Int64Lit { .. })
    );
    let valid_int_src = matches!(
        src_ty,
        TypeId::USIZE | TypeId::ISIZE | TypeId::U64 | TypeId::I64
    ) || (is_int_lit && src_ty.is_integer());
    if !valid_int_src {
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

pub(super) fn check_raw_ptr_binary(
    table: &AstTable,
    checker: &BorrowChecker,
    op: BinaryOp,
    lhs: ExprId,
    rhs: ExprId,
    sp: Span,
    report: &mut SemaReport,
) {
    let lty = infer_ty(table, checker, lhs);
    let rty = infer_ty(table, checker, rhs);
    let l_ptr = lty.is_some_and(|t| t.is_raw_ptr());
    let r_ptr = rty.is_some_and(|t| t.is_raw_ptr());
    if !l_ptr && !r_ptr {
        return;
    }
    let is_cmp = matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::ULt
            | BinaryOp::ULe
            | BinaryOp::UGt
            | BinaryOp::UGe
    );
    if !is_cmp {
        report.push_simple(
            "E0369",
            format!(
                "Binary operation `{:?}` cannot be applied to raw pointer type `{}`",
                op,
                describe_type(table, lty.or(rty).unwrap_or(TypeId::UNKNOWN))
            ),
            sp,
        );
    }
    if let (Some(lt), Some(rt)) = (lty, rty) {
        if lt.is_raw_ptr() != rt.is_raw_ptr() {
            report.push_simple(
                "E0308",
                format!(
                    "Mismatched types in pointer comparison: `{}` vs `{}`",
                    describe_type(table, lt),
                    describe_type(table, rt)
                ),
                sp,
            );
        }
    }
}

pub(super) fn extract_ordering_code(table: &AstTable, eid: ExprId) -> Option<u8> {
    let (view, _) = table.pod.expr_node(eid)?;
    match view {
        ExprView::Cast { expr, ty } if ty == TypeId::ORDERING => {
            extract_ordering_code(table, expr)
        }
        ExprView::IntLit(v) if (0..=4).contains(&v) => Some(v as u8),
        ExprView::IntLit(v) => Some((v as u64).min(255) as u8),
        ExprView::Int64Lit { pool_idx, .. } => {
            table.cold.int64_bits(pool_idx).map(|v| v.min(255) as u8)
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
    checker: &BorrowChecker,
    arg: ExprId,
    role: &str,
    method: &str,
    sp: Span,
    report: &mut SemaReport,
) {
    if let Some(ty) = infer_ty(table, checker, arg) {
        if !matches!(ty.strip_ref(), TypeId::ORDERING | TypeId::UNKNOWN | TypeId::GENERIC_T) {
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
                format!("Invalid atomic `Ordering` discriminant `{}` in `{}`", code, method),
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
    checker: &BorrowChecker,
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
                format!("`{}` takes 1 `Ordering` argument, supplied {}", cname, args.len()),
                sp,
            );
        } else {
            check_ordering_arg(table, checker, args[0], "ordering", method, sp, report);
        }
        return true;
    }

    if method == "new" || method.starts_with("new_") {
        if args.len() != 1 {
            report.push_simple(
                "E0061",
                format!("`{}` takes 1 initial value argument, supplied {}", cname, args.len()),
                sp,
            );
        } else if let Some(ety) = explicit_ty {
            if let Some((inner, _)) = ety.atomic_info() {
                if let Some(vty) = infer_ty(table, checker, args[0]) {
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
    let recv_ty = infer_ty(table, checker, recv_expr)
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
    if let (Some(exp_t), Some(act_t)) = (explicit_ty, infer_ty(table, checker, recv_expr).map(|t| t.strip_ref())) {
        if act_t.is_atomic() && exp_t != act_t && !(is_atomic_ptr_ty(exp_t) && is_atomic_ptr_ty(act_t)) {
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
                    format!("`{}` takes 2 arguments (self, order), supplied {}", cname, args.len()),
                    sp,
                );
            } else {
                check_ordering_arg(table, checker, args[1], "ordering", "load", sp, report);
            }
        }
        "store" => {
            if args.len() != 3 {
                report.push_simple(
                    "E0061",
                    format!("`{}` takes 3 arguments (self, val, order), supplied {}", cname, args.len()),
                    sp,
                );
            } else {
                if let Some(vty) = infer_ty(table, checker, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], vty, cname, sp, report);
                }
                check_ordering_arg(table, checker, args[2], "ordering", "store", sp, report);
            }
        }
        "swap" => {
            if args.len() != 3 {
                report.push_simple(
                    "E0061",
                    format!("`{}` takes 3 arguments (self, val, order), supplied {}", cname, args.len()),
                    sp,
                );
            } else {
                if let Some(vty) = infer_ty(table, checker, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], vty, cname, sp, report);
                }
                check_ordering_arg(table, checker, args[2], "ordering", "swap", sp, report);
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
                    format!("`{}` takes 3 arguments (self, val, order), supplied {}", cname, args.len()),
                    sp,
                );
            } else {
                if let Some(vty) = infer_ty(table, checker, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], vty, cname, sp, report);
                }
                check_ordering_arg(table, checker, args[2], "ordering", method, sp, report);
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
                if let Some(cty) = infer_ty(table, checker, args[1]) {
                    check_atomic_value_compat(table, inner_ty, args[1], cty, cname, sp, report);
                }
                if let Some(nty) = infer_ty(table, checker, args[2]) {
                    check_atomic_value_compat(table, inner_ty, args[2], nty, cname, sp, report);
                }
                check_ordering_arg(
                    table,
                    checker,
                    args[3],
                    "success ordering",
                    method,
                    sp,
                    report,
                );
                check_ordering_arg(
                    table,
                    checker,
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

pub(super) fn check_inline_asm(
    table: &AstTable,
    checker: &mut BorrowChecker,
    asm_idx: u32,
    sp: Span,
    report: &mut SemaReport,
) {
    if !is_in_unsafe(checker, table) {
        emit_e0133(report, "use of inline assembly", sp);
    }
    let Some(spec) = table.cold.inline_asm(asm_idx).cloned() else {
        report.push_simple(
            "E0669",
            format!("Missing inline assembly descriptor at index {}", asm_idx),
            sp,
        );
        return;
    };
    if spec.template.trim().is_empty() {
        report.push_simple("E0669", "Inline assembly template cannot be empty".to_string(), sp);
    }
    for op in &spec.operands {
        if matches!(op.dir, AsmDir::In | AsmDir::InOut) && op.expr != ExprId::NONE {
            if let Some(ty) = infer_ty(table, checker, op.expr) {
                let base = ty.strip_ref();
                let scalar_or_ptr = base.is_integer()
                    || base.is_float()
                    || matches!(base, TypeId::BOOL | TypeId::CHAR)
                    || base.is_raw_ptr();
                if !scalar_or_ptr && !matches!(base, TypeId::UNKNOWN | TypeId::GENERIC_T) {
                    report.push_simple(
                        "E0669",
                        format!(
                            "Invalid inline assembly operand type `{}`; expected integer, float, bool, char, or raw pointer",
                            describe_type(table, ty)
                        ),
                        sp,
                    );
                }
            }
        }
        if matches!(op.dir, AsmDir::Out | AsmDir::InOut | AsmDir::LateOut) {
            let target_sym = op.out_target.or_else(|| {
                if op.expr != ExprId::NONE {
                    match table.pod.expr_node(op.expr).map(|(v, _)| v) {
                        Some(ExprView::Var(sym)) => Some(sym),
                        _ => None,
                    }
                } else {
                    None
                }
            });
            let Some(sym) = target_sym else {
                report.push_simple(
                    "E0308",
                    "Inline assembly output operand must bind to a mutable variable".to_string(),
                    sp,
                );
                continue;
            };
            if !matches!(
                checker.query(table, BorrowQuery::IsDeclaredVar(sym)),
                BorrowQueryResult::Bool(true)
            ) {
                let name = table.symbols.resolve(sym);
                report.push_simple(
                    "E0425",
                    format!("Cannot find value `{}` in this scope for `asm!` output", name),
                    sp,
                );
                continue;
            }
            checker.check(
                table,
                BorrowCheckOp::CheckVarAssignWritable {
                    target: sym,
                    span: sp,
                },
                report,
            );
        }
    }
}

pub(super) fn check_transmute(
    table: &AstTable,
    checker: &BorrowChecker,
    expr: ExprId,
    target_ty: TypeId,
    sp: Span,
    report: &mut SemaReport,
) {
    if !is_in_unsafe(checker, table) {
        emit_e0133(report, "call to `core::mem::transmute`", sp);
    }
    let src_ty = effective_expr_ty_with_ref(table, checker, expr);
    let src_layout = src_ty.and_then(|t| resolve_layout_for_sema(table, t, 0));
    let dst_layout = resolve_layout_for_sema(table, target_ty, 0);
    match (src_layout, dst_layout) {
        (Some((src_sz, _)), Some((dst_sz, _))) if src_sz == dst_sz => {}
        (Some((src_sz, _)), Some((dst_sz, _))) => {
            let src_name = src_ty
                .map(|t| describe_type(table, t))
                .unwrap_or_else(|| "<unknown>".to_string());
            let dst_name = describe_type(table, target_ty);
            report.push_simple(
                "E0512",
                format!(
                    "E0512: cannot transmute between types of different sizes, or dependently-sized types: transmute called with types of different sizes (`{}` is {} bytes, `{}` is {} bytes)",
                    src_name, src_sz, dst_name, dst_sz
                ),
                sp,
            );
        }
        _ => {
            let src_name = src_ty
                .map(|t| describe_type(table, t))
                .unwrap_or_else(|| "<unknown>".to_string());
            let dst_name = describe_type(table, target_ty);
            report.push_simple(
                "E0512",
                format!(
                    "E0512: cannot transmute between types of different sizes, or dependently-sized types: transmute called with types of different sizes or unresolved layout (`{}` to `{}`)",
                    src_name, dst_name
                ),
                sp,
            );
        }
    }
}

pub(super) fn check_intrinsic_call(
    table: &AstTable,
    checker: &BorrowChecker,
    cname: &str,
    args: &[ExprId],
    sp: Span,
    report: &mut SemaReport,
) {
    let requires_unsafe = matches!(
        cname,
        "intrinsic::copy_nonoverlapping"
            | "intrinsic::copy"
            | "intrinsic::write_bytes"
            | "intrinsic::abort"
    );
    if requires_unsafe && !is_in_unsafe(checker, table) {
        emit_e0133(report, &format!("call to unsafe intrinsic `{}`", cname), sp);
    }

    let expected_arity = match cname {
        "intrinsic::copy_nonoverlapping" | "intrinsic::copy" | "intrinsic::write_bytes" => {
            Some(3usize)
        }
        "intrinsic::rol" | "intrinsic::ror" => Some(2usize),
        "intrinsic::ctlz"
        | "intrinsic::cttz"
        | "intrinsic::ctpop"
        | "intrinsic::bswap"
        | "intrinsic::likely"
        | "intrinsic::unlikely"
        | "intrinsic::black_box" => Some(1usize),
        "intrinsic::abort" => Some(0usize),
        "intrinsic::needs_drop" => None,
        _ => None,
    };
    if let Some(exp) = expected_arity {
        if args.len() != exp {
            report.push_simple(
                "E0061",
                format!(
                    "Intrinsic `{}` expects {} argument(s), but {} were supplied",
                    cname,
                    exp,
                    args.len()
                ),
                sp,
            );
        }
    } else if cname == "intrinsic::needs_drop" && args.len() > 1 {
        report.push_simple(
            "E0061",
            format!(
                "Intrinsic `{}` expects at most 1 type-carrier argument, but {} were supplied",
                cname,
                args.len()
            ),
            sp,
        );
    }
}
