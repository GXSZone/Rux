//! Semantic verification for `extern` FFI declarations, `extern static` access,
//! variadic C calls, `#[no_mangle]`/`#[export_name]` uniqueness, and FFI `#[repr]` checks.
//!
//! Boundary invariant: strictly downward-only on
//! `super::{borrow, diagnostic, ownership, types}` and `crate::core`.

use super::borrow::{BorrowChecker, BorrowQuery, BorrowQueryResult};
use super::diagnostic::{DiagnosticLabel, SemaReport};
use super::ownership::apply_callable_arg_move;
use super::types::{
    check_type_op, check_value_against_expected, describe_type, SemaBorrowEnv, TypeCheckOp,
};
use crate::core::cold_meta::ColdReprTarget;
use crate::core::layout::ReprKind;
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{ExprId, Span, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

/// Validates `#[no_mangle]` / `#[export_name]` symbol uniqueness and FFI `#[repr]`
/// safety across `extern` declarations, `extern static`s, and exported C-ABI functions.
pub(super) fn validate_extern_and_ffi(table: &AstTable, report: &mut SemaReport) {
    let ext = table.cold.pools().ext.view();
    let mut seen_exports: HashMap<String, Span> = HashMap::new();

    for exp in ext.fn_exports {
        let Some(func) = table.functions.get(exp.fn_idx as usize) else {
            continue;
        };
        if exp.no_mangle && exp.export_name.is_some() {
            report.push_simple(
                "E0758",
                format!(
                    "`#[no_mangle]` and `#[export_name]` cannot both be applied to `{}`",
                    table.symbols.resolve(func.name)
                ),
                func.name_span,
            );
        }
        let exported_name = if let Some(ref custom) = exp.export_name {
            if custom.is_empty() {
                report.push_simple(
                    "E0758",
                    format!(
                        "`#[export_name]` on `{}` cannot be empty",
                        table.symbols.resolve(func.name)
                    ),
                    func.name_span,
                );
                continue;
            }
            Some(custom.clone())
        } else if exp.no_mangle {
            let full = table.symbols.resolve(func.name);
            Some(full.rsplit("::").next().unwrap_or(full).to_string())
        } else {
            None
        };

        if let Some(sym_name) = exported_name {
            if let Some(&first_sp) = seen_exports.get(&sym_name) {
                report.push_rich(
                    "E0428",
                    format!(
                        "Symbol `{}` is exported multiple times via `#[no_mangle]` or `#[export_name]`",
                        sym_name
                    ),
                    func.name_span,
                    vec![DiagnosticLabel {
                        span: first_sp,
                        message: format!("first export of `{}` occurs here", sym_name),
                    }],
                    Some("give each exported symbol a unique `#[export_name = \"...\"]`".to_string()),
                    None,
                );
            } else {
                seen_exports.insert(sym_name, func.name_span);
            }
        }

        if exp.abi.is_c_abi() {
            let fn_name = table.symbols.resolve(func.name);
            let ctx = format!("`extern` function `{}`", fn_name);
            for &(_, pty) in &func.params {
                check_ffi_safe_type(table, pty, &ctx, func.name_span, report, 0);
            }
            check_ffi_safe_type(table, func.return_ty, &ctx, func.name_span, report, 0);
        }
    }

    for decl in ext.extern_fns {
        if decl.abi.is_c_abi() {
            let ctx = format!("`extern` declaration `{}`", table.symbols.resolve(decl.local_name));
            for &pty in &decl.params {
                check_ffi_safe_type(table, pty, &ctx, decl.span, report, 0);
            }
            check_ffi_safe_type(table, decl.return_ty, &ctx, decl.span, report, 0);
        }
    }

    for st in ext.extern_statics {
        if st.link_name.starts_with("__rux_local_static::") {
            continue;
        }
        let ctx = format!("`extern static` `{}`", table.symbols.resolve(st.local_name));
        check_ffi_safe_type(table, st.ty, &ctx, st.span, report, 0);
    }
}

fn check_ffi_safe_type(
    table: &AstTable,
    ty: TypeId,
    context: &str,
    span: Span,
    report: &mut SemaReport,
    depth: usize,
) {
    if depth >= 16
        || matches!(
            ty,
            TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER | TypeId::UNIT
        )
        || ty.is_c_variadic()
    {
        return;
    }
    if ty.is_raw_ptr() {
        return;
    }
    if let Some(sig_idx) = ty.fn_ptr_idx() {
        let (abi, _) = table.cold.fn_ptr_abi(sig_idx);
        if !abi.is_c_abi() {
            report.push_simple(
                "E0517",
                format!(
                    "FFI-unsafe function pointer `{}` in {}: use `extern \"C\" fn(...)`",
                    describe_type(table, ty),
                    context
                ),
                span,
            );
        }
        return;
    }
    if ty.is_explicit_ref() {
        let inner = ty.strip_one_ref();
        if matches!(inner, TypeId::STR | TypeId::BYTES) || ty.is_slice_fat_ptr() || ty.is_dyn_fat_ptr() {
            report.push_simple(
                "E0517",
                format!(
                    "FFI-unsafe fat reference `{}` in {}",
                    describe_type(table, ty),
                    context
                ),
                span,
            );
        }
        return;
    }
    if ty == TypeId::STRING || ty.is_tuple() || ty.is_closure_ty() || ty.is_slice() || ty.is_extern_opaque() {
        report.push_simple(
            "E0517",
            format!(
                "FFI-unsafe type `{}` in {}",
                describe_type(table, ty),
                context
            ),
            span,
        );
        return;
    }
    match ty.classify() {
        TypeKind::Struct(sidx) => {
            let repr = table.cold.repr(ColdReprTarget::Struct(sidx));
            if repr.kind == ReprKind::Rust {
                report.push_simple(
                    "E0517",
                    format!(
                        "FFI-unsafe struct `{}` in {}: add `#[repr(C)]` or `#[repr(transparent)]`",
                        describe_type(table, ty),
                        context
                    ),
                    span,
                );
            } else if repr.kind == ReprKind::Transparent {
                if let Some(sdef) = table.structs.get(sidx) {
                    if let Some(first) = sdef.fields.first() {
                        check_ffi_safe_type(table, first.ty, context, span, report, depth + 1);
                    }
                }
            }
        }
        TypeKind::Enum(eidx) => {
            let repr = table.cold.repr(ColdReprTarget::Enum(eidx));
            if repr.kind == ReprKind::Rust && repr.int_repr.is_none() {
                report.push_simple(
                    "E0517",
                    format!(
                        "FFI-unsafe enum `{}` in {}: add `#[repr(C)]` or an integer repr",
                        describe_type(table, ty),
                        context
                    ),
                    span,
                );
            }
        }
        TypeKind::Union(uidx) => {
            if let Some(udef) = table.cold.union_def(uidx) {
                if udef.repr.kind == ReprKind::Rust {
                    report.push_simple(
                        "E0517",
                        format!(
                            "FFI-unsafe union `{}` in {}: add `#[repr(C)]`",
                            describe_type(table, ty),
                            context
                        ),
                        span,
                    );
                }
            }
        }
        TypeKind::Array(elem, _) => {
            check_ffi_safe_type(table, elem, context, span, report, depth + 1);
        }
        TypeKind::Vec(_) | TypeKind::Map(_, _) => {
            report.push_simple(
                "E0517",
                format!(
                    "FFI-unsafe container type `{}` in {}",
                    describe_type(table, ty),
                    context
                ),
                span,
            );
        }
        _ => {}
    }
}

/// Validates a direct call to an `extern` function (`E0133` unsafe boundary, fixed vs variadic arity, fixed param types).
///
/// Returns `true` when `callee` resolved to an `ExternFnDecl`.
pub(super) fn check_extern_fn_call(
    table: &AstTable,
    callee: SymbolId,
    args: &[ExprId],
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) -> bool {
    if table.functions.iter().any(|f| f.name == callee) {
        return false;
    }
    let Some(decl) = table
        .cold
        .pools()
        .ext
        .view()
        .extern_fns
        .iter()
        .find(|ef| ef.local_name == callee)
        .cloned()
    else {
        return false;
    };
    let cname = table.symbols.resolve(callee);
    if decl.is_unsafe && !checker.is_in_unsafe() {
        report.push_simple(
            "E0133",
            format!(
                "E0133: call to extern function `{}` is unsafe and requires unsafe function or block",
                cname
            ),
            sp,
        );
    }
    if decl.is_variadic {
        if args.len() < decl.params.len() {
            report.push_simple(
                "E0401",
                format!(
                    "Extern variadic function `{}` requires at least {} argument(s), but {} were supplied",
                    cname,
                    decl.params.len(),
                    args.len()
                ),
                sp,
            );
        }
    } else if args.len() != decl.params.len() {
        report.push_simple(
            "E0401",
            format!(
                "Extern function `{}` expects {} argument(s), but {} were supplied",
                cname,
                decl.params.len(),
                args.len()
            ),
            sp,
        );
    }

    for (arg_idx, (&exp_ty, &arg_eid)) in decl.params.iter().zip(args.iter()).enumerate() {
        let owner_prefix = cname.rsplit_once("::").map(|(p, _)| p).unwrap_or("");
        let owner_is_type = !owner_prefix.is_empty()
            && (table.structs.iter().any(|s| {
                let sn = table.symbols.resolve(s.name);
                sn == owner_prefix || sn.rsplit("::").next() == Some(owner_prefix)
            }) || table.enums.iter().any(|e| {
                let en = table.symbols.resolve(e.name);
                en == owner_prefix || en.rsplit("::").next() == Some(owner_prefix)
            }));
        let is_rust_method_autoref = arg_idx == 0
            && decl.abi == crate::core::ext_meta::ExternAbi::Rust
            && owner_is_type
            && exp_ty.is_explicit_ref()
            && !exp_ty.is_dyn_fat_ptr()
            && !matches!(
                table.pod.expr_node(arg_eid).map(|(v, _)| v),
                Some(ExprView::Borrow { .. } | ExprView::DynCoerce { .. })
            );
        let check_ty = if is_rust_method_autoref {
            exp_ty.strip_one_ref()
        } else {
            exp_ty
        };
        check_value_against_expected(
            table,
            checker,
            check_ty,
            arg_eid,
            sp,
            "extern function call",
            report,
        );
        apply_callable_arg_move(table, exp_ty, arg_eid, sp, checker, report);
    }
    true
}

/// Enforces `E0133` when reading an `extern static` outside `unsafe`.
pub(super) fn check_extern_static_read(
    table: &AstTable,
    sym: SymbolId,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    if matches!(
        checker.query(table, BorrowQuery::IsDeclaredVar(sym)),
        BorrowQueryResult::Bool(true)
    ) {
        return;
    }
    if table
        .cold
        .pools()
        .ext
        .view()
        .extern_statics
        .iter()
        .any(|s| {
            s.local_name == sym
                && (!s.link_name.starts_with("__rux_local_static::") || s.is_mut)
        })
        && !checker.is_in_unsafe()
    {
        report.push_simple(
            "E0133",
            format!(
                "E0133: use of extern static `{}` is unsafe and requires unsafe function or block",
                table.symbols.resolve(sym)
            ),
            sp,
        );
    }
}

/// Enforces `E0133` and mutability checks when taking `&raw const/mut` of an `extern static`.
pub(super) fn check_extern_static_raw_addr(
    table: &AstTable,
    is_mut: bool,
    target: ExprId,
    sp: Span,
    checker: &BorrowChecker,
    report: &mut SemaReport,
) {
    let mut cur = target;
    for _ in 0..16 {
        let Some((view, _)) = table.pod.expr_node(cur) else {
            return;
        };
        match view {
            ExprView::Var(sym) => {
                if matches!(
                    checker.query(table, BorrowQuery::IsDeclaredVar(sym)),
                    BorrowQueryResult::Bool(true)
                ) {
                    return;
                }
                if let Some(st) = table
                    .cold
                    .pools()
                    .ext
                    .view()
                    .extern_statics
                    .iter()
                    .find(|s| s.local_name == sym)
                {
                    let requires_unsafe =
                        !st.link_name.starts_with("__rux_local_static::") || st.is_mut;
                    if requires_unsafe && !checker.is_in_unsafe() {
                        report.push_simple(
                            "E0133",
                            format!(
                                "E0133: use of extern static `{}` is unsafe and requires unsafe function or block",
                                table.symbols.resolve(sym)
                            ),
                            sp,
                        );
                    }
                    if is_mut && !st.is_mut {
                        report.push_simple(
                            "E0596",
                            format!(
                                "Cannot borrow immutable extern static `{}` as mutable",
                                table.symbols.resolve(sym)
                            ),
                            sp,
                        );
                    }
                }
                return;
            }
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => cur = base,
            _ => return,
        }
    }
}

/// Enforces `E0133`, `mut` check (`E0594`), and RHS type checking when assigning to an `extern static`.
///
/// Returns `true` when `target` resolved to an `ExternStaticDecl` (not shadowed by a local variable).
pub(super) fn check_extern_static_assign(
    table: &AstTable,
    target: SymbolId,
    value: ExprId,
    sp: Span,
    checker: &mut BorrowChecker,
    report: &mut SemaReport,
) -> bool {
    if matches!(
        checker.query(table, BorrowQuery::IsDeclaredVar(target)),
        BorrowQueryResult::Bool(true)
    ) {
        return false;
    }
    let Some(st) = table
        .cold
        .pools()
        .ext
        .view()
        .extern_statics
        .iter()
        .find(|s| s.local_name == target)
        .cloned()
    else {
        return false;
    };
    let sname = table.symbols.resolve(target);
    let requires_unsafe = !st.link_name.starts_with("__rux_local_static::") || st.is_mut;
    if requires_unsafe && !checker.is_in_unsafe() {
        report.push_simple(
            "E0133",
            format!(
                "E0133: modification of extern static `{}` is unsafe and requires unsafe function or block",
                sname
            ),
            sp,
        );
    }
    if !st.is_mut {
        report.push_simple(
            "E0594",
            format!("Cannot assign to immutable extern static `{}`", sname),
            sp,
        );
    }
    check_type_op(
        table,
        checker,
        TypeCheckOp::FloatPairExpr {
            expected: st.ty,
            actual_expr: value,
            span: sp,
            context: "extern static assignment",
        },
        report,
    );
    check_type_op(
        table,
        checker,
        TypeCheckOp::RawPtrExprAssign {
            expected: st.ty,
            value,
            span: sp,
            context: "extern static assignment",
        },
        report,
    );
    check_type_op(
        table,
        checker,
        TypeCheckOp::FnPtrOrTupleAssign {
            expected: st.ty,
            value,
            span: sp,
            context: "extern static assignment",
        },
        report,
    );
    true
}
