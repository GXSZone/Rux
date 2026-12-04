//! Type inference, compatibility, floating-point checks, and unsafe/atomic
//! verification for `rux::sema`.
//!
//! Boundary invariant: submodules form an acyclic DAG:
//! `compat -> {atomic, float} -> unsafe_op -> mod`
//! and never depend upward on `sema::borrow`.

mod atomic;
mod callable;
mod compat;
mod dyn_trait;
mod float;
mod unsafe_op;

pub(in crate::sema) use atomic::is_atomic_builtin_callee;
pub(in crate::sema) use callable::{
    check_closure_call_sig, check_fn_ptr_call_sig, check_fn_ptr_or_tuple_assign,
    check_value_against_expected,
};
pub(in crate::sema) use compat::{
    describe_type, extract_field_access_chain, extract_field_path_shared, is_async_builtin_callee,
    is_pin_loan_wrapper_callee, is_struct_non_copy, is_type_copy, lookup_var_type_maps,
    parse_tuple_field_index, step_struct_init_chain, struct_field_borrow_from_type,
    struct_field_borrow_is_leaf_ref, struct_has_drop_impl, DynBitSet, SemaBorrowEnv,
};
#[cfg(test)]
pub(in crate::sema) use unsafe_op::fnv1a_64_str;
pub(in crate::sema) use unsafe_op::{set_ext_unsafe_hashes, validate_repr_and_unions};

use super::diagnostic::SemaReport;
use atomic::{check_atomic_call, infer_atomic_call_ty};
use callable::check_pin_assign_compat;
use compat::{infer_builtin_call_ty, infer_concrete_ty, lookup_composite_field_ty, strip_async_path};
use dyn_trait::{check_dyn_call, check_dyn_coerce, check_dyn_fat_ptr_assign, unwrap_dyn_base};
use float::{
    check_float_binary, check_float_call, check_float_cast, check_float_expr_assign,
    check_float_field_assign, check_float_index_assign, check_float_pair_strict,
    check_float_struct_init, check_float_unary_neg, check_float_var_assign, check_int64_binary,
    check_int64_cast,
};
use unsafe_op::{
    check_inline_asm, check_intrinsic_call, check_raw_addr_of, check_raw_deref_assign,
    check_raw_ptr_binary, check_raw_ptr_cast, check_raw_ptr_expr_assign,
    check_raw_ptr_pair_compat, check_transmute, check_union_borrow_field, check_union_field_read,
    check_union_init, check_unsafe_and_ptr_call, check_unsafe_deref,
};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

pub(in crate::sema) enum CallTypeCheckKind {
    FloatAndUnsafe,
    FloatOnly,
    Atomic,
    Intrinsic,
}

/// Unified type/float/unsafe/atomic validation operation executed via [`check_type_op`].
pub(in crate::sema) enum TypeCheckOp<'a> {
    FloatPairExpr { expected: TypeId, actual_expr: ExprId, span: Span, context: &'a str },
    FloatVarAssign { target: SymbolId, value: ExprId, span: Span },
    FloatFieldAssign { base: SymbolId, field: SymbolId, value: ExprId, span: Span },
    FloatIndexAssign { base: SymbolId, value: ExprId, span: Span },
    FloatExprAssign { target_expr: ExprId, value: ExprId, span: Span },
    FloatStructInit { struct_name: SymbolId, list_start: u32, list_len: u16, span: Span },
    RawPtrExprAssign { expected: TypeId, value: ExprId, span: Span, context: &'a str },
    RawPtrExprPair { expected: TypeId, actual_expr: ExprId, span: Span, context: &'a str },
    RawDerefAssign { ptr_expr: ExprId, value: ExprId, span: Span },
    Cast { inner: ExprId, target_ty: TypeId, span: Span },
    UnaryNeg { inner: ExprId, span: Span },
    Binary { op: BinaryOp, lhs: ExprId, rhs: ExprId, span: Span },
    UnsafeDeref { inner: ExprId, span: Span },
    RawAddrOf { is_mut: bool, target: ExprId, span: Span },
    UnionFieldRead { base: ExprId, field: SymbolId, span: Span },
    UnionBorrowField { base: SymbolId, field: SymbolId, span: Span },
    UnionInit { union_name: SymbolId, field: SymbolId, value: ExprId, span: Span },
    InlineAsm { asm_idx: u32, span: Span },
    Transmute { expr: ExprId, target_ty: TypeId, span: Span },
    FnPtrOrTupleAssign { expected: TypeId, value: ExprId, span: Span, context: &'a str },
    DynCoerce { expr: ExprId, vtable_spec_idx: u32, is_mut: bool, span: Span },
    DynCall { dyn_call_idx: u32, receiver: ExprId, args: &'a [ExprId], span: Span },
    Call { callee: SymbolId, cname: &'a str, args: &'a [ExprId], span: Span, kind: CallTypeCheckKind },
}

/// Deep entrypoint dispatching float, raw-pointer, union, atomic, and intrinsic checks.
pub(in crate::sema) fn check_type_op(
    table: &AstTable,
    env: &mut dyn SemaBorrowEnv,
    op: TypeCheckOp<'_>,
    report: &mut SemaReport,
) {
    match op {
        TypeCheckOp::FloatPairExpr { expected, actual_expr, span, context } => {
            if let Some(act_ty) = infer_concrete_ty(table, env, actual_expr) {
                check_float_pair_strict(table, expected, act_ty, span, context, report);
            }
        }
        TypeCheckOp::FloatVarAssign { target, value, span } => {
            check_float_var_assign(table, env, target, value, span, report);
        }
        TypeCheckOp::FloatFieldAssign { base, field, value, span } => {
            check_float_field_assign(table, env, base, field, value, span, report);
        }
        TypeCheckOp::FloatIndexAssign { base, value, span } => {
            check_float_index_assign(table, env, base, value, span, report);
        }
        TypeCheckOp::FloatExprAssign { target_expr, value, span } => {
            check_float_expr_assign(table, env, target_expr, value, span, report);
        }
        TypeCheckOp::FloatStructInit { struct_name, list_start, list_len, span } => {
            check_float_struct_init(table, env, struct_name, list_start, list_len, span, report);
        }
        TypeCheckOp::RawPtrExprAssign { expected, value, span, context } => {
            check_raw_ptr_expr_assign(table, env, expected, value, span, context, report);
        }
        TypeCheckOp::RawPtrExprPair { expected, actual_expr, span, context } => {
            if let Some(act_ty) = unsafe_op_effective_ty(table, env, actual_expr) {
                check_raw_ptr_pair_compat(table, expected, act_ty, span, context, report);
            }
        }
        TypeCheckOp::RawDerefAssign { ptr_expr, value, span } => {
            check_raw_deref_assign(table, env, ptr_expr, value, span, report);
        }
        TypeCheckOp::Cast { inner, target_ty, span } => {
            check_float_cast(table, env, inner, target_ty, span, report);
            check_raw_ptr_cast(table, env, inner, target_ty, span, report);
            check_int64_cast(table, env, inner, target_ty, span, report);
            if target_ty.is_fn_ptr() {
                check_fn_ptr_or_tuple_assign(table, env, target_ty, inner, span, "cast", report);
            }
        }
        TypeCheckOp::UnaryNeg { inner, span } => {
            check_float_unary_neg(table, env, inner, span, report);
        }
        TypeCheckOp::Binary { op, lhs, rhs, span } => {
            check_float_binary(table, env, op, lhs, rhs, span, report);
            check_raw_ptr_binary(table, env, op, lhs, rhs, span, report);
            check_int64_binary(table, env, op, lhs, rhs, span, report);
        }
        TypeCheckOp::UnsafeDeref { inner, span } => check_unsafe_deref(table, env, inner, span, report),
        TypeCheckOp::RawAddrOf { is_mut, target, span } => check_raw_addr_of(table, env, is_mut, target, span, report),
        TypeCheckOp::UnionFieldRead { base, field, span } => check_union_field_read(table, env, base, field, span, report),
        TypeCheckOp::UnionBorrowField { base, field, span } => check_union_borrow_field(table, env, base, field, span, report),
        TypeCheckOp::UnionInit { union_name, field, value, span } => {
            check_union_init(table, env, union_name, field, value, span, report);
        }
        TypeCheckOp::InlineAsm { asm_idx, span } => check_inline_asm(table, env, asm_idx, span, report),
        TypeCheckOp::Transmute { expr, target_ty, span } => check_transmute(table, env, expr, target_ty, span, report),
        TypeCheckOp::FnPtrOrTupleAssign { expected, value, span, context } => {
            check_fn_ptr_or_tuple_assign(table, env, expected, value, span, context, report);
            check_dyn_fat_ptr_assign(table, env, expected, value, span, context, report);
            check_pin_assign_compat(table, env, expected, value, span, context, report);
        }
        TypeCheckOp::DynCoerce { expr, vtable_spec_idx, is_mut, span } => {
            check_dyn_coerce(table, env, expr, vtable_spec_idx, is_mut, span, report);
        }
        TypeCheckOp::DynCall { dyn_call_idx, receiver, args, span } => {
            check_dyn_call(table, env, dyn_call_idx, receiver, args, span, report);
        }
        TypeCheckOp::Call { callee, cname, args, span, kind } => match kind {
            CallTypeCheckKind::FloatAndUnsafe => {
                check_float_call(table, env, callee, cname, args, span, report);
                check_unsafe_and_ptr_call(table, env, callee, cname, args, span, report);
                if is_async_builtin_callee(cname) && !table.functions.iter().any(|f| f.name == callee) {
                    check_async_builtin_call(table, env, cname, args, span, report);
                }
                if let Some(func) = table.functions.iter().find(|f| f.name == callee) {
                    for (&(_, pty), &arg_eid) in func.params.iter().zip(args.iter()) {
                        check_fn_ptr_or_tuple_assign(
                            table,
                            env,
                            pty,
                            arg_eid,
                            span,
                            "function call",
                            report,
                        );
                        check_dyn_fat_ptr_assign(
                            table,
                            env,
                            pty,
                            arg_eid,
                            span,
                            "function call",
                            report,
                        );
                        check_pin_assign_compat(
                            table,
                            env,
                            pty,
                            arg_eid,
                            span,
                            "function call",
                            report,
                        );
                    }
                }
            }
            CallTypeCheckKind::FloatOnly => check_float_call(table, env, callee, cname, args, span, report),
            CallTypeCheckKind::Atomic => {
                let _ = check_atomic_call(table, env, callee, cname, args, span, report);
            }
            CallTypeCheckKind::Intrinsic => check_intrinsic_call(table, env, cname, args, span, report),
        },
    }
}

fn unsafe_op_effective_ty(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expr_id: ExprId,
) -> Option<TypeId> {
    let base_ty = infer_concrete_ty(table, env, expr_id)?;
    if base_ty.is_raw_ptr() || base_ty.is_explicit_ref() {
        return Some(base_ty);
    }
    match table.pod.expr_node(expr_id).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, .. }) | Some(ExprView::BorrowField { kind, .. }) => {
            Some(TypeId::ref_of_elem(base_ty, kind))
        }
        Some(ExprView::Var(sym)) if env.is_ref_var(sym) => {
            env.ref_kind(sym).map(|rk| TypeId::ref_of_elem(base_ty, rk)).or(Some(base_ty))
        }
        _ => Some(base_ty),
    }
}

fn resolve_enum_def_for_arm<'a>(
    table: &'a AstTable,
    scrut_ty: Option<TypeId>,
    enum_name: SymbolId,
) -> Option<&'a crate::core::pod_ast::EnumDef> {
    scrut_ty
        .and_then(|t| match t.classify() {
            TypeKind::Enum(eidx) => table.enums.get(eidx),
            _ => None,
        })
        .or_else(|| {
            if enum_name != SymbolId::NONE {
                table.enums.iter().find(|e| e.name == enum_name)
            } else {
                None
            }
        })
}

fn resolve_arm_binding_ty(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    scrutinee: ExprId,
    scrut_ty: Option<TypeId>,
    enum_name: SymbolId,
    variant_name: SymbolId,
    bi: usize,
) -> Option<TypeId> {
    if let Some(edef) = resolve_enum_def_for_arm(table, scrut_ty, enum_name) {
        let ename = table.symbols.resolve(edef.name);
        if (ename == "Option" || ename == "Result") && bi == 0 {
            if let Some((pty, _)) = infer_match_payload_info_with(
                table,
                var_types,
                var_structs,
                var_enums,
                &HashMap::new(),
                scrutinee,
            ) {
                if pty != TypeId::UNKNOWN {
                    return Some(pty);
                }
            }
        }
        return edef
            .variants
            .iter()
            .find(|v| v.name == variant_name)
            .and_then(|vdef| {
                vdef.payload_types
                    .get(bi)
                    .copied()
                    .filter(|&t| t != TypeId::UNKNOWN)
            });
    }
    if bi == 0 {
        return infer_match_payload_info_with(
            table,
            var_types,
            var_structs,
            var_enums,
            &HashMap::new(),
            scrutinee,
        )
        .map(|(t, _)| t)
        .filter(|&t| t != TypeId::UNKNOWN);
    }
    None
}

pub(in crate::sema) fn infer_expr_type_with(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    expr_id: ExprId,
) -> Option<TypeId> {
    infer_expr_type_depth(table, var_types, var_structs, var_enums, expr_id, 0)
}

fn infer_expr_type_depth(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    expr_id: ExprId,
    depth: usize,
) -> Option<TypeId> {
    if expr_id == ExprId::NONE || depth >= 32 {
        return None;
    }
    let (view, _) = table.pod.expr_node(expr_id)?;
    match view {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
            lookup_var_type_maps(var_types, var_structs, var_enums, sym).or_else(|| {
                table
                    .cold
                    .pools()
                    .ext
                    .view()
                    .extern_statics
                    .iter()
                    .find(|s| s.local_name == sym)
                    .map(|s| s.ty)
            })
        }
        ExprView::BorrowField { base, field, .. } => {
            let bty = lookup_var_type_maps(var_types, var_structs, var_enums, base)?;
            lookup_composite_field_ty(table, bty, field)
        }
        ExprView::Deref(inner) => {
            infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
                .map(|raw_t| {
                    let t = raw_t.pin_inner_ty().unwrap_or(raw_t);
                    t.strip_one_raw_ptr()
                        .map(|(pointee, _)| pointee)
                        .unwrap_or_else(|| t.strip_ref())
                })
        }
        ExprView::UnsafeBlock(inner) | ExprView::UnaryNeg(inner) => {
            infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
        }
        ExprView::RawAddrOf { is_mut, target } => {
            let t = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                target,
                depth + 1,
            )?;
            Some(TypeId::raw_ptr_of(t, is_mut))
        }
        ExprView::SizeOf(_) | ExprView::AlignOf(_) => Some(TypeId::USIZE),
        ExprView::UnionInit { union_name, .. } => table
            .cold
            .pools().unions.iter().position(|u| u.name == union_name)
            .map(|uidx| TypeId::union_type(uidx as u32)),
        ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => Some(ty),
        ExprView::IntLit(_) | ExprView::SliceLen(_) => Some(TypeId::I32),
        ExprView::Int64Lit { is_unsigned, .. } => {
            Some(if is_unsigned { TypeId::U64 } else { TypeId::I64 })
        }
        ExprView::InlineAsm(_) => Some(TypeId::UNIT),
        ExprView::FloatLit { is_f64, .. } => {
            Some(if is_f64 { TypeId::F64 } else { TypeId::F32 })
        }
        ExprView::BoolLit(_) => Some(TypeId::BOOL),
        ExprView::StrLit(_) => Some(TypeId::STR),
        ExprView::ByteStrLit(_) => Some(TypeId::BYTES),
        ExprView::SubSlice { base, .. } => match infer_expr_type_depth(
            table,
            var_types,
            var_structs,
            var_enums,
            base,
            depth + 1,
        )
        .map(|t| t.strip_ref())
        {
            Some(TypeId::STR | TypeId::STRING) => Some(TypeId::STR),
            _ => Some(TypeId::BYTES),
        },
        ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            let elems = table.pod.expr_list(list_start, list_len);
            let mut chosen: Option<TypeId> = None;
            for &e in elems {
                if let Some(t) =
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, e, depth + 1)
                {
                    if t == TypeId::UNKNOWN {
                        continue;
                    }
                    let is_placeholder = match t.classify() {
                        TypeKind::Enum(eidx) => table.enums.get(eidx).is_some_and(|ed| {
                            matches!(table.symbols.resolve(ed.name), "Option" | "Result")
                        }),
                        _ => false,
                    };
                    if chosen.is_none() || !is_placeholder {
                        chosen = Some(t);
                        if !is_placeholder {
                            break;
                        }
                    }
                }
            }
            Some(TypeId::array_of(chosen.unwrap_or(TypeId::I32), list_len as u32))
        }
        ExprView::StructInit { struct_name, .. } => table
            .structs
            .iter()
            .position(|s| s.name == struct_name)
            .map(|i| TypeId::struct_type(i as u32)),
        ExprView::EnumInit { enum_name, .. } => table
            .enums
            .iter()
            .position(|e| e.name == enum_name)
            .map(|i| TypeId::enum_type(i as u32)),
        ExprView::Binary { op, lhs, rhs } => {
            if matches!(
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
            ) {
                Some(TypeId::BOOL)
            } else {
                let lty =
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, lhs, depth + 1)
                        .filter(|&t| t != TypeId::UNKNOWN);
                let rty =
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, rhs, depth + 1)
                        .filter(|&t| t != TypeId::UNKNOWN);
                let l_is_unsuffixed = matches!(
                    table.pod.expr_node(lhs).map(|(v, _)| v),
                    Some(ExprView::IntLit(_))
                );
                if l_is_unsuffixed && rty.is_some_and(|t| t.is_integer() && t != TypeId::I32) {
                    rty
                } else {
                    lty.or(rty).or(Some(TypeId::I32))
                }
            }
        }
        ExprView::ArrayIndex { base, .. } => {
            let bty = lookup_var_type_maps(var_types, var_structs, var_enums, base)?;
            match bty.classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ if matches!(bty.strip_ref(), TypeId::BYTES | TypeId::STR | TypeId::STRING) => {
                    Some(TypeId::I32)
                }
                _ => None,
            }
        }
        ExprView::SliceIndex { base, .. } => {
            let bty =
                infer_expr_type_depth(table, var_types, var_structs, var_enums, base, depth + 1)?;
            match bty.classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ if matches!(bty.strip_ref(), TypeId::BYTES | TypeId::STR | TypeId::STRING) => {
                    Some(TypeId::I32)
                }
                _ => None,
            }
        }
        ExprView::FieldAccess { base, field } => {
            let bty =
                infer_expr_type_depth(table, var_types, var_structs, var_enums, base, depth + 1)?;
            lookup_composite_field_ty(table, bty, field)
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            let args = table.pod.expr_list(list_start, arg_count);
            if let Some(builtin_res) = infer_builtin_call_ty(table, cname, args, &mut |eid| {
                infer_expr_type_depth(table, var_types, var_structs, var_enums, eid, depth + 1)
            }) {
                return builtin_res;
            }
            if let Some(aty) = infer_atomic_call_ty(table, cname, args, &mut |eid| {
                infer_expr_type_depth(table, var_types, var_structs, var_enums, eid, depth + 1)
            }) {
                return Some(aty);
            }
            if let Some(fty) = table
                .functions
                .iter()
                .find(|f| f.name == callee)
                .map(|f| f.return_ty)
                .or_else(|| {
                    table
                        .cold
                        .pools()
                        .ext
                        .view()
                        .extern_fns
                        .iter()
                        .find(|ef| ef.local_name == callee)
                        .map(|ef| ef.return_ty)
                })
                .filter(|&ty| ty != TypeId::UNKNOWN && ty != TypeId::UNIT)
            {
                return Some(fty);
            }
            if let Some(vty) = lookup_var_type_maps(var_types, var_structs, var_enums, callee) {
                if let Some(sig_idx) = vty.fn_ptr_idx() {
                    return table.cold.fn_ptr_sig(sig_idx).map(|s| s.return_ty);
                }
                if let Some(cidx) = vty.closure_idx() {
                    return table.cold.closure_meta(cidx).map(|m| m.return_ty);
                }
            }
            if let Some(std_res) = super::trait_sys::infer_std_call_ty(table, cname, args, &mut |eid| {
                infer_expr_type_depth(table, var_types, var_structs, var_enums, eid, depth + 1)
            }) {
                return std_res;
            }
            None
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            let tty = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                then_expr,
                depth + 1,
            );
            if has_else && else_expr != ExprId::NONE {
                let ety = infer_expr_type_depth(
                    table,
                    var_types,
                    var_structs,
                    var_enums,
                    else_expr,
                    depth + 1,
                );
                match (tty, ety) {
                    (Some(TypeId::NEVER), Some(e)) => Some(e),
                    (Some(t), _) if t != TypeId::NEVER => Some(t),
                    (_, Some(e)) => Some(e),
                    _ => tty,
                }
            } else {
                tty
            }
        }
        ExprView::Try(inner) => {
            if let Some(ty) =
                infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
            {
                if let TypeKind::Enum(eidx) = ty.classify() {
                    if let Some(edef) = table.enums.get(eidx) {
                        if let Some(v) = edef.variants.iter().find(|v| {
                            matches!(table.symbols.resolve(v.name), "Ok" | "Some")
                                || v.discriminant == 1
                        }) {
                            if let Some(&pty) = v.payload_types.first() {
                                if pty != TypeId::UNKNOWN {
                                    return Some(pty);
                                }
                            }
                        }
                    }
                }
            }
            infer_match_payload_info_with(
                table,
                var_types,
                var_structs,
                var_enums,
                &HashMap::new(),
                inner,
            )
            .map(|(t, _)| t)
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            if tail == ExprId::NONE {
                return Some(TypeId::UNIT);
            }
            let mut sub_types = var_types.clone();
            let mut sub_structs = var_structs.clone();
            let mut sub_enums = var_enums.clone();
            for off in 0..stmt_len as usize {
                if let Some((stmt, _)) = table.pod.stmt_node(StmtId(stmt_start + off as u32)) {
                    match stmt {
                        StmtView::Let { name, ty, init, .. } => {
                            let resolved = if ty != TypeId::UNKNOWN {
                                Some(ty)
                            } else {
                                infer_expr_type_depth(
                                    table,
                                    &sub_types,
                                    &sub_structs,
                                    &sub_enums,
                                    init,
                                    depth + 1,
                                )
                            };
                            sub_types.remove(&name);
                            sub_structs.remove(&name);
                            sub_enums.remove(&name);
                            if let Some(t) = resolved {
                                sub_types.insert(name, t);
                                match t.classify() {
                                    TypeKind::Struct(si) => {
                                        sub_structs.insert(name, si);
                                    }
                                    TypeKind::Enum(ei) => {
                                        sub_enums.insert(name, ei);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        StmtView::Move { source, dest } => {
                            if let Some(t) = lookup_var_type_maps(
                                &sub_types,
                                &sub_structs,
                                &sub_enums,
                                source,
                            ) {
                                sub_types.insert(dest, t);
                                match t.classify() {
                                    TypeKind::Struct(si) => {
                                        sub_structs.insert(dest, si);
                                    }
                                    TypeKind::Enum(ei) => {
                                        sub_enums.insert(dest, ei);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            infer_expr_type_depth(
                table,
                &sub_types,
                &sub_structs,
                &sub_enums,
                tail,
                depth + 1,
            )
        }
        ExprView::Closure { closure_idx, .. } => Some(TypeId::closure_ty(closure_idx)),
        ExprView::AsyncBlock { machine_idx, .. } => Some(TypeId::future_sm(machine_idx)),
        ExprView::Await { future_expr, .. } => {
            let fut_ty = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                future_expr,
                depth + 1,
            )?;
            super::trait_sys::resolve_future_output_ty(table, fut_ty)
        }
        ExprView::TupleLit {
            list_start,
            list_len,
        } => {
            let elems = table.pod.expr_list(list_start, list_len);
            let elem_tys: Vec<TypeId> = elems
                .iter()
                .map(|&e| {
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, e, depth + 1)
                        .unwrap_or(TypeId::UNKNOWN)
                })
                .collect();
            let exact = (0u32..)
                .map_while(|i| table.cold.tuple_meta(i).map(|tm| (i, tm)))
                .find(|(_, tm)| tm.elem_types == elem_tys)
                .map(|(i, _)| TypeId::tuple(i));
            exact.or_else(|| {
                (0u32..)
                    .map_while(|i| table.cold.tuple_meta(i).map(|tm| (i, tm)))
                    .find(|(_, tm)| {
                        tm.elem_types.len() == elem_tys.len()
                            && tm.elem_types.iter().zip(elem_tys.iter()).all(|(&a, &b)| {
                                a == b || a == TypeId::UNKNOWN || b == TypeId::UNKNOWN
                            })
                    })
                    .map(|(i, _)| TypeId::tuple(i))
            })
        }
        ExprView::FnPtrCall { fn_expr, .. } => {
            let fty = infer_expr_type_depth(table, var_types, var_structs, var_enums, fn_expr, depth + 1)?;
            if let Some(sig_idx) = fty.fn_ptr_idx() {
                table.cold.fn_ptr_sig(sig_idx).map(|s| s.return_ty)
            } else if let Some(cidx) = fty.closure_idx() {
                table.cold.closure_meta(cidx).map(|m| m.return_ty)
            } else {
                None
            }
        }
        ExprView::DynCoerce {
            expr,
            vtable_spec_idx,
            is_mut,
        } => {
            let vt = table.cold.pools().vtable_specs.get(vtable_spec_idx as usize)?;
            let dyn_base = unwrap_dyn_base(vt.dyn_ty);
            if dyn_base == TypeId::UNKNOWN {
                return None;
            }
            let src_is_raw = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                expr,
                depth + 1,
            )
            .is_some_and(|t| t.is_raw_ptr());
            if src_is_raw || vt.dyn_ty.is_raw_ptr() {
                Some(TypeId::raw_ptr_of(dyn_base, is_mut))
            } else {
                Some(TypeId::ref_of_elem(
                    dyn_base,
                    if is_mut {
                        crate::core::BorrowKind::Mutable
                    } else {
                        crate::core::BorrowKind::Shared
                    },
                ))
            }
        }
        ExprView::DynCall { dyn_call_idx, .. } => {
            let dc = table.cold.pools().dyn_calls.get(dyn_call_idx as usize)?;
            if dc.return_ty != TypeId::UNKNOWN {
                Some(dc.return_ty)
            } else {
                table
                    .cold
                    .find_trait_ext(crate::core::cold_meta::TraitExtKey::Name(dc.trait_name))
                    .and_then(|td| {
                        let m_short = super::trait_sys::strip_trait_path(
                            table.symbols.resolve(dc.method_name),
                        );
                        td.methods.iter().find(|m| {
                            m.name == dc.method_name
                                || super::trait_sys::strip_trait_path(
                                    table.symbols.resolve(m.name),
                                ) == m_short
                        })
                    })
                    .map(|m| m.return_ty)
            }
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            let scrut_ty = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                scrutinee,
                depth + 1,
            );
            let mut fallback: Option<TypeId> = None;
            for arm in table.pod.match_arms(arm_start, arm_count) {
                let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                let resolved = if bind_cnt > 0 {
                    let mut arm_types = var_types.clone();
                    let mut arm_structs = var_structs.clone();
                    let mut arm_enums = var_enums.clone();
                    for bi in 0..bind_cnt {
                        let bsym = arm.bindings[bi];
                        if bsym == SymbolId::NONE {
                            continue;
                        }
                        arm_types.remove(&bsym);
                        arm_structs.remove(&bsym);
                        arm_enums.remove(&bsym);
                        if let Some(t) = resolve_arm_binding_ty(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            scrutinee,
                            scrut_ty,
                            arm.enum_name,
                            arm.variant_name,
                            bi,
                        ) {
                            arm_types.insert(bsym, t);
                            match t.classify() {
                                TypeKind::Struct(si) => {
                                    arm_structs.insert(bsym, si);
                                }
                                TypeKind::Enum(ei) => {
                                    arm_enums.insert(bsym, ei);
                                }
                                _ => {}
                            }
                        }
                    }
                    infer_expr_type_depth(
                        table,
                        &arm_types,
                        &arm_structs,
                        &arm_enums,
                        arm.body,
                        depth + 1,
                    )
                } else {
                    infer_expr_type_depth(
                        table,
                        var_types,
                        var_structs,
                        var_enums,
                        arm.body,
                        depth + 1,
                    )
                }
                .or_else(|| {
                    let body_leaf = match table.pod.expr_node(arm.body).map(|(v, _)| v) {
                        Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                        _ => arm.body,
                    };
                    let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(body_leaf) else {
                        return None;
                    };
                    let bi = (0..bind_cnt).find(|&i| arm.bindings[i] == bsym)?;
                    resolve_arm_binding_ty(
                        table,
                        var_types,
                        var_structs,
                        var_enums,
                        scrutinee,
                        scrut_ty,
                        arm.enum_name,
                        arm.variant_name,
                        bi,
                    )
                });
                if let Some(ty) = resolved {
                    let is_dummy_zero = matches!(
                        table.pod.expr_node(arm.body).map(|(v, _)| v),
                        Some(ExprView::IntLit(0))
                    );
                    if ty != TypeId::NEVER && (!is_dummy_zero || ty != TypeId::I32) {
                        return Some(ty);
                    }
                    if fallback.is_none() || fallback == Some(TypeId::NEVER) {
                        fallback = Some(ty);
                    }
                }
            }
            fallback
        }
        _ => None,
    }
}

fn first_enum_payload_ty(table: &AstTable, eidx: usize) -> Option<TypeId> {
    let edef = table.enums.get(eidx)?;
    for v in &edef.variants {
        if let Some(&pty) = v.payload_types.first() {
            if pty != TypeId::UNKNOWN && pty != TypeId::UNIT {
                return Some(pty);
            }
        }
    }
    None
}

pub(in crate::sema) fn infer_match_payload_info_with(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    var_match_payloads: &HashMap<SymbolId, (TypeId, bool)>,
    scrutinee: ExprId,
) -> Option<(TypeId, bool)> {
    let (view, _) = table.pod.expr_node(scrutinee)?;
    match view {
        ExprView::Var(sym) => var_match_payloads
            .get(&sym)
            .copied()
            .or_else(|| var_enums.get(&sym).and_then(|&ei| first_enum_payload_ty(table, ei)).map(|t| (t, false))),
        ExprView::Borrow { target: sym, .. } => var_match_payloads
            .get(&sym)
            .map(|&(pty, _)| (pty, true))
            .or_else(|| var_enums.get(&sym).and_then(|&ei| first_enum_payload_ty(table, ei)).map(|t| (t, true))),
        ExprView::EnumInit { list_start, payload_len, .. } if payload_len >= 1 => {
            let first = table.pod.expr_list(list_start, payload_len as u16)[0];
            infer_expr_type_with(table, var_types, var_structs, var_enums, first).map(|t| (t, false))
        }
        ExprView::Call { callee, list_start, arg_count } => {
            let cname = table.symbols.resolve(callee);
            if cname == "__elem_borrow" && arg_count >= 1 {
                return table.pod.expr_list(list_start, arg_count).last().and_then(|&e| {
                    infer_match_payload_info_with(table, var_types, var_structs, var_enums, var_match_payloads, e)
                }).map(|(t, _)| (t, true));
            }
            let first = *table.pod.expr_list(list_start, arg_count).first()?;
            if let Some(rty) = infer_expr_type_with(table, var_types, var_structs, var_enums, first) {
                match (cname, rty.classify()) {
                    ("Vec::pop", TypeKind::Vec(elem)) => return Some((elem, false)),
                    ("HashMap::get", TypeKind::Map(_, vty)) => return Some((vty, true)),
                    ("HashMap::remove" | "HashMap::insert", TypeKind::Map(_, vty)) => return Some((vty, false)),
                    _ => {}
                }
            }
            infer_expr_type_with(table, var_types, var_structs, var_enums, scrutinee)
                .and_then(|ty| match ty.classify() {
                    TypeKind::Enum(ei) => first_enum_payload_ty(table, ei).map(|p| (p, false)),
                    _ => None,
                })
        }
        ExprView::Match { scrutinee: inner, .. } => infer_match_payload_info_with(
            table, var_types, var_structs, var_enums, var_match_payloads, inner,
        ),
        _ => infer_expr_type_with(table, var_types, var_structs, var_enums, scrutinee).and_then(|ty| {
            match ty.classify() {
                TypeKind::Enum(ei) => first_enum_payload_ty(table, ei).map(|p| (p, false)),
                _ => None,
            }
        }),
    }
}

fn check_async_builtin_call(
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
                if let Err(reason) = super::trait_sys::verify_future_trait_and_output(table, fty) {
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
