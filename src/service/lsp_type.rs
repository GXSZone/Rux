use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId};
use std::collections::HashMap;

pub(super) fn infer_expr_type(
    ast: &AstTable,
    expr_id: ExprId,
    sym_types: &HashMap<SymbolId, TypeId>,
) -> TypeId {
    let Some((expr, _)) = ast.pod.expr_node(expr_id) else {
        return TypeId::UNKNOWN;
    };
    match expr {
        ExprView::IntLit(_) => TypeId::I32,
        ExprView::BoolLit(_) => TypeId::BOOL,
        ExprView::StrLit(_) => TypeId::STR,
        ExprView::ByteStrLit(_) | ExprView::SubSlice { .. } => TypeId::BYTES,
        ExprView::Var(sym) => sym_types.get(&sym).copied().unwrap_or(TypeId::I32),
        ExprView::Binary { op, lhs, .. } => match op {
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::ULt
            | BinaryOp::ULe
            | BinaryOp::UGt
            | BinaryOp::UGe => TypeId::BOOL,
            _ => infer_expr_type(ast, lhs, sym_types),
        },
        ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => match kind {
            BorrowKind::Shared => TypeId::REF_I32,
            BorrowKind::Mutable => TypeId::MUT_REF_I32,
        },
        ExprView::Deref(_)
        | ExprView::FieldAccess { .. }
        | ExprView::ArrayIndex { .. }
        | ExprView::SliceLen(_)
        | ExprView::SliceIndex { .. }
        | ExprView::Try(_) => TypeId::I32,
        ExprView::StructInit { struct_name, .. } => ast
            .structs
            .iter()
            .position(|d| d.name == struct_name)
            .map(|i| TypeId::struct_type(i as u32))
            .unwrap_or(TypeId::UNIT),
        ExprView::EnumInit { enum_name, .. } => ast
            .enums
            .iter()
            .position(|d| d.name == enum_name)
            .map(|i| TypeId::enum_type(i as u32))
            .unwrap_or(TypeId::I32),
        ExprView::ArrayLit { list_len, .. } => TypeId::array_i32(list_len as u32),
        ExprView::Call { callee, .. } => {
            let cname = ast.symbols.resolve(callee);
            if cname == "Vec::new" || cname == "Vec::with_capacity" {
                return TypeId::VEC_I32;
            }
            if matches!(cname, "String::new" | "String::from" | "to_string") {
                return TypeId::STRING;
            }
            ast.functions
                .iter()
                .find(|f| f.name == callee)
                .map(|f| f.return_ty)
                .unwrap_or(TypeId::I32)
        }
        ExprView::If { then_expr, .. } => infer_expr_type(ast, then_expr, sym_types),
        ExprView::Match {
            arm_start,
            arm_count,
            ..
        } => ast
            .pod
            .match_arms(arm_start, arm_count)
            .first()
            .map(|a| infer_expr_type(ast, a.body, sym_types))
            .unwrap_or(TypeId::I32),
        ExprView::Block { tail, .. } => {
            if tail == ExprId::NONE {
                TypeId::UNIT
            } else {
                infer_expr_type(ast, tail, sym_types)
            }
        }
        ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => ty,
        ExprView::FloatLit { is_f64, .. } => {
            if is_f64 {
                TypeId::F64
            } else {
                TypeId::F32
            }
        }
        ExprView::UnaryNeg(inner) | ExprView::UnsafeBlock(inner) => {
            infer_expr_type(ast, inner, sym_types)
        }
        ExprView::RawAddrOf { is_mut, target } => {
            TypeId::raw_ptr_of(infer_expr_type(ast, target, sym_types), is_mut)
        }
        ExprView::SizeOf(_) | ExprView::AlignOf(_) => TypeId::USIZE,
        ExprView::UnionInit { union_name, .. } => ast
            .cold
            .pools()
            .unions
            .iter()
            .position(|u| u.name == union_name)
            .map(|i| TypeId::union_type(i as u32))
            .unwrap_or(TypeId::UNIT),
        ExprView::Int64Lit { is_unsigned, .. } => {
            if is_unsigned {
                TypeId::U64
            } else {
                TypeId::I64
            }
        }
        ExprView::Closure { closure_idx, .. } => TypeId::closure_ty(closure_idx),
        ExprView::TupleLit {
            list_start,
            list_len,
        } => {
            let elems = ast.pod.expr_list(list_start, list_len);
            if elems.is_empty() {
                TypeId::UNIT
            } else {
                TypeId::UNKNOWN
            }
        }
        ExprView::FnPtrCall { fn_expr, .. } => {
            let fn_ty = infer_expr_type(ast, fn_expr, sym_types);
            fn_ty
                .fn_ptr_idx()
                .and_then(|idx| ast.cold.fn_ptr_sig(idx))
                .map_or(TypeId::UNKNOWN, |sig| sig.return_ty)
        }
        ExprView::DynCoerce {
            vtable_spec_idx,
            is_mut,
            ..
        } => ast
            .cold
            .pools()
            .vtable_specs
            .get(vtable_spec_idx as usize)
            .map_or(TypeId::UNKNOWN, |vt| {
                let kind = if is_mut {
                    crate::core::BorrowKind::Mutable
                } else {
                    crate::core::BorrowKind::Shared
                };
                TypeId::ref_of_elem(vt.dyn_ty, kind)
            }),
        ExprView::DynCall { dyn_call_idx, .. } => ast
            .cold
            .pools()
            .dyn_calls
            .get(dyn_call_idx as usize)
            .map_or(TypeId::UNKNOWN, |dc| dc.return_ty),
        ExprView::AsyncBlock { machine_idx, .. } => TypeId::future_sm(machine_idx),
        ExprView::Await { future_expr, .. } => infer_expr_type(ast, future_expr, sym_types)
            .future_sm_idx()
            .and_then(|idx| ast.cold.async_machine_meta(idx))
            .map_or(TypeId::UNKNOWN, |am| am.output_ty),
        ExprView::Tombstone | ExprView::InlineAsm(_) => TypeId::UNKNOWN,
    }
}
