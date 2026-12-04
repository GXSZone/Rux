//! Nested struct/tuple/array borrow path extraction and field projection queries
//! for `rux::sema::borrow`.
//!
//! Boundary invariant: strictly downward-only on `super::scope`,
//! `super::super::types`, and `crate::core` (never imports `super::env` or `super::place`).

use super::scope::BorrowChecker;
use super::super::types::{
    extract_field_access_chain, infer_expr_type_with, is_type_copy,
    struct_field_borrow_from_type, struct_field_borrow_is_leaf_ref,
};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashSet;

impl BorrowChecker {
    pub(super) fn struct_field_borrow_from_expr_type(
        &self,
        table: &AstTable,
        root_expr: ExprId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        let ty = self.infer_expr_type(table, root_expr)?;
        struct_field_borrow_from_type(table, ty, fields)
    }

    pub(super) fn field_ref_kind_along_path(
        &self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        if fields.is_empty() {
            return self.ref_kinds.get(&base).copied();
        }
        let mut acc = self.ref_kinds.get(&base).copied();
        if acc == Some(BorrowKind::Shared) {
            return Some(BorrowKind::Shared);
        }
        for end in 1..=fields.len() {
            if let Some(&rk) = self.field_ref_kinds.get(&(base, fields[..end].to_vec())) {
                if rk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                acc = Some(rk);
            }
        }
        if let Some(base_ty) = self.lookup_var_type(base) {
            if let Some(sbk) = struct_field_borrow_from_type(table, base_ty, fields) {
                if sbk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                if acc.is_none() {
                    acc = Some(sbk);
                }
            }
        }
        acc
    }

    pub(super) fn array_field_ref_kind_along_path(
        &self,
        table: &AstTable,
        arr_sym: SymbolId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        let mut acc = self.array_elem_ref_kinds.get(&arr_sym).copied();
        if acc == Some(BorrowKind::Shared) {
            return Some(BorrowKind::Shared);
        }
        for end in 1..=fields.len() {
            if let Some(&rk) = self
                .array_elem_field_ref_kinds
                .get(&(arr_sym, fields[..end].to_vec()))
            {
                if rk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                acc = Self::merge_borrow_kinds(acc, Some(rk));
            }
        }
        if let Some(arr_ty) = self.lookup_var_type(arr_sym) {
            let elem_ty = match arr_ty.classify() {
                TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                _ => None,
            };
            if let Some(ety) = elem_ty {
                if let Some(sbk) = struct_field_borrow_from_type(table, ety, fields) {
                    if sbk == BorrowKind::Shared {
                        return Some(BorrowKind::Shared);
                    }
                    if acc.is_none() {
                        acc = Some(sbk);
                    }
                }
            }
        }
        acc
    }

    pub(super) fn prefix_field_ref_kind(
        &self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        if fields.len() <= 1 {
            return self.ref_kinds.get(&base).copied();
        }
        self.field_ref_kind_along_path(table, base, &fields[..fields.len() - 1])
    }

    pub(super) fn expr_field_chain_borrow_kind(
        &self,
        table: &AstTable,
        expr_id: ExprId,
    ) -> Option<BorrowKind> {
        let masked = HashSet::new();
        self.expr_borrowed_kind_masked(table, expr_id, &masked, 0)
    }

    pub(super) fn array_elem_ref_kind(&self, base: SymbolId) -> Option<BorrowKind> {
        self.array_elem_ref_kinds.get(&base).copied()
    }

    #[inline]
    pub(super) fn merge_borrow_kinds(
        a: Option<BorrowKind>,
        b: Option<BorrowKind>,
    ) -> Option<BorrowKind> {
        match (a, b) {
            (Some(BorrowKind::Shared), _) | (_, Some(BorrowKind::Shared)) => {
                Some(BorrowKind::Shared)
            }
            (Some(k), _) | (_, Some(k)) => Some(k),
            (None, None) => None,
        }
    }

    pub(super) fn collect_struct_type_field_borrows(
        table: &AstTable,
        ty: TypeId,
        prefix: &mut Vec<SymbolId>,
        out: &mut Vec<(Vec<SymbolId>, BorrowKind)>,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
            for (fi, &elem_ty) in tmeta.elem_types.iter().enumerate() {
                let fsym = table
                    .symbols
                    .lookup(&format!("_{}", fi))
                    .or_else(|| table.symbols.lookup(&fi.to_string()));
                if let Some(fsym) = fsym {
                    prefix.push(fsym);
                    if let Some(bk) = elem_ty.borrow_kind() {
                        out.push((prefix.clone(), bk));
                    }
                    Self::collect_struct_type_field_borrows(table, elem_ty, prefix, out, depth + 1);
                    prefix.pop();
                }
            }
            return;
        }
        let TypeKind::Struct(sidx) = ty.classify() else {
            return;
        };
        let Some(sdef) = table.structs.get(sidx) else {
            return;
        };
        for (fi, fdef) in sdef.fields.iter().enumerate() {
            prefix.push(fdef.name);
            let decl_bk = table
                .struct_field_borrow(sidx, fi)
                .or_else(|| fdef.ty.borrow_kind());
            if let Some(bk) = decl_bk {
                out.push((prefix.clone(), bk));
            }
            Self::collect_struct_type_field_borrows(table, fdef.ty, prefix, out, depth + 1);
            prefix.pop();
        }
    }

    pub(super) fn expr_borrowed_kind(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        depth: usize,
    ) -> Option<BorrowKind> {
        let masked = HashSet::new();
        self.expr_borrowed_kind_masked(table, expr_id, &masked, depth)
    }

    pub(super) fn expr_borrowed_kind_masked(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> Option<BorrowKind> {
        if expr_id == ExprId::NONE || depth >= 16 {
            return None;
        }
        let (view, _) = table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => Some(kind),
            ExprView::DynCoerce {
                expr,
                vtable_spec_idx,
                is_mut,
            } => {
                let is_owned_wrapper = self
                    .infer_expr_type(table, expr)
                    .is_some_and(|t| matches!(t.classify(), TypeKind::Struct(_)))
                    || table
                        .cold
                        .pools()
                        .vtable_specs
                        .get(vtable_spec_idx as usize)
                        .is_some_and(|vt| matches!(vt.dyn_ty.classify(), TypeKind::Struct(_)));
                if is_owned_wrapper {
                    None
                } else {
                    Some(if is_mut {
                        BorrowKind::Mutable
                    } else {
                        BorrowKind::Shared
                    })
                }
            }
            ExprView::Var(sym) => {
                if masked.contains(&sym) {
                    None
                } else {
                    self.ref_kinds.get(&sym).copied()
                }
            }
            ExprView::Deref(inner) | ExprView::UnsafeBlock(inner) => {
                self.expr_borrowed_kind_masked(table, inner, masked, depth + 1)
            }
            ExprView::FieldAccess { base, .. } => {
                if let Some((root, fields)) = extract_field_access_chain(table, expr_id) {
                    let field_non_copy = infer_expr_type_with(
                        table,
                        &self.var_types,
                        &self.var_structs,
                        &self.var_enums,
                        expr_id,
                    )
                    .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t));
                    match table.pod.expr_node(root).map(|(v, _)| v) {
                        Some(ExprView::Var(bsym)) if !masked.contains(&bsym) => {
                            let mut direct_acc: Option<BorrowKind> = None;
                            let mut prefix_acc = self.ref_kinds.get(&bsym).copied();
                            for end in 1..=fields.len() {
                                if let Some(&rk) =
                                    self.field_ref_kinds.get(&(bsym, fields[..end].to_vec()))
                                {
                                    if end == fields.len() {
                                        direct_acc = Self::merge_borrow_kinds(direct_acc, Some(rk));
                                    } else {
                                        prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(rk));
                                    }
                                }
                            }
                            if let Some(sbk) = self.lookup_var_type(bsym).and_then(|bty| {
                                struct_field_borrow_from_type(table, bty, &fields)
                            }) {
                                if field_non_copy
                                    || struct_field_borrow_is_leaf_ref(
                                        table,
                                        self.lookup_var_type(bsym),
                                        &fields,
                                    )
                                {
                                    direct_acc = Self::merge_borrow_kinds(direct_acc, Some(sbk));
                                } else {
                                    prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(sbk));
                                }
                            }
                            if direct_acc.is_some() {
                                return Self::merge_borrow_kinds(prefix_acc, direct_acc);
                            }
                            if field_non_copy {
                                return prefix_acc;
                            }
                            return None;
                        }
                        Some(ExprView::ArrayIndex { base: arr_sym, .. })
                            if !masked.contains(&arr_sym) =>
                        {
                            let mut direct_acc: Option<BorrowKind> = None;
                            let mut prefix_acc = self.array_elem_ref_kinds.get(&arr_sym).copied();
                            for end in 1..=fields.len() {
                                if let Some(&rk) = self
                                    .array_elem_field_ref_kinds
                                    .get(&(arr_sym, fields[..end].to_vec()))
                                {
                                    if end == fields.len() {
                                        direct_acc = Self::merge_borrow_kinds(direct_acc, Some(rk));
                                    } else {
                                        prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(rk));
                                    }
                                }
                            }
                            let elem_ty = self.lookup_var_type(arr_sym).and_then(|t| {
                                match t.classify() {
                                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                                    _ => None,
                                }
                            });
                            if let Some(sbk) =
                                elem_ty.and_then(|ety| struct_field_borrow_from_type(table, ety, &fields))
                            {
                                if field_non_copy
                                    || struct_field_borrow_is_leaf_ref(table, elem_ty, &fields)
                                {
                                    direct_acc = Self::merge_borrow_kinds(direct_acc, Some(sbk));
                                } else {
                                    prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(sbk));
                                }
                            }
                            if direct_acc.is_some() {
                                return Self::merge_borrow_kinds(prefix_acc, direct_acc);
                            }
                            if field_non_copy {
                                return prefix_acc;
                            }
                            return None;
                        }
                        Some(ExprView::StructInit { .. }) => {
                            let mut walk = root;
                            for (step, &fld) in fields.iter().enumerate() {
                                if let Some((
                                    ExprView::StructInit {
                                        struct_name,
                                        list_start,
                                        list_len,
                                    },
                                    _,
                                )) = table.pod.expr_node(walk)
                                {
                                    if let Some(arg_e) = table
                                        .structs
                                        .iter()
                                        .find(|s| s.name == struct_name)
                                        .and_then(|sdef| {
                                            sdef.fields.iter().position(|f| f.name == fld)
                                        })
                                        .and_then(|fi| {
                                            table.pod.expr_list(list_start, list_len).get(fi).copied()
                                        })
                                    {
                                        if step + 1 == fields.len() {
                                            return self.expr_borrowed_kind_masked(
                                                table,
                                                arg_e,
                                                masked,
                                                depth + 1,
                                            );
                                        }
                                        walk = arg_e;
                                        continue;
                                    }
                                } else if let Some((ExprView::Var(wsym), _)) =
                                    table.pod.expr_node(walk)
                                {
                                    if !masked.contains(&wsym) {
                                        if let Some(k) = self.field_ref_kind_along_path(
                                            table,
                                            wsym,
                                            &fields[step..],
                                        ) {
                                            if field_non_copy
                                                || self
                                                    .field_ref_kinds
                                                    .contains_key(&(wsym, fields[step..].to_vec()))
                                                || struct_field_borrow_is_leaf_ref(
                                                    table,
                                                    self.lookup_var_type(wsym),
                                                    &fields[step..],
                                                )
                                            {
                                                return Some(k);
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                        }
                        _ => {
                            if let Some(sbk) =
                                self.struct_field_borrow_from_expr_type(table, root, &fields)
                            {
                                let rty = self.infer_expr_type(table, root);
                                if field_non_copy
                                    || struct_field_borrow_is_leaf_ref(table, rty, &fields)
                                {
                                    return Some(sbk);
                                }
                            }
                        }
                    }
                }
                let base_bk = self.expr_borrowed_kind_masked(table, base, masked, depth + 1)?;
                let field_non_copy = infer_expr_type_with(
                    table,
                    &self.var_types,
                    &self.var_structs,
                    &self.var_enums,
                    expr_id,
                )
                .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t));
                if field_non_copy {
                    Some(base_bk)
                } else {
                    None
                }
            }
            ExprView::ArrayIndex { base, .. } => {
                if masked.contains(&base) {
                    None
                } else {
                    self.array_elem_ref_kinds
                        .get(&base)
                        .copied()
                        .or_else(|| {
                            self.lookup_var_type(base).and_then(|t| match t.classify() {
                                TypeKind::Array(elem, _) | TypeKind::Vec(elem) => elem.borrow_kind(),
                                _ => None,
                            })
                        })
                        .or_else(|| self.ref_kinds.get(&base).copied())
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let elem_bk = self.infer_expr_type(table, base).and_then(|t| {
                    match t.classify() {
                        TypeKind::Array(elem, _) | TypeKind::Vec(elem) => elem.borrow_kind(),
                        _ => None,
                    }
                });
                let var_bk = if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                    (!masked.contains(&bsym))
                        .then(|| self.array_elem_ref_kinds.get(&bsym).copied())
                        .flatten()
                } else {
                    None
                };
                Self::merge_borrow_kinds(
                    Self::merge_borrow_kinds(elem_bk, var_bk),
                    self.expr_borrowed_kind_masked(table, base, masked, depth + 1),
                )
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = table.symbols.resolve(callee);
                if cname == "__elem_borrow" {
                    let args = table.pod.expr_list(list_start, arg_count);
                    return args
                        .first()
                        .and_then(|&a| self.expr_borrowed_kind_masked(table, a, masked, depth + 1))
                        .or(Some(BorrowKind::Shared));
                }
                if matches!(
                    cname,
                    "HashMap::get"
                        | "HashMap::index"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "String::as_str"
                        | "String::as_bytes"
                ) {
                    return Some(BorrowKind::Shared);
                }
                table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| table.fn_ret_borrows.get(idx).copied().flatten())
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let k_then = self.expr_borrowed_kind_masked(table, then_expr, masked, depth + 1);
                let k_else = if has_else && else_expr != ExprId::NONE {
                    self.expr_borrowed_kind_masked(table, else_expr, masked, depth + 1)
                } else {
                    None
                };
                Self::merge_borrow_kinds(k_then, k_else)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_bk = self.expr_borrowed_kind_masked(table, scrutinee, masked, depth + 1);
                let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
                let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
                let mut acc: Option<BorrowKind> = None;
                for (arm_idx, arm) in table.pod.match_arms(arm_start, arm_count).iter().enumerate() {
                    let mut arm_masked = masked.clone();
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    for bi in 0..bind_cnt {
                        if arm.bindings[bi] != SymbolId::NONE {
                            arm_masked.insert(arm.bindings[bi]);
                        }
                    }
                    let body_bk =
                        self.expr_borrowed_kind_masked(table, arm.body, &arm_masked, depth + 1);
                    acc = Self::merge_borrow_kinds(acc, body_bk);
                    let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                    let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                    let body_leaf = match table.pod.expr_node(arm.body).map(|(v, _)| v) {
                        Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                        _ => arm.body,
                    };
                    if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(body_leaf) {
                        if let Some(bi) = (0..bind_cnt).find(|&i| arm.bindings[i] == bsym) {
                            if (ref_mask & (1u8 << bi)) != 0 {
                                let rk = if (mut_mask & (1u8 << bi)) != 0 {
                                    BorrowKind::Mutable
                                } else {
                                    BorrowKind::Shared
                                };
                                acc = Self::merge_borrow_kinds(acc, Some(rk));
                            } else if let Some(sbk) = scrut_bk {
                                acc = Self::merge_borrow_kinds(acc, Some(sbk));
                            }
                        }
                    }
                }
                acc
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                let mut sub_masked = masked.clone();
                let mut let_inits: Vec<(SymbolId, ExprId)> = Vec::new();
                for off in 0..stmt_len as usize {
                    if let Some((StmtView::Let { name, init, .. }, _)) =
                        table.pod.stmt_node(StmtId(stmt_start + off as u32))
                    {
                        sub_masked.insert(name);
                        let_inits.push((name, init));
                    }
                }
                if let Some((ExprView::Var(t), _)) = table.pod.expr_node(tail) {
                    if let Some((_, init_e)) = let_inits.iter().rev().find(|&&(n, _)| n == t) {
                        return self.expr_borrowed_kind_masked(table, *init_e, masked, depth + 1);
                    }
                }
                self.expr_borrowed_kind_masked(table, tail, &sub_masked, depth + 1)
            }
            _ => None,
        }
    }

    pub(super) fn expr_is_borrowed_place_impl(&self, table: &AstTable, expr_id: ExprId) -> bool {
        let masked = HashSet::new();
        self.expr_is_borrowed_place_masked(table, expr_id, &masked, 0)
    }

    fn expr_is_borrowed_place_masked(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> bool {
        if expr_id == ExprId::NONE || depth >= 32 {
            return false;
        }
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Borrow { .. }
            | ExprView::BorrowField { .. }
            | ExprView::ArrayIndex { .. }
            | ExprView::SliceIndex { .. } => true,
            ExprView::Var(sym) => !masked.contains(&sym) && self.ref_kinds.contains_key(&sym),
            ExprView::Deref(inner) | ExprView::UnsafeBlock(inner) => {
                self.expr_is_borrowed_place_masked(table, inner, masked, depth + 1)
            }
            ExprView::FieldAccess { base: inner, field } => {
                self.expr_is_borrowed_place_masked(table, inner, masked, depth + 1)
                    || self.expr_field_is_borrowed_masked(table, inner, field, masked, depth + 1)
            }
            ExprView::Call { callee, .. } => {
                if matches!(
                    table.symbols.resolve(callee),
                    "HashMap::get"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "__elem_borrow"
                        | "String::as_str"
                        | "String::as_bytes"
                ) {
                    return true;
                }
                table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| table.fn_ret_borrows.get(idx).copied().flatten())
                    .is_some()
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.expr_is_borrowed_place_masked(table, then_expr, masked, depth + 1)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.expr_is_borrowed_place_masked(table, else_expr, masked, depth + 1))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                let mut sub_masked = masked.clone();
                let mut let_inits: Vec<(SymbolId, ExprId)> = Vec::new();
                for off in 0..stmt_len as usize {
                    if let Some((StmtView::Let { name, init, .. }, _)) =
                        table.pod.stmt_node(StmtId(stmt_start + off as u32))
                    {
                        sub_masked.insert(name);
                        let_inits.push((name, init));
                    }
                }
                if let Some((ExprView::Var(tsym), _)) = table.pod.expr_node(tail) {
                    if let Some((_, init_e)) = let_inits.iter().rev().find(|&&(n, _)| n == tsym) {
                        return self.expr_is_borrowed_place_masked(table, *init_e, masked, depth + 1);
                    }
                }
                self.expr_is_borrowed_place_masked(table, tail, &sub_masked, depth + 1)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_borrowed =
                    self.expr_is_borrowed_place_masked(table, scrutinee, masked, depth + 1);
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    let mut arm_masked = masked.clone();
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    for bi in 0..bind_cnt {
                        if arm.bindings[bi] != SymbolId::NONE {
                            arm_masked.insert(arm.bindings[bi]);
                        }
                    }
                    if self.expr_is_borrowed_place_masked(table, arm.body, &arm_masked, depth + 1) {
                        return true;
                    }
                    if scrut_borrowed {
                        let body_leaf = match table.pod.expr_node(arm.body).map(|(v, _)| v) {
                            Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                            _ => arm.body,
                        };
                        if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(body_leaf) {
                            if (0..bind_cnt).any(|i| arm.bindings[i] == bsym) {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn expr_field_is_borrowed_masked(
        &self,
        table: &AstTable,
        base: ExprId,
        field: SymbolId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> bool {
        if base == ExprId::NONE || depth >= 32 {
            return false;
        }
        let mut fields = Vec::new();
        let mut cur = base;
        for _ in 0..32 {
            match table.pod.expr_node(cur).map(|(v, _)| v) {
                Some(ExprView::FieldAccess { base: inner, field: f }) => {
                    fields.push(f);
                    cur = inner;
                }
                Some(ExprView::Deref(inner)) => {
                    cur = inner;
                }
                _ => break,
            }
        }
        fields.reverse();
        fields.push(field);

        match table.pod.expr_node(cur).map(|(v, _)| v) {
            Some(ExprView::Var(bsym)) => {
                !masked.contains(&bsym)
                    && self.field_ref_kind_along_path(table, bsym, &fields).is_some()
            }
            Some(ExprView::ArrayIndex { base: arr_sym, .. }) => {
                !masked.contains(&arr_sym)
                    && self
                        .array_field_ref_kind_along_path(table, arr_sym, &fields)
                        .is_some()
            }
            Some(ExprView::StructInit { .. }) => {
                let mut walk = cur;
                for (step, &fld) in fields.iter().enumerate() {
                    if let Some((
                        ExprView::StructInit {
                            struct_name,
                            list_start,
                            list_len,
                        },
                        _,
                    )) = table.pod.expr_node(walk)
                    {
                        if let Some((sidx, sdef)) = table
                            .structs
                            .iter()
                            .enumerate()
                            .find(|(_, s)| s.name == struct_name)
                        {
                            if let Some(fi) = sdef.fields.iter().position(|f| f.name == fld) {
                                if table.struct_field_borrow(sidx, fi).is_some() {
                                    return true;
                                }
                                if let Some(&arg_e) =
                                    table.pod.expr_list(list_start, list_len).get(fi)
                                {
                                    if step + 1 == fields.len() {
                                        return self
                                            .expr_borrowed_kind_masked(
                                                table,
                                                arg_e,
                                                masked,
                                                depth + 1,
                                            )
                                            .is_some()
                                            || self.expr_is_borrowed_place_masked(
                                                table,
                                                arg_e,
                                                masked,
                                                depth + 1,
                                            );
                                    }
                                    walk = arg_e;
                                    continue;
                                }
                            }
                        }
                    } else if let Some((ExprView::Var(wsym), _)) = table.pod.expr_node(walk) {
                        if !masked.contains(&wsym)
                            && self
                                .field_ref_kind_along_path(table, wsym, &fields[step..])
                                .is_some()
                        {
                            return true;
                        }
                    }
                    break;
                }
                self.expr_borrowed_kind_masked(table, base, masked, depth + 1)
                    .is_some()
            }
            _ => {
                if self
                    .struct_field_borrow_from_expr_type(table, cur, &fields)
                    .is_some()
                {
                    return true;
                }
                self.expr_borrowed_kind_masked(table, base, masked, depth + 1)
                    .is_some()
            }
        }
    }
}
