//! `let`-commit staging, move metadata transfer, and assignment borrow refresh
//! for `rux::sema::borrow`.
//!
//! Boundary invariant: strictly downward-only on `super::{scope, env, path}`,
//! `super::super::types`, and `crate::core`.

use super::env::{FlowEnvSnapshot, MoveBorrowMetadata};
use super::scope::{ActiveLoanOrigin, BorrowChecker};
use super::super::types::{
    extract_field_access_chain, extract_field_path_shared, is_type_copy,
};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

impl BorrowChecker {
    pub(super) fn commit_let_init(
        &mut self,
        table: &AstTable,
        name: SymbolId,
        effective_ty: TypeId,
        init: ExprId,
        span: Span,
    ) {
        self.staging_let_sym = None;
        let staged = std::mem::take(&mut self.staged_let_loans);
        let non_copy_val = !is_type_copy(table, effective_ty);
        if let Some((
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            },
            _,
        )) = table.pod.expr_node(init)
        {
            let cname = table.symbols.resolve(callee);
            if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val") {
                for (bit, kind, lspan) in staged {
                    self.loan_origins.insert(
                        bit,
                        ActiveLoanOrigin {
                            loan_span: lspan,
                            holder: Some(name),
                            kind,
                        },
                    );
                    self.push_holder_loan(name, bit, kind);
                    if non_copy_val {
                        self.ref_kinds.insert(name, kind);
                    }
                }
                if non_copy_val {
                    self.ref_kinds.entry(name).or_insert(BorrowKind::Shared);
                }
                return;
            }
            if cname == "__elem_borrow" {
                for (bit, kind, lspan) in staged {
                    self.loan_origins.insert(
                        bit,
                        ActiveLoanOrigin {
                            loan_span: lspan,
                            holder: Some(name),
                            kind,
                        },
                    );
                    self.push_holder_loan(name, bit, kind);
                    self.ref_kinds.insert(name, kind);
                }
                let args = table.pod.expr_list(list_start, arg_count);
                if args.len() == 1 && non_copy_val {
                    self.ref_kinds.entry(name).or_insert(BorrowKind::Shared);
                    self.propagate_match_source_loan(table, args[0], name, span);
                }
                return;
            }
        }
        let is_struct_or_closure_holder = matches!(
            table.pod.expr_node(init).map(|(v, _)| v),
            Some(
                ExprView::Closure { .. }
                    | ExprView::AsyncBlock { .. }
                    | ExprView::TupleLit { .. }
            )
        ) || (matches!(effective_ty.classify(), TypeKind::Struct(_))
            && matches!(
                table.pod.expr_node(init).map(|(v, _)| v),
                Some(ExprView::DynCoerce { .. } | ExprView::Call { .. })
            ));
        for (bit, kind, lspan) in staged {
            self.loan_origins.insert(
                bit,
                ActiveLoanOrigin {
                    loan_span: lspan,
                    holder: Some(name),
                    kind,
                },
            );
            if !is_struct_or_closure_holder {
                self.ref_kinds.insert(name, kind);
            }
            self.push_holder_loan(name, bit, kind);
        }
        if let Some((ExprView::DynCoerce { is_mut, .. }, _)) = table.pod.expr_node(init) {
            if !effective_ty.is_raw_ptr() && !matches!(effective_ty.classify(), TypeKind::Struct(_)) {
                self.ref_kinds.insert(
                    name,
                    if is_mut {
                        BorrowKind::Mutable
                    } else {
                        BorrowKind::Shared
                    },
                );
            }
        }
        if matches!(
            table.pod.expr_node(init).map(|(v, _)| v),
            Some(ExprView::Closure { .. } | ExprView::AsyncBlock { .. })
        ) {
            return;
        }
        if let Some(mp) = self.infer_match_payload_info(table, init) {
            self.var_match_payloads.insert(name, mp);
        }
        if matches!(
            table.pod.expr_node(init).map(|(v, _)| v),
            Some(ExprView::Match { .. })
        ) {
            if let Some((_, true)) = self.infer_match_payload_info(table, init) {
                if non_copy_val {
                    self.ref_kinds.entry(name).or_insert(BorrowKind::Shared);
                    self.propagate_match_source_loan(table, init, name, span);
                }
            }
        }
        let init_view = table.pod.expr_node(init).map(|(v, _)| v);
        let env = FlowEnvSnapshot::default();
        let mut collected = Vec::new();
        let mut prefix = Vec::new();
        self.collect_expr_field_borrows_with_env(
            table,
            init,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        if effective_ty != TypeId::UNKNOWN {
            let mut tpfx = Vec::new();
            Self::collect_struct_type_field_borrows(
                table,
                effective_ty,
                &mut tpfx,
                &mut collected,
                0,
            );
        }
        let (arr_bk, arr_fields) = self.collect_array_borrows_with_env(table, init, &env, 0);
        self.apply_collected_borrows_to_var(name, collected, arr_bk, arr_fields);

        if !self.ref_kinds.contains_key(&name)
            && !(matches!(effective_ty.classify(), TypeKind::Struct(_))
                && matches!(init_view, Some(ExprView::DynCoerce { .. })))
        {
            if let Some(bk) = self.expr_borrowed_kind(table, init, 0) {
                let is_deref_copy =
                    matches!(init_view, Some(ExprView::Deref(_))) && !non_copy_val;
                if !is_deref_copy
                    && (non_copy_val
                        || bk == BorrowKind::Mutable
                        || !is_type_copy(table, effective_ty))
                {
                    self.ref_kinds.insert(name, bk);
                }
            }
        }
    }

    pub(super) fn snapshot_move_borrow_metadata(&self, source: SymbolId) -> MoveBorrowMetadata {
        let ref_kind = self.ref_kinds.get(&source).copied();
        let field_ref_kinds = self
            .field_ref_kinds
            .iter()
            .filter_map(|((b, path), &k)| (*b == source).then(|| (path.clone(), k)))
            .collect();
        let array_elem_ref_kind = self.array_elem_ref_kinds.get(&source).copied();
        let array_elem_field_ref_kinds = self
            .array_elem_field_ref_kinds
            .iter()
            .filter_map(|((b, path), &k)| (*b == source).then(|| (path.clone(), k)))
            .collect();
        let match_payload = self.var_match_payloads.get(&source).copied();
        MoveBorrowMetadata::new(
            ref_kind,
            field_ref_kinds,
            array_elem_ref_kind,
            array_elem_field_ref_kinds,
            match_payload,
        )
    }

    pub(super) fn apply_move_borrow_metadata(
        &mut self,
        dest: SymbolId,
        snap: MoveBorrowMetadata,
    ) {
        self.field_ref_kinds.retain(|(b, _), _| *b != dest);
        self.array_elem_field_ref_kinds
            .retain(|(b, _), _| *b != dest);
        snap.apply_to(
            dest,
            &mut self.ref_kinds,
            &mut self.array_elem_ref_kinds,
            &mut self.field_ref_kinds,
            &mut self.array_elem_field_ref_kinds,
            &mut self.var_match_payloads,
        );
    }

    pub(super) fn refresh_assign_borrows(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        value: ExprId,
    ) {
        let env = FlowEnvSnapshot::default();
        let new_rk = self.expr_borrowed_kind(table, value, 0);
        let mut collected = Vec::new();
        let mut prefix = Vec::new();
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        let (arr_rk, arr_fields) = self.collect_array_borrows_with_env(table, value, &env, 0);
        self.field_ref_kinds.retain(|(b, _), _| *b != target);
        self.array_elem_ref_kinds.remove(&target);
        self.array_elem_field_ref_kinds
            .retain(|(b, _), _| *b != target);
        if let Some(rk) = new_rk {
            let target_non_copy = self.underlying_type_is_non_copy(table, target);
            let is_deref_copy = matches!(
                table.pod.expr_node(value).map(|(v, _)| v),
                Some(ExprView::Deref(_))
            ) && !target_non_copy;
            if !is_deref_copy && (target_non_copy || rk == BorrowKind::Mutable) {
                self.ref_kinds.insert(target, rk);
            }
        } else if self.ref_kinds.contains_key(&target) && !self.param_vars.contains(&target) {
            self.ref_kinds.remove(&target);
        }
        self.apply_collected_borrows_to_var(target, collected, arr_rk, arr_fields);
    }

    pub(super) fn refresh_field_assign_borrows(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        value: ExprId,
    ) {
        let env = FlowEnvSnapshot::default();
        let mut prefix = vec![field];
        let mut collected = Vec::new();
        if let Some(bk) = self.expr_borrowed_kind(table, value, 0) {
            collected.push((prefix.clone(), bk));
        }
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        self.field_ref_kinds
            .retain(|(b, path), _| !(*b == base && path.first() == Some(&field)));
        for (path, bk) in collected {
            let entry = self.field_ref_kinds.entry((base, path)).or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
    }

    pub(super) fn refresh_path_field_assign_borrows(
        &mut self,
        table: &AstTable,
        target_expr: ExprId,
        value: ExprId,
    ) {
        let env = FlowEnvSnapshot::default();
        if let Some((base, fields)) = extract_field_path_shared(table, target_expr) {
            let mut prefix = fields.clone();
            let mut collected = Vec::new();
            if let Some(bk) = self.expr_borrowed_kind(table, value, 0) {
                collected.push((prefix.clone(), bk));
            }
            self.collect_expr_field_borrows_with_env(
                table,
                value,
                &env,
                &mut prefix,
                &mut collected,
                0,
            );
            self.field_ref_kinds
                .retain(|(b, path), _| !(*b == base && path.starts_with(&fields)));
            for (path, bk) in collected {
                let entry = self.field_ref_kinds.entry((base, path)).or_insert(bk);
                if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                    *entry = merged;
                }
            }
            return;
        }
        if let Some((root, fields)) = extract_field_access_chain(table, target_expr) {
            if let Some((ExprView::ArrayIndex { base: arr_sym, .. }, _)) =
                table.pod.expr_node(root)
            {
                let mut prefix = fields;
                let mut collected = Vec::new();
                if let Some(bk) = self.expr_borrowed_kind(table, value, 0) {
                    collected.push((prefix.clone(), bk));
                }
                self.collect_expr_field_borrows_with_env(
                    table,
                    value,
                    &env,
                    &mut prefix,
                    &mut collected,
                    0,
                );
                for (path, bk) in collected {
                    let entry = self
                        .array_elem_field_ref_kinds
                        .entry((arr_sym, path))
                        .or_insert(bk);
                    if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                        *entry = merged;
                    }
                }
            }
        }
    }

    pub(super) fn refresh_index_assign_borrows(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        value: ExprId,
    ) {
        let env = FlowEnvSnapshot::default();
        let elem_bk = self.expr_borrowed_kind(table, value, 0);
        let mut prefix = Vec::new();
        let mut collected = Vec::new();
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        if let Some(bk) = elem_bk {
            let entry = self.array_elem_ref_kinds.entry(base).or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
        for (path, bk) in collected {
            let entry = self
                .array_elem_field_ref_kinds
                .entry((base, path))
                .or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
    }
}
