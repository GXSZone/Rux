//! Causal diagnostic chain formatting, type/payload inference queries,
//! binding declarations, and mutable-origin helpers for `rux::sema::borrow`.
//!
//! Boundary invariant: strictly downward-only on `super::scope`,
//! `super::super::{diagnostic, types}`, and `crate::core`.

use super::scope::{ActiveLoanOrigin, BorrowChecker, MutBorrowOrigin};
use super::super::diagnostic::{DiagnosticLabel, SemaReport};
use super::super::types::{
    infer_expr_type_with, infer_match_payload_info_with, is_struct_non_copy, is_type_copy,
    lookup_var_type_maps,
};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};

impl BorrowChecker {
    pub(super) fn build_loan_causal_chain(
        &self,
        table: &AstTable,
        conflict_bit: u32,
        conflict_span: Span,
        conflict_desc: &str,
    ) -> (Vec<DiagnosticLabel>, Option<String>) {
        let mut labels = Vec::new();
        let mut help = None;
        if let Some(orig) = self.loan_origins.get(&conflict_bit) {
            let kind_str = match orig.kind {
                BorrowKind::Shared => "immutable (`&`)",
                BorrowKind::Mutable => "mutable (`&mut`)",
            };
            labels.push(DiagnosticLabel {
                span: orig.loan_span,
                message: format!("[1] {} borrow originates here", kind_str),
            });
            labels.push(DiagnosticLabel {
                span: conflict_span,
                message: format!("[2] {}", conflict_desc),
            });
            if let Some(holder) = orig.holder {
                if let Some(&last_idx) = self.last_use_stmt.get(&holder) {
                    if let Some((_, rel_sp)) = table.pod.stmt_node(StmtId(last_idx as u32)) {
                        let hname = table.symbols.resolve(holder);
                        labels.push(DiagnosticLabel {
                            span: rel_sp,
                            message: format!(
                                "[3] borrow held by `{}` stays live until its last NLL use here",
                                hname
                            ),
                        });
                        help = Some(format!(
                            "Polonius NLL automatically releases `{}` right after that last use; move the conflicting statement past it",
                            hname
                        ));
                    }
                }
            }
        }
        (labels, help)
    }

    pub(super) fn build_immutable_causal_hint(
        &self,
        sym: SymbolId,
        name: &str,
        conflict_span: Span,
        action: &str,
    ) -> (Vec<DiagnosticLabel>, Option<String>) {
        let mut labels = Vec::new();
        if let Some(&dsp) = self.decl_spans.get(&sym) {
            labels.push(DiagnosticLabel {
                span: dsp,
                message: format!("[1] `{}` declared as immutable binding here", name),
            });
            labels.push(DiagnosticLabel {
                span: conflict_span,
                message: format!("[2] {}", action),
            });
        }
        (
            labels,
            Some(format!(
                "declare `{}` as mutable: `let mut {} = ...;`",
                name, name
            )),
        )
    }

    pub(super) fn report_loan_conflict(
        &self,
        table: &AstTable,
        report: &mut SemaReport,
        code: &'static str,
        conflict_bit: u32,
        span: Span,
        msg: String,
        desc: &str,
    ) {
        let (labels, help) = self.build_loan_causal_chain(table, conflict_bit, span, desc);
        report.push_rich(code, msg, span, labels, help, None);
    }

    pub(super) fn report_immutable_error(
        &self,
        report: &mut SemaReport,
        code: &'static str,
        sym: SymbolId,
        name: &str,
        span: Span,
        msg: String,
        action: &str,
    ) {
        let (labels, help) = self.build_immutable_causal_hint(sym, name, span, action);
        report.push_rich(code, msg, span, labels, help, None);
    }

    pub(super) fn emit_e0382_moved_at(
        &self,
        table: &AstTable,
        sym: SymbolId,
        move_span: Option<Span>,
        use_span: Span,
        partial: bool,
        action_desc: &str,
        report: &mut SemaReport,
    ) {
        let name = table.symbols.resolve(sym);
        let mut labels = Vec::new();
        if let Some(msp) = move_span {
            let m_msg = if partial {
                format!("[1] field of `{}` moved here", name)
            } else {
                format!("[1] value `{}` moved here", name)
            };
            labels.push(DiagnosticLabel {
                span: msp,
                message: m_msg,
            });
            labels.push(DiagnosticLabel {
                span: use_span,
                message: format!("[2] {}", action_desc),
            });
        }
        let headline = if partial {
            format!("Use of partially moved value `{}`", name)
        } else {
            format!("Use of moved value `{}`", name)
        };
        report.push_rich(
            "E0382",
            headline,
            use_span,
            labels,
            Some(format!(
                "borrow `&{}` instead of moving if you still need `{}`",
                name, name
            )),
            None,
        );
    }

    pub(super) fn lookup_var_type(&self, sym: SymbolId) -> Option<TypeId> {
        lookup_var_type_maps(&self.var_types, &self.var_structs, &self.var_enums, sym)
    }

    pub(super) fn infer_expr_type(&self, table: &AstTable, expr_id: ExprId) -> Option<TypeId> {
        infer_expr_type_with(
            table,
            &self.var_types,
            &self.var_structs,
            &self.var_enums,
            expr_id,
        )
    }

    pub(super) fn infer_match_payload_info(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
    ) -> Option<(TypeId, bool)> {
        infer_match_payload_info_with(
            table,
            &self.var_types,
            &self.var_structs,
            &self.var_enums,
            &self.var_match_payloads,
            scrutinee,
        )
    }

    pub(super) fn var_was_moved_in_scope(&self, sym: SymbolId) -> bool {
        if let Some(bit) = self.lookup_var_bit(sym) {
            if self.moved_vars.contains(bit) {
                return true;
            }
        }
        self.any_field_moved(sym).is_some() || self.any_nested_field_moved(sym).is_some()
    }

    pub(super) fn var_is_non_copy_struct(&self, table: &AstTable, sym: SymbolId) -> bool {
        if let Some(&sidx) = self.var_structs.get(&sym) {
            return is_struct_non_copy(table, sidx);
        }
        if let Some(&ty) = self.var_types.get(&sym) {
            if let TypeKind::Struct(sidx) = ty.classify() {
                return is_struct_non_copy(table, sidx);
            }
        }
        false
    }

    pub(super) fn underlying_type_is_non_copy(&self, table: &AstTable, sym: SymbolId) -> bool {
        if self.var_is_non_copy_struct(table, sym) {
            return true;
        }
        if let Some(&ty) = self.var_types.get(&sym) {
            return !is_type_copy(table, ty);
        }
        false
    }

    pub(super) fn var_is_non_copy(&self, table: &AstTable, sym: SymbolId) -> bool {
        if self.ref_kinds.contains_key(&sym) {
            return false;
        }
        self.underlying_type_is_non_copy(table, sym)
    }

    pub(super) fn is_ref_var(&self, sym: SymbolId) -> bool {
        self.ref_kinds.contains_key(&sym)
    }

    #[inline]
    pub(super) fn is_binding_mutably_accessible(&self, sym: SymbolId, bit: u32) -> bool {
        match self.ref_kinds.get(&sym).copied() {
            Some(BorrowKind::Shared) => false,
            Some(BorrowKind::Mutable) => true,
            None => self.mutable_vars.contains(bit),
        }
    }

    pub(super) fn decl_span(&self, sym: SymbolId) -> Option<Span> {
        self.decl_spans.get(&sym).copied()
    }

    pub(super) fn begin_let_init(&mut self, sym: SymbolId) {
        self.staging_let_sym = Some(sym);
        self.staged_let_loans.clear();
    }

    pub(super) fn propagate_match_source_loan(
        &mut self,
        table: &AstTable,
        expr_id: ExprId,
        dest: SymbolId,
        span: Span,
    ) {
        if let Some((ExprView::Match { scrutinee, .. }, _)) = table.pod.expr_node(expr_id) {
            if let Some((ExprView::Var(scrut_sym), _)) = table.pod.expr_node(scrutinee) {
                if let Some(loans) = self.holder_loans.get(&scrut_sym).cloned() {
                    for (bit, kind) in loans {
                        self.push_holder_loan(dest, bit, kind);
                        self.loan_origins.entry(bit).or_insert(ActiveLoanOrigin {
                            loan_span: span,
                            holder: Some(dest),
                            kind,
                        });
                    }
                }
            }
        }
    }

    pub(super) fn register_param(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
        borrow_kind: Option<BorrowKind>,
        mutable: bool,
        span: Span,
    ) {
        self.register_param_inner(sym, ty, borrow_kind, mutable, span);
    }

    pub(super) fn register_external_ref_var(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
        bk: BorrowKind,
        sp: Span,
    ) {
        self.register_param_inner(sym, ty, Some(bk), bk == BorrowKind::Mutable, sp);
        self.external_ref_vars.insert(sym);
    }

    fn register_param_inner(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
        borrow_kind: Option<BorrowKind>,
        mutable: bool,
        span: Span,
    ) {
        self.declared_vars.insert(sym);
        self.param_vars.insert(sym);
        self.decl_spans.insert(sym, span);
        self.var_types.insert(sym, ty);
        if let Some(bk) = borrow_kind.or_else(|| {
            ty.is_explicit_ref()
                .then(|| ty.borrow_kind())
                .flatten()
        }) {
            self.ref_kinds.insert(sym, bk);
        }
        let vbit = self.ensure_var_bit(sym);
        if mutable {
            self.mutable_vars.insert(vbit);
        } else {
            self.mutable_vars.remove(vbit);
        }
        match ty.classify() {
            TypeKind::Enum(idx) => {
                self.var_enums.insert(sym, idx);
            }
            TypeKind::Struct(idx) => {
                self.var_structs.insert(sym, idx);
            }
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) => {
                if let Some(ebk) = elem.borrow_kind() {
                    self.array_elem_ref_kinds.insert(sym, ebk);
                }
            }
            _ => {}
        }
    }

    pub(super) fn declare_let(
        &mut self,
        name: SymbolId,
        mutable: bool,
        ty: TypeId,
        inferred_enum: Option<usize>,
        inferred_struct: Option<usize>,
        span: Span,
    ) {
        let newly_declared = self.declared_vars.insert(name);
        self.bind_in_current_scope(name, newly_declared);
        self.decl_spans.insert(name, span);
        self.var_types.insert(name, ty);
        if ty.is_explicit_ref() {
            if let Some(bk) = ty.borrow_kind() {
                self.ref_kinds.entry(name).or_insert(bk);
            }
        }
        let vbit = self.ensure_var_bit(name);
        if mutable {
            self.mutable_vars.insert(vbit);
        } else {
            self.mutable_vars.remove(vbit);
        }
        self.moved_vars.remove(vbit);
        match ty.classify() {
            TypeKind::Enum(idx) => {
                self.var_enums.insert(name, idx);
            }
            TypeKind::Struct(idx) => {
                self.var_structs.insert(name, idx);
            }
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) => {
                if let Some(ebk) = elem.borrow_kind() {
                    self.array_elem_ref_kinds.entry(name).or_insert(ebk);
                }
            }
            _ => {
                if let Some(idx) = inferred_enum {
                    self.var_enums.insert(name, idx);
                }
                if let Some(idx) = inferred_struct {
                    self.var_structs.insert(name, idx);
                }
            }
        }
    }

    pub(super) fn copy_src_type_hints_if_missing(&mut self, source: SymbolId, dest: SymbolId) {
        if !self.var_structs.contains_key(&dest) {
            if let Some(&sidx) = self.var_structs.get(&source) {
                self.var_structs.insert(dest, sidx);
            }
        }
        if !self.var_enums.contains_key(&dest) {
            if let Some(&eidx) = self.var_enums.get(&source) {
                self.var_enums.insert(dest, eidx);
            }
        }
        if !self.var_types.contains_key(&dest) {
            if let Some(&ty) = self.var_types.get(&source) {
                self.var_types.insert(dest, ty);
            }
        }
    }

    pub(super) fn is_declared_var(&self, sym: SymbolId) -> bool {
        self.declared_vars.contains(&sym)
    }

    pub(super) fn is_non_ref_declared_local(&self, sym: SymbolId) -> bool {
        self.declared_vars.contains(&sym)
            && !self.param_vars.contains(&sym)
            && !self.ref_kinds.contains_key(&sym)
    }

    pub(super) fn var_scope_depth(&self, sym: SymbolId) -> usize {
        if self.param_vars.contains(&sym) {
            return 0;
        }
        self.scope_stack
            .iter()
            .rposition(|sc| sc.iter().any(|e| e.sym == sym))
            .map(|i| i + 1)
            .unwrap_or(0)
    }

    pub(super) fn mut_origins_of(&self, sym: SymbolId) -> &[MutBorrowOrigin] {
        self.mut_borrow_origins
            .get(&sym)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub(super) fn set_mut_origins(&mut self, sym: SymbolId, origins: Vec<MutBorrowOrigin>) {
        if origins.is_empty() {
            self.mut_borrow_origins.remove(&sym);
        } else {
            self.mut_borrow_origins.insert(sym, origins);
        }
    }

    pub(super) fn merge_mut_origins(&mut self, sym: SymbolId, origins: &[MutBorrowOrigin]) {
        if origins.is_empty() {
            return;
        }
        let entry = self.mut_borrow_origins.entry(sym).or_default();
        for &o in origins {
            if !entry.contains(&o) {
                entry.push(o);
            }
        }
    }

    pub(super) fn make_mut_origin(&self, sym: SymbolId) -> MutBorrowOrigin {
        MutBorrowOrigin {
            sym,
            decl_depth: self.var_scope_depth(sym),
            is_non_ref_local: self.is_non_ref_declared_local(sym),
        }
    }

    pub(super) fn min_effective_store_depth(&self, target_sym: SymbolId, deref_write: bool) -> usize {
        let base = self.var_scope_depth(target_sym);
        if !deref_write {
            return base;
        }
        self.mut_origins_of(target_sym)
            .iter()
            .map(|o| o.decl_depth)
            .min()
            .map(|m| m.min(base))
            .unwrap_or(base)
    }

    pub(super) fn ref_kind(&self, sym: SymbolId) -> Option<BorrowKind> {
        self.ref_kinds.get(&sym).copied()
    }

    pub(super) fn clear_expr_mut_origins(&mut self, expr_id: ExprId) {
        self.expr_mut_origins.remove(&expr_id);
    }

    pub(super) fn get_expr_mut_origins(&self, expr_id: ExprId) -> &[MutBorrowOrigin] {
        self.expr_mut_origins
            .get(&expr_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub(super) fn set_expr_mut_origins(
        &mut self,
        expr_id: ExprId,
        origins: Vec<MutBorrowOrigin>,
    ) {
        if origins.is_empty() {
            self.expr_mut_origins.remove(&expr_id);
        } else {
            self.expr_mut_origins.insert(expr_id, origins);
        }
    }

    pub(super) fn extend_expr_mut_origins(&mut self, expr_id: ExprId, origins: &[MutBorrowOrigin]) {
        if origins.is_empty() {
            return;
        }
        let entry = self.expr_mut_origins.entry(expr_id).or_default();
        for &o in origins {
            if !entry.contains(&o) {
                entry.push(o);
            }
        }
    }

    pub(super) fn acquire_container_mut_handle_loan(
        &mut self,
        table: &AstTable,
        container_sym: Option<SymbolId>,
        arg_sym: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bit = self.ensure_var_bit(arg_sym);
        if self.mutable_loans.contains(bit) || self.shared_loans.contains(bit) {
            let name = table.symbols.resolve(arg_sym);
            let msg = format!(
                "Cannot borrow `{}` as mutable more than once at a time",
                name
            );
            self.report_loan_conflict(
                table,
                report,
                "E0499",
                bit,
                span,
                msg,
                "mutable reference handle already stored in active container",
            );
            return;
        }
        self.mutable_loans.insert(bit);
        self.loan_origins.insert(
            bit,
            ActiveLoanOrigin {
                loan_span: span,
                holder: None,
                kind: BorrowKind::Mutable,
            },
        );
        if let Some(csym) = container_sym {
            let entry = self.container_held_loans.entry(csym).or_default();
            if !entry.contains(&bit) {
                entry.push(bit);
            }
        } else {
            self.stmt_temp_loans.push((bit, BorrowKind::Mutable));
        }
    }
}
