//! Pattern-arm binding, view-mask method-call conflict verification,
//! container mutation checks, and place read checks for `rux::sema::borrow`.
//!
//! Boundary invariant: strictly downward-only on `super::{scope, place}`,
//! `super::super::{diagnostic, pattern, types, view_mask}`, and `crate::core`.

use super::scope::BorrowChecker;
use super::super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::super::types::{check_extended_match, is_type_copy};
use super::super::view_mask::MethodViewSummary;
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, MAX_MATCH_BINDINGS};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

impl BorrowChecker {
    pub(super) fn check_deref_assign(
        &self,
        table: &AstTable,
        target: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        if self.ref_kinds.get(&target) == Some(&BorrowKind::Shared) {
            let tname = table.symbols.resolve(target);
            let mut labels = Vec::new();
            if let Some(&dsp) = self.decl_spans.get(&target) {
                labels.push(DiagnosticLabel {
                    span: dsp,
                    message: format!("[1] `{}` holds a shared `&` reference", tname),
                });
                labels.push(DiagnosticLabel {
                    span,
                    message: "[2] mutation through `&` is forbidden".into(),
                });
            }
            report.push_rich(
                "E0594",
                format!("Cannot assign to `*{}` behind `&` shared reference", tname),
                span,
                labels,
                Some(format!("change `{}` to a mutable borrow `&mut ...`", tname)),
                None,
            );
        }
    }

    pub(super) fn check_var_read(
        &self,
        table: &AstTable,
        sym: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let name = table.symbols.resolve(sym);
        if !self.declared_vars.contains(&sym) {
            let ext = table.cold.pools().ext.view();
            if table.functions.iter().any(|f| f.name == sym)
                || ext.extern_statics.iter().any(|s| s.local_name == sym)
                || ext.extern_fns.iter().any(|ef| ef.local_name == sym)
                || table.constants.iter().any(|c| c.name == sym)
                || table
                    .structs
                    .iter()
                    .any(|s| s.name == sym && s.fields.is_empty())
                || is_known_const_or_imported_path(table, sym, name)
            {
                return;
            }
            let candidates: Vec<&str> = self
                .declared_vars
                .iter()
                .map(|&s| table.symbols.resolve(s))
                .collect();
            let suggested = suggest_closest(name, candidates.iter().copied());
            let help = suggested.map(|sug| format!("did you mean local variable `{}`?", sug));
            let fix = suggested.map(|sug| CodeFix {
                title: format!("Replace with `{}`", sug),
                span,
                replacement: sug.to_string(),
            });
            report.push_rich(
                "E0425",
                format!("Cannot find value `{}` in this scope", name),
                span,
                Vec::new(),
                help,
                fix,
            );
            return;
        }
        let vbit = self.lookup_var_bit(sym);
        let _ = self.check_not_moved(table, sym, span, "value read here after move", report);
        let conflict = if let Some(bit) = vbit.filter(|&b| self.mutable_loans.contains(b)) {
            Some(bit)
        } else {
            self.any_field_loaned(sym, false, true)
        };
        if let Some(cbit) = conflict {
            let msg = format!("Cannot use `{}` while mutably borrowed", name);
            self.report_loan_conflict(
                table,
                report,
                "E0503",
                cbit,
                span,
                msg,
                "read of mutably borrowed value occurs here",
            );
        }
    }

    pub(super) fn check_field_read(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        allow_partial_base: bool,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_struct_field(table, base, field, span, report);
        let bbit = self.ensure_var_bit(base);
        if !self.check_not_moved_whole(table, base, span, "field read here after move", report) {
            return;
        }
        let fbit = self.field_bit(base, field);
        if self.moved_vars.contains(fbit) {
            let msp = self.move_origins.get(&fbit).copied();
            let desc = format!(
                "field `{}.{}` read here after move",
                table.symbols.resolve(base),
                table.symbols.resolve(field)
            );
            self.emit_e0382_moved_at(table, base, msp, span, true, &desc, report);
            return;
        }
        if !allow_partial_base {
            if let Some(msp) = self.nested_child_moved(base, &[field]) {
                let desc = format!(
                    "partially moved field `{}.{}` read here after move",
                    table.symbols.resolve(base),
                    table.symbols.resolve(field)
                );
                self.emit_e0382_moved_at(table, base, Some(msp), span, true, &desc, report);
                return;
            }
        }
        let conflict = if self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = conflict {
            let msg = format!(
                "Cannot read `{}.{}` while mutably borrowed",
                table.symbols.resolve(base),
                table.symbols.resolve(field)
            );
            self.report_loan_conflict(
                table,
                report,
                "E0503",
                cbit,
                span,
                msg,
                "conflicting field read occurs here",
            );
        }
    }

    pub(super) fn check_index_read(
        &self,
        table: &AstTable,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let _ = self.check_not_moved(table, base, span, "indexed here after move", report);
        if let Some(bbit) = self.lookup_var_bit(base) {
            if self.mutable_loans.contains(bbit) {
                let msg = format!(
                    "Cannot index `{}` while mutably borrowed",
                    table.symbols.resolve(base)
                );
                self.report_loan_conflict(
                    table,
                    report,
                    "E0503",
                    bbit,
                    span,
                    msg,
                    "conflicting array read occurs here",
                );
            }
        }
    }

    pub(super) fn check_match(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
        scrut_ty: Option<TypeId>,
        arms: &[MatchArm],
        span: Span,
        report: &mut SemaReport,
    ) {
        check_extended_match(
            table,
            &self.var_enums,
            scrutinee,
            scrut_ty,
            arms,
            span,
            report,
        );
    }

    pub(super) fn bind_extended_bindings(
        &mut self,
        bindings: &[(SymbolId, TypeId)],
        mutable: bool,
        span: Span,
    ) {
        for &(bsym, bty) in bindings {
            if bsym == SymbolId::NONE {
                continue;
            }
            let vbit = self.ensure_var_bit(bsym);
            let prev_mut = self.mutable_vars.contains(vbit);
            let prev_rk = self.ref_kinds.get(&bsym).copied();
            let eff_bk = bty.borrow_kind().or(prev_rk);
            let eff_mut = mutable || prev_mut || eff_bk == Some(BorrowKind::Mutable);
            self.declare_let(bsym, eff_mut, bty, None, None, span);
            if let Some(rk) = eff_bk {
                self.ref_kinds.insert(bsym, rk);
            }
        }
    }

    pub(super) fn bind_pattern_arm(
        &mut self,
        table: &AstTable,
        arm: &MatchArm,
        mut_mask: u8,
        ref_mask: u8,
        scrut_ty: Option<TypeId>,
        payload_info: Option<(TypeId, bool)>,
        is_borrowed_scrut: bool,
        scrut_is_mut: bool,
    ) -> [bool; MAX_MATCH_BINDINGS] {
        let mut non_copy_flags = [false; MAX_MATCH_BINDINGS];
        let edef_opt = scrut_ty
            .and_then(|t| match t.classify() {
                TypeKind::Enum(eidx) => table.enums.get(eidx),
                _ => None,
            })
            .or_else(|| {
                if arm.enum_name != SymbolId::NONE {
                    table.enums.iter().find(|e| e.name == arm.enum_name)
                } else {
                    None
                }
            });
        let generic_dyn_override = edef_opt.is_some_and(|ed| {
            let en = table.symbols.resolve(ed.name);
            en == "Option" || en == "Result"
        }) && payload_info
            .is_some_and(|(t, bor)| t != TypeId::I32 || bor);
        let vdef_opt = edef_opt.and_then(|ed| ed.variants.iter().find(|v| v.name == arm.variant_name));

        for i in 0..(arm.binding_count as usize).min(arm.bindings.len()) {
            let bsym = arm.bindings[i];
            if bsym != SymbolId::NONE {
                let (pty, is_bor) = if generic_dyn_override && i == 0 {
                    let (t, b) = payload_info.unwrap();
                    (Some(t), b || is_borrowed_scrut)
                } else if let Some(vdef) = vdef_opt {
                    let vty = vdef
                        .payload_types
                        .get(i)
                        .copied()
                        .filter(|&t| t != TypeId::UNKNOWN)
                        .or_else(|| if i == 0 { payload_info.map(|(t, _)| t) } else { None });
                    let bor = is_borrowed_scrut || (i == 0 && payload_info.is_some_and(|(_, b)| b));
                    (vty, bor)
                } else {
                    let vty = if i == 0 { payload_info.map(|(t, _)| t) } else { None };
                    let bor = is_borrowed_scrut || (i == 0 && payload_info.is_some_and(|(_, b)| b));
                    (vty, bor)
                };
                let eff_ty = pty.unwrap_or(TypeId::UNKNOWN);
                let is_mut = (mut_mask & (1u8 << i)) != 0;
                let is_ref_bind = (ref_mask & (1u8 << i)) != 0;
                let eff_bk = eff_ty.borrow_kind();
                let is_bor_eff = is_bor || is_ref_bind || eff_bk.is_some();
                self.declare_let(bsym, is_mut, eff_ty, None, None, arm.span);
                let scrut_is_mut = scrut_is_mut
                    || (is_borrowed_scrut
                        && scrut_ty.and_then(|t| t.borrow_kind()) == Some(BorrowKind::Mutable));
                if is_ref_bind || eff_bk.is_some() || (is_bor_eff && !is_type_copy(table, eff_ty)) {
                    let rk = eff_bk.unwrap_or(if (is_ref_bind && is_mut) || scrut_is_mut {
                        BorrowKind::Mutable
                    } else {
                        BorrowKind::Shared
                    });
                    self.ref_kinds.insert(bsym, rk);
                }
                non_copy_flags[i] =
                    !is_bor_eff && eff_ty != TypeId::UNKNOWN && !is_type_copy(table, eff_ty);
            }
        }
        non_copy_flags
    }

    pub(super) fn check_pattern_ref_mut_scrutinee(
        &mut self,
        table: &AstTable,
        scrutinee: ExprId,
        payload_info: Option<(TypeId, bool)>,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.check_pattern_ref_mut_expr(table, scrutinee, payload_info, span, report);
    }

    fn check_pattern_ref_mut_expr(
        &mut self,
        table: &AstTable,
        expr_id: ExprId,
        payload_info: Option<(TypeId, bool)>,
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::Var(sym) => {
                let bit = self.ensure_var_bit(sym);
                let name = table.symbols.resolve(sym);
                if !self.is_binding_mutably_accessible(sym, bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable, as it is not declared as mutable",
                        name
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        sym,
                        name,
                        span,
                        msg,
                        "cannot borrow as mutable in `ref mut` pattern",
                    );
                } else if self.mutable_loans.contains(bit) {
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
                        "second mutable borrow in `ref mut` pattern",
                    );
                } else if self.shared_loans.contains(bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable because it is also borrowed as immutable",
                        name
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0502",
                        bit,
                        span,
                        msg,
                        "mutable borrow in `ref mut` pattern conflicts with active shared loan",
                    );
                }
            }
            ExprView::Deref(inner) => {
                self.check_pattern_ref_mut_expr(table, inner, payload_info, span, report);
            }
            ExprView::Borrow { kind, target } => {
                if kind == BorrowKind::Shared {
                    let tname = table.symbols.resolve(target);
                    let msg = format!(
                        "Cannot borrow `{}` as mutable behind `&` shared reference",
                        tname
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        target,
                        tname,
                        span,
                        msg,
                        "cannot borrow as mutable behind shared reference",
                    );
                }
            }
            ExprView::BorrowField { kind, base, .. } => {
                if kind == BorrowKind::Shared {
                    let bname = table.symbols.resolve(base);
                    let msg = format!(
                        "Cannot borrow field of `{}` as mutable behind `&` shared reference",
                        bname
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        bname,
                        span,
                        msg,
                        "cannot borrow as mutable behind shared reference",
                    );
                }
            }
            ExprView::FieldAccess { base, .. } => {
                self.check_pattern_ref_mut_expr(table, base, None, span, report);
            }
            ExprView::ArrayIndex { base, .. } => {
                let bit = self.ensure_var_bit(base);
                let name = table.symbols.resolve(base);
                if !self.is_binding_mutably_accessible(base, bit) {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable, as it is not declared as mutable",
                        name
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        name,
                        span,
                        msg,
                        "cannot borrow indexed element as mutable",
                    );
                }
            }
            ExprView::SliceIndex { base, .. } => {
                self.check_pattern_ref_mut_expr(table, base, None, span, report);
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = table.symbols.resolve(callee);
                let args = table.pod.expr_list(list_start, arg_count);
                if cname == "__elem_borrow" {
                    if let Some(&arg0) = args.first() {
                        self.check_pattern_ref_mut_expr(table, arg0, None, span, report);
                    }
                } else if cname == "HashMap::get" || payload_info.is_some_and(|(_, bor)| bor) {
                    report.push_simple(
                        "E0596",
                        "Cannot borrow shared reference as mutable in `ref mut` pattern".to_string(),
                        span,
                    );
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub(super) fn expr_is_borrowed_place(&self, table: &AstTable, expr_id: ExprId) -> bool {
        self.expr_is_borrowed_place_impl(table, expr_id)
    }

    pub(super) fn check_try_borrowed_non_copy(
        &self,
        table: &AstTable,
        inner: ExprId,
        span: Span,
        report: &mut SemaReport,
    ) {
        if !self.expr_is_borrowed_place(table, inner) {
            return;
        }
        let inner_ty = self.infer_expr_type(table, inner).map(|t| t.strip_ref());
        let payload_info = self.infer_match_payload_info(table, inner);
        let non_copy_enum =
            inner_ty.is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t));
        let non_copy_payload = payload_info
            .is_some_and(|(pty, _)| pty != TypeId::UNKNOWN && !is_type_copy(table, pty));
        if non_copy_enum || non_copy_payload {
            report.push_rich(
                "E0507",
                "Cannot move out of borrowed value with `?` operator".to_string(),
                span,
                Vec::new(),
                Some("borrowed `Result`/`Option` contains non-Copy payload".to_string()),
                None,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn report_field_view_conflict(
        &self,
        table: &AstTable,
        report: &mut SemaReport,
        mname: &str,
        bname: &str,
        fname: &str,
        fbit: u32,
        reads: bool,
        writes: bool,
        span: Span,
    ) -> bool {
        if writes && self.mutable_loans.contains(fbit) {
            let msg = format!(
                "Cannot call `{}`: mutates `{}.{}` while already mutably borrowed",
                mname, bname, fname
            );
            let desc = format!(
                "method `{}` mutates `{}.{}` which is already mutably borrowed",
                mname, bname, fname
            );
            self.report_loan_conflict(table, report, "E0499", fbit, span, msg, &desc);
            return true;
        }
        if writes && self.shared_loans.contains(fbit) {
            let msg = format!(
                "Cannot call `{}`: mutates `{}.{}` while immutably borrowed",
                mname, bname, fname
            );
            let desc = format!(
                "method `{}` mutates `{}.{}` while immutably borrowed",
                mname, bname, fname
            );
            self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
            return true;
        }
        if reads && self.mutable_loans.contains(fbit) {
            let msg = format!(
                "Cannot call `{}`: reads `{}.{}` while mutably borrowed",
                mname, bname, fname
            );
            let desc = format!(
                "method `{}` reads `{}.{}` while mutably borrowed",
                mname, bname, fname
            );
            self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_method_view_call(
        &mut self,
        table: &AstTable,
        callee: SymbolId,
        base: SymbolId,
        summary: &MethodViewSummary,
        call_borrow: Option<BorrowKind>,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = self.ensure_var_bit(base);
        let bname = table.symbols.resolve(base);
        let mname = table.symbols.resolve(callee);

        if !self.check_not_moved(table, base, span, "method called here after move", report) {
            return;
        }
        if (summary.receiver_borrow == Some(BorrowKind::Mutable)
            && !self.is_binding_mutably_accessible(base, bbit))
            || (call_borrow == Some(BorrowKind::Shared)
                && (summary.receiver_borrow == Some(BorrowKind::Mutable) || summary.any_write()))
        {
            let msg = format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, mname);
            self.report_immutable_error(
                report,
                "E0596",
                base,
                bname,
                span,
                msg,
                "cannot invoke `&mut self` method on immutable receiver",
            );
        }
        if self.mutable_loans.contains(bbit)
            || (summary.any_write() && self.shared_loans.contains(bbit))
        {
            let msg = format!(
                "Cannot invoke `{}` on `{}` while whole struct is borrowed",
                mname, bname
            );
            self.report_loan_conflict(
                table,
                report,
                "E0502",
                bbit,
                span,
                msg,
                "conflicting method receiver borrow",
            );
            return;
        }

        let resolved_sidx = summary
            .struct_idx
            .or_else(|| self.var_structs.get(&base).copied())
            .or_else(|| {
                self.var_types.get(&base).and_then(|ty| match ty.classify() {
                    TypeKind::Struct(idx) => Some(idx),
                    _ => None,
                })
            });

        let mut had_conflict = false;
        if let Some(sdef) = resolved_sidx.and_then(|idx| table.structs.get(idx)) {
            for (ord, fdef) in sdef.fields.iter().enumerate() {
                let (reads, writes) = summary.accesses_field_pos(ord);
                if !writes && !reads {
                    continue;
                }
                let Some(&fbit) = self.field_bits.get(&(base, fdef.name)) else {
                    continue;
                };
                let fname = table.symbols.resolve(fdef.name);
                if self.report_field_view_conflict(
                    table, report, mname, bname, fname, fbit, reads, writes, span,
                ) {
                    had_conflict = true;
                }
            }
        } else if summary.is_external_sig {
            let writes = summary.any_write();
            let reads = summary.any_read();
            if writes || reads {
                let mut active_fields: Vec<(SymbolId, u32)> = self
                    .field_bits
                    .iter()
                    .filter_map(|(&(b, f), &bit)| (b == base).then_some((f, bit)))
                    .collect();
                active_fields.sort_by_key(|&(_, bit)| bit);
                for (fsym, fbit) in active_fields {
                    let fname = table.symbols.resolve(fsym);
                    if self.report_field_view_conflict(
                        table, report, mname, bname, fname, fbit, reads, writes, span,
                    ) {
                        had_conflict = true;
                    }
                }
            }
        }
        if !had_conflict && self.any_field_loaned(base, true, true).is_some() {
            report.interproc_view_borrows += 1;
        }
    }

    pub(super) fn check_vec_mutate(
        &mut self,
        table: &AstTable,
        method: &str,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = self.ensure_var_bit(base);
        let bname = table.symbols.resolve(base);
        if !self.check_not_moved(table, base, span, "value mutated here after move", report) {
            return;
        }
        if !self.is_binding_mutably_accessible(base, bbit) {
            let msg = format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, method);
            self.report_immutable_error(
                report,
                "E0596",
                base,
                bname,
                span,
                msg,
                "cannot mutate immutable receiver",
            );
        }
        if self.mutable_loans.contains(bbit) {
            let msg = format!(
                "Cannot borrow `{}` as mutable more than once at a time (`{}`)",
                bname, method
            );
            let desc = format!(
                "`{}` mutates/reallocates `{}` while already mutably borrowed",
                method, bname
            );
            self.report_loan_conflict(table, report, "E0499", bbit, span, msg, &desc);
        } else if self.shared_loans.contains(bbit) {
            let msg = format!(
                "Cannot borrow `{}` as mutable (`{}`) because it is also borrowed as immutable",
                bname, method
            );
            let desc = format!(
                "`{}` may reallocate `{}` while an element reference is still live",
                method, bname
            );
            self.report_loan_conflict(table, report, "E0502", bbit, span, msg, &desc);
        }
    }

    pub(super) fn check_vec_mutate_field(
        &mut self,
        table: &AstTable,
        method: &str,
        base: SymbolId,
        fields: &[SymbolId],
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some(&first_field) = fields.first() else {
            return;
        };
        let bbit = self.ensure_var_bit(base);
        if !self.check_not_moved_whole(table, base, span, "field mutated here after move", report) {
            return;
        }
        let fbit = self.field_bit(base, first_field);
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(first_field);
        if self.moved_vars.contains(fbit) {
            let msp = self.move_origins.get(&fbit).copied();
            self.emit_e0382_moved_at(
                table,
                base,
                msp,
                span,
                true,
                "moved field mutated here",
                report,
            );
            return;
        }
        if fields.len() >= 2 {
            if let Some(msp) = self.nested_ancestor_moved(base, fields) {
                self.emit_e0382_moved_at(
                    table,
                    base,
                    Some(msp),
                    span,
                    true,
                    "moved field mutated here",
                    report,
                );
                return;
            }
        }
        match self.field_ref_kind_along_path(table, base, fields) {
            Some(BorrowKind::Shared) => {
                let msg = format!(
                    "Cannot borrow `{}.{}` as mutable for `{}` behind `&` shared reference",
                    bname, fname, method
                );
                self.report_immutable_error(
                    report,
                    "E0596",
                    base,
                    bname,
                    span,
                    msg,
                    "cannot mutate behind shared reference",
                );
            }
            Some(BorrowKind::Mutable) => {}
            None => {
                if !self.is_binding_mutably_accessible(base, bbit) {
                    let msg = format!(
                        "Cannot borrow immutable `{}.{}` as mutable for `{}`",
                        bname, fname, method
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        bname,
                        span,
                        msg,
                        "cannot mutate field of immutable struct",
                    );
                }
            }
        }
        let mut_conflict = if self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = mut_conflict {
            let msg = format!(
                "Cannot borrow `{}.{}` as mutable more than once (`{}`)",
                bname, fname, method
            );
            self.report_loan_conflict(
                table,
                report,
                "E0499",
                cbit,
                span,
                msg,
                "field mutation conflicts with mutable borrow",
            );
            return;
        }
        let shr_conflict = if self.shared_loans.contains(fbit) {
            Some(fbit)
        } else if self.shared_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = shr_conflict {
            let msg = format!(
                "Cannot borrow `{}.{}` as mutable (`{}`) while immutably borrowed",
                bname, fname, method
            );
            self.report_loan_conflict(
                table,
                report,
                "E0502",
                cbit,
                span,
                msg,
                "collection mutation conflicts with active element borrow",
            );
        }
    }

    pub(super) fn check_closure_call_access(
        &mut self,
        table: &AstTable,
        sym: SymbolId,
        requires_mut: bool,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bit = self.ensure_var_bit(sym);
        let name = table.symbols.resolve(sym);
        if !self.check_not_moved(table, sym, span, "closure invoked here after move", report) {
            return;
        }
        if requires_mut {
            if !self.is_binding_mutably_accessible(sym, bit) {
                let msg = format!(
                    "Cannot borrow `{}` as mutable, as it is not declared as mutable",
                    name
                );
                self.report_immutable_error(
                    report,
                    "E0596",
                    sym,
                    name,
                    span,
                    msg,
                    "cannot invoke `FnMut` closure through immutable binding",
                );
            }
            if self.mutable_loans.contains(bit) {
                let msg = format!("Cannot borrow closure `{}` as mutable more than once at a time", name);
                self.report_loan_conflict(
                    table,
                    report,
                    "E0499",
                    bit,
                    span,
                    msg,
                    "closure is already mutably borrowed",
                );
            } else if self.shared_loans.contains(bit) {
                let msg = format!(
                    "Cannot borrow closure `{}` as mutable because it is also borrowed as immutable",
                    name
                );
                self.report_loan_conflict(
                    table,
                    report,
                    "E0502",
                    bit,
                    span,
                    msg,
                    "closure is currently immutably borrowed",
                );
            }
        } else if self.mutable_loans.contains(bit) {
            let msg = format!("Cannot invoke closure `{}` while mutably borrowed", name);
            self.report_loan_conflict(
                table,
                report,
                "E0503",
                bit,
                span,
                msg,
                "closure is mutably borrowed here",
            );
        }
    }
}

fn is_known_const_or_imported_path(table: &AstTable, sym: SymbolId, name: &str) -> bool {
    if matches!(
        name,
        "char::REPLACEMENT_CHARACTER"
            | "core::char::REPLACEMENT_CHARACTER"
            | "std::char::REPLACEMENT_CHARACTER"
    ) || name.starts_with("Self::")
    {
        return true;
    }
    if let Some((enum_path, var_name)) = name.rsplit_once("::") {
        if table.enums.iter().any(|e| {
            let en = table.symbols.resolve(e.name);
            (en == enum_path || en.ends_with(&format!("::{}", enum_path)))
                && e.variants
                    .iter()
                    .any(|v| table.symbols.resolve(v.name) == var_name)
        }) {
            return true;
        }
        if table.constants.iter().any(|c| {
            let cn = table.symbols.resolve(c.name);
            cn == name || cn.ends_with(&format!("::{}", name))
        }) {
            return true;
        }
    }
    if table.imports.is_empty() {
        return false;
    }
    if table.imports.iter().any(|imp| imp.item_name == Some(sym)) {
        return true;
    }
    let prefix = name.split("::").next().unwrap_or(name);
    let type_prefix = name.rsplit_once("::").map(|(l, _)| l).unwrap_or(prefix);
    table.imports.iter().any(|imp| {
        let mod_name = table.symbols.resolve(imp.module_name);
        if mod_name == prefix || mod_name == type_prefix {
            return true;
        }
        if let Some(item) = imp.item_name {
            let iname = table.symbols.resolve(item);
            if iname == name
                || iname == prefix
                || iname == type_prefix
                || format!("{}::{}", mod_name, iname) == name
                || format!("{}::{}", mod_name, iname) == type_prefix
            {
                return true;
            }
            if let Some(rest) = name.strip_prefix(mod_name).and_then(|s| s.strip_prefix("::")) {
                if rest == iname || rest.starts_with(&format!("{}::", iname)) {
                    return true;
                }
            }
        }
        false
    })
}
