//! # DP3 `sema::borrow` — Causal Polonius NLL Split-Borrow and Ownership Engine
//!
//! Boundary invariant: strictly downward-only on `super::{borrow_scope, diagnostic, pattern, type_info, view_mask}` and `crate::core`.
//! Encapsulates Copy vs. `has_drop` move enforcement, field/index/var read & write verification,
//! and split-field loan acquisition. Scope/snapshot/causal helpers live in `borrow_scope.rs`.

pub(super) use super::borrow_scope::BorrowChecker;
use super::borrow_scope::ActiveLoanOrigin;
use super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::pattern::check_match_exhaustiveness;
use super::type_info::{describe_type, is_type_copy, struct_has_drop_impl};
use super::view_mask::MethodViewSummary;
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, MAX_MATCH_BINDINGS};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

impl BorrowChecker {
    #[inline]
    pub(super) fn check_match(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
        scrut_ty: Option<TypeId>,
        arms: &[MatchArm],
        span: Span,
        report: &mut SemaReport,
    ) {
        check_match_exhaustiveness(
            table,
            &self.var_enums,
            scrutinee,
            scrut_ty,
            arms,
            span,
            report,
        );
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
                if is_ref_bind || eff_bk.is_some() || (is_bor_eff && !is_type_copy(table, eff_ty)) {
                    let rk = eff_bk.unwrap_or(if is_ref_bind && is_mut {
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
    fn expr_is_borrowed_place(&self, table: &AstTable, expr_id: ExprId) -> bool {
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

    pub(super) fn check_not_moved_whole(
        &self,
        table: &AstTable,
        sym: SymbolId,
        span: Span,
        action_desc: &str,
        report: &mut SemaReport,
    ) -> bool {
        if let Some(bit) = self.lookup_var_bit(sym) {
            if self.moved_vars.contains(bit) {
                let msp = self.move_origins.get(&bit).copied();
                self.emit_e0382_moved_at(table, sym, msp, span, false, action_desc, report);
                return false;
            }
        }
        true
    }

    fn check_not_moved(
        &self,
        table: &AstTable,
        sym: SymbolId,
        span: Span,
        action_desc: &str,
        report: &mut SemaReport,
    ) -> bool {
        if !self.check_not_moved_whole(table, sym, span, action_desc, report) {
            return false;
        }
        if let Some(fbit) = self.any_field_moved(sym) {
            let msp = self.move_origins.get(&fbit).copied();
            self.emit_e0382_moved_at(table, sym, msp, span, true, action_desc, report);
            return false;
        }
        if let Some(msp) = self.any_nested_field_moved(sym) {
            self.emit_e0382_moved_at(table, sym, Some(msp), span, true, action_desc, report);
            return false;
        }
        true
    }

    pub(super) fn check_method_view_call(
        &mut self,
        table: &AstTable,
        callee: SymbolId,
        base: SymbolId,
        summary: MethodViewSummary,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = self.ensure_var_bit(base);
        let bname = table.symbols.resolve(base);
        let mname = table.symbols.resolve(callee);

        if !self.check_not_moved(table, base, span, "method called here after move", report) {
            return;
        }
        if summary.receiver_borrow == Some(BorrowKind::Mutable)
            && !self.is_binding_mutably_accessible(base, bbit)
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
            || (summary.write_mask != 0 && self.shared_loans.contains(bbit))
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

        let mut had_conflict = false;
        if let Some(sdef) = table.structs.get(summary.struct_idx) {
            for (ord, fdef) in sdef.fields.iter().enumerate() {
                let mask_bit = 1u16 << ord.min(15);
                let writes = (summary.write_mask & mask_bit) != 0;
                let reads = (summary.read_mask & mask_bit) != 0;
                if !writes && !reads {
                    continue;
                }
                let fbit = self.field_bit(base, fdef.name);
                let fname = table.symbols.resolve(fdef.name);
                if writes && self.mutable_loans.contains(fbit) {
                    had_conflict = true;
                    let msg = format!(
                        "Cannot call `{}`: mutates `{}.{}` while already mutably borrowed",
                        mname, bname, fname
                    );
                    let desc = format!(
                        "method `{}` mutates `{}.{}` which is already mutably borrowed",
                        mname, bname, fname
                    );
                    self.report_loan_conflict(table, report, "E0499", fbit, span, msg, &desc);
                } else if writes && self.shared_loans.contains(fbit) {
                    had_conflict = true;
                    let msg = format!(
                        "Cannot call `{}`: mutates `{}.{}` while immutably borrowed",
                        mname, bname, fname
                    );
                    let desc = format!(
                        "method `{}` mutates `{}.{}` while immutably borrowed",
                        mname, bname, fname
                    );
                    self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
                } else if reads && self.mutable_loans.contains(fbit) {
                    had_conflict = true;
                    let msg = format!(
                        "Cannot call `{}`: reads `{}.{}` while mutably borrowed",
                        mname, bname, fname
                    );
                    let desc = format!(
                        "method `{}` reads `{}.{}` while mutably borrowed",
                        mname, bname, fname
                    );
                    self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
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

    pub(super) fn verify_type_has_field(
        &self,
        table: &AstTable,
        ty: TypeId,
        base_sym: Option<SymbolId>,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        if ty == TypeId::UNKNOWN || ty == TypeId::GENERIC_T {
            return;
        }
        let fname = table.symbols.resolve(field);
        if let TypeKind::Struct(sidx) = ty.classify() {
            let Some(sdef) = table.structs.get(sidx) else {
                return;
            };
            if sdef.fields.iter().any(|f| f.name == field) {
                return;
            }
            let sname = table.symbols.resolve(sdef.name);
            let candidates: Vec<&str> = sdef
                .fields
                .iter()
                .map(|f| table.symbols.resolve(f.name))
                .collect();
            let suggested = suggest_closest(fname, candidates.iter().copied());
            let help = suggested.map(|sug| {
                if let Some(bsym) = base_sym {
                    format!("did you mean `{}.{}`?", table.symbols.resolve(bsym), sug)
                } else {
                    format!("did you mean field `{}`?", sug)
                }
            });
            let f_start = span.end.saturating_sub(fname.len() as u32);
            let fix = suggested.map(|sug| CodeFix {
                title: format!("Replace field with `{}`", sug),
                span: Span::new(f_start, span.end),
                replacement: sug.to_string(),
            });
            report.push_rich(
                "E0609",
                format!("No field `{}` on struct `{}`", fname, sname),
                span,
                Vec::new(),
                help,
                fix,
            );
            return;
        }
        let ty_name = describe_type(table, ty);
        report.push_rich(
            "E0609",
            format!("No field `{}` on non-struct type `{}`", fname, ty_name),
            span,
            Vec::new(),
            Some(format!(
                "`{}` has type `{}`, which has no struct fields",
                base_sym
                    .map(|s| table.symbols.resolve(s))
                    .unwrap_or("expression"),
                ty_name
            )),
            None,
        );
    }

    fn verify_struct_field(
        &self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        if let Some(&sidx) = self.var_structs.get(&base) {
            self.verify_type_has_field(
                table,
                TypeId::struct_type(sidx as u32),
                Some(base),
                field,
                span,
                report,
            );
            return;
        }
        if let Some(&ty) = self.var_types.get(&base) {
            self.verify_type_has_field(table, ty, Some(base), field, span, report);
        }
    }

    pub(super) fn mark_var_moved(
        &mut self,
        table: &AstTable,
        source: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let sbit = self.ensure_var_bit(source);
        if self.moved_vars.contains(sbit) {
            return;
        }
        let sname = table.symbols.resolve(source);
        let conflict_bit = if self.shared_loans.contains(sbit) || self.mutable_loans.contains(sbit) {
            Some(sbit)
        } else {
            self.any_field_loaned(source, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let msg = format!("Cannot move out of `{}` while borrowed", sname);
            self.report_loan_conflict(
                table,
                report,
                "E0505",
                cbit,
                span,
                msg,
                "move out of borrowed value occurs here",
            );
        }
        self.moved_vars.insert(sbit);
        self.move_origins.insert(sbit, span);
    }

    fn nested_child_moved(&self, base: SymbolId, prefix: &[SymbolId]) -> Option<Span> {
        self.nested_moved_paths
            .iter()
            .find(|((b, path), _)| {
                *b == base && path.len() > prefix.len() && path.starts_with(prefix)
            })
            .map(|(_, &sp)| sp)
    }

    fn nested_ancestor_moved(&self, base: SymbolId, target: &[SymbolId]) -> Option<Span> {
        self.nested_moved_paths
            .iter()
            .find(|((b, path), _)| {
                *b == base && target.len() >= path.len() && target.starts_with(path)
            })
            .map(|(_, &sp)| sp)
    }

    fn find_enclosing_drop_struct(
        &self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
    ) -> Option<SymbolId> {
        let mut cur_ty = self.lookup_var_type(base)?;
        for &fld in fields {
            let TypeKind::Struct(sidx) = cur_ty.classify() else {
                break;
            };
            let sdef = table.structs.get(sidx)?;
            if struct_has_drop_impl(table, sidx) {
                return Some(sdef.name);
            }
            cur_ty = sdef.fields.iter().find(|f| f.name == fld)?.ty;
        }
        None
    }

    pub(super) fn mark_field_path_moved(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some(&first_field) = fields.first() else {
            return;
        };
        if let Some(drop_struct_sym) = self.find_enclosing_drop_struct(table, base, fields) {
            let sname = table.symbols.resolve(drop_struct_sym);
            let mut labels = Vec::new();
            if let Some(&dsp) = self.decl_spans.get(&base) {
                labels.push(DiagnosticLabel {
                    span: dsp,
                    message: format!("[1] value of type `{}` implements `Drop`", sname),
                });
            }
            labels.push(DiagnosticLabel {
                span,
                message: "[2] cannot move out of field of `Drop` struct".to_string(),
            });
            report.push_rich(
                "E0509",
                format!(
                    "Cannot move out of type `{}`, which implements the `Drop` trait",
                    sname
                ),
                span,
                labels,
                Some("cannot move a non-Copy field out of a type that implements `Drop`".to_string()),
                None,
            );
            return;
        }
        let bbit = self.ensure_var_bit(base);
        if self.moved_vars.contains(bbit) {
            return;
        }
        if let Some(msp) = self.nested_child_moved(base, fields) {
            self.emit_e0382_moved_at(
                table,
                base,
                Some(msp),
                span,
                true,
                "parent field moved here after child field move",
                report,
            );
            return;
        }
        if let Some(msp) = self.nested_ancestor_moved(base, fields) {
            self.emit_e0382_moved_at(
                table,
                base,
                Some(msp),
                span,
                true,
                "nested field moved here after prior move",
                report,
            );
            return;
        }
        if fields.len() == 1 {
            let fbit = self.field_bit(base, first_field);
            if self.moved_vars.contains(fbit) {
                return;
            }
            let bname = table.symbols.resolve(base);
            let fname = table.symbols.resolve(first_field);
            let conflict_bit = if self.shared_loans.contains(fbit) || self.mutable_loans.contains(fbit) {
                Some(fbit)
            } else if self.shared_loans.contains(bbit) || self.mutable_loans.contains(bbit) {
                Some(bbit)
            } else {
                None
            };
            if let Some(cbit) = conflict_bit {
                let msg = format!("Cannot move out of `{}.{}` while borrowed", bname, fname);
                self.report_loan_conflict(
                    table,
                    report,
                    "E0505",
                    cbit,
                    span,
                    msg,
                    "move out of borrowed field occurs here",
                );
            }
            self.moved_vars.insert(fbit);
            self.move_origins.insert(fbit, span);
        } else {
            let fbit = self.field_bit(base, first_field);
            if self.moved_vars.contains(fbit) {
                return;
            }
            let key = (base, fields.to_vec());
            if let Some(&msp) = self.nested_moved_paths.get(&key) {
                self.emit_e0382_moved_at(
                    table,
                    base,
                    Some(msp),
                    span,
                    true,
                    "nested field moved again here",
                    report,
                );
                return;
            }
            self.nested_moved_paths.insert(key, span);
        }
    }

    pub(super) fn check_nested_field_path_read(
        &self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
        allow_partial_base: bool,
        span: Span,
        report: &mut SemaReport,
    ) -> bool {
        if let Some(msp) = self.nested_ancestor_moved(base, fields) {
            self.emit_e0382_moved_at(
                table,
                base,
                Some(msp),
                span,
                true,
                "nested field read here after move",
                report,
            );
            return false;
        }
        if !allow_partial_base {
            if let Some(msp) = self.nested_child_moved(base, fields) {
                self.emit_e0382_moved_at(
                    table,
                    base,
                    Some(msp),
                    span,
                    true,
                    "partially moved field read here after move",
                    report,
                );
                return false;
            }
        }
        true
    }

    pub(super) fn check_move_source(
        &mut self,
        table: &AstTable,
        source: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let sbit = self.ensure_var_bit(source);
        let sname = table.symbols.resolve(source);
        if self.moved_vars.contains(sbit) {
            let mut labels = Vec::new();
            if let Some(&msp) = self.move_origins.get(&sbit) {
                labels.push(DiagnosticLabel {
                    span: msp,
                    message: format!("[1] value `{}` previously moved here", sname),
                });
                labels.push(DiagnosticLabel {
                    span,
                    message: "[2] value used here after move".into(),
                });
            }
            report.push_rich(
                "E0382",
                format!("Use of moved value `{}`", sname),
                span,
                labels,
                Some(format!(
                    "consider borrowing `&{}` instead of transferring ownership with `move`",
                    sname
                )),
                None,
            );
        } else if let Some(fbit) = self.any_field_moved(source) {
            let msp = self.move_origins.get(&fbit).copied();
            self.emit_e0382_moved_at(
                table,
                source,
                msp,
                span,
                true,
                "value moved here after partial move",
                report,
            );
        } else if let Some(msp) = self.any_nested_field_moved(source) {
            self.emit_e0382_moved_at(
                table,
                source,
                Some(msp),
                span,
                true,
                "value moved here after partial move",
                report,
            );
        }
        let conflict_bit = if self.shared_loans.contains(sbit) || self.mutable_loans.contains(sbit) {
            Some(sbit)
        } else {
            self.any_field_loaned(source, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let msg = format!("Cannot move out of `{}` while borrowed", sname);
            self.report_loan_conflict(
                table,
                report,
                "E0505",
                cbit,
                span,
                msg,
                "move out of borrowed value occurs here",
            );
        }
        self.moved_vars.insert(sbit);
        self.move_origins.insert(sbit, span);
    }

    pub(super) fn check_move(
        &mut self,
        table: &AstTable,
        source: SymbolId,
        dest: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.check_move_source(table, source, span, report);
        let src_struct = self.var_structs.get(&source).copied();
        let src_enum = self.var_enums.get(&source).copied();
        let src_type = self.var_types.get(&source).copied();
        let borrow_snap = self.snapshot_move_borrow_metadata(source);
        let newly_declared = self.declared_vars.insert(dest);
        self.bind_in_current_scope(dest, newly_declared);
        self.decl_spans.insert(dest, span);
        let dbit = self.ensure_var_bit(dest);
        self.moved_vars.remove(dbit);
        if let Some(sidx) = src_struct {
            self.var_structs.insert(dest, sidx);
        }
        if let Some(eidx) = src_enum {
            self.var_enums.insert(dest, eidx);
        }
        if let Some(ty) = src_type {
            self.var_types.insert(dest, ty);
        }
        self.apply_move_borrow_metadata(dest, borrow_snap);
    }

    pub(super) fn check_var_assign_writable(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let tbit = self.ensure_var_bit(target);
        let tname = table.symbols.resolve(target);
        if !self.mutable_vars.contains(tbit) {
            let msg = format!("Cannot assign twice to immutable variable `{}`", tname);
            self.report_immutable_error(
                report,
                "E0384",
                target,
                tname,
                span,
                msg,
                "cannot assign twice to immutable variable",
            );
        }
        let conflict_bit = if self.shared_loans.contains(tbit) || self.mutable_loans.contains(tbit) {
            Some(tbit)
        } else {
            self.any_field_loaned(target, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let msg = format!("Cannot assign to `{}` because it is borrowed", tname);
            self.report_loan_conflict(
                table,
                report,
                "E0506",
                cbit,
                span,
                msg,
                "conflicting assignment occurs here",
            );
        }
    }

    pub(super) fn clear_var_moved_on_assign(&mut self, target: SymbolId) {
        let tbit = self.ensure_var_bit(target);
        self.moved_vars.remove(tbit);
        self.move_origins.remove(&tbit);
        if let Some(mask) = self.base_field_masks.get(&target) {
            let mut bits = Vec::new();
            for (w_idx, &w) in mask.words.iter().enumerate() {
                let mut rem = w;
                while rem != 0 {
                    let tz = rem.trailing_zeros();
                    bits.push((w_idx as u32) * 64 + tz);
                    rem &= rem - 1;
                }
            }
            for fbit in bits {
                self.moved_vars.remove(fbit);
                self.move_origins.remove(&fbit);
            }
        }
        self.nested_moved_paths.retain(|(b, _), _| *b != target);
    }

    pub(super) fn check_field_assign(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_struct_field(table, base, field, span, report);
        let bbit = self.ensure_var_bit(base);
        if !self.check_not_moved_whole(table, base, span, "field assigned here after move", report) {
            return;
        }
        let fbit = self.field_bit(base, field);
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(field);
        if self.ref_kinds.get(&base) == Some(&BorrowKind::Shared) {
            let msg = format!("Cannot mutate `{}.{}` behind `&` shared reference", bname, fname);
            self.report_immutable_error(
                report,
                "E0594",
                base,
                bname,
                span,
                msg,
                "cannot mutate field behind shared reference",
            );
        } else if !self.is_binding_mutably_accessible(base, bbit) {
            let msg = format!("Cannot mutate `{}.{}` on immutable `{}`", bname, fname, bname);
            self.report_immutable_error(
                report,
                "E0384",
                base,
                bname,
                span,
                msg,
                "cannot mutate field on immutable struct",
            );
        }
        let conflict = if self.shared_loans.contains(fbit) || self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.shared_loans.contains(bbit) || self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = conflict {
            let msg = format!("Cannot assign to `{}.{}` while borrowed", bname, fname);
            self.report_loan_conflict(
                table,
                report,
                "E0506",
                cbit,
                span,
                msg,
                "conflicting field mutation occurs here",
            );
        }
    }

    pub(super) fn clear_field_moved_on_assign(&mut self, base: SymbolId, field: SymbolId) {
        let fbit = self.field_bit(base, field);
        self.moved_vars.remove(fbit);
        self.move_origins.remove(&fbit);
        self.nested_moved_paths
            .retain(|(b, path), _| !(*b == base && path.first() == Some(&field)));
    }

    pub(super) fn check_path_field_assign(
        &mut self,
        table: &AstTable,
        target_expr: ExprId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some((base, fields)) = super::type_info::extract_field_path_shared(table, target_expr)
        else {
            self.check_indexed_lvalue_assign(table, target_expr, span, report);
            return;
        };
        let Some(&first_field) = fields.first() else {
            return;
        };
        let mut cur_ty = self.lookup_var_type(base);
        for &fld in &fields {
            if let Some(ty) = cur_ty {
                self.verify_type_has_field(table, ty, Some(base), fld, span, report);
                cur_ty = match ty.classify() {
                    TypeKind::Struct(sidx) => table
                        .structs
                        .get(sidx)
                        .and_then(|sd| sd.fields.iter().find(|f| f.name == fld))
                        .map(|f| f.ty),
                    _ => None,
                };
            }
        }
        let bbit = self.ensure_var_bit(base);
        if !self.check_not_moved_whole(table, base, span, "field assigned here after move", report) {
            return;
        }
        let fbit = self.field_bit(base, first_field);
        if fields.len() >= 2 && self.moved_vars.contains(fbit) {
            let msp = self.move_origins.get(&fbit).copied();
            self.emit_e0382_moved_at(
                table,
                base,
                msp,
                span,
                true,
                "nested field assigned here after parent field move",
                report,
            );
            return;
        }
        if let Some(msp) = self.nested_moved_paths.iter().find_map(|((b, path), &sp)| {
            if *b == base && fields.len() > path.len() && fields.starts_with(path) {
                Some(sp)
            } else {
                None
            }
        }) {
            self.emit_e0382_moved_at(
                table,
                base,
                Some(msp),
                span,
                true,
                "nested field assigned here after ancestor move",
                report,
            );
            return;
        }
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(first_field);
        match self.prefix_field_ref_kind(table, base, &fields) {
            Some(BorrowKind::Shared) => {
                let msg = format!("Cannot mutate `{}.{}` behind `&` shared reference", bname, fname);
                self.report_immutable_error(
                    report,
                    "E0594",
                    base,
                    bname,
                    span,
                    msg,
                    "cannot mutate field behind shared reference",
                );
            }
            Some(BorrowKind::Mutable) => {}
            None => {
                if !self.is_binding_mutably_accessible(base, bbit) {
                    let msg = format!("Cannot mutate `{}.{}` on immutable `{}`", bname, fname, bname);
                    self.report_immutable_error(
                        report,
                        "E0384",
                        base,
                        bname,
                        span,
                        msg,
                        "cannot mutate field on immutable struct",
                    );
                }
            }
        }
        let conflict = if self.shared_loans.contains(fbit) || self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.shared_loans.contains(bbit) || self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = conflict {
            let msg = format!("Cannot assign to `{}.{}` while borrowed", bname, fname);
            self.report_loan_conflict(
                table,
                report,
                "E0506",
                cbit,
                span,
                msg,
                "conflicting nested field mutation occurs here",
            );
        }
    }

    fn check_indexed_lvalue_assign(
        &mut self,
        table: &AstTable,
        target_expr: ExprId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let mut segs: Vec<(bool, SymbolId)> = Vec::new();
        let mut cur = target_expr;
        let mut root_sym = SymbolId::NONE;
        for _ in 0..16 {
            let Some((view, _)) = table.pod.expr_node(cur) else {
                return;
            };
            match view {
                ExprView::FieldAccess { base, field } => {
                    segs.push((false, field));
                    cur = base;
                }
                ExprView::SliceIndex { base, .. } => {
                    segs.push((true, SymbolId::NONE));
                    cur = base;
                }
                ExprView::ArrayIndex { base, .. } => {
                    segs.push((true, SymbolId::NONE));
                    root_sym = base;
                    break;
                }
                ExprView::Deref(base) => {
                    cur = base;
                }
                ExprView::Var(sym) => {
                    root_sym = sym;
                    break;
                }
                _ => return,
            }
        }
        if root_sym == SymbolId::NONE || segs.is_empty() {
            return;
        }
        segs.reverse();

        let mut cur_ty = self.lookup_var_type(root_sym);
        for &(is_idx, fld) in &segs {
            if let Some(ty) = cur_ty {
                if is_idx {
                    cur_ty = match ty.classify() {
                        TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                        TypeKind::ArrayI32(_) => Some(TypeId::I32),
                        _ => None,
                    };
                } else {
                    self.verify_type_has_field(table, ty, Some(root_sym), fld, span, report);
                    cur_ty = match ty.classify() {
                        TypeKind::Struct(sidx) => table
                            .structs
                            .get(sidx)
                            .and_then(|sd| sd.fields.iter().find(|f| f.name == fld))
                            .map(|f| f.ty),
                        _ => None,
                    };
                }
            }
        }

        let bbit = self.ensure_var_bit(root_sym);
        let bname = table.symbols.resolve(root_sym);
        if !segs[0].0 {
            let first_field = segs[0].1;
            if !self.check_not_moved_whole(
                table,
                root_sym,
                span,
                "indexed field assigned here after move",
                report,
            ) {
                return;
            }
            let fbit = self.field_bit(root_sym, first_field);
            let fname = table.symbols.resolve(first_field);
            if self.moved_vars.contains(fbit) {
                let msp = self.move_origins.get(&fbit).copied();
                self.emit_e0382_moved_at(
                    table,
                    root_sym,
                    msp,
                    span,
                    true,
                    "indexed field assigned here after parent field move",
                    report,
                );
                return;
            }
            if self.ref_kinds.get(&root_sym) == Some(&BorrowKind::Shared) {
                let msg = format!(
                    "Cannot mutate `{}.{}` behind `&` shared reference",
                    bname, fname
                );
                self.report_immutable_error(
                    report,
                    "E0594",
                    root_sym,
                    bname,
                    span,
                    msg,
                    "cannot mutate field behind shared reference",
                );
            } else if !self.is_binding_mutably_accessible(root_sym, bbit) {
                let msg = format!(
                    "Cannot mutate `{}.{}` on immutable `{}`",
                    bname, fname, bname
                );
                self.report_immutable_error(
                    report,
                    "E0384",
                    root_sym,
                    bname,
                    span,
                    msg,
                    "cannot mutate field on immutable struct",
                );
            }
            let conflict = if self.shared_loans.contains(fbit) || self.mutable_loans.contains(fbit)
            {
                Some(fbit)
            } else if self.shared_loans.contains(bbit) || self.mutable_loans.contains(bbit) {
                Some(bbit)
            } else {
                None
            };
            if let Some(cbit) = conflict {
                let msg = format!("Cannot assign to `{}.{}` while borrowed", bname, fname);
                self.report_loan_conflict(
                    table,
                    report,
                    "E0506",
                    cbit,
                    span,
                    msg,
                    "conflicting indexed field mutation occurs here",
                );
            }
        } else {
            if !self.check_not_moved(
                table,
                root_sym,
                span,
                "indexed element field assigned here after move",
                report,
            ) {
                return;
            }
            if self.ref_kinds.get(&root_sym) == Some(&BorrowKind::Shared) {
                let msg = format!("Cannot mutate `{}[..]` behind `&` shared reference", bname);
                self.report_immutable_error(
                    report,
                    "E0594",
                    root_sym,
                    bname,
                    span,
                    msg,
                    "cannot mutate element behind shared reference",
                );
            } else if !self.is_binding_mutably_accessible(root_sym, bbit) {
                let msg = format!("Cannot mutate `{}[..]` on immutable `{}`", bname, bname);
                self.report_immutable_error(
                    report,
                    "E0384",
                    root_sym,
                    bname,
                    span,
                    msg,
                    "cannot mutate element of immutable container",
                );
            }
            let conflict = if self.shared_loans.contains(bbit) || self.mutable_loans.contains(bbit)
            {
                Some(bbit)
            } else {
                self.any_field_loaned(root_sym, true, true)
            };
            if let Some(cbit) = conflict {
                let msg = format!("Cannot mutate `{}[..]` while borrowed", bname);
                self.report_loan_conflict(
                    table,
                    report,
                    "E0506",
                    cbit,
                    span,
                    msg,
                    "conflicting indexed element mutation occurs here",
                );
            }
        }
    }

    pub(super) fn clear_path_field_moved(&mut self, table: &AstTable, target_expr: ExprId) {
        let Some((base, fields)) = super::type_info::extract_field_path_shared(table, target_expr)
        else {
            return;
        };
        let Some(&first_field) = fields.first() else {
            return;
        };
        if fields.len() == 1 {
            let fbit = self.field_bit(base, first_field);
            self.moved_vars.remove(fbit);
            self.move_origins.remove(&fbit);
        }
        self.nested_moved_paths
            .retain(|(b, path), _| !(*b == base && path.starts_with(&fields)));
    }

    pub(super) fn check_index_assign(
        &self,
        table: &AstTable,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        if !self.check_not_moved(table, base, span, "index assigned here after move", report) {
            return;
        }
        let bbit = self.lookup_var_bit(base);
        let bname = table.symbols.resolve(base);
        let is_mut = bbit
            .map(|b| self.is_binding_mutably_accessible(base, b))
            .unwrap_or(false);
        if !is_mut {
            let msg = format!("Cannot index-assign immutable array `{}`", bname);
            self.report_immutable_error(
                report,
                "E0384",
                base,
                bname,
                span,
                msg,
                "cannot mutate element of immutable array",
            );
        }
        if let Some(b) = bbit {
            if self.shared_loans.contains(b) || self.mutable_loans.contains(b) {
                let msg = format!("Cannot mutate `{}[..]` while borrowed", bname);
                self.report_loan_conflict(
                    table,
                    report,
                    "E0506",
                    b,
                    span,
                    msg,
                    "conflicting element write occurs here",
                );
            }
        }
    }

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

    pub(super) fn acquire_var_loan(
        &mut self,
        table: &AstTable,
        kind: BorrowKind,
        target: SymbolId,
        holder: Option<SymbolId>,
        span: Span,
        report: &mut SemaReport,
    ) {
        report.total_loans += 1;
        let tbit = self.ensure_var_bit(target);
        let tname = table.symbols.resolve(target);
        let _ = self.check_not_moved(table, target, span, "borrowed here after move", report);
        match kind {
            BorrowKind::Shared => {
                let conflict = if self.mutable_loans.contains(tbit) {
                    Some(tbit)
                } else {
                    self.any_field_loaned(target, false, true)
                };
                if let Some(cbit) = conflict {
                    let msg = format!(
                        "Cannot borrow `{}` as immutable because it is also borrowed as mutable",
                        tname
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0502",
                        cbit,
                        span,
                        msg,
                        "immutable borrow conflicts with active mutable loan",
                    );
                }
                self.shared_loans.insert(tbit);
            }
            BorrowKind::Mutable => {
                if !self.is_binding_mutably_accessible(target, tbit) {
                    let msg = format!("Cannot borrow immutable `{}` as mutable", tname);
                    self.report_immutable_error(
                        report,
                        "E0596",
                        target,
                        tname,
                        span,
                        msg,
                        "cannot borrow immutable variable as mutable",
                    );
                }
                let mut_conflict = if self.mutable_loans.contains(tbit) {
                    Some(tbit)
                } else {
                    self.any_field_loaned(target, false, true)
                };
                if let Some(cbit) = mut_conflict {
                    let msg = format!("Cannot borrow `{}` as mutable more than once at a time", tname);
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0499",
                        cbit,
                        span,
                        msg,
                        "second mutable borrow occurs here",
                    );
                }
                let shr_conflict = if self.shared_loans.contains(tbit) {
                    Some(tbit)
                } else {
                    self.any_field_loaned(target, true, false)
                };
                if let Some(cbit) = shr_conflict {
                    let msg = format!(
                        "Cannot borrow `{}` as mutable because it is also borrowed as immutable",
                        tname
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0502",
                        cbit,
                        span,
                        msg,
                        "mutable borrow conflicts with active shared loan",
                    );
                }
                self.mutable_loans.insert(tbit);
            }
        }
        self.record_loan_holder(tbit, kind, holder, span);
    }

    pub(super) fn acquire_field_loan(
        &mut self,
        table: &AstTable,
        kind: BorrowKind,
        base: SymbolId,
        field: SymbolId,
        holder: Option<SymbolId>,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_struct_field(table, base, field, span, report);
        report.total_loans += 1;
        report.split_field_loans += 1;
        let bbit = self.ensure_var_bit(base);
        let _ =
            self.check_not_moved_whole(table, base, span, "field borrowed here after move", report);
        let fbit = self.field_bit(base, field);
        if self.moved_vars.contains(fbit) {
            let msp = self.move_origins.get(&fbit).copied();
            self.emit_e0382_moved_at(
                table,
                base,
                msp,
                span,
                true,
                "moved field borrowed here",
                report,
            );
        } else if let Some(msp) = self.nested_child_moved(base, &[field]) {
            self.emit_e0382_moved_at(
                table,
                base,
                Some(msp),
                span,
                true,
                "partially moved field borrowed here",
                report,
            );
        }
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(field);

        match kind {
            BorrowKind::Shared => {
                let conflict = if self.mutable_loans.contains(fbit) {
                    Some(fbit)
                } else if self.mutable_loans.contains(bbit) {
                    Some(bbit)
                } else {
                    None
                };
                if let Some(cbit) = conflict {
                    let msg = format!(
                        "Cannot borrow `{}.{}` as immutable while mutably borrowed",
                        bname, fname
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0502",
                        cbit,
                        span,
                        msg,
                        "shared field borrow conflicts with active mutable loan",
                    );
                }
                self.shared_loans.insert(fbit);
            }
            BorrowKind::Mutable => {
                if !self.is_binding_mutably_accessible(base, bbit) {
                    let msg = format!(
                        "Cannot borrow `{}.{}` as mutable on immutable `{}`",
                        bname, fname, bname
                    );
                    self.report_immutable_error(
                        report,
                        "E0596",
                        base,
                        bname,
                        span,
                        msg,
                        "cannot mutably borrow field of immutable struct",
                    );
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
                        "Cannot borrow `{}.{}` as mutable more than once at a time",
                        bname, fname
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0499",
                        cbit,
                        span,
                        msg,
                        "second mutable borrow of same field occurs here",
                    );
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
                        "Cannot borrow `{}.{}` as mutable while immutably borrowed",
                        bname, fname
                    );
                    self.report_loan_conflict(
                        table,
                        report,
                        "E0502",
                        cbit,
                        span,
                        msg,
                        "mutable field borrow conflicts with active shared loan",
                    );
                }
                self.mutable_loans.insert(fbit);
            }
        }
        self.record_loan_holder(fbit, kind, holder, span);
    }

    pub(super) fn acquire_scoped_iter_loan(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) -> u32 {
        let tbit = self.ensure_var_bit(target);
        let tname = table.symbols.resolve(target);
        let conflict = if self.mutable_loans.contains(tbit) {
            Some(tbit)
        } else {
            self.any_field_loaned(target, false, true)
        };
        if let Some(cbit) = conflict {
            let msg = format!(
                "Cannot borrow `{}` as immutable for iteration while mutably borrowed",
                tname
            );
            self.report_loan_conflict(
                table,
                report,
                "E0502",
                cbit,
                span,
                msg,
                "iterator borrow conflicts with active mutable loan",
            );
        }
        self.shared_loans.insert(tbit);
        self.loan_origins.entry(tbit).or_insert(ActiveLoanOrigin {
            loan_span: span,
            holder: None,
            kind: BorrowKind::Shared,
        });
        *self.scoped_shared_loan_counts.entry(tbit).or_insert(0) += 1;
        tbit
    }
}
