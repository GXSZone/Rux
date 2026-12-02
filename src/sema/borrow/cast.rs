//! # DP3 `sema::borrow_cast` — Loan Acquisition and Cast Borrow Checking Helpers
//!
//! Extracted from `borrow.rs` to keep modules concise and serve as the landing zone for M2-B `Cast` checks.

use super::scope::{ActiveLoanOrigin, BorrowChecker};
use super::super::diagnostic::SemaReport;
use crate::core::pod_ast::AstTable;
use crate::core::{BorrowKind, Span, SymbolId};

impl BorrowChecker {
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
