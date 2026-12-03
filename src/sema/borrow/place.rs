//! Move state tracking, lvalue assignment writability, and place read
//! verification for `rux::sema::borrow`.
//!
//! Boundary invariant: strictly downward-only on `super::{scope, path, env}`,
//! `super::super::{diagnostic, type_info}`, and `crate::core`.

use super::scope::BorrowChecker;
use super::super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::super::type_info::{describe_type, extract_field_path_shared, struct_has_drop_impl};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};

impl BorrowChecker {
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

    pub(super) fn check_not_moved(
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
        if let TypeKind::Union(uidx) = ty.classify() {
            let Some(udef) = table.cold.union_def(uidx) else {
                return;
            };
            if udef.fields.iter().any(|f| f.name == field) {
                return;
            }
            let uname = table.symbols.resolve(udef.name);
            report.push_simple(
                "E0609",
                format!("No field `{}` on union `{}`", fname, uname),
                span,
            );
            return;
        }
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

    pub(super) fn verify_struct_field(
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
        let Some((base, fields)) = extract_field_path_shared(table, target_expr)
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
                    TypeKind::Union(uidx) => table
                        .cold
                        .union_def(uidx)
                        .and_then(|ud| ud.fields.iter().find(|f| f.name == fld))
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
                        TypeKind::Union(uidx) => table
                            .cold
                            .union_def(uidx)
                            .and_then(|ud| ud.fields.iter().find(|f| f.name == fld))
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
        let Some((base, fields)) = extract_field_path_shared(table, target_expr)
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
}
