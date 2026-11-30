//! # DP3 `sema::borrow` — Causal Polonius NLL Split-Borrow and Ownership Engine
//!
//! Boundary invariant: strictly downward-only on `super::{diagnostic, view_mask}` and `crate::core`.
//! Encapsulates dynamic `DynBitSet` loan/move bitmaps, causal loan origins, NLL release points,
//! Copy vs. `has_drop` move enforcement, and lexical scope tracking.

use super::diagnostic::{suggest_closest, CodeFix, DiagnosticLabel, SemaReport};
use super::pattern::check_match_exhaustiveness;
use super::view_mask::MethodViewSummary;
use crate::core::pod_ast::{AstTable, MatchArm};
use crate::core::{BorrowKind, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct DynBitSet {
    words: Vec<u64>,
}

impl DynBitSet {
    #[inline]
    fn new() -> Self {
        Self { words: Vec::new() }
    }

    #[inline]
    fn insert(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i >= self.words.len() {
            self.words.resize(i + 1, 0);
        }
        self.words[i] |= 1u64 << (bit & 63);
    }

    #[inline]
    fn remove(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i < self.words.len() {
            self.words[i] &= !(1u64 << (bit & 63));
        }
    }

    #[inline]
    fn contains(&self, bit: u32) -> bool {
        let i = (bit as usize) >> 6;
        i < self.words.len() && (self.words[i] & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    fn first_intersecting_bit(&self, other: &Self) -> Option<u32> {
        let n = self.words.len().min(other.words.len());
        for w in 0..n {
            let common = self.words[w] & other.words[w];
            if common != 0 {
                return Some((w as u32) * 64 + common.trailing_zeros());
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
struct ActiveLoanOrigin {
    loan_span: Span,
    holder: Option<SymbolId>,
    kind: BorrowKind,
}

/// Returns `true` when struct `struct_idx` must be treated as non-Copy (explicitly non-Copy or `has_drop`).
pub(super) fn is_struct_non_copy(table: &AstTable, struct_idx: usize) -> bool {
    if table.struct_has_drop.get(struct_idx).copied().unwrap_or(false) {
        return true;
    }
    if let Some(sdef) = table.structs.get(struct_idx) {
        if !sdef.is_copy {
            return true;
        }
        return table.trait_impls.iter().any(|imp| {
            imp.struct_name == sdef.name && table.symbols.resolve(imp.trait_name) == "Drop"
        });
    }
    false
}

/// Returns `true` when `ty` exhibits Copy semantics (scalars, Copy structs, and enums with Copy payloads).
pub(super) fn is_type_copy(table: &AstTable, ty: TypeId) -> bool {
    is_type_copy_depth(table, ty, 0)
}

fn is_type_copy_depth(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    if ty.is_integer()
        || matches!(
            ty,
            TypeId::BOOL
                | TypeId::UNIT
                | TypeId::STR
                | TypeId::BYTES
                | TypeId::REF_I32
                | TypeId::UNKNOWN
                | TypeId::GENERIC_T
        )
    {
        return true;
    }
    match ty.classify() {
        TypeKind::ArrayI32(_) => true,
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|edef| {
                edef.variants.iter().all(|v| {
                    v.payload_types
                        .iter()
                        .all(|&pty| is_type_copy_depth(table, pty, depth + 1))
                })
            })
            .unwrap_or(true),
        TypeKind::Struct(sidx) => !is_struct_non_copy(table, sidx),
        TypeKind::Primitive(_) => ty != TypeId::STRING && ty != TypeId::MUT_REF_I32,
        TypeKind::Vec(_) | TypeKind::Map(_, _) => false,
    }
}

/// Cohesive per-function Polonius NLL ownership, split-field borrow, causal tracking, and scope analyzer.
pub(super) struct BorrowChecker {
    mutable_vars: DynBitSet,
    shared_loans: DynBitSet,
    mutable_loans: DynBitSet,
    moved_vars: DynBitSet,
    declared_vars: HashSet<SymbolId>,
    param_vars: HashSet<SymbolId>,
    decl_spans: HashMap<SymbolId, Span>,
    move_origins: HashMap<u32, Span>,
    loan_origins: HashMap<u32, ActiveLoanOrigin>,
    ref_kinds: HashMap<SymbolId, BorrowKind>,
    holder_loans: HashMap<SymbolId, (u32, BorrowKind)>,
    stmt_temp_loans: Vec<(u32, BorrowKind)>,
    last_use_stmt: HashMap<SymbolId, usize>,
    var_bits: HashMap<SymbolId, u32>,
    field_bits: HashMap<(SymbolId, SymbolId), u32>,
    base_field_masks: HashMap<SymbolId, DynBitSet>,
    var_enums: HashMap<SymbolId, usize>,
    var_structs: HashMap<SymbolId, usize>,
    var_types: HashMap<SymbolId, TypeId>,
    scope_stack: Vec<Vec<SymbolId>>,
    next_loan_bit: u32,
}

impl BorrowChecker {
    pub(super) fn new() -> Self {
        Self {
            mutable_vars: DynBitSet::new(),
            shared_loans: DynBitSet::new(),
            mutable_loans: DynBitSet::new(),
            moved_vars: DynBitSet::new(),
            declared_vars: HashSet::new(),
            param_vars: HashSet::new(),
            decl_spans: HashMap::new(),
            move_origins: HashMap::new(),
            loan_origins: HashMap::new(),
            ref_kinds: HashMap::new(),
            holder_loans: HashMap::new(),
            stmt_temp_loans: Vec::new(),
            last_use_stmt: HashMap::new(),
            var_bits: HashMap::new(),
            field_bits: HashMap::new(),
            base_field_masks: HashMap::new(),
            var_enums: HashMap::new(),
            var_structs: HashMap::new(),
            var_types: HashMap::new(),
            scope_stack: Vec::new(),
            next_loan_bit: 0,
        }
    }

    #[inline]
    fn ensure_var_bit(&mut self, sym: SymbolId) -> u32 {
        if let Some(&b) = self.var_bits.get(&sym) {
            return b;
        }
        let bit = self.next_loan_bit;
        self.next_loan_bit += 1;
        self.var_bits.insert(sym, bit);
        bit
    }

    #[inline]
    fn lookup_var_bit(&self, sym: SymbolId) -> Option<u32> {
        self.var_bits.get(&sym).copied()
    }

    #[inline]
    pub(super) fn check_match(
        &self,
        table: &AstTable,
        scrutinee: crate::core::ExprId,
        arms: &[MatchArm],
        span: Span,
        report: &mut SemaReport,
    ) {
        check_match_exhaustiveness(table, &self.var_enums, scrutinee, arms, span, report);
    }

    pub(super) fn enter_scope(&mut self) {
        self.scope_stack.push(Vec::new());
    }

    pub(super) fn exit_scope(&mut self) {
        if let Some(vars) = self.scope_stack.pop() {
            for sym in vars {
                self.declared_vars.remove(&sym);
                self.var_structs.remove(&sym);
                self.var_enums.remove(&sym);
                self.var_types.remove(&sym);
                if let Some((bit, kind)) = self.holder_loans.remove(&sym) {
                    match kind {
                        BorrowKind::Shared => self.shared_loans.remove(bit),
                        BorrowKind::Mutable => self.mutable_loans.remove(bit),
                    }
                    self.loan_origins.remove(&bit);
                }
            }
        }
    }

    fn track_in_current_scope(&mut self, sym: SymbolId, newly_declared: bool) {
        if newly_declared {
            if let Some(frame) = self.scope_stack.last_mut() {
                frame.push(sym);
            }
        }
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

    pub(super) fn var_is_non_copy(&self, table: &AstTable, sym: SymbolId) -> bool {
        if self.ref_kinds.contains_key(&sym) {
            return false;
        }
        if self.var_is_non_copy_struct(table, sym) {
            return true;
        }
        if self.param_vars.contains(&sym) {
            return false;
        }
        if let Some(&ty) = self.var_types.get(&sym) {
            return !is_type_copy(table, ty);
        }
        false
    }

    pub(super) fn is_ref_var(&self, sym: SymbolId) -> bool {
        self.ref_kinds.contains_key(&sym)
    }

    pub(super) fn is_param_or_ref(&self, sym: SymbolId) -> bool {
        self.ref_kinds.contains_key(&sym) || self.param_vars.contains(&sym)
    }

    fn field_bit(&mut self, base: SymbolId, field: SymbolId) -> u32 {
        if let Some(&b) = self.field_bits.get(&(base, field)) {
            return b;
        }
        let bit = self.next_loan_bit;
        self.next_loan_bit += 1;
        self.field_bits.insert((base, field), bit);
        self.base_field_masks.entry(base).or_default().insert(bit);
        bit
    }

    fn any_field_loaned(&self, base: SymbolId, shared: bool, mutable: bool) -> Option<u32> {
        let mask = self.base_field_masks.get(&base)?;
        if mutable {
            if let Some(bit) = self.mutable_loans.first_intersecting_bit(mask) {
                return Some(bit);
            }
        }
        if shared {
            if let Some(bit) = self.shared_loans.first_intersecting_bit(mask) {
                return Some(bit);
            }
        }
        None
    }

    pub(super) fn push_pattern_bindings(&mut self, arm: &MatchArm) -> Vec<SymbolId> {
        let mut newly_bound = Vec::new();
        for i in 0..arm.binding_count as usize {
            let bsym = arm.bindings[i];
            if bsym != SymbolId::NONE && self.declared_vars.insert(bsym) {
                newly_bound.push(bsym);
            }
        }
        newly_bound
    }

    pub(super) fn pop_pattern_bindings(&mut self, bindings: Vec<SymbolId>) {
        for bsym in bindings {
            self.declared_vars.remove(&bsym);
        }
    }

    fn build_loan_causal_chain(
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
                            message: format!("[3] borrow held by `{}` stays live until its last NLL use here", hname),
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

    fn build_immutable_causal_hint(
        &self,
        sym: SymbolId,
        name: &str,
        conflict_span: Span,
        action: &str,
    ) -> (Vec<DiagnosticLabel>, Option<String>) {
        let mut labels = Vec::new();
        if let Some(&dsp) = self.decl_spans.get(&sym) {
            labels.push(DiagnosticLabel { span: dsp, message: format!("[1] `{}` declared as immutable binding here", name) });
            labels.push(DiagnosticLabel { span: conflict_span, message: format!("[2] {}", action) });
        }
        (labels, Some(format!("declare `{}` as mutable: `let mut {} = ...;`", name, name)))
    }

    fn report_loan_conflict(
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

    fn report_immutable_error(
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

    #[inline]
    pub(super) fn record_use(&mut self, sym: SymbolId, stmt_idx: usize, loop_anchor: Option<usize>) {
        let eff = loop_anchor.map(|l| l.max(stmt_idx)).unwrap_or(stmt_idx);
        self.last_use_stmt
            .entry(sym)
            .and_modify(|prev| if eff > *prev { *prev = eff })
            .or_insert(eff);
    }

    pub(super) fn register_param(&mut self, sym: SymbolId, ty: TypeId, mutable: bool, span: Span) {
        self.declared_vars.insert(sym);
        self.param_vars.insert(sym);
        self.decl_spans.insert(sym, span);
        self.var_types.insert(sym, ty);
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
            _ => {}
        }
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

        if self.moved_vars.contains(bbit) {
            report.push_simple("E0382", format!("Use of moved receiver `{}`", bname), span);
            return;
        }
        if summary.receiver_borrow == Some(BorrowKind::Mutable) && !self.mutable_vars.contains(bbit) {
            let msg = format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, mname);
            self.report_immutable_error(report, "E0596", base, bname, span, msg, "cannot invoke `&mut self` method on immutable receiver");
        }
        if self.mutable_loans.contains(bbit) || (summary.write_mask != 0 && self.shared_loans.contains(bbit)) {
            let msg = format!("Cannot invoke `{}` on `{}` while whole struct is borrowed", mname, bname);
            self.report_loan_conflict(table, report, "E0502", bbit, span, msg, "conflicting method receiver borrow");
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
                    let msg = format!("Cannot call `{}`: mutates `{}.{}` while already mutably borrowed", mname, bname, fname);
                    let desc = format!("method `{}` mutates `{}.{}` which is already mutably borrowed", mname, bname, fname);
                    self.report_loan_conflict(table, report, "E0499", fbit, span, msg, &desc);
                } else if writes && self.shared_loans.contains(fbit) {
                    had_conflict = true;
                    let msg = format!("Cannot call `{}`: mutates `{}.{}` while immutably borrowed", mname, bname, fname);
                    let desc = format!("method `{}` mutates `{}.{}` while immutably borrowed", mname, bname, fname);
                    self.report_loan_conflict(table, report, "E0502", fbit, span, msg, &desc);
                } else if reads && self.mutable_loans.contains(fbit) {
                    had_conflict = true;
                    let msg = format!("Cannot call `{}`: reads `{}.{}` while mutably borrowed", mname, bname, fname);
                    let desc = format!("method `{}` reads `{}.{}` while mutably borrowed", mname, bname, fname);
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
        if !self.mutable_vars.contains(bbit) {
            let msg = format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, method);
            self.report_immutable_error(report, "E0596", base, bname, span, msg, "cannot mutate immutable `Vec`");
        }
        if self.mutable_loans.contains(bbit) {
            let msg = format!("Cannot borrow `{}` as mutable more than once at a time (`{}`)", bname, method);
            let desc = format!("`{}` mutates/reallocates `{}` while already mutably borrowed", method, bname);
            self.report_loan_conflict(table, report, "E0499", bbit, span, msg, &desc);
        } else if self.shared_loans.contains(bbit) {
            let msg = format!("Cannot borrow `{}` as mutable (`{}`) because it is also borrowed as immutable", bname, method);
            let desc = format!("`{}` may reallocate `{}` while an element reference is still live", method, bname);
            self.report_loan_conflict(table, report, "E0502", bbit, span, msg, &desc);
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
        self.track_in_current_scope(name, newly_declared);
        self.decl_spans.insert(name, span);
        self.var_types.insert(name, ty);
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

    fn verify_struct_field(
        &self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let Some(&sidx) = self.var_structs.get(&base) else { return };
        let Some(sdef) = table.structs.get(sidx) else { return };
        if sdef.fields.iter().any(|f| f.name == field) {
            return;
        }
        let sname = table.symbols.resolve(sdef.name);
        let fname = table.symbols.resolve(field);
        let candidates: Vec<&str> = sdef.fields.iter().map(|f| table.symbols.resolve(f.name)).collect();
        let suggested = suggest_closest(fname, candidates.iter().copied());
        let help = suggested.map(|sug| format!("did you mean `{}.{}`?", table.symbols.resolve(base), sug));
        let f_start = span.end.saturating_sub(fname.len() as u32);
        let fix = suggested.map(|sug| CodeFix {
            title: format!("Replace field with `{}`", sug),
            span: Span::new(f_start, span.end),
            replacement: sug.to_string(),
        });
        report.push_rich("E0609", format!("No field `{}` on struct `{}`", fname, sname), span, Vec::new(), help, fix);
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
            self.report_loan_conflict(table, report, "E0505", cbit, span, msg, "move out of borrowed value occurs here");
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
        let sbit = self.ensure_var_bit(source);
        let sname = table.symbols.resolve(source);
        if self.moved_vars.contains(sbit) {
            let mut labels = Vec::new();
            if let Some(&msp) = self.move_origins.get(&sbit) {
                labels.push(DiagnosticLabel { span: msp, message: format!("[1] value `{}` previously moved here", sname) });
                labels.push(DiagnosticLabel { span, message: "[2] value used here after move".into() });
            }
            report.push_rich(
                "E0382",
                format!("Use of moved value `{}`", sname),
                span,
                labels,
                Some(format!("consider borrowing `&{}` instead of transferring ownership with `move`", sname)),
                None,
            );
        }
        let conflict_bit = if self.shared_loans.contains(sbit) || self.mutable_loans.contains(sbit) {
            Some(sbit)
        } else {
            self.any_field_loaned(source, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let msg = format!("Cannot move out of `{}` while borrowed", sname);
            self.report_loan_conflict(table, report, "E0505", cbit, span, msg, "move out of borrowed value occurs here");
        }
        self.moved_vars.insert(sbit);
        self.move_origins.insert(sbit, span);
        let newly_declared = self.declared_vars.insert(dest);
        self.track_in_current_scope(dest, newly_declared);
        self.decl_spans.insert(dest, span);
        let dbit = self.ensure_var_bit(dest);
        self.moved_vars.remove(dbit);
        if let Some(&sidx) = self.var_structs.get(&source) {
            self.var_structs.insert(dest, sidx);
        }
        if let Some(&eidx) = self.var_enums.get(&source) {
            self.var_enums.insert(dest, eidx);
        }
        if let Some(&ty) = self.var_types.get(&source) {
            self.var_types.insert(dest, ty);
        }
    }

    pub(super) fn check_var_assign(&mut self, table: &AstTable, target: SymbolId, span: Span, report: &mut SemaReport) {
        let tbit = self.ensure_var_bit(target);
        let tname = table.symbols.resolve(target);
        if !self.mutable_vars.contains(tbit) {
            let msg = format!("Cannot assign twice to immutable variable `{}`", tname);
            self.report_immutable_error(report, "E0384", target, tname, span, msg, "cannot assign twice to immutable variable");
        }
        let conflict_bit = if self.shared_loans.contains(tbit) || self.mutable_loans.contains(tbit) {
            Some(tbit)
        } else {
            self.any_field_loaned(target, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let msg = format!("Cannot assign to `{}` because it is borrowed", tname);
            self.report_loan_conflict(table, report, "E0506", cbit, span, msg, "conflicting assignment occurs here");
        }
        self.moved_vars.remove(tbit);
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
        let fbit = self.field_bit(base, field);
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(field);
        if !self.mutable_vars.contains(bbit) {
            let msg = format!("Cannot mutate `{}.{}` on immutable `{}`", bname, fname, bname);
            self.report_immutable_error(report, "E0384", base, bname, span, msg, "cannot mutate field on immutable struct");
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
            self.report_loan_conflict(table, report, "E0506", cbit, span, msg, "conflicting field mutation occurs here");
        }
    }

    pub(super) fn check_index_assign(&self, table: &AstTable, base: SymbolId, span: Span, report: &mut SemaReport) {
        let bbit = self.lookup_var_bit(base);
        let bname = table.symbols.resolve(base);
        let is_mut = bbit.map(|b| self.mutable_vars.contains(b)).unwrap_or(false);
        if !is_mut {
            let msg = format!("Cannot index-assign immutable array `{}`", bname);
            self.report_immutable_error(report, "E0384", base, bname, span, msg, "cannot mutate element of immutable array");
        }
        if let Some(b) = bbit {
            if self.shared_loans.contains(b) || self.mutable_loans.contains(b) {
                let msg = format!("Cannot mutate `{}[..]` while borrowed", bname);
                self.report_loan_conflict(table, report, "E0506", b, span, msg, "conflicting element write occurs here");
            }
        }
    }

    pub(super) fn check_deref_assign(&self, table: &AstTable, target: SymbolId, span: Span, report: &mut SemaReport) {
        if self.ref_kinds.get(&target) == Some(&BorrowKind::Shared) {
            let tname = table.symbols.resolve(target);
            let mut labels = Vec::new();
            if let Some(&dsp) = self.decl_spans.get(&target) {
                labels.push(DiagnosticLabel { span: dsp, message: format!("[1] `{}` holds a shared `&` reference", tname) });
                labels.push(DiagnosticLabel { span, message: "[2] mutation through `&` is forbidden".into() });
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

    pub(super) fn check_var_read(&self, table: &AstTable, sym: SymbolId, span: Span, report: &mut SemaReport) {
        let name = table.symbols.resolve(sym);
        if !self.declared_vars.contains(&sym) {
            let candidates: Vec<&str> = self.declared_vars.iter().map(|&s| table.symbols.resolve(s)).collect();
            let suggested = suggest_closest(name, candidates.iter().copied());
            let help = suggested.map(|sug| format!("did you mean local variable `{}`?", sug));
            let fix = suggested.map(|sug| CodeFix {
                title: format!("Replace with `{}`", sug),
                span,
                replacement: sug.to_string(),
            });
            report.push_rich("E0425", format!("Cannot find value `{}` in this scope", name), span, Vec::new(), help, fix);
            return;
        }
        let vbit = self.lookup_var_bit(sym);
        if let Some(bit) = vbit {
            if self.moved_vars.contains(bit) {
                let mut labels = Vec::new();
                if let Some(&msp) = self.move_origins.get(&bit) {
                    labels.push(DiagnosticLabel { span: msp, message: format!("[1] value `{}` moved here", name) });
                    labels.push(DiagnosticLabel { span, message: "[2] value read here after move".into() });
                }
                report.push_rich(
                    "E0382",
                    format!("Read of moved value `{}`", name),
                    span,
                    labels,
                    Some(format!("borrow `&{}` instead of moving if you still need `{}`", name, name)),
                    None,
                );
            }
        }
        let conflict = if let Some(bit) = vbit.filter(|&b| self.mutable_loans.contains(b)) {
            Some(bit)
        } else {
            self.any_field_loaned(sym, false, true)
        };
        if let Some(cbit) = conflict {
            let msg = format!("Cannot use `{}` while mutably borrowed", name);
            self.report_loan_conflict(table, report, "E0503", cbit, span, msg, "read of mutably borrowed value occurs here");
        }
    }

    pub(super) fn check_field_read(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_struct_field(table, base, field, span, report);
        let bbit = self.ensure_var_bit(base);
        let fbit = self.field_bit(base, field);
        let conflict = if self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = conflict {
            let msg = format!("Cannot read `{}.{}` while mutably borrowed", table.symbols.resolve(base), table.symbols.resolve(field));
            self.report_loan_conflict(table, report, "E0503", cbit, span, msg, "conflicting field read occurs here");
        }
    }

    pub(super) fn check_index_read(&self, table: &AstTable, base: SymbolId, span: Span, report: &mut SemaReport) {
        if let Some(bbit) = self.lookup_var_bit(base) {
            if self.mutable_loans.contains(bbit) {
                let msg = format!("Cannot index `{}` while mutably borrowed", table.symbols.resolve(base));
                self.report_loan_conflict(table, report, "E0503", bbit, span, msg, "conflicting array read occurs here");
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
        if self.moved_vars.contains(tbit) {
            report.push_simple("E0382", format!("Cannot borrow moved value `{}`", tname), span);
        }
        match kind {
            BorrowKind::Shared => {
                let conflict = if self.mutable_loans.contains(tbit) { Some(tbit) } else { self.any_field_loaned(target, false, true) };
                if let Some(cbit) = conflict {
                    let msg = format!("Cannot borrow `{}` as immutable because it is also borrowed as mutable", tname);
                    self.report_loan_conflict(table, report, "E0502", cbit, span, msg, "immutable borrow conflicts with active mutable loan");
                }
                self.shared_loans.insert(tbit);
            }
            BorrowKind::Mutable => {
                if !self.mutable_vars.contains(tbit) {
                    let msg = format!("Cannot borrow immutable `{}` as mutable", tname);
                    self.report_immutable_error(report, "E0596", target, tname, span, msg, "cannot borrow immutable variable as mutable");
                }
                let mut_conflict = if self.mutable_loans.contains(tbit) { Some(tbit) } else { self.any_field_loaned(target, false, true) };
                if let Some(cbit) = mut_conflict {
                    let msg = format!("Cannot borrow `{}` as mutable more than once at a time", tname);
                    self.report_loan_conflict(table, report, "E0499", cbit, span, msg, "second mutable borrow occurs here");
                }
                let shr_conflict = if self.shared_loans.contains(tbit) { Some(tbit) } else { self.any_field_loaned(target, true, false) };
                if let Some(cbit) = shr_conflict {
                    let msg = format!("Cannot borrow `{}` as mutable because it is also borrowed as immutable", tname);
                    self.report_loan_conflict(table, report, "E0502", cbit, span, msg, "mutable borrow conflicts with active shared loan");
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
        let fbit = self.field_bit(base, field);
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
                    let msg = format!("Cannot borrow `{}.{}` as immutable while mutably borrowed", bname, fname);
                    self.report_loan_conflict(table, report, "E0502", cbit, span, msg, "shared field borrow conflicts with active mutable loan");
                }
                self.shared_loans.insert(fbit);
            }
            BorrowKind::Mutable => {
                if !self.mutable_vars.contains(bbit) {
                    let msg = format!("Cannot borrow `{}.{}` as mutable on immutable `{}`", bname, fname, bname);
                    self.report_immutable_error(report, "E0596", base, bname, span, msg, "cannot mutably borrow field of immutable struct");
                }
                let mut_conflict = if self.mutable_loans.contains(fbit) {
                    Some(fbit)
                } else if self.mutable_loans.contains(bbit) {
                    Some(bbit)
                } else {
                    None
                };
                if let Some(cbit) = mut_conflict {
                    let msg = format!("Cannot borrow `{}.{}` as mutable more than once at a time", bname, fname);
                    self.report_loan_conflict(table, report, "E0499", cbit, span, msg, "second mutable borrow of same field occurs here");
                }
                let shr_conflict = if self.shared_loans.contains(fbit) {
                    Some(fbit)
                } else if self.shared_loans.contains(bbit) {
                    Some(bbit)
                } else {
                    None
                };
                if let Some(cbit) = shr_conflict {
                    let msg = format!("Cannot borrow `{}.{}` as mutable while immutably borrowed", bname, fname);
                    self.report_loan_conflict(table, report, "E0502", cbit, span, msg, "mutable field borrow conflicts with active shared loan");
                }
                self.mutable_loans.insert(fbit);
            }
        }
        self.record_loan_holder(fbit, kind, holder, span);
    }

    fn record_loan_holder(&mut self, bit: u32, kind: BorrowKind, holder: Option<SymbolId>, span: Span) {
        self.loan_origins.insert(bit, ActiveLoanOrigin { loan_span: span, holder, kind });
        if let Some(h) = holder {
            self.ref_kinds.insert(h, kind);
            self.holder_loans.insert(h, (bit, kind));
        } else {
            self.stmt_temp_loans.push((bit, kind));
        }
    }

    pub(super) fn release_expired_nll(&mut self, stmt_idx: usize) {
        for (tbit, tkind) in std::mem::take(&mut self.stmt_temp_loans) {
            let still_held = self.holder_loans.values().any(|&(b, k)| b == tbit && k == tkind);
            if !still_held {
                match tkind {
                    BorrowKind::Shared => self.shared_loans.remove(tbit),
                    BorrowKind::Mutable => self.mutable_loans.remove(tbit),
                }
                if !self.holder_loans.values().any(|&(b, _)| b == tbit) {
                    self.loan_origins.remove(&tbit);
                }
            }
        }
        let expired: Vec<SymbolId> = self
            .holder_loans
            .keys()
            .copied()
            .filter(|sym| self.last_use_stmt.get(sym).map(|&last| last <= stmt_idx).unwrap_or(true))
            .collect();
        for sym in expired {
            if let Some((bit, kind)) = self.holder_loans.remove(&sym) {
                match kind {
                    BorrowKind::Shared => self.shared_loans.remove(bit),
                    BorrowKind::Mutable => self.mutable_loans.remove(bit),
                }
                self.loan_origins.remove(&bit);
            }
        }
    }
}
