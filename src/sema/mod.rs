//! # DP3 `sema` — Causal Polonius NLL Split-Borrow, Typo Suggestion, and Exhaustive Pattern Engine
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax` and `mir`,
//! operating purely on immutable `&AstTable`).
//! `BorrowChecker` encapsulates `BitSet256` loan/move bitmaps, causal loan origins, NLL release
//! sites, struct/enum type tracking, and Damerau-Levenshtein fix-it synthesis.

pub mod diagnostic;
pub mod view_mask;

pub use diagnostic::{
    edit_distance, suggest_closest, CodeFix, DiagnosticLabel, DiagnosticRenderer, SemaDiagnostic,
};
pub use view_mask::populate_ast_view_masks;

use crate::core::pod_ast::{AstTable, EnumDef, ExprView, MatchArm, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};
use view_mask::{compute_method_view_masks, verify_trait_impls, MethodViewSummary};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct BitSet256 {
    words: [u64; 4],
}

impl BitSet256 {
    #[inline(always)]
    const fn new() -> Self {
        Self { words: [0; 4] }
    }

    #[inline(always)]
    fn insert(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i < 4 {
            self.words[i] |= 1u64 << (bit & 63);
        }
    }

    #[inline(always)]
    fn remove(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i < 4 {
            self.words[i] &= !(1u64 << (bit & 63));
        }
    }

    #[inline(always)]
    fn contains(&self, bit: u32) -> bool {
        let i = (bit as usize) >> 6;
        i < 4 && (self.words[i] & (1u64 << (bit & 63))) != 0
    }

    #[inline(always)]
    fn first_intersecting_bit(&self, other: &Self) -> Option<u32> {
        for w in 0..4 {
            let common = self.words[w] & other.words[w];
            if common != 0 {
                return Some((w as u32) * 64 + common.trailing_zeros());
            }
        }
        None
    }
}

#[derive(Debug, Default, Clone)]
pub struct SemaReport {
    pub checked_functions: usize,
    pub total_loans: usize,
    pub split_field_loans: usize,
    pub interproc_view_borrows: usize,
    pub diagnostics: Vec<SemaDiagnostic>,
}

impl SemaReport {
    pub fn is_ok(&self) -> bool {
        self.diagnostics.is_empty()
    }

    fn push_simple(&mut self, code: &'static str, message: String, span: Span) {
        self.diagnostics.push(SemaDiagnostic {
            code,
            message,
            span,
            labels: Vec::new(),
            help: None,
            fix: None,
        });
    }

    fn push_rich(
        &mut self,
        code: &'static str,
        message: String,
        span: Span,
        labels: Vec<DiagnosticLabel>,
        help: Option<String>,
        fix: Option<CodeFix>,
    ) {
        self.diagnostics.push(SemaDiagnostic {
            code,
            message,
            span,
            labels,
            help,
            fix,
        });
    }
}

#[derive(Clone, Copy)]
struct ActiveLoanOrigin {
    loan_span: Span,
    holder: Option<SymbolId>,
    kind: BorrowKind,
}

/// Cohesive per-function Polonius NLL ownership, split-field borrow, causal tracking, and enum/struct analyzer.
struct BorrowChecker {
    mutable_vars: BitSet256,
    shared_loans: BitSet256,
    mutable_loans: BitSet256,
    moved_vars: BitSet256,
    declared_vars: HashSet<SymbolId>,
    decl_spans: HashMap<SymbolId, Span>,
    move_origins: HashMap<u32, Span>,
    loan_origins: HashMap<u32, ActiveLoanOrigin>,
    ref_kinds: HashMap<SymbolId, BorrowKind>,
    holder_loans: HashMap<SymbolId, (u32, BorrowKind)>,
    stmt_temp_loans: Vec<(u32, BorrowKind)>,
    last_use_stmt: HashMap<SymbolId, usize>,
    field_bits: HashMap<(SymbolId, SymbolId), u32>,
    base_field_masks: HashMap<SymbolId, BitSet256>,
    var_enums: HashMap<SymbolId, usize>,
    var_structs: HashMap<SymbolId, usize>,
    next_field_bit: u32,
}

impl BorrowChecker {
    fn new() -> Self {
        Self {
            mutable_vars: BitSet256::new(),
            shared_loans: BitSet256::new(),
            mutable_loans: BitSet256::new(),
            moved_vars: BitSet256::new(),
            declared_vars: HashSet::new(),
            decl_spans: HashMap::new(),
            move_origins: HashMap::new(),
            loan_origins: HashMap::new(),
            ref_kinds: HashMap::new(),
            holder_loans: HashMap::new(),
            stmt_temp_loans: Vec::new(),
            last_use_stmt: HashMap::new(),
            field_bits: HashMap::new(),
            base_field_masks: HashMap::new(),
            var_enums: HashMap::new(),
            var_structs: HashMap::new(),
            next_field_bit: 128,
        }
    }

    #[inline(always)]
    fn var_bit(sym: SymbolId) -> u32 {
        sym.0 & 127
    }

    fn field_bit(&mut self, base: SymbolId, field: SymbolId) -> u32 {
        if let Some(&b) = self.field_bits.get(&(base, field)) {
            return b;
        }
        let bit = self.next_field_bit.min(255);
        self.next_field_bit = (self.next_field_bit + 1).min(255);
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

    fn push_pattern_bindings(&mut self, arm: &MatchArm) -> Vec<SymbolId> {
        let mut newly_bound = Vec::new();
        for i in 0..arm.binding_count as usize {
            let bsym = arm.bindings[i];
            if bsym != SymbolId::NONE && self.declared_vars.insert(bsym) {
                newly_bound.push(bsym);
            }
        }
        newly_bound
    }

    fn pop_pattern_bindings(&mut self, bindings: Vec<SymbolId>) {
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
                        labels.push(DiagnosticLabel {
                            span: rel_sp,
                            message: format!(
                                "[3] borrow held by `{}` stays live until its last NLL use here",
                                table.symbols.resolve(holder)
                            ),
                        });
                        help = Some(format!(
                            "Polonius NLL automatically releases `{}` right after that last use; move the conflicting statement past it",
                            table.symbols.resolve(holder)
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
            labels.push(DiagnosticLabel {
                span: dsp,
                message: format!("[1] `{}` declared as immutable binding here", name),
            });
            labels.push(DiagnosticLabel {
                span: conflict_span,
                message: format!("[2] {}", action),
            });
        }
        let help = Some(format!(
            "declare `{}` as mutable: `let mut {} = ...;`",
            name, name
        ));
        (labels, help)
    }

    #[inline]
    fn record_use(&mut self, sym: SymbolId, stmt_idx: usize, loop_anchor: Option<usize>) {
        let eff = loop_anchor.map(|l| l.max(stmt_idx)).unwrap_or(stmt_idx);
        self.last_use_stmt
            .entry(sym)
            .and_modify(|prev| {
                if eff > *prev {
                    *prev = eff;
                }
            })
            .or_insert(eff);
    }

    fn register_param(&mut self, sym: SymbolId, ty: TypeId, mutable: bool, span: Span) {
        self.declared_vars.insert(sym);
        self.decl_spans.insert(sym, span);
        if mutable {
            self.mutable_vars.insert(Self::var_bit(sym));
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

    fn check_method_view_call(
        &mut self,
        table: &AstTable,
        callee: SymbolId,
        base: SymbolId,
        summary: MethodViewSummary,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = Self::var_bit(base);
        let bname = table.symbols.resolve(base);
        let mname = table.symbols.resolve(callee);

        if self.moved_vars.contains(bbit) {
            report.push_simple("E0382", format!("Use of moved receiver `{}`", bname), span);
            return;
        }
        if summary.receiver_borrow == Some(BorrowKind::Mutable) && !self.mutable_vars.contains(bbit)
        {
            let (labels, help) = self.build_immutable_causal_hint(
                base,
                bname,
                span,
                "cannot invoke `&mut self` method on immutable receiver",
            );
            report.push_rich(
                "E0596",
                format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, mname),
                span,
                labels,
                help,
                None,
            );
        }
        if self.mutable_loans.contains(bbit)
            || (summary.write_mask != 0 && self.shared_loans.contains(bbit))
        {
            let (labels, help) =
                self.build_loan_causal_chain(table, bbit, span, "conflicting method receiver borrow");
            report.push_rich(
                "E0502",
                format!("Cannot invoke `{}` on `{}` while whole struct is borrowed", mname, bname),
                span,
                labels,
                help,
                None,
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
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        fbit,
                        span,
                        &format!("method `{}` mutates `{}.{}` which is already mutably borrowed", mname, bname, fname),
                    );
                    report.push_rich(
                        "E0499",
                        format!(
                            "Cannot call `{}`: mutates `{}.{}` while already mutably borrowed",
                            mname, bname, fname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                } else if writes && self.shared_loans.contains(fbit) {
                    had_conflict = true;
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        fbit,
                        span,
                        &format!("method `{}` mutates `{}.{}` while immutably borrowed", mname, bname, fname),
                    );
                    report.push_rich(
                        "E0502",
                        format!(
                            "Cannot call `{}`: mutates `{}.{}` while immutably borrowed",
                            mname, bname, fname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                } else if reads && self.mutable_loans.contains(fbit) {
                    had_conflict = true;
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        fbit,
                        span,
                        &format!("method `{}` reads `{}.{}` while mutably borrowed", mname, bname, fname),
                    );
                    report.push_rich(
                        "E0502",
                        format!(
                            "Cannot call `{}`: reads `{}.{}` while mutably borrowed",
                            mname, bname, fname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
            }
        }

        if !had_conflict && self.any_field_loaned(base, true, true).is_some() {
            report.interproc_view_borrows += 1;
        }
    }

    fn check_vec_mutate(
        &mut self,
        table: &AstTable,
        method: &str,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = Self::var_bit(base);
        let bname = table.symbols.resolve(base);
        if !self.mutable_vars.contains(bbit) {
            let (labels, help) = self.build_immutable_causal_hint(
                base,
                bname,
                span,
                "cannot mutate immutable `Vec`",
            );
            report.push_rich(
                "E0596",
                format!("Cannot borrow immutable `{}` as mutable for `{}`", bname, method),
                span,
                labels,
                help,
                None,
            );
        }
        if self.mutable_loans.contains(bbit) {
            let (labels, help) = self.build_loan_causal_chain(
                table,
                bbit,
                span,
                &format!("`{}` mutates/reallocates `{}` while already mutably borrowed", method, bname),
            );
            report.push_rich(
                "E0499",
                format!("Cannot borrow `{}` as mutable more than once at a time (`{}`)", bname, method),
                span,
                labels,
                help,
                None,
            );
        } else if self.shared_loans.contains(bbit) {
            let (labels, help) = self.build_loan_causal_chain(
                table,
                bbit,
                span,
                &format!("`{}` may reallocate `{}` while an element reference is still live", method, bname),
            );
            report.push_rich(
                "E0502",
                format!("Cannot borrow `{}` as mutable (`{}`) because it is also borrowed as immutable", bname, method),
                span,
                labels,
                help,
                None,
            );
        }
    }

    fn declare_let(
        &mut self,
        name: SymbolId,
        mutable: bool,
        ty: TypeId,
        inferred_enum: Option<usize>,
        inferred_struct: Option<usize>,
        span: Span,
    ) {
        self.declared_vars.insert(name);
        self.decl_spans.insert(name, span);
        let vbit = Self::var_bit(name);
        if mutable {
            self.mutable_vars.insert(vbit);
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
        let Some(&sidx) = self.var_structs.get(&base) else {
            return;
        };
        let Some(sdef) = table.structs.get(sidx) else {
            return;
        };
        if sdef.fields.iter().any(|f| f.name == field) {
            return;
        }
        let sname = table.symbols.resolve(sdef.name);
        let fname = table.symbols.resolve(field);
        let candidates: Vec<&str> = sdef
            .fields
            .iter()
            .map(|f| table.symbols.resolve(f.name))
            .collect();
        let suggested = suggest_closest(fname, candidates.iter().copied());
        let help = suggested.map(|sug| format!("did you mean `{}.{}`?", table.symbols.resolve(base), sug));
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
    }

    fn resolve_enum_for_match(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
        arms: &[MatchArm],
    ) -> Option<usize> {
        for arm in arms {
            if arm.enum_name != SymbolId::NONE {
                if let Some(idx) = table.enums.iter().position(|e| e.name == arm.enum_name) {
                    return Some(idx);
                }
            }
        }
        match table.pod.expr_node(scrutinee).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => self.var_enums.get(&sym).copied(),
            Some(ExprView::EnumInit { enum_name, .. }) => {
                table.enums.iter().position(|e| e.name == enum_name)
            }
            Some(ExprView::Call { callee, .. }) => table
                .functions
                .iter()
                .find(|f| f.name == callee)
                .and_then(|f| match f.return_ty.classify() {
                    TypeKind::Enum(idx) => Some(idx),
                    _ => None,
                }),
            _ => None,
        }
    }

    fn check_match_exhaustiveness(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
        arms: &[MatchArm],
        span: Span,
        report: &mut SemaReport,
    ) {
        if arms.is_empty() {
            report.push_simple("E0004", "Non-exhaustive `match`: empty match arms".into(), span);
            return;
        }
        let has_wildcard = arms.iter().any(|a| a.is_wildcard);
        if let Some(enum_idx) = self.resolve_enum_for_match(table, scrutinee, arms) {
            let edef: &EnumDef = &table.enums[enum_idx];
            let enum_label = table.symbols.resolve(edef.name);
            let variant_names: Vec<&str> = edef
                .variants
                .iter()
                .map(|v| table.symbols.resolve(v.name))
                .collect();
            let mut covered = HashSet::new();
            for arm in arms {
                if arm.is_wildcard {
                    continue;
                }
                if let Some(vdef) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                    covered.insert(vdef.name);
                } else {
                    let v_raw = table.symbols.resolve(arm.variant_name);
                    let suggested = suggest_closest(v_raw, variant_names.iter().copied());
                    let help =
                        suggested.map(|sug| format!("did you mean `{}::{}`?", enum_label, sug));
                    let fix = suggested.map(|sug| CodeFix {
                        title: format!("Replace variant with `{}::{}`", enum_label, sug),
                        span: arm.span,
                        replacement: format!("{}::{} => 0", enum_label, sug),
                    });
                    report.push_rich(
                        "E0599",
                        format!("Unknown variant `{}` for enum `{}`", v_raw, enum_label),
                        arm.span,
                        Vec::new(),
                        help,
                        fix,
                    );
                }
            }
            if !has_wildcard {
                let mut missing_names = Vec::new();
                let mut stub_arms = Vec::new();
                for vdef in &edef.variants {
                    if !covered.contains(&vdef.name) {
                        let vname = table.symbols.resolve(vdef.name);
                        missing_names.push(vname);
                        if vdef.payload_types.is_empty() {
                            stub_arms.push(format!("{}::{} => 0,", enum_label, vname));
                        } else {
                            let binds: Vec<String> = (0..vdef.payload_types.len())
                                .map(|i| format!("v{}", i))
                                .collect();
                            stub_arms.push(format!(
                                "{}::{}({}) => 0,",
                                enum_label,
                                vname,
                                binds.join(", ")
                            ));
                        }
                    }
                }
                if !missing_names.is_empty() {
                    let insert_pos = span.end.saturating_sub(1);
                    let patch = format!(" {} ", stub_arms.join(" "));
                    report.push_rich(
                        "E0004",
                        format!(
                            "Non-exhaustive patterns on `{}`: missing `{}`",
                            enum_label,
                            missing_names.join("`, `")
                        ),
                        span,
                        vec![DiagnosticLabel {
                            span: edef.name_span,
                            message: format!("enum `{}` defined here", enum_label),
                        }],
                        Some(format!("ensure all variants are handled: {}", stub_arms.join(" "))),
                        Some(CodeFix {
                            title: format!("Add missing `{}` match arms", enum_label),
                            span: Span::new(insert_pos, insert_pos),
                            replacement: patch,
                        }),
                    );
                }
            }
        } else if !has_wildcard {
            let insert_pos = span.end.saturating_sub(1);
            report.push_rich(
                "E0004",
                "Non-exhaustive scalar `match`: wildcard `_` arm required".into(),
                span,
                Vec::new(),
                Some("scalar `i32` match requires a catch-all `_ => ...` arm".into()),
                Some(CodeFix {
                    title: "Add wildcard `_ => 0` arm".into(),
                    span: Span::new(insert_pos, insert_pos),
                    replacement: " _ => 0, ".into(),
                }),
            );
        }
    }

    fn check_move(
        &mut self,
        table: &AstTable,
        source: SymbolId,
        dest: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let sbit = Self::var_bit(source);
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
        }
        let conflict_bit = if self.shared_loans.contains(sbit) || self.mutable_loans.contains(sbit)
        {
            Some(sbit)
        } else {
            self.any_field_loaned(source, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let (labels, help) =
                self.build_loan_causal_chain(table, cbit, span, "move out of borrowed value occurs here");
            report.push_rich(
                "E0505",
                format!("Cannot move out of `{}` while borrowed", sname),
                span,
                labels,
                help,
                None,
            );
        }
        self.moved_vars.insert(sbit);
        self.move_origins.insert(sbit, span);
        self.declared_vars.insert(dest);
        self.decl_spans.insert(dest, span);
        self.moved_vars.remove(Self::var_bit(dest));
        if let Some(&sidx) = self.var_structs.get(&source) {
            self.var_structs.insert(dest, sidx);
        }
        if let Some(&eidx) = self.var_enums.get(&source) {
            self.var_enums.insert(dest, eidx);
        }
    }

    fn check_var_assign(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let tbit = Self::var_bit(target);
        let tname = table.symbols.resolve(target);
        if !self.mutable_vars.contains(tbit) {
            let (labels, help) = self.build_immutable_causal_hint(
                target,
                tname,
                span,
                "cannot assign twice to immutable variable",
            );
            report.push_rich(
                "E0384",
                format!("Cannot assign twice to immutable variable `{}`", tname),
                span,
                labels,
                help,
                None,
            );
        }
        let conflict_bit = if self.shared_loans.contains(tbit) || self.mutable_loans.contains(tbit)
        {
            Some(tbit)
        } else {
            self.any_field_loaned(target, true, true)
        };
        if let Some(cbit) = conflict_bit {
            let (labels, help) =
                self.build_loan_causal_chain(table, cbit, span, "conflicting assignment occurs here");
            report.push_rich(
                "E0506",
                format!("Cannot assign to `{}` because it is borrowed", tname),
                span,
                labels,
                help,
                None,
            );
        }
        self.moved_vars.remove(tbit);
    }

    fn check_field_assign(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_struct_field(table, base, field, span, report);
        let bbit = Self::var_bit(base);
        let fbit = self.field_bit(base, field);
        let bname = table.symbols.resolve(base);
        let fname = table.symbols.resolve(field);
        if !self.mutable_vars.contains(bbit) {
            let (labels, help) =
                self.build_immutable_causal_hint(base, bname, span, "cannot mutate field on immutable struct");
            report.push_rich(
                "E0384",
                format!("Cannot mutate `{}.{}` on immutable `{}`", bname, fname, bname),
                span,
                labels,
                help,
                None,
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
            let (labels, help) =
                self.build_loan_causal_chain(table, cbit, span, "conflicting field mutation occurs here");
            report.push_rich(
                "E0506",
                format!("Cannot assign to `{}.{}` while borrowed", bname, fname),
                span,
                labels,
                help,
                None,
            );
        }
    }

    fn check_index_assign(
        &self,
        table: &AstTable,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = Self::var_bit(base);
        let bname = table.symbols.resolve(base);
        if !self.mutable_vars.contains(bbit) {
            let (labels, help) =
                self.build_immutable_causal_hint(base, bname, span, "cannot mutate element of immutable array");
            report.push_rich(
                "E0384",
                format!("Cannot index-assign immutable array `{}`", bname),
                span,
                labels,
                help,
                None,
            );
        }
        if self.shared_loans.contains(bbit) || self.mutable_loans.contains(bbit) {
            let (labels, help) =
                self.build_loan_causal_chain(table, bbit, span, "conflicting element write occurs here");
            report.push_rich(
                "E0506",
                format!("Cannot mutate `{}[..]` while borrowed", bname),
                span,
                labels,
                help,
                None,
            );
        }
    }

    fn check_deref_assign(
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

    fn check_var_read(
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

        let vbit = Self::var_bit(sym);
        if self.moved_vars.contains(vbit) {
            let mut labels = Vec::new();
            if let Some(&msp) = self.move_origins.get(&vbit) {
                labels.push(DiagnosticLabel {
                    span: msp,
                    message: format!("[1] value `{}` moved here", name),
                });
                labels.push(DiagnosticLabel {
                    span,
                    message: "[2] value read here after move".into(),
                });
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
        let conflict = if self.mutable_loans.contains(vbit) {
            Some(vbit)
        } else {
            self.any_field_loaned(sym, false, true)
        };
        if let Some(cbit) = conflict {
            let (labels, help) =
                self.build_loan_causal_chain(table, cbit, span, "read of mutably borrowed value occurs here");
            report.push_rich(
                "E0503",
                format!("Cannot use `{}` while mutably borrowed", name),
                span,
                labels,
                help,
                None,
            );
        }
    }

    fn check_field_read(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        self.verify_struct_field(table, base, field, span, report);
        let bbit = Self::var_bit(base);
        let fbit = self.field_bit(base, field);
        let conflict = if self.mutable_loans.contains(fbit) {
            Some(fbit)
        } else if self.mutable_loans.contains(bbit) {
            Some(bbit)
        } else {
            None
        };
        if let Some(cbit) = conflict {
            let (labels, help) =
                self.build_loan_causal_chain(table, cbit, span, "conflicting field read occurs here");
            report.push_rich(
                "E0503",
                format!(
                    "Cannot read `{}.{}` while mutably borrowed",
                    table.symbols.resolve(base),
                    table.symbols.resolve(field)
                ),
                span,
                labels,
                help,
                None,
            );
        }
    }

    fn check_index_read(
        &self,
        table: &AstTable,
        base: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bbit = Self::var_bit(base);
        if self.mutable_loans.contains(bbit) {
            let (labels, help) =
                self.build_loan_causal_chain(table, bbit, span, "conflicting array read occurs here");
            report.push_rich(
                "E0503",
                format!(
                    "Cannot index `{}` while mutably borrowed",
                    table.symbols.resolve(base)
                ),
                span,
                labels,
                help,
                None,
            );
        }
    }

    fn acquire_var_loan(
        &mut self,
        table: &AstTable,
        kind: BorrowKind,
        target: SymbolId,
        holder: Option<SymbolId>,
        span: Span,
        report: &mut SemaReport,
    ) {
        report.total_loans += 1;
        let tbit = Self::var_bit(target);
        let tname = table.symbols.resolve(target);
        if self.moved_vars.contains(tbit) {
            report.push_simple("E0382", format!("Cannot borrow moved value `{}`", tname), span);
        }
        match kind {
            BorrowKind::Shared => {
                let conflict = if self.mutable_loans.contains(tbit) {
                    Some(tbit)
                } else {
                    self.any_field_loaned(target, false, true)
                };
                if let Some(cbit) = conflict {
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        cbit,
                        span,
                        "immutable borrow conflicts with active mutable loan",
                    );
                    report.push_rich(
                        "E0502",
                        format!(
                            "Cannot borrow `{}` as immutable because it is also borrowed as mutable",
                            tname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
                self.shared_loans.insert(tbit);
            }
            BorrowKind::Mutable => {
                if !self.mutable_vars.contains(tbit) {
                    let (labels, help) = self.build_immutable_causal_hint(
                        target,
                        tname,
                        span,
                        "cannot borrow immutable variable as mutable",
                    );
                    report.push_rich(
                        "E0596",
                        format!("Cannot borrow immutable `{}` as mutable", tname),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
                let mut_conflict = if self.mutable_loans.contains(tbit) {
                    Some(tbit)
                } else {
                    self.any_field_loaned(target, false, true)
                };
                if let Some(cbit) = mut_conflict {
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        cbit,
                        span,
                        "second mutable borrow occurs here",
                    );
                    report.push_rich(
                        "E0499",
                        format!("Cannot borrow `{}` as mutable more than once at a time", tname),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
                let shr_conflict = if self.shared_loans.contains(tbit) {
                    Some(tbit)
                } else {
                    self.any_field_loaned(target, true, false)
                };
                if let Some(cbit) = shr_conflict {
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        cbit,
                        span,
                        "mutable borrow conflicts with active shared loan",
                    );
                    report.push_rich(
                        "E0502",
                        format!(
                            "Cannot borrow `{}` as mutable because it is also borrowed as immutable",
                            tname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
                self.mutable_loans.insert(tbit);
            }
        }
        self.loan_origins.insert(
            tbit,
            ActiveLoanOrigin {
                loan_span: span,
                holder,
                kind,
            },
        );
        if let Some(h) = holder {
            self.ref_kinds.insert(h, kind);
            self.holder_loans.insert(h, (tbit, kind));
        } else {
            self.stmt_temp_loans.push((tbit, kind));
        }
    }

    fn acquire_field_loan(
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
        let bbit = Self::var_bit(base);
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
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        cbit,
                        span,
                        "shared field borrow conflicts with active mutable loan",
                    );
                    report.push_rich(
                        "E0502",
                        format!(
                            "Cannot borrow `{}.{}` as immutable while mutably borrowed",
                            bname, fname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
                self.shared_loans.insert(fbit);
            }
            BorrowKind::Mutable => {
                if !self.mutable_vars.contains(bbit) {
                    let (labels, help) = self.build_immutable_causal_hint(
                        base,
                        bname,
                        span,
                        "cannot mutably borrow field of immutable struct",
                    );
                    report.push_rich(
                        "E0596",
                        format!(
                            "Cannot borrow `{}.{}` as mutable on immutable `{}`",
                            bname, fname, bname
                        ),
                        span,
                        labels,
                        help,
                        None,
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
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        cbit,
                        span,
                        "second mutable borrow of same field occurs here",
                    );
                    report.push_rich(
                        "E0499",
                        format!(
                            "Cannot borrow `{}.{}` as mutable more than once at a time",
                            bname, fname
                        ),
                        span,
                        labels,
                        help,
                        None,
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
                    let (labels, help) = self.build_loan_causal_chain(
                        table,
                        cbit,
                        span,
                        "mutable field borrow conflicts with active shared loan",
                    );
                    report.push_rich(
                        "E0502",
                        format!(
                            "Cannot borrow `{}.{}` as mutable while immutably borrowed",
                            bname, fname
                        ),
                        span,
                        labels,
                        help,
                        None,
                    );
                }
                self.mutable_loans.insert(fbit);
            }
        }
        self.loan_origins.insert(
            fbit,
            ActiveLoanOrigin {
                loan_span: span,
                holder,
                kind,
            },
        );
        if let Some(h) = holder {
            self.ref_kinds.insert(h, kind);
            self.holder_loans.insert(h, (fbit, kind));
        } else {
            self.stmt_temp_loans.push((fbit, kind));
        }
    }

    fn release_expired_nll(&mut self, stmt_idx: usize) {
        for (tbit, tkind) in std::mem::take(&mut self.stmt_temp_loans) {
            let still_held = self
                .holder_loans
                .values()
                .any(|&(b, k)| b == tbit && k == tkind);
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
            .filter(|sym| {
                self.last_use_stmt
                    .get(sym)
                    .map(|&last| last <= stmt_idx)
                    .unwrap_or(true)
            })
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

pub struct SemaAnalyzer;

impl SemaAnalyzer {
    /// Runs causal Polonius NLL split-field borrow verification, typo checks, and `match` exhaustiveness analysis.
    pub fn analyze(table: &AstTable) -> SemaReport {
        let mut report = SemaReport {
            checked_functions: table.functions.len(),
            ..Default::default()
        };
        report.diagnostics.extend(verify_trait_impls(table));
        let view_masks = compute_method_view_masks(table);

        for func in &table.functions {
            let mut checker = BorrowChecker::new();
            for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
                let is_mut_param = if p_idx == 0 && func.receiver_struct.is_some() {
                    func.receiver_borrow != Some(BorrowKind::Shared)
                } else {
                    pty == TypeId::MUT_REF_I32
                        || matches!(pty.classify(), TypeKind::Vec(_))
                        || pty == TypeId::STRING
                };
                checker.register_param(psym, pty, is_mut_param, func.name_span);
            }
            Self::scan_last_uses(
                table,
                func.stmt_start as usize,
                func.stmt_len as usize,
                None,
                &mut checker,
            );
            Self::check_stmts(
                table,
                &view_masks,
                func.stmt_start as usize,
                func.stmt_len as usize,
                false,
                &mut checker,
                &mut report,
            );
        }
        report
    }

    fn scan_last_uses(
        table: &AstTable,
        start: usize,
        len: usize,
        loop_anchor: Option<usize>,
        checker: &mut BorrowChecker,
    ) {
        for idx in start..(start + len) {
            let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let { init, .. } => {
                    Self::scan_expr(table, init, idx, loop_anchor, checker);
                }
                StmtView::Move { source, .. } => checker.record_use(source, idx, loop_anchor),
                StmtView::Assign { value, .. } => {
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::FieldAssign { base, value, .. } => {
                    checker.record_use(base, idx, loop_anchor);
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.record_use(base, idx, loop_anchor);
                    Self::scan_expr(table, index, idx, loop_anchor, checker);
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.record_use(target, idx, loop_anchor);
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let anchor = Some(
                        loop_anchor
                            .unwrap_or(idx)
                            .max(body_start as usize + body_len as usize),
                    );
                    Self::scan_expr(table, cond, idx, anchor, checker);
                    Self::scan_last_uses(
                        table,
                        body_start as usize,
                        body_len as usize,
                        anchor,
                        checker,
                    );
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    Self::scan_expr(table, cond, idx, loop_anchor, checker);
                    Self::scan_last_uses(
                        table,
                        then_start as usize,
                        (then_len + else_len) as usize,
                        loop_anchor,
                        checker,
                    );
                }
                StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                    Self::scan_expr(table, value, idx, loop_anchor, checker);
                }
                StmtView::Break | StmtView::Continue => {}
            }
        }
    }

    fn scan_expr(
        table: &AstTable,
        expr_id: ExprId,
        stmt_idx: usize,
        loop_anchor: Option<usize>,
        checker: &mut BorrowChecker,
    ) {
        if expr_id == ExprId::NONE {
            return;
        }
        let Some((expr, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match expr {
            ExprView::Var(s) | ExprView::Borrow { target: s, .. } => {
                checker.record_use(s, stmt_idx, loop_anchor);
            }
            ExprView::BorrowField { base, .. } => {
                checker.record_use(base, stmt_idx, loop_anchor);
            }
            ExprView::Deref(t) | ExprView::FieldAccess { base: t, .. } | ExprView::SliceLen(t) | ExprView::Try(t) => {
                Self::scan_expr(table, t, stmt_idx, loop_anchor, checker);
            }
            ExprView::SubSlice { base, start, end } => {
                Self::scan_expr(table, base, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, start, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, end, stmt_idx, loop_anchor, checker);
            }
            ExprView::ArrayIndex { base, index } => {
                checker.record_use(base, stmt_idx, loop_anchor);
                Self::scan_expr(table, index, stmt_idx, loop_anchor, checker);
            }
            ExprView::SliceIndex { base, index } => {
                Self::scan_expr(table, base, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, index, stmt_idx, loop_anchor, checker);
            }
            ExprView::Binary { lhs, rhs, .. } => {
                Self::scan_expr(table, lhs, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, rhs, stmt_idx, loop_anchor, checker);
            }
            ExprView::StructInit {
                list_start,
                list_len,
                ..
            }
            | ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::Call {
                list_start,
                arg_count: list_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, list_len) {
                    Self::scan_expr(table, item, stmt_idx, loop_anchor, checker);
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, payload_len as u16) {
                    Self::scan_expr(table, item, stmt_idx, loop_anchor, checker);
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                Self::scan_expr(table, scrutinee, stmt_idx, loop_anchor, checker);
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    Self::scan_expr(table, arm.body, stmt_idx, loop_anchor, checker);
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                Self::scan_expr(table, cond, stmt_idx, loop_anchor, checker);
                Self::scan_expr(table, then_expr, stmt_idx, loop_anchor, checker);
                if has_else {
                    Self::scan_expr(table, else_expr, stmt_idx, loop_anchor, checker);
                }
            }
            _ => {}
        }
    }

    fn infer_init_types(table: &AstTable, init: ExprId) -> (Option<usize>, Option<usize>) {
        match table.pod.expr_node(init).map(|(v, _)| v) {
            Some(ExprView::EnumInit { enum_name, .. }) => {
                (table.enums.iter().position(|e| e.name == enum_name), None)
            }
            Some(ExprView::StructInit { struct_name, .. }) => (
                None,
                table.structs.iter().position(|s| s.name == struct_name),
            ),
            Some(ExprView::Call { callee, .. }) => {
                if table.symbols.resolve(callee) == "Vec::pop" {
                    let opt_idx = table.enums.iter().position(|e| table.symbols.resolve(e.name) == "Option");
                    return (opt_idx, None);
                }
                if let Some(f) = table.functions.iter().find(|f| f.name == callee) {
                    match f.return_ty.classify() {
                        TypeKind::Enum(idx) => return (Some(idx), None),
                        TypeKind::Struct(idx) => return (None, Some(idx)),
                        _ => {}
                    }
                }
                (None, None)
            }
            _ => (None, None),
        }
    }

    fn verify_call_target(table: &AstTable, callee: SymbolId, span: Span, report: &mut SemaReport) {
        let cname = table.symbols.resolve(callee);
        if cname.contains("::")
            || matches!(
                cname,
                "fs_write" | "fs_size" | "fs_read_byte" | "os_alloc_page" | "process_exit" | "__elem_borrow"
            )
            || table.functions.iter().any(|f| f.name == callee)
            || table
                .imports
                .iter()
                .any(|imp| imp.item_name == Some(callee))
        {
            return;
        }

        let mut candidates: Vec<&str> = vec!["fs_write", "fs_size", "fs_read_byte", "os_alloc_page"];
        for f in &table.functions {
            candidates.push(table.symbols.resolve(f.name));
        }
        for imp in &table.imports {
            if let Some(it) = imp.item_name {
                candidates.push(table.symbols.resolve(it));
            }
        }
        let suggested = suggest_closest(cname, candidates.iter().copied());
        let help = suggested.map(|sug| format!("did you mean function `{}`?", sug));
        let callee_end = (span.start + cname.len() as u32).min(span.end);
        let fix = suggested.map(|sug| CodeFix {
            title: format!("Replace callee with `{}`", sug),
            span: Span::new(span.start, callee_end),
            replacement: sug.to_string(),
        });
        report.push_rich(
            "E0425",
            format!("Cannot find function `{}` in this scope", cname),
            span,
            Vec::new(),
            help,
            fix,
        );
    }

    fn check_stmts(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        start: usize,
        len: usize,
        in_loop: bool,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        for idx in start..(start + len) {
            let Some((stmt, sp)) = table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let {
                    name,
                    mutable,
                    ty,
                    init,
                } => {
                    Self::check_expr(table, view_masks, init, Some(name), checker, report);
                    let (inf_enum, inf_struct) = Self::infer_init_types(table, init);
                    checker.declare_let(name, mutable, ty, inf_enum, inf_struct, sp);
                }
                StmtView::Move { source, dest } => {
                    checker.check_move(table, source, dest, sp, report);
                }
                StmtView::Assign { target, value } => {
                    checker.check_var_assign(table, target, sp, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::FieldAssign { base, field, value } => {
                    checker.check_field_assign(table, base, field, sp, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::IndexAssign { base, index, value } => {
                    checker.check_index_assign(table, base, sp, report);
                    Self::check_expr(table, view_masks, index, None, checker, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::DerefAssign { target, value } => {
                    checker.check_deref_assign(table, target, sp, report);
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    Self::check_expr(table, view_masks, cond, None, checker, report);
                    Self::check_stmts(
                        table,
                        view_masks,
                        body_start as usize,
                        body_len as usize,
                        true,
                        checker,
                        report,
                    );
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    Self::check_expr(table, view_masks, cond, None, checker, report);
                    Self::check_stmts(
                        table,
                        view_masks,
                        then_start as usize,
                        then_len as usize,
                        in_loop,
                        checker,
                        report,
                    );
                    if else_len > 0 {
                        Self::check_stmts(
                            table,
                            view_masks,
                            then_start as usize + then_len as usize,
                            else_len as usize,
                            in_loop,
                            checker,
                            report,
                        );
                    }
                }
                StmtView::Break => {
                    if !in_loop {
                        report.push_rich(
                            "E0268",
                            "`break` outside of a loop".into(),
                            sp,
                            Vec::new(),
                            Some("`break` can only be used inside an enclosing loop body".into()),
                            None,
                        );
                    }
                }
                StmtView::Continue => {
                    if !in_loop {
                        report.push_rich(
                            "E0268",
                            "`continue` outside of a loop".into(),
                            sp,
                            Vec::new(),
                            Some(
                                "`continue` can only be used inside an enclosing loop body"
                                    .into(),
                            ),
                            None,
                        );
                    }
                }
                StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                    Self::check_expr(table, view_masks, value, None, checker, report);
                }
            }
            checker.release_expired_nll(idx);
        }
    }

    fn check_expr(
        table: &AstTable,
        view_masks: &HashMap<SymbolId, MethodViewSummary>,
        expr_id: ExprId,
        assigned_to: Option<SymbolId>,
        checker: &mut BorrowChecker,
        report: &mut SemaReport,
    ) {
        if expr_id == ExprId::NONE {
            return;
        }
        let Some((expr, sp)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match expr {
            ExprView::Var(sym) => {
                checker.check_var_read(table, sym, sp, report);
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                    checker.check_field_read(table, bsym, field, sp, report);
                } else {
                    Self::check_expr(table, view_masks, base, None, checker, report);
                }
            }
            ExprView::ArrayIndex { base, index } => {
                checker.check_index_read(table, base, sp, report);
                Self::check_expr(table, view_masks, index, None, checker, report);
            }
            ExprView::SliceLen(inner) | ExprView::Try(inner) => {
                Self::check_expr(table, view_masks, inner, None, checker, report);
            }
            ExprView::SubSlice { base, start, end } => {
                Self::check_expr(table, view_masks, base, None, checker, report);
                Self::check_expr(table, view_masks, start, None, checker, report);
                Self::check_expr(table, view_masks, end, None, checker, report);
            }
            ExprView::SliceIndex { base, index } => {
                Self::check_expr(table, view_masks, base, None, checker, report);
                Self::check_expr(table, view_masks, index, None, checker, report);
            }
            ExprView::Borrow { kind, target } => {
                checker.acquire_var_loan(table, kind, target, assigned_to, sp, report);
            }
            ExprView::BorrowField { kind, base, field } => {
                checker.acquire_field_loan(table, kind, base, field, assigned_to, sp, report);
            }
            ExprView::Deref(t) => Self::check_expr(table, view_masks, t, None, checker, report),
            ExprView::Binary { lhs, rhs, .. } => {
                Self::check_expr(table, view_masks, lhs, None, checker, report);
                Self::check_expr(table, view_masks, rhs, None, checker, report);
            }
            ExprView::StructInit {
                list_start,
                list_len,
                ..
            }
            | ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                for &item in table.pod.expr_list(list_start, list_len) {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                Self::verify_call_target(table, callee, sp, report);
                let call_args = table.pod.expr_list(list_start, arg_count);
                let cname = table.symbols.resolve(callee);
                if cname == "__elem_borrow" && call_args.len() == 2 {
                    Self::check_expr(table, view_masks, call_args[0], assigned_to, checker, report);
                    if let Some((ExprView::ArrayIndex { index, .. }, _)) = table.pod.expr_node(call_args[1]) {
                        Self::check_expr(table, view_masks, index, None, checker, report);
                    }
                    return;
                }
                if matches!(cname, "HashMap::get") {
                    if let Some(&first_arg) = call_args.first() {
                        if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                            for &item in &call_args[1..] {
                                Self::check_expr(table, view_masks, item, None, checker, report);
                            }
                            checker.acquire_var_loan(
                                table,
                                BorrowKind::Shared,
                                base_sym,
                                assigned_to,
                                sp,
                                report,
                            );
                            return;
                        }
                    }
                }
                if matches!(cname, "Option::copied" | "Option::cloned") {
                    for &item in call_args {
                        Self::check_expr(table, view_masks, item, None, checker, report);
                    }
                    return;
                }
                if matches!(
                    cname,
                    "Vec::push" | "Vec::pop" | "Vec::clear" | "HashMap::insert" | "HashMap::remove" | "HashMap::clear"
                ) {
                    if let Some(&first_arg) = call_args.first() {
                        if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                            for &item in &call_args[1..] {
                                Self::check_expr(table, view_masks, item, None, checker, report);
                            }
                            checker.check_vec_mutate(table, cname, base_sym, sp, report);
                            return;
                        }
                    }
                }
                if let (Some(&summary), Some(&first_arg)) = (view_masks.get(&callee), call_args.first())
                {
                    if let Some((ExprView::Var(base_sym), _)) = table.pod.expr_node(first_arg) {
                        for &item in &call_args[1..] {
                            Self::check_expr(table, view_masks, item, None, checker, report);
                        }
                        checker.check_method_view_call(table, callee, base_sym, summary, sp, report);
                        return;
                    }
                }
                for &item in call_args {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, payload_len as u16) {
                    Self::check_expr(table, view_masks, item, None, checker, report);
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                Self::check_expr(table, view_masks, scrutinee, None, checker, report);
                let arms = table.pod.match_arms(arm_start, arm_count);
                checker.check_match_exhaustiveness(table, scrutinee, arms, sp, report);
                for arm in arms {
                    let newly_bound = checker.push_pattern_bindings(arm);
                    Self::check_expr(table, view_masks, arm.body, None, checker, report);
                    checker.pop_pattern_bindings(newly_bound);
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                Self::check_expr(table, view_masks, cond, None, checker, report);
                Self::check_expr(table, view_masks, then_expr, None, checker, report);
                if has_else {
                    Self::check_expr(table, view_masks, else_expr, None, checker, report);
                }
            }
            _ => {}
        }
    }
}
