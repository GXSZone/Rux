//! # DP3 `sema::diag` — Multi-Span Causal Diagnostics, Suggestions, Fix-It Patches, and JSON Formatter
//!
//! Provides zero-dependency multi-span source rendering alongside Damerau-Levenshtein
//! typo suggestions, machine-applicable `CodeFix` edits, and Cargo-compatible JSON output.

mod diagnostic;
pub mod json_diag;

pub use diagnostic::{edit_distance, suggest_closest, DiagnosticRenderer};

use crate::core::Span;

/// Secondary source annotation attached to a causal chain (e.g., loan origin or NLL release site).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticLabel {
    pub span: Span,
    pub message: String,
}

/// Machine-applicable source replacement or insertion patch (shared by CLI hints and LSP QuickFix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeFix {
    pub title: String,
    pub span: Span,
    pub replacement: String,
}

/// Rich semantic diagnostic carrying causal spans, actionable remediation hints, and optional auto-fix patches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemaDiagnostic {
    pub code: &'static str,
    pub message: String,
    pub span: Span,
    pub labels: Vec<DiagnosticLabel>,
    pub help: Option<String>,
    pub fix: Option<CodeFix>,
}

/// Aggregated semantic analysis report returned by `SemaAnalyzer::analyze`.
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

    pub(in crate::sema) fn push_simple(&mut self, code: &'static str, message: String, span: Span) {
        self.diagnostics.push(SemaDiagnostic {
            code,
            message,
            span,
            labels: Vec::new(),
            help: None,
            fix: None,
        });
    }

    pub(in crate::sema) fn push_rich(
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
