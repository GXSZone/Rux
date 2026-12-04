//! # DP3 `sema::diag` — Multi-Span Causal Diagnostics, Suggestions, Fix-It Patches, and JSON Formatter
//!
//! Provides zero-dependency multi-span source rendering alongside Damerau-Levenshtein
//! typo suggestions, machine-applicable `CodeFix` edits, and Cargo-compatible JSON output.

mod diagnostic;
pub mod json_diag;
pub mod lints;
pub mod suggestions;

pub use diagnostic::{edit_distance, suggest_closest, DiagnosticRenderer};
pub use lints::run_lints;
pub use suggestions::{
    enrich_report_diagnostics, suggest_closest_with_distance, suggest_field, suggest_local_variable,
    suggest_method,
};

use crate::core::Span;
use std::collections::HashMap;

/// Severity classification for a semantic diagnostic or lint.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DiagSeverity {
    #[default]
    Error,
    Warning,
}

impl DiagSeverity {
    /// Returns the lowercase `rustc`-compatible level label (`"error"` or `"warning"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }

    /// Returns `true` when this severity represents a hard error.
    #[inline]
    pub const fn is_error(self) -> bool {
        matches!(self, Self::Error)
    }

    /// Returns `true` when this severity represents a non-fatal warning.
    #[inline]
    pub const fn is_warning(self) -> bool {
        matches!(self, Self::Warning)
    }
}

/// Configured enforcement level for a compiler lint.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LintLevel {
    Allow,
    #[default]
    Warn,
    Deny,
    Forbid,
}

impl LintLevel {
    /// Parses a lint level keyword or short CLI prefix (`allow`/`warn`/`deny`/`forbid`).
    pub fn parse(spec: &str) -> Option<Self> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "allow" | "a" => Some(Self::Allow),
            "warn" | "w" => Some(Self::Warn),
            "deny" | "d" => Some(Self::Deny),
            "forbid" | "f" => Some(Self::Forbid),
            _ => None,
        }
    }

    /// Maps a [`LintLevel`] to the emitted [`DiagSeverity`], returning `None` when allowed.
    #[inline]
    pub const fn to_severity(self) -> Option<DiagSeverity> {
        match self {
            Self::Allow => None,
            Self::Warn => Some(DiagSeverity::Warning),
            Self::Deny | Self::Forbid => Some(DiagSeverity::Error),
        }
    }
}

/// Configurable lint-level policy honoring CLI flags (`-W`/`-D`/`-A`/`-F`, `--cap-lints`)
/// and item-level `#[allow(...)]` / `#[warn(...)]` / `#[deny(...)]` / `#[forbid(...)]` attributes.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LintConfig {
    overrides: HashMap<String, LintLevel>,
    warnings_as_errors: bool,
    allow_warnings: bool,
    forbid_warnings: bool,
    cap_lints: Option<LintLevel>,
}

impl LintConfig {
    /// Creates a default [`LintConfig`] matching standard `rustc` warn-by-default lints.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Normalizes a lint name (`-` -> `_`, stripping optional `rust::` namespace).
    pub fn normalize_lint_name(name: &str) -> String {
        let trimmed = name.trim();
        let unprefixed = trimmed.strip_prefix("rust::").unwrap_or(trimmed);
        unprefixed.replace('-', "_")
    }

    fn apply_single(&mut self, level: LintLevel, raw_name: &str) {
        let norm = Self::normalize_lint_name(raw_name);
        if norm.is_empty() {
            return;
        }
        if norm == "unused" {
            for member in [
                "unused_variables",
                "unused_mut",
                "dead_code",
                "unreachable_code",
                "unused_imports",
            ] {
                self.apply_single(level, member);
            }
            return;
        }
        if norm == "warnings" {
            match level {
                LintLevel::Allow if !self.forbid_warnings => {
                    self.allow_warnings = true;
                    self.warnings_as_errors = false;
                }
                LintLevel::Warn if !self.forbid_warnings => {
                    self.allow_warnings = false;
                    self.warnings_as_errors = false;
                }
                LintLevel::Deny => {
                    self.warnings_as_errors = true;
                    self.allow_warnings = false;
                }
                LintLevel::Forbid => {
                    self.forbid_warnings = true;
                    self.warnings_as_errors = true;
                    self.allow_warnings = false;
                }
                _ => {}
            }
            return;
        }
        if self.overrides.get(&norm) == Some(&LintLevel::Forbid) && level != LintLevel::Forbid {
            return;
        }
        self.overrides.insert(norm, level);
    }

    /// Applies a CLI lint flag (`-W`/`-D`/`-A`/`-F`), supporting comma-separated lint names.
    pub fn apply_cli_flag(&mut self, level: LintLevel, lint_spec: &str) {
        for part in lint_spec.split(',') {
            self.apply_single(level, part);
        }
    }

    /// Applies an item-level or crate-level lint attribute (`#[allow(...)]`, `#[warn(...)]`, `#[deny(...)]`, `#[forbid(...)]`).
    #[inline]
    pub fn apply_attr(&mut self, level: LintLevel, lint_spec: &str) {
        self.apply_cli_flag(level, lint_spec);
    }

    /// Returns a derived [`LintConfig`] with item-level attribute overrides layered on top of `self`.
    pub fn scoped_with_attrs(&self, attrs: &[(LintLevel, &str)]) -> Self {
        let mut scoped = self.clone();
        for &(level, spec) in attrs {
            scoped.apply_attr(level, spec);
        }
        scoped
    }

    /// Derives a scoped [`LintConfig`] from cold-stored `#[allow/warn/deny/forbid(...)]` entries.
    pub fn scoped_with_cold_attrs(&self, entries: &[crate::core::cold_meta::LintAttrEntry]) -> Self {
        if entries.is_empty() {
            return self.clone();
        }
        let mut scoped = self.clone();
        for e in entries {
            let lvl = match e.level {
                crate::core::cold_meta::ColdLintLevel::Allow => LintLevel::Allow,
                crate::core::cold_meta::ColdLintLevel::Warn => LintLevel::Warn,
                crate::core::cold_meta::ColdLintLevel::Deny => LintLevel::Deny,
                crate::core::cold_meta::ColdLintLevel::Forbid => LintLevel::Forbid,
            };
            scoped.apply_attr(lvl, &e.lint);
        }
        scoped
    }

    /// Sets the `--cap-lints` upper bound on effective lint levels.
    #[inline]
    pub fn set_cap_lints(&mut self, cap: Option<LintLevel>) {
        self.cap_lints = cap;
    }

    /// Parses and applies a `--cap-lints <level>` string.
    pub fn set_cap_lints_str(&mut self, spec: &str) -> Result<(), String> {
        let parsed = LintLevel::parse(spec)
            .ok_or_else(|| format!("Unsupported `--cap-lints` level `{}`", spec))?;
        self.cap_lints = Some(parsed);
        Ok(())
    }

    /// Returns the configured `--cap-lints` ceiling, if any.
    #[inline]
    pub const fn cap_lints(&self) -> Option<LintLevel> {
        self.cap_lints
    }

    /// Returns the built-in default [`LintLevel`] for a lint identifier.
    pub fn default_level(lint_name: &str) -> LintLevel {
        match lint_name {
            "missing_docs"
            | "unreachable_pub"
            | "unused_crate_dependencies"
            | "elided_lifetimes_in_paths"
            | "variant_size_differences"
            | "trivial_casts"
            | "trivial_numeric_casts"
            | "unsafe_code" => LintLevel::Allow,
            _ => LintLevel::Warn,
        }
    }

    /// Computes the effective [`LintLevel`] for `lint_name` after overrides, `warnings` flags, and `--cap-lints`.
    pub fn effective_level(&self, lint_name: &str) -> LintLevel {
        let norm = Self::normalize_lint_name(lint_name);
        let base = self
            .overrides
            .get(&norm)
            .copied()
            .unwrap_or_else(|| Self::default_level(&norm));
        let with_warnings = match base {
            LintLevel::Warn => {
                if self.forbid_warnings {
                    LintLevel::Forbid
                } else if self.warnings_as_errors {
                    LintLevel::Deny
                } else if self.allow_warnings {
                    LintLevel::Allow
                } else {
                    LintLevel::Warn
                }
            }
            other => other,
        };
        match self.cap_lints {
            Some(cap) => with_warnings.min(cap),
            None => with_warnings,
        }
    }

    /// Resolves the emitted [`DiagSeverity`] for `lint_name`, or `None` if suppressed (`Allow`).
    #[inline]
    pub fn effective_severity(&self, lint_name: &str) -> Option<DiagSeverity> {
        self.effective_level(lint_name).to_severity()
    }
}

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

/// Rich semantic diagnostic carrying severity, causal spans, remediation hints, and optional auto-fix patches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemaDiagnostic {
    pub code: &'static str,
    pub severity: DiagSeverity,
    pub lint_name: Option<&'static str>,
    pub message: String,
    pub span: Span,
    pub labels: Vec<DiagnosticLabel>,
    pub help: Option<String>,
    pub fix: Option<CodeFix>,
}

impl SemaDiagnostic {
    /// Constructs a hard semantic error diagnostic (`DiagSeverity::Error`).
    pub fn error(code: &'static str, message: String, span: Span) -> Self {
        Self {
            code,
            severity: DiagSeverity::Error,
            lint_name: None,
            message,
            span,
            labels: Vec::new(),
            help: None,
            fix: None,
        }
    }

    /// Constructs a lint diagnostic tagged with `lint_name` and resolved `severity`.
    pub fn lint(
        code: &'static str,
        lint_name: &'static str,
        severity: DiagSeverity,
        message: String,
        span: Span,
    ) -> Self {
        Self {
            code,
            severity,
            lint_name: Some(lint_name),
            message,
            span,
            labels: Vec::new(),
            help: None,
            fix: None,
        }
    }

    /// Attaches secondary causal labels to the diagnostic.
    pub fn with_labels(mut self, labels: Vec<DiagnosticLabel>) -> Self {
        self.labels = labels;
        self
    }

    /// Attaches an optional help note to the diagnostic.
    pub fn with_help(mut self, help: Option<String>) -> Self {
        self.help = help;
        self
    }

    /// Attaches an optional machine-applicable [`CodeFix`] patch.
    pub fn with_fix(mut self, fix: Option<CodeFix>) -> Self {
        self.fix = fix;
        self
    }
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
    /// Returns `true` when at least one `DiagSeverity::Error` diagnostic was recorded.
    #[inline]
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(|d| d.severity.is_error())
    }

    /// Counts recorded `DiagSeverity::Error` diagnostics.
    #[inline]
    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity.is_error())
            .count()
    }

    /// Counts recorded `DiagSeverity::Warning` diagnostics.
    #[inline]
    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity.is_warning())
            .count()
    }

    /// Returns `true` when analysis completed with zero errors (warnings alone leave `is_ok()` true).
    #[inline]
    pub fn is_ok(&self) -> bool {
        !self.has_errors()
    }

    /// Appends a pre-built [`SemaDiagnostic`].
    #[inline]
    pub fn push_diagnostic(&mut self, diag: SemaDiagnostic) {
        self.diagnostics.push(diag);
    }

    /// Records a lint diagnostic using its resolved [`DiagSeverity`].
    pub fn push_lint(
        &mut self,
        code: &'static str,
        lint_name: &'static str,
        severity: DiagSeverity,
        message: String,
        span: Span,
        help: Option<String>,
        fix: Option<CodeFix>,
    ) {
        let diag = SemaDiagnostic::lint(code, lint_name, severity, message, span)
            .with_help(help)
            .with_fix(fix);
        self.diagnostics.push(diag);
    }

    pub(in crate::sema) fn push_simple(&mut self, code: &'static str, message: String, span: Span) {
        self.diagnostics
            .push(SemaDiagnostic::error(code, message, span));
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
        let diag = SemaDiagnostic::error(code, message, span)
            .with_labels(labels)
            .with_help(help)
            .with_fix(fix);
        self.diagnostics.push(diag);
    }
}
