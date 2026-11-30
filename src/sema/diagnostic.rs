//! # DP3 `sema::diagnostic` — Multi-Span Causal Diagnostics, Levenshtein Suggestions, and Fix-It Patches
//!
//! Provides zero-dependency multi-span source rendering (highlighting loan origins, conflict sites,
//! and Polonius NLL release points) alongside Damerau-Levenshtein typo suggestions and machine-applicable `CodeFix` edits.

use crate::core::Span;
use std::fmt::Write as _;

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

    pub(super) fn push_simple(&mut self, code: &'static str, message: String, span: Span) {
        self.diagnostics.push(SemaDiagnostic {
            code,
            message,
            span,
            labels: Vec::new(),
            help: None,
            fix: None,
        });
    }

    pub(super) fn push_rich(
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

/// Computes optimal Damerau-Levenshtein edit distance (insertions, deletions, substitutions, adjacent transpositions).
pub fn edit_distance(a: &str, b: &str) -> usize {
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    let m = ca.len();
    let n = cb.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let width = n + 1;
    let mut dp = vec![0usize; (m + 1) * width];
    for i in 0..=m {
        dp[i * width] = i;
    }
    for j in 0..=n {
        dp[j] = j;
    }

    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(ca[i - 1] != cb[j - 1]);
            let del = dp[(i - 1) * width + j] + 1;
            let ins = dp[i * width + (j - 1)] + 1;
            let sub = dp[(i - 1) * width + (j - 1)] + cost;
            let mut best = del.min(ins).min(sub);
            if i > 1 && j > 1 && ca[i - 1] == cb[j - 2] && ca[i - 2] == cb[j - 1] {
                best = best.min(dp[(i - 2) * width + (j - 2)] + 1);
            }
            dp[i * width + j] = best;
        }
    }
    dp[m * width + n]
}

/// Finds the closest identifier candidate within an adaptive edit-distance threshold.
pub fn suggest_closest<'a>(
    typo: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    if typo.is_empty() || typo == "<unknown>" {
        return None;
    }
    let max_dist = if typo.len() <= 3 { 1 } else { 2 };
    let mut best: Option<(&'a str, usize)> = None;
    for cand in candidates {
        if cand.is_empty() || cand == typo || cand == "<unknown>" {
            continue;
        }
        if cand.len().abs_diff(typo.len()) > max_dist {
            continue;
        }
        let dist = edit_distance(typo, cand);
        if dist <= max_dist {
            match best {
                Some((_, prev_d)) if dist >= prev_d => {}
                _ => best = Some((cand, dist)),
            }
        }
    }
    best.map(|(s, _)| s)
}

/// Multi-span causal source snippet renderer (zero external dependencies).
pub struct DiagnosticRenderer;

impl DiagnosticRenderer {
    /// Converts a byte offset in `source` to 1-based `(line_no, col_no, line_start_byte, line_end_byte)`.
    pub fn locate_line(source: &str, byte_offset: u32) -> (usize, usize, usize, usize) {
        let clamped = (byte_offset as usize).min(source.len());
        let mut line_no = 1usize;
        let mut line_start = 0usize;
        for (idx, b) in source.bytes().enumerate() {
            if idx >= clamped {
                break;
            }
            if b == b'\n' {
                line_no += 1;
                line_start = idx + 1;
            }
        }
        let mut line_end = clamped;
        while line_end < source.len() && !matches!(source.as_bytes()[line_end], b'\n' | b'\r') {
            line_end += 1;
        }
        let col_no = clamped.saturating_sub(line_start) + 1;
        (line_no, col_no, line_start, line_end)
    }

    /// Formats a rich `SemaDiagnostic` with numbered causal spans, source underlines, help notes, and fix patches.
    pub fn render_sema(file_name: &str, source: &str, diag: &SemaDiagnostic) -> String {
        let mut out = String::with_capacity(384);
        let (p_line, p_col, _, _) = Self::locate_line(source, diag.span.start);
        let _ = writeln!(out, "error[{}]: {}", diag.code, diag.message);
        let _ = writeln!(out, "  --> {}:{}:{}", file_name, p_line, p_col);

        // Collect all spans in chronological source order when causal labels exist, otherwise render primary span.
        let mut annotations: Vec<(Span, char, String)> = Vec::with_capacity(diag.labels.len() + 1);
        if diag.labels.is_empty() {
            annotations.push((diag.span, '^', diag.message.clone()));
        } else {
            for lbl in &diag.labels {
                let marker = if lbl.span == diag.span { '^' } else { '-' };
                annotations.push((lbl.span, marker, lbl.message.clone()));
            }
            if !annotations.iter().any(|(sp, _, _)| *sp == diag.span) {
                annotations.push((diag.span, '^', "error occurs here".to_string()));
            }
            annotations.sort_by_key(|(sp, _, _)| sp.start);
        }

        let max_line = annotations
            .iter()
            .map(|(sp, _, _)| Self::locate_line(source, sp.start).0)
            .max()
            .unwrap_or(p_line);
        let gutter = max_line.to_string().len().max(2);

        let _ = writeln!(out, "{:width$} |", "", width = gutter + 1);
        for (sp, ch, note) in &annotations {
            let (ln, col, l_start, l_end) = Self::locate_line(source, sp.start);
            let line_text = &source[l_start..l_end];
            let raw_len = sp.end.saturating_sub(sp.start) as usize;
            let max_rem = l_end.saturating_sub(sp.start as usize).max(1);
            let caret_len = raw_len.clamp(1, max_rem);

            let _ = writeln!(out, " {:>width$} | {}", ln, line_text, width = gutter);
            let pad = col.saturating_sub(1);
            let underline: String = std::iter::repeat(*ch).take(caret_len).collect();
            let _ = writeln!(
                out,
                "{:width$} | {:pad$}{} {}",
                "",
                "",
                underline,
                note,
                width = gutter + 1,
                pad = pad
            );
        }

        if let Some(help) = &diag.help {
            let _ = writeln!(out, "{:width$} |", "", width = gutter + 1);
            let _ = writeln!(out, "{:width$} = help: {}", "", help, width = gutter + 1);
        }
        if let Some(fix) = &diag.fix {
            let _ = writeln!(
                out,
                "{:width$} = fix [{}]: `{}`",
                "",
                fix.title,
                fix.replacement.replace('\n', "\\n"),
                width = gutter + 1
            );
        }
        out
    }

    /// Formats a syntax `ParseError` with source line numbers and caret underlining.
    pub fn render_syntax(file_name: &str, source: &str, message: &str, span: Span) -> String {
        let diag = SemaDiagnostic {
            code: "E0001",
            message: message.to_string(),
            span,
            labels: Vec::new(),
            help: None,
            fix: None,
        };
        Self::render_sema(file_name, source, &diag)
    }
}
