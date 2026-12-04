//! Multi-span causal source snippet renderer and Damerau-Levenshtein typo suggester.

use super::SemaDiagnostic;
use crate::core::Span;
use std::fmt::Write as _;

fn init_edit_matrix(m: usize, n: usize) -> (usize, Vec<usize>) {
    let width = n + 1;
    let mut dp = vec![0usize; (m + 1) * width];
    for i in 0..=m {
        dp[i * width] = i;
    }
    for j in 0..=n {
        dp[j] = j;
    }
    (width, dp)
}

fn dp_step_cell(
    dp: &[usize],
    width: usize,
    ca: &[char],
    cb: &[char],
    i: usize,
    j: usize,
) -> usize {
    let cost = usize::from(ca[i - 1] != cb[j - 1]);
    let del = dp[(i - 1) * width + j] + 1;
    let ins = dp[i * width + (j - 1)] + 1;
    let sub = dp[(i - 1) * width + (j - 1)] + cost;
    let mut best = del.min(ins).min(sub);
    if i > 1 && j > 1 && ca[i - 1] == cb[j - 2] && ca[i - 2] == cb[j - 1] {
        best = best.min(dp[(i - 2) * width + (j - 2)] + 1);
    }
    best
}

/// Computes optimal Damerau-Levenshtein edit distance (insertions, deletions, substitutions, adjacent transpositions).
pub fn edit_distance(a: &str, b: &str) -> usize {
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    let (m, n) = (ca.len(), cb.len());
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let (width, mut dp) = init_edit_matrix(m, n);
    for i in 1..=m {
        for j in 1..=n {
            dp[i * width + j] = dp_step_cell(&dp, width, &ca, &cb, i, j);
        }
    }
    dp[m * width + n]
}

fn candidate_edit_score(
    cand: &str,
    typo: &str,
    max_dist: usize,
    best_dist: Option<usize>,
) -> Option<usize> {
    if cand.is_empty() || cand == typo || cand == "<unknown>" {
        return None;
    }
    if cand.len().abs_diff(typo.len()) > max_dist {
        return None;
    }
    let dist = edit_distance(typo, cand);
    if dist > max_dist {
        return None;
    }
    if matches!(best_dist, Some(prev) if dist >= prev) {
        return None;
    }
    Some(dist)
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
        if let Some(dist) = candidate_edit_score(cand, typo, max_dist, best.map(|(_, d)| d)) {
            best = Some((cand, dist));
        }
    }
    best.map(|(s, _)| s)
}

fn collect_sorted_annotations(diag: &SemaDiagnostic) -> Vec<(Span, char, String)> {
    let mut annotations: Vec<(Span, char, String)> = Vec::with_capacity(diag.labels.len() + 1);
    if diag.labels.is_empty() {
        annotations.push((diag.span, '^', diag.message.clone()));
        return annotations;
    }
    for lbl in &diag.labels {
        let marker = if lbl.span == diag.span { '^' } else { '-' };
        annotations.push((lbl.span, marker, lbl.message.clone()));
    }
    if !annotations.iter().any(|(sp, _, _)| *sp == diag.span) {
        let fallback = if diag.severity.is_warning() {
            "warning emitted here"
        } else {
            "error occurs here"
        };
        annotations.push((diag.span, '^', fallback.to_string()));
    }
    annotations.sort_by_key(|(sp, _, _)| sp.start);
    annotations
}

fn compute_gutter(source: &str, default_line: usize, annotations: &[(Span, char, String)]) -> usize {
    let max_line = annotations
        .iter()
        .map(|(sp, _, _)| DiagnosticRenderer::locate_line(source, sp.start).0)
        .max()
        .unwrap_or(default_line);
    max_line.to_string().len().max(2)
}

fn render_annotation_entry(
    out: &mut String,
    source: &str,
    sp: Span,
    ch: char,
    note: &str,
    gutter: usize,
) {
    let (ln, col, l_start, l_end) = DiagnosticRenderer::locate_line(source, sp.start);
    let line_text = &source[l_start..l_end];
    let raw_len = sp.end.saturating_sub(sp.start) as usize;
    let max_rem = l_end.saturating_sub(sp.start as usize).max(1);
    let caret_len = raw_len.clamp(1, max_rem);

    let _ = writeln!(out, " {:>width$} | {}", ln, line_text, width = gutter);
    let pad = col.saturating_sub(1);
    let underline: String = std::iter::repeat(ch).take(caret_len).collect();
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

fn render_diag_footer(out: &mut String, diag: &SemaDiagnostic, gutter: usize) {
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
        if diag.code.is_empty() {
            let _ = writeln!(out, "{}: {}", diag.severity.as_str(), diag.message);
        } else {
            let _ = writeln!(out, "{}[{}]: {}", diag.severity.as_str(), diag.code, diag.message);
        }
        let _ = writeln!(out, "  --> {}:{}:{}", file_name, p_line, p_col);

        let annotations = collect_sorted_annotations(diag);
        let gutter = compute_gutter(source, p_line, &annotations);

        let _ = writeln!(out, "{:width$} |", "", width = gutter + 1);
        for (sp, ch, note) in &annotations {
            render_annotation_entry(&mut out, source, *sp, *ch, note, gutter);
        }
        render_diag_footer(&mut out, diag, gutter);
        out
    }

    /// Formats a syntax `ParseError` with source line numbers and caret underlining.
    pub fn render_syntax(file_name: &str, source: &str, message: &str, span: Span) -> String {
        let diag = SemaDiagnostic::error("E0001", message.to_string(), span);
        Self::render_sema(file_name, source, &diag)
    }
}
