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
    annotations.sort_by_key(|(sp, ch, _)| (sp.start, usize::from(*ch != '^'), sp.end));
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

fn char_col_offset(line_text: &str, byte_in_line: usize) -> usize {
    let mut clamped = byte_in_line.min(line_text.len());
    while clamped > 0 && !line_text.is_char_boundary(clamped) {
        clamped -= 1;
    }
    line_text[..clamped].chars().count()
}

fn render_annotation_entry(
    out: &mut String,
    source: &str,
    sp: Span,
    ch: char,
    note: &str,
    gutter: usize,
    prev_line: &mut Option<usize>,
) {
    let (ln, _byte_col, l_start, l_end) = DiagnosticRenderer::locate_line(source, sp.start);
    let line_text = &source[l_start..l_end];
    let start_in_line = (sp.start as usize).saturating_sub(l_start).min(line_text.len());
    let end_in_line = (sp.end as usize).clamp(start_in_line, line_text.len());
    let pad = char_col_offset(line_text, start_in_line);
    let end_col = char_col_offset(line_text, end_in_line);
    let caret_len = end_col.saturating_sub(pad).max(1);

    if let Some(prev) = *prev_line {
        if ln > prev + 1 {
            let _ = writeln!(out, "{:>width$}", "...", width = gutter);
        }
    }
    if *prev_line != Some(ln) {
        let _ = writeln!(out, " {:>width$} | {}", ln, line_text, width = gutter);
        *prev_line = Some(ln);
    }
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

fn render_diag_header(out: &mut String, diag: &SemaDiagnostic) {
    if let Some(_lint) = diag.lint_name {
        if diag.severity.is_warning() || !diag.code.starts_with('E') {
            let _ = writeln!(out, "{}: {}", diag.severity.as_str(), diag.message);
            return;
        }
    }
    if diag.code.is_empty() {
        let _ = writeln!(out, "{}: {}", diag.severity.as_str(), diag.message);
    } else {
        let _ = writeln!(out, "{}[{}]: {}", diag.severity.as_str(), diag.code, diag.message);
    }
}

fn render_diag_footer(out: &mut String, diag: &SemaDiagnostic, gutter: usize) {
    let has_footer = diag.help.is_some() || diag.fix.is_some() || diag.lint_name.is_some();
    if has_footer {
        let _ = writeln!(out, "{:width$} |", "", width = gutter + 1);
    }
    if let Some(help) = &diag.help {
        let _ = writeln!(out, "{:width$} = help: {}", "", help, width = gutter + 1);
    }
    if let Some(fix) = &diag.fix {
        let _ = writeln!(
            out,
            "{:width$} = suggestion [{}]: `{}`",
            "",
            fix.title,
            fix.replacement.replace('\n', "\\n"),
            width = gutter + 1
        );
    }
    if let Some(lint) = diag.lint_name {
        let tag = if diag.severity.is_warning() { "warn" } else { "deny" };
        let _ = writeln!(out, "{:width$} = note: #[{}({})]", "", tag, lint, width = gutter + 1);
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
        render_diag_header(&mut out, diag);
        let _ = writeln!(out, "  --> {}:{}:{}", file_name, p_line, p_col);

        let annotations = collect_sorted_annotations(diag);
        let gutter = compute_gutter(source, p_line, &annotations);

        let _ = writeln!(out, "{:width$} |", "", width = gutter + 1);
        let mut prev_line = None;
        for (sp, ch, note) in &annotations {
            render_annotation_entry(&mut out, source, *sp, *ch, note, gutter, &mut prev_line);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sema::diag::{CodeFix, DiagSeverity, DiagnosticLabel};

    #[test]
    fn renders_multi_span_errors_and_lint_warnings_cleanly() {
        let src = "fn main() {\n    let x = 1;\n    let y = 2;\n    let z = x;\n}\n";
        let x_sp = Span::new(src.find("let x").unwrap() as u32, src.find("let x").unwrap() as u32 + 5);
        let z_sp = Span::new(src.find("let z").unwrap() as u32, src.find("let z").unwrap() as u32 + 5);
        let err = SemaDiagnostic::error("E0382", "Use of moved value `x`".into(), z_sp)
            .with_labels(vec![
                DiagnosticLabel { span: x_sp, message: "[1] value `x` moved here".into() },
                DiagnosticLabel { span: z_sp, message: "[2] value used here after move".into() },
            ])
            .with_help(Some("borrow `&x` instead".into()));
        let rendered_err = DiagnosticRenderer::render_sema("src/main.rs", src, &err);
        assert!(rendered_err.contains("error[E0382]: Use of moved value `x`"));
        assert!(rendered_err.contains("..."));
        assert!(rendered_err.contains("^^^ [2] value used here after move"));
        assert!(rendered_err.contains("--- [1] value `x` moved here"));
        assert!(rendered_err.contains("= help: borrow `&x` instead"));

        let warn = SemaDiagnostic::lint(
            "unused_variables",
            "unused_variables",
            DiagSeverity::Warning,
            "unused variable: `y`".into(),
            Span::new(src.find("y =").unwrap() as u32, src.find("y =").unwrap() as u32 + 1),
        )
        .with_fix(Some(CodeFix {
            title: "Prefix with `_`".into(),
            span: Span::new(src.find("y =").unwrap() as u32, src.find("y =").unwrap() as u32 + 1),
            replacement: "_y".into(),
        }));
        let rendered_warn = DiagnosticRenderer::render_sema("src/main.rs", src, &warn);
        assert!(rendered_warn.starts_with("warning: unused variable: `y`"));
        assert!(rendered_warn.contains("= suggestion [Prefix with `_`]: `_y`"));
        assert!(rendered_warn.contains("= note: #[warn(unused_variables)]"));
    }
}
