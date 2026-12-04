//! # DP3 `sema::json_diag` — Rustc-Compatible `--error-format=json` Diagnostic Formatter
//!
//! Formats [`SemaDiagnostic`], syntax parse errors, and emitted artifact notices into
//! single-line NDJSON records matching Cargo's `rustc` JSON diagnostic parser.

use super::{DiagnosticRenderer, SemaDiagnostic};
use crate::core::Span;
use std::fmt::Write as _;
use std::path::Path;

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

fn push_json_code(out: &mut String, code: Option<&str>) {
    match code {
        Some(c) if !c.is_empty() => {
            out.push_str("{\"code\":");
            push_json_str(out, c);
            out.push_str(",\"explanation\":null}");
        }
        _ => out.push_str("null"),
    }
}

fn push_json_diag_prefix(out: &mut String, message: &str, code: Option<&str>, level: &str) {
    out.push_str("{\"$message_type\":\"diagnostic\",\"message\":");
    push_json_str(out, message);
    out.push_str(",\"code\":");
    push_json_code(out, code);
    out.push_str(",\"level\":");
    push_json_str(out, level);
}

fn char_col_1based(line: &str, byte_in_line: usize) -> usize {
    let clamped = byte_in_line.min(line.len());
    line[..clamped].chars().count() + 1
}

struct SpanMetrics<'a> {
    start_b: usize,
    end_b: usize,
    line_start: usize,
    line_end: usize,
    col_start: usize,
    col_end: usize,
    hl_end: usize,
    line_text: &'a str,
}

fn compute_span_metrics<'a>(source: &'a str, span: Span) -> SpanMetrics<'a> {
    let start_b = (span.start as usize).min(source.len());
    let end_b = (span.end as usize).clamp(start_b, source.len());
    let (line_start, _, l_start_b, l_end_b) = DiagnosticRenderer::locate_line(source, start_b as u32);
    let (line_end, _, end_line_start_b, _) = DiagnosticRenderer::locate_line(source, end_b as u32);
    let line_text = &source[l_start_b..l_end_b];
    let col_start = char_col_1based(line_text, start_b.saturating_sub(l_start_b));
    let col_end = if line_end == line_start {
        let raw_end = char_col_1based(line_text, end_b.saturating_sub(l_start_b));
        raw_end.max(col_start + usize::from(end_b > start_b))
    } else {
        let end_line_text = &source[end_line_start_b..end_b.min(source.len())];
        end_line_text.chars().count() + 1
    };
    let hl_end = if line_end == line_start {
        col_end
    } else {
        line_text.chars().count() + 1
    };
    SpanMetrics {
        start_b,
        end_b,
        line_start,
        line_end,
        col_start,
        col_end,
        hl_end,
        line_text,
    }
}

fn push_json_span_text(out: &mut String, line_text: &str, col_start: usize, hl_end: usize) {
    out.push_str(",\"text\":[{\"text\":");
    push_json_str(out, line_text);
    let _ = write!(
        out,
        ",\"highlight_start\":{},\"highlight_end\":{}}}]",
        col_start, hl_end
    );
}

fn push_json_span_suggestion(
    out: &mut String,
    label: Option<&str>,
    suggested_replacement: Option<&str>,
) {
    out.push_str(",\"label\":");
    push_json_opt_str(out, label);
    out.push_str(",\"suggested_replacement\":");
    push_json_opt_str(out, suggested_replacement);
    out.push_str(",\"suggestion_applicability\":");
    push_json_opt_str(out, suggested_replacement.map(|_| "MachineApplicable"));
}

fn push_json_span(
    out: &mut String,
    file_name: &str,
    source: &str,
    span: Span,
    is_primary: bool,
    label: Option<&str>,
    suggested_replacement: Option<&str>,
) {
    let m = compute_span_metrics(source, span);
    out.push('{');
    out.push_str("\"file_name\":");
    push_json_str(out, file_name);
    let _ = write!(
        out,
        ",\"byte_start\":{},\"byte_end\":{},\"line_start\":{},\"line_end\":{},\"column_start\":{},\"column_end\":{},\"is_primary\":{}",
        m.start_b, m.end_b, m.line_start, m.line_end, m.col_start, m.col_end, is_primary
    );
    push_json_span_text(out, m.line_text, m.col_start, m.hl_end);
    push_json_span_suggestion(out, label, suggested_replacement);
    out.push_str(",\"expansion\":null}");
}

fn push_json_child_msg(
    out: &mut String,
    first: &mut bool,
    level: &str,
    message: &str,
    span_entry: Option<(&str, &str, Span, &str, &str)>,
) {
    if !*first {
        out.push(',');
    }
    *first = false;
    out.push_str("{\"$message_type\":\"diagnostic\",\"message\":");
    push_json_str(out, message);
    out.push_str(",\"code\":null,\"level\":");
    push_json_str(out, level);
    out.push_str(",\"spans\":[");
    if let Some((file_name, source, sp, title, replacement)) = span_entry {
        push_json_span(out, file_name, source, sp, true, Some(title), Some(replacement));
    }
    out.push_str("],\"children\":[],\"rendered\":null}");
}

fn push_json_children(
    out: &mut String,
    file_name: &str,
    source: &str,
    diag: &SemaDiagnostic,
    level: &str,
) {
    out.push_str("],\"children\":[");
    let mut first = true;
    if let Some(help_text) = &diag.help {
        push_json_child_msg(out, &mut first, "help", help_text, None);
    }
    if let Some(lint) = diag.lint_name {
        let tag = if level == "warning" { "warn" } else { "deny" };
        let note = format!("#[{}({})]", tag, lint);
        push_json_child_msg(out, &mut first, "note", &note, None);
    }
    if let Some(fix) = &diag.fix {
        let msg = format!("suggestion: {}", fix.title);
        push_json_child_msg(
            out,
            &mut first,
            "help",
            &msg,
            Some((
                file_name,
                source,
                fix.span,
                fix.title.as_str(),
                fix.replacement.as_str(),
            )),
        );
    }
    out.push_str("],\"rendered\":");
}

fn format_plain_rendered(level: &str, code: Option<&str>, message: &str) -> String {
    match code {
        Some(c) if !c.is_empty() => format!("{}[{}]: {}\n", level, c, message),
        _ => format!("{}: {}\n", level, message),
    }
}

/// Formats a [`SemaDiagnostic`] as a single-line Cargo/rustc `--error-format=json` record.
pub fn format_json_diagnostic(
    file_name: &str,
    source: &str,
    diag: &SemaDiagnostic,
    level: &str,
) -> String {
    let rendered = DiagnosticRenderer::render_sema(file_name, source, diag);
    let mut out = String::with_capacity(rendered.len() + 256);
    let effective_code = if !diag.code.is_empty() {
        Some(diag.code)
    } else {
        diag.lint_name
    };
    push_json_diag_prefix(&mut out, &diag.message, effective_code, level);
    out.push_str(",\"spans\":[");

    let primary_label = diag
        .labels
        .iter()
        .find(|l| l.span == diag.span)
        .map(|l| l.message.as_str())
        .unwrap_or(diag.message.as_str());
    let replacement = diag.fix.as_ref().map(|f| f.replacement.as_str());
    push_json_span(
        &mut out,
        file_name,
        source,
        diag.span,
        true,
        Some(primary_label),
        replacement,
    );
    let mut skipped_primary = false;
    for lbl in &diag.labels {
        if !skipped_primary && lbl.span == diag.span && lbl.message == primary_label {
            skipped_primary = true;
            continue;
        }
        out.push(',');
        push_json_span(
            &mut out,
            file_name,
            source,
            lbl.span,
            false,
            Some(lbl.message.as_str()),
            None,
        );
    }
    push_json_children(&mut out, file_name, source, diag, level);
    push_json_str(&mut out, &rendered);
    out.push('}');
    out
}

/// Formats a syntax parse error as a single-line Cargo/rustc `--error-format=json` record.
pub fn format_json_syntax_diagnostic(
    file_name: &str,
    source: &str,
    message: &str,
    span: Span,
) -> String {
    let diag = SemaDiagnostic::error("E0001", message.to_string(), span);
    format_json_diagnostic(file_name, source, &diag, "error")
}

/// Formats an un-spanned summary/driver error or warning as a single-line JSON diagnostic.
pub fn format_json_message(level: &str, code: Option<&str>, message: &str) -> String {
    let mut out = String::with_capacity(message.len() + 128);
    push_json_diag_prefix(&mut out, message, code, level);
    out.push_str(",\"spans\":[],\"children\":[],\"rendered\":");
    let rendered = format_plain_rendered(level, code, message);
    push_json_str(&mut out, &rendered);
    out.push('}');
    out
}

/// Formats a Cargo/rustc `--error-format=json` artifact emission notice.
///
/// `emit_kind` is typically `"dep-info"`, `"metadata"`, or `"link"`.
pub fn format_json_artifact_notice(artifact_path: &Path, emit_kind: &str) -> String {
    let mut out = String::with_capacity(96);
    out.push_str("{\"$message_type\":\"artifact\",\"artifact\":");
    push_json_str(&mut out, &artifact_path.to_string_lossy());
    out.push_str(",\"emit\":");
    push_json_str(&mut out, emit_kind);
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sema::diagnostic::{CodeFix, DiagnosticLabel};

    #[test]
    fn json_diagnostic_emits_single_line_with_spans_and_rendered() {
        let src = "fn main() {\n    let x: i32 = true;\n}\n";
        let start = src.find("true").unwrap() as u32;
        let lbl_start = src.find("i32").unwrap() as u32;
        let diag = SemaDiagnostic::error(
            "E0308",
            "mismatched types: expected `i32`, found `bool`".into(),
            Span::new(start, start + 4),
        )
        .with_labels(vec![DiagnosticLabel {
            span: Span::new(lbl_start, lbl_start + 3),
            message: "expected due to this".into(),
        }])
        .with_help(Some("use an integer literal".into()))
        .with_fix(Some(CodeFix {
            title: "replace with 1".into(),
            span: Span::new(start, start + 4),
            replacement: "1".into(),
        }));

        let json = format_json_diagnostic("src/main.rs", src, &diag, "error");
        assert!(!json.contains('\n'), "must be single-line NDJSON");
        assert!(json.contains("\"$message_type\":\"diagnostic\""));
        assert!(json.contains("\"code\":{\"code\":\"E0308\",\"explanation\":null}"));
        assert!(json.contains("\"level\":\"error\""));
        assert!(json.contains("\"line_start\":2"));
        assert!(json.contains("\"is_primary\":true"));
        assert!(json.contains("\"is_primary\":false"));
        assert!(json.contains("\"suggested_replacement\":\"1\""));
        assert!(json.contains("\"level\":\"help\""));
        assert!(json.contains("\"rendered\":"));
    }

    #[test]
    fn json_warning_lint_emits_warn_note_child_and_warning_level() {
        let src = "fn main() {\n    let unused_val = 1;\n}\n";
        let start = src.find("unused_val").unwrap() as u32;
        let diag = SemaDiagnostic::lint(
            "unused_variables",
            "unused_variables",
            crate::sema::diag::DiagSeverity::Warning,
            "unused variable: `unused_val`".into(),
            Span::new(start, start + 10),
        )
        .with_help(Some(
            "if this is intentional, prefix it with an underscore: `_unused_val`".into(),
        ))
        .with_fix(Some(CodeFix {
            title: "Prefix with `_`".into(),
            span: Span::new(start, start + 10),
            replacement: "_unused_val".into(),
        }));

        let json = format_json_diagnostic("src/main.rs", src, &diag, "warning");
        assert!(!json.contains('\n'));
        assert!(json.contains("\"level\":\"warning\""));
        assert!(json.contains("\"code\":{\"code\":\"unused_variables\",\"explanation\":null}"));
        assert!(json.contains("\"level\":\"note\""));
        assert!(json.contains("#[warn(unused_variables)]"));
        assert!(json.contains("\"level\":\"help\""));
        assert!(json.contains("suggestion: Prefix with `_`"));
        assert!(json.contains("\"column_start\":9"));
        assert!(json.contains("\"column_end\":19"));
    }

    #[test]
    fn json_artifact_notice_escapes_windows_backslashes() {
        let line = format_json_artifact_notice(
            Path::new("C:\\work\\target\\debug\\deps\\app.exe"),
            "link",
        );
        assert!(!line.contains('\n'));
        assert_eq!(
            line,
            "{\"$message_type\":\"artifact\",\"artifact\":\"C:\\\\work\\\\target\\\\debug\\\\deps\\\\app.exe\",\"emit\":\"link\"}"
        );
    }
}
