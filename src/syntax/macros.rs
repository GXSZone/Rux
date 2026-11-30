//! Compile-time zero-overhead Rust `print!` / `println!` format string splitter, string unescaper,
//! and constant integer expression evaluator.
//!
//! Eliminates `core::fmt::Formatter` vtable bloat by decomposing standard Rust format strings
//! (`"fib = {}, total = {:?}"`) into flat `StmtView::Print` sequences at parse time.

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, ExprId, Span, SymbolId};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FormatPiece {
    Literal(String),
    Placeholder,
}

/// Unescapes standard Rust string (`"..."`) and byte-string (`b"..."`) literals.
pub(super) fn unescape_rust_str(raw: &str) -> String {
    let trimmed = raw.strip_prefix('b').unwrap_or(raw);
    let inner = if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('0') => out.push('\0'),
                Some(o) => {
                    out.push('\\');
                    out.push(o);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Evaluates a compile-time `const` integer POD expression against already-bound constants.
pub(super) fn eval_const_expr(
    table: &AstTable,
    const_values: &HashMap<SymbolId, i32>,
    id: ExprId,
) -> i32 {
    let Some((view, _)) = table.pod.expr_node(id) else {
        return 0;
    };
    match view {
        ExprView::IntLit(v) => v,
        ExprView::BoolLit(b) => i32::from(b),
        ExprView::Var(s) => const_values.get(&s).copied().unwrap_or(0),
        ExprView::Binary { op, lhs, rhs } => {
            let l = eval_const_expr(table, const_values, lhs);
            let r = eval_const_expr(table, const_values, rhs);
            match op {
                BinaryOp::Add => l.wrapping_add(r),
                BinaryOp::Sub => l.wrapping_sub(r),
                BinaryOp::Mul => l.wrapping_mul(r),
                BinaryOp::Div => if r != 0 { l.wrapping_div(r) } else { 0 },
                BinaryOp::Rem => if r != 0 { l.wrapping_rem(r) } else { 0 },
                BinaryOp::BitAnd => l & r,
                BinaryOp::BitOr => l | r,
                BinaryOp::BitXor => l ^ r,
                BinaryOp::Shl => l.wrapping_shl((r as u32) & 31),
                BinaryOp::Shr => l.wrapping_shr((r as u32) & 31),
                _ => 0,
            }
        }
        _ => 0,
    }
}

/// Lowers a parsed Rust format string + argument expressions into flat `StmtView::Print` nodes.
pub(super) fn emit_formatted_prints(
    table: &mut AstTable,
    fmt_str: &str,
    fmt_span: Span,
    full_span: Span,
    fmt_args: Vec<ExprId>,
    newline: bool,
    out: &mut Vec<(StmtView, Span)>,
) {
    let pieces = split_format_string(fmt_str);
    if fmt_args.is_empty() && !pieces.iter().any(|p| matches!(p, FormatPiece::Placeholder)) {
        let clean: String = pieces
            .into_iter()
            .filter_map(|p| match p {
                FormatPiece::Literal(s) => Some(s),
                FormatPiece::Placeholder => None,
            })
            .collect();
        let sym = table.symbols.intern(&clean);
        let val = table.pod.push_expr(ExprView::StrLit(sym), fmt_span);
        out.push((StmtView::Print { value: val, newline }, full_span));
        return;
    }

    let mut arg_iter = fmt_args.into_iter();
    let mut print_ops: Vec<ExprId> = Vec::new();
    for piece in pieces {
        match piece {
            FormatPiece::Literal(lit) => {
                if !lit.is_empty() {
                    let sym = table.symbols.intern(&lit);
                    print_ops.push(table.pod.push_expr(ExprView::StrLit(sym), fmt_span));
                }
            }
            FormatPiece::Placeholder => {
                if let Some(arg_expr) = arg_iter.next() {
                    print_ops.push(arg_expr);
                }
            }
        }
    }

    if print_ops.is_empty() {
        let sym = table.symbols.intern("");
        let val = table.pod.push_expr(ExprView::StrLit(sym), fmt_span);
        out.push((StmtView::Print { value: val, newline }, full_span));
    } else {
        let last_idx = print_ops.len() - 1;
        for (idx, val_expr) in print_ops.into_iter().enumerate() {
            out.push((
                StmtView::Print {
                    value: val_expr,
                    newline: newline && idx == last_idx,
                },
                full_span,
            ));
        }
    }
}

/// Splits an unescaped Rust format string into literal runs and `{}` / `{:?}` placeholders,
/// handling `{{` and `}}` escape pairs identically to `rustc`.
pub(super) fn split_format_string(fmt: &str) -> Vec<FormatPiece> {
    let mut pieces = Vec::new();
    let mut cur_lit = String::new();
    let mut chars = fmt.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '{' {
            if chars.peek() == Some(&'{') {
                chars.next();
                cur_lit.push('{');
                continue;
            }
            if !cur_lit.is_empty() {
                pieces.push(FormatPiece::Literal(std::mem::take(&mut cur_lit)));
            }
            for inner in chars.by_ref() {
                if inner == '}' {
                    break;
                }
            }
            pieces.push(FormatPiece::Placeholder);
        } else if c == '}' {
            if chars.peek() == Some(&'}') {
                chars.next();
            }
            cur_lit.push('}');
        } else {
            cur_lit.push(c);
        }
    }

    if !cur_lit.is_empty() {
        pieces.push(FormatPiece::Literal(cur_lit));
    }
    pieces
}
