//! Compile-time zero-overhead Rust `print!` / `println!` format string splitter, string unescaper,
//! and constant integer expression evaluator.
//!
//! Eliminates `core::fmt::Formatter` vtable bloat by decomposing standard Rust format strings
//! (`"fib = {}, total = {:?}"`) into flat `StmtView::Print` sequences at parse time.

use crate::core::cold_meta::{Const64Kind};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::syntax) enum FormatPiece {
    Literal(String),
    Placeholder,
}

/// Unescapes standard Rust string (`"..."`) and byte-string (`b"..."`) literals.
pub(in crate::syntax) fn unescape_rust_str(raw: &str) -> String {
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

/// Evaluates a compile-time `const` 64-bit integer POD expression against already-bound constants.
pub(in crate::syntax) fn eval_const_expr64(
    table: &AstTable,
    const_values: &HashMap<SymbolId, i32>,
    const_int64_values: &HashMap<SymbolId, (u64, TypeId)>,
    id: ExprId,
) -> u64 {
    let Some((view, _)) = table.pod.expr_node(id) else {
        return 0;
    };
    match view {
        ExprView::IntLit(v) => (v as i64) as u64,
        ExprView::Int64Lit { pool_idx, .. } => table.cold.const64_bits(Const64Kind::Int, pool_idx).unwrap_or(0),
        ExprView::BoolLit(b) => u64::from(b),
        ExprView::Var(s) => const_int64_values
            .get(&s)
            .map(|&(bits, _)| bits)
            .unwrap_or_else(|| const_values.get(&s).map(|&v| (v as i64) as u64).unwrap_or(0)),
        ExprView::UnaryNeg(inner) => {
            eval_const_expr64(table, const_values, const_int64_values, inner).wrapping_neg()
        }
        ExprView::Binary { op, lhs, rhs } => {
            let l = eval_const_expr64(table, const_values, const_int64_values, lhs);
            let r = eval_const_expr64(table, const_values, const_int64_values, rhs);
            let (ls, rs) = (l as i64, r as i64);
            match op {
                BinaryOp::Add => l.wrapping_add(r),
                BinaryOp::Sub => l.wrapping_sub(r),
                BinaryOp::Mul => l.wrapping_mul(r),
                BinaryOp::Div => if rs != 0 { ls.wrapping_div(rs) as u64 } else { 0 },
                BinaryOp::Rem => if rs != 0 { ls.wrapping_rem(rs) as u64 } else { 0 },
                BinaryOp::BitAnd => l & r,
                BinaryOp::BitOr => l | r,
                BinaryOp::BitXor => l ^ r,
                BinaryOp::Shl => l.wrapping_shl((r as u32) & 63),
                BinaryOp::Shr => (ls.wrapping_shr((r as u32) & 63)) as u64,
                BinaryOp::UDiv => if r != 0 { l / r } else { 0 },
                BinaryOp::URem => if r != 0 { l % r } else { 0 },
                BinaryOp::ULt => u64::from(l < r),
                BinaryOp::ULe => u64::from(l <= r),
                BinaryOp::UGt => u64::from(l > r),
                BinaryOp::UGe => u64::from(l >= r),
                BinaryOp::UShr => l.wrapping_shr((r as u32) & 63),
                _ => 0,
            }
        }
        ExprView::Cast { expr, .. } => {
            eval_const_expr64(table, const_values, const_int64_values, expr)
        }
        _ => 0,
    }
}

/// Evaluates a compile-time `const` integer POD expression against already-bound constants.
pub(in crate::syntax) fn eval_const_expr(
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
                BinaryOp::UDiv => if r != 0 { ((l as u32) / (r as u32)) as i32 } else { 0 },
                BinaryOp::URem => if r != 0 { ((l as u32) % (r as u32)) as i32 } else { 0 },
                BinaryOp::ULt => i32::from((l as u32) < (r as u32)),
                BinaryOp::ULe => i32::from((l as u32) <= (r as u32)),
                BinaryOp::UGt => i32::from((l as u32) > (r as u32)),
                BinaryOp::UGe => i32::from((l as u32) >= (r as u32)),
                BinaryOp::UShr => ((l as u32).wrapping_shr((r as u32) & 31)) as i32,
                _ => 0,
            }
        }
        ExprView::Cast { expr, ty } => {
            let v = eval_const_expr(table, const_values, expr);
            match ty {
                TypeId::U8 => v & 0xFF,
                TypeId::U16 => v & 0xFFFF,
                _ => v,
            }
        }
        _ => 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum PrintHoistAction {
    Skip,
    Direct,
    BorrowVar(SymbolId),
}

pub(in crate::syntax) fn expr_may_have_side_effect(
    table: &AstTable,
    id: ExprId,
    depth: usize,
) -> bool {
    if depth >= 32 {
        return true;
    }
    let Some((view, _)) = table.pod.expr_node(id) else {
        return false;
    };
    match view {
        ExprView::Tombstone
        | ExprView::IntLit(_)
        | ExprView::BoolLit(_)
        | ExprView::StrLit(_)
        | ExprView::ByteStrLit(_)
        | ExprView::FloatLit { .. }
        | ExprView::Var(_)
        | ExprView::Borrow { .. }
        | ExprView::BorrowField { .. }
        | ExprView::SizeOf(_)
        | ExprView::AlignOf(_) => false,
        ExprView::Deref(e)
        | ExprView::FieldAccess { base: e, .. }
        | ExprView::ArrayIndex { index: e, .. }
        | ExprView::SliceLen(e)
        | ExprView::UnaryNeg(e)
        | ExprView::UnsafeBlock(e)
        | ExprView::RawAddrOf { target: e, .. }
        | ExprView::UnionInit { value: e, .. }
        | ExprView::Cast { expr: e, .. }
        | ExprView::Transmute { expr: e, .. }
        | ExprView::Closure { env_init: e, .. }
        | ExprView::DynCoerce { expr: e, .. }
        | ExprView::AsyncBlock { env_init: e, .. } => expr_may_have_side_effect(table, e, depth + 1),
        ExprView::Binary { lhs, rhs, .. } | ExprView::SliceIndex { base: lhs, index: rhs } => {
            expr_may_have_side_effect(table, lhs, depth + 1)
                || expr_may_have_side_effect(table, rhs, depth + 1)
        }
        ExprView::SubSlice { base, start, end } => {
            expr_may_have_side_effect(table, base, depth + 1)
                || expr_may_have_side_effect(table, start, depth + 1)
                || expr_may_have_side_effect(table, end, depth + 1)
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
        | ExprView::TupleLit {
            list_start,
            list_len,
        } => table
            .pod
            .expr_list(list_start, list_len)
            .iter()
            .any(|&sub| expr_may_have_side_effect(table, sub, depth + 1)),
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => table
            .pod
            .expr_list(list_start, payload_len as u16)
            .iter()
            .any(|&sub| expr_may_have_side_effect(table, sub, depth + 1)),
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            if matches!(
                table.symbols.resolve(callee),
                "HashMap::index"
                    | "HashMap::get"
                    | "__elem_borrow"
                    | "String::len"
                    | "String::is_empty"
                    | "String::as_str"
                    | "String::as_bytes"
                    | "Vec::len"
                    | "Vec::is_empty"
                    | "HashMap::len"
                    | "HashMap::is_empty"
                    | "HashMap::contains_key"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
            ) {
                table
                    .pod
                    .expr_list(list_start, arg_count)
                    .iter()
                    .any(|&a| expr_may_have_side_effect(table, a, depth + 1))
            } else {
                true
            }
        }
        ExprView::If { .. }
        | ExprView::Match { .. }
        | ExprView::Try(_)
        | ExprView::Block { .. }
        | ExprView::InlineAsm(_)
        | ExprView::FnPtrCall { .. }
        | ExprView::DynCall { .. }
        | ExprView::Await { .. } => true,
        ExprView::Int64Lit { .. } => false,
    }
}

/// Lowers a parsed Rust format string + argument expressions into flat `StmtView::Print` nodes.
#[allow(clippy::too_many_arguments)]
pub(in crate::syntax) fn emit_formatted_prints(
    table: &mut AstTable,
    synth_counter: &mut u32,
    fmt_str: &str,
    fmt_span: Span,
    full_span: Span,
    mut fmt_args: Vec<ExprId>,
    hoist_actions: &[PrintHoistAction],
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

    let mut has_prior_output = false;
    let mut arg_idx = 0usize;
    let mut last_hoist_idx: Option<usize> = None;
    for piece in &pieces {
        match piece {
            FormatPiece::Literal(lit) => {
                if !lit.is_empty() {
                    has_prior_output = true;
                }
            }
            FormatPiece::Placeholder => {
                if arg_idx < fmt_args.len() {
                    if has_prior_output && expr_may_have_side_effect(table, fmt_args[arg_idx], 0) {
                        last_hoist_idx = Some(arg_idx);
                    }
                    has_prior_output = true;
                    arg_idx += 1;
                }
            }
        }
    }

    if let Some(last) = last_hoist_idx {
        for (idx, arg_slot) in fmt_args.iter_mut().take(last + 1).enumerate() {
            let action = hoist_actions.get(idx).copied().unwrap_or_else(|| {
                if expr_may_have_side_effect(table, *arg_slot, 0) {
                    PrintHoistAction::Direct
                } else {
                    PrintHoistAction::Skip
                }
            });
            let arg_span = table.pod.expr_node(*arg_slot).map(|(_, s)| s).unwrap_or(fmt_span);
            let init_expr = match action {
                PrintHoistAction::Skip => continue,
                PrintHoistAction::Direct => *arg_slot,
                PrintHoistAction::BorrowVar(src_sym) => table.pod.push_expr(
                    ExprView::Borrow {
                        kind: BorrowKind::Shared,
                        target: src_sym,
                    },
                    arg_span,
                ),
            };
            let sym = table
                .symbols
                .intern(&format!("__fmt_arg_{}", *synth_counter));
            *synth_counter += 1;
            out.push((
                StmtView::Let {
                    name: sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: init_expr,
                },
                full_span,
            ));
            *arg_slot = table.pod.push_expr(ExprView::Var(sym), arg_span);
        }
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
pub(in crate::syntax) fn split_format_string(fmt: &str) -> Vec<FormatPiece> {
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

/// Lowers `format!(fmt, args...)` into a zero-vtable `String::new()` + `push_str` / `__rux_push_int`
/// builder sequence emitted into `out`.
pub(in crate::syntax) fn emit_format_string_builder(
    table: &mut AstTable,
    fmt_str: &str,
    fmt_span: Span,
    full_span: Span,
    args: &[(ExprId, bool)],
    tmp_sym: SymbolId,
    out: &mut Vec<(StmtView, Span)>,
) {
    let str_new = table.symbols.intern("String::new");
    let init_call = table.pod.push_expr(
        ExprView::Call {
            callee: str_new,
            list_start: 0,
            arg_count: 0,
        },
        fmt_span,
    );
    out.push((
        StmtView::Let {
            name: tmp_sym,
            mutable: true,
            ty: TypeId::STRING,
            init: init_call,
        },
        full_span,
    ));

    let push_str_sym = table.symbols.intern("String::push_str");
    let push_int_sym = table.symbols.intern("__rux_push_int");
    let pieces = split_format_string(fmt_str);
    let mut arg_iter = args.iter().copied();
    for piece in pieces {
        match piece {
            FormatPiece::Literal(lit) => {
                if !lit.is_empty() {
                    let s_var = table.pod.push_expr(ExprView::Var(tmp_sym), fmt_span);
                    let lit_sym = table.symbols.intern(&lit);
                    let lit_e = table.pod.push_expr(ExprView::StrLit(lit_sym), fmt_span);
                    let (ls, lc) = table.pod.push_expr_list(&[s_var, lit_e]);
                    let c = table.pod.push_expr(
                        ExprView::Call {
                            callee: push_str_sym,
                            list_start: ls,
                            arg_count: lc,
                        },
                        full_span,
                    );
                    out.push((StmtView::Expr(c), full_span));
                }
            }
            FormatPiece::Placeholder => {
                if let Some((arg_e, is_str)) = arg_iter.next() {
                    if is_str {
                        let pass_e = match table.pod.expr_node(arg_e).map(|(v, _)| v) {
                            Some(ExprView::Var(sym)) => table.pod.push_expr(
                                ExprView::Borrow {
                                    kind: BorrowKind::Shared,
                                    target: sym,
                                },
                                fmt_span,
                            ),
                            _ => arg_e,
                        };
                        let s_var = table.pod.push_expr(ExprView::Var(tmp_sym), fmt_span);
                        let (ls, lc) = table.pod.push_expr_list(&[s_var, pass_e]);
                        let c = table.pod.push_expr(
                            ExprView::Call {
                                callee: push_str_sym,
                                list_start: ls,
                                arg_count: lc,
                            },
                            full_span,
                        );
                        out.push((StmtView::Expr(c), full_span));
                    } else {
                        let mut_ref = table.pod.push_expr(
                            ExprView::Borrow {
                                kind: BorrowKind::Mutable,
                                target: tmp_sym,
                            },
                            fmt_span,
                        );
                        let (ls, lc) = table.pod.push_expr_list(&[mut_ref, arg_e]);
                        let c = table.pod.push_expr(
                            ExprView::Call {
                                callee: push_int_sym,
                                list_start: ls,
                                arg_count: lc,
                            },
                            full_span,
                        );
                        out.push((StmtView::Expr(c), full_span));
                    }
                }
            }
        }
    }
}
