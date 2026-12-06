//! Rust `std::fmt` format template & specifier parser (`{}`, `{:?}`, `{:#?}`,
//! `{:x}`, `{:X}`, `{:02X}`, `{:>N}`, `{:<N}`, `{:^N}`, `{:.N}`, `{:b}`, `{:o}`,
//! `{:p}`, positional, and named placeholders) and alignment/padding emitter for
//! `rux::syntax::macro_exp`.

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::state::PodParser;

/// Selector inside a Rust format placeholder (`{}`, `{0}`, `{name}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::syntax) enum FormatSelector {
    Next,
    Positional(usize),
    Named(String),
}

/// Formatting trait / radix mode parsed from `{...}` specifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) enum FormatKind {
    Display,
    Debug,
    DebugPretty,
    LowerHex,
    UpperHex,
    LowerHexAlt,
    UpperHexAlt,
    Binary,
    Octal,
    Pointer,
}

/// Parsed format specifier options (`width`, `precision`, `zero_pad`, `align`, `fill`, `kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) struct FormatSpec {
    pub kind: FormatKind,
    pub zero_pad: bool,
    pub width: Option<usize>,
    pub precision: Option<usize>,
    pub align: Option<char>,
    pub fill: Option<char>,
}

impl Default for FormatSpec {
    #[inline]
    fn default() -> Self {
        Self {
            kind: FormatKind::Display,
            zero_pad: false,
            width: None,
            precision: None,
            align: None,
            fill: None,
        }
    }
}

impl FormatSpec {
    #[inline]
    pub(in crate::syntax) const fn is_plain_display(&self) -> bool {
        matches!(self.kind, FormatKind::Display)
            && !self.zero_pad
            && self.width.is_none()
            && self.precision.is_none()
            && self.align.is_none()
    }

    #[inline]
    pub(in crate::syntax) const fn needs_padding(&self) -> bool {
        matches!(self.width, Some(w) if w > 0)
    }

    #[inline]
    pub(in crate::syntax) const fn effective_fill_char(&self, is_str: bool) -> char {
        if let Some(f) = self.fill {
            return f;
        }
        if self.zero_pad && !is_str {
            return '0';
        }
        ' '
    }

    #[inline]
    pub(in crate::syntax) const fn effective_align(&self, is_str: bool) -> char {
        if let Some(a) = self.align {
            return a;
        }
        if !is_str || self.zero_pad {
            '>'
        } else {
            '<'
        }
    }
}

/// Piece of a parsed Rust format template string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::syntax) enum FormatPieceSpec {
    Literal(String),
    Placeholder {
        selector: FormatSelector,
        spec: FormatSpec,
    },
}

/// Parses a Rust format template string into literal runs, typed `{...}` placeholders,
/// and optional dynamic width selectors (`width$`, `0$`, `$`), supporting `{}`, `{:?}`,
/// `{:#?}`, `{:x}`, `{:X}`, `{:#x}`, `{:#X}`, `{:b}`, `{:o}`, `{:p}`, `{:.N}`, `{:0W}`,
/// `{:>W}`, `{:<W}`, `{:^W}`, `{:width$}`, `{:>width$}`, positional `{0}`, named `{name}`,
/// and `{{`/`}}`.
pub(in crate::syntax) fn parse_format_template_with_dyn(
    fmt: &str,
) -> Vec<(FormatPieceSpec, Option<FormatSelector>)> {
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
                pieces.push((FormatPieceSpec::Literal(std::mem::take(&mut cur_lit)), None));
            }
            let mut inside = String::new();
            for inner in chars.by_ref() {
                if inner == '}' {
                    break;
                }
                inside.push(inner);
            }
            pieces.push(parse_placeholder_inner(&inside));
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
        pieces.push((FormatPieceSpec::Literal(cur_lit), None));
    }
    pieces
}

/// Parses a Rust format template string into literal runs and typed `{...}` placeholders.
pub(in crate::syntax) fn parse_format_template(fmt: &str) -> Vec<FormatPieceSpec> {
    parse_format_template_with_dyn(fmt)
        .into_iter()
        .map(|(piece, _)| piece)
        .collect()
}

fn parse_placeholder_inner(inside: &str) -> (FormatPieceSpec, Option<FormatSelector>) {
    let (arg_part, spec_part) = match inside.split_once(':') {
        Some((a, s)) => (a.trim(), Some(s)),
        None => (inside.trim(), None),
    };
    let selector = if arg_part.is_empty() {
        FormatSelector::Next
    } else if arg_part.bytes().all(|b| b.is_ascii_digit()) {
        FormatSelector::Positional(arg_part.parse::<usize>().unwrap_or(0))
    } else {
        FormatSelector::Named(arg_part.to_string())
    };
    let (spec, width_selector) = spec_part
        .map(parse_format_spec_with_dyn)
        .unwrap_or_else(|| (FormatSpec::default(), None));
    (FormatPieceSpec::Placeholder { selector, spec }, width_selector)
}

/// Parses the specification part after `:` inside `{...}`, returning optional dynamic width selector.
pub(in crate::syntax) fn parse_format_spec_with_dyn(
    raw: &str,
) -> (FormatSpec, Option<FormatSelector>) {
    let mut spec = FormatSpec::default();
    let mut width_selector = None;
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0usize;

    // Optional `[fill]align`
    if chars.len() >= 2 && matches!(chars[1], '<' | '>' | '^') {
        spec.fill = Some(chars[0]);
        spec.align = Some(chars[1]);
        i = 2;
    } else if !chars.is_empty() && matches!(chars[0], '<' | '>' | '^') {
        spec.align = Some(chars[0]);
        i = 1;
    }

    // Optional `+` / `-` sign
    if i < chars.len() && matches!(chars[i], '+' | '-') {
        i += 1;
    }

    // Optional `#` alternate flag
    let mut alt = false;
    if i < chars.len() && chars[i] == '#' {
        alt = true;
        i += 1;
    }

    // Optional `0` zero-padding
    if i < chars.len() && chars[i] == '0' {
        spec.zero_pad = true;
        i += 1;
    }

    // Optional width: static digits or dynamic `$` / `<pos>$` / `<name>$`
    let mut w_val = 0usize;
    let mut has_w = false;
    while i < chars.len() && chars[i].is_ascii_digit() {
        has_w = true;
        w_val = w_val * 10 + (chars[i] as usize - '0' as usize);
        i += 1;
    }
    if i < chars.len() && chars[i] == '$' {
        i += 1;
        width_selector = Some(if has_w {
            FormatSelector::Positional(w_val)
        } else {
            FormatSelector::Next
        });
    } else if has_w {
        spec.width = Some(w_val);
    } else if i < chars.len() && (chars[i].is_ascii_alphabetic() || chars[i] == '_') {
        let start = i;
        let mut j = i;
        while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
            j += 1;
        }
        if j < chars.len() && chars[j] == '$' {
            let name: String = chars[start..j].iter().collect();
            width_selector = Some(FormatSelector::Named(name));
            i = j + 1;
        }
    }

    // Optional `.N` precision
    if i < chars.len() && chars[i] == '.' {
        i += 1;
        let mut p_val = 0usize;
        let mut has_p = false;
        while i < chars.len() && chars[i].is_ascii_digit() {
            has_p = true;
            p_val = p_val * 10 + (chars[i] as usize - '0' as usize);
            i += 1;
        }
        if has_p {
            spec.precision = Some(p_val);
        }
    }

    // Optional format type suffix
    if i < chars.len() {
        spec.kind = match chars[i] {
            '?' => {
                if alt {
                    FormatKind::DebugPretty
                } else {
                    FormatKind::Debug
                }
            }
            'x' => {
                if alt {
                    FormatKind::LowerHexAlt
                } else {
                    FormatKind::LowerHex
                }
            }
            'X' => {
                if alt {
                    FormatKind::UpperHexAlt
                } else {
                    FormatKind::UpperHex
                }
            }
            'b' => FormatKind::Binary,
            'o' => FormatKind::Octal,
            'p' => FormatKind::Pointer,
            _ => FormatKind::Display,
        };
    }

    (spec, width_selector)
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn emit_push_str_lit_to_buf(
        &mut self,
        buf_sym: SymbolId,
        push_str_sym: SymbolId,
        lit: &str,
        fmt_span: Span,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        let s_var = self.table.pod.push_expr(ExprView::Var(buf_sym), fmt_span);
        let lit_sym = self.table.symbols.intern(lit);
        let lit_e = self.table.pod.push_expr(ExprView::StrLit(lit_sym), fmt_span);
        let (ls, lc) = self.table.pod.push_expr_list(&[s_var, lit_e]);
        let c = self.table.pod.push_expr(
            ExprView::Call {
                callee: push_str_sym,
                list_start: ls,
                arg_count: lc,
            },
            full_sp,
        );
        out.push((StmtView::Expr(c), full_sp));
    }

    fn emit_pad_loop(
        &mut self,
        buf_sym: SymbolId,
        push_str_sym: SymbolId,
        fill_str: &str,
        count_expr: ExprId,
        fmt_span: Span,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        let rem_sym = self.fresh_synth_sym("pad_rem");
        out.push((
            StmtView::Let {
                name: rem_sym,
                mutable: true,
                ty: TypeId::I32,
                init: count_expr,
            },
            full_sp,
        ));
        let cond_lhs = self.table.pod.push_expr(ExprView::Var(rem_sym), fmt_span);
        let zero = self.table.pod.push_expr(ExprView::IntLit(0), fmt_span);
        let cond = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Gt,
                lhs: cond_lhs,
                rhs: zero,
            },
            fmt_span,
        );
        let mut loop_body = Vec::new();
        self.emit_push_str_lit_to_buf(
            buf_sym,
            push_str_sym,
            fill_str,
            fmt_span,
            full_sp,
            &mut loop_body,
        );
        let dec_lhs = self.table.pod.push_expr(ExprView::Var(rem_sym), fmt_span);
        let one = self.table.pod.push_expr(ExprView::IntLit(1), fmt_span);
        let dec = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Sub,
                lhs: dec_lhs,
                rhs: one,
            },
            fmt_span,
        );
        loop_body.push((
            StmtView::Assign {
                target: rem_sym,
                value: dec,
            },
            full_sp,
        ));
        let (body_start, body_len) = self.table.pod.push_stmts(&loop_body);
        out.push((
            StmtView::While {
                cond,
                body_start,
                body_len,
            },
            full_sp,
        ));
    }

    fn emit_unpadded_placeholder_to_buf(
        &mut self,
        buf_sym: SymbolId,
        push_str_sym: SymbolId,
        push_int_sym: SymbolId,
        expr: ExprId,
        is_str: bool,
        spec: FormatSpec,
        fmt_span: Span,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        if spec.is_plain_display() || (matches!(spec.kind, FormatKind::Display) && spec.precision.is_none()) {
            if is_str {
                let pass_e = match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                    Some(ExprView::Var(sym)) => self.table.pod.push_expr(
                        ExprView::Borrow {
                            kind: BorrowKind::Shared,
                            target: sym,
                        },
                        fmt_span,
                    ),
                    _ => expr,
                };
                let s_var = self.table.pod.push_expr(ExprView::Var(buf_sym), fmt_span);
                let (ls, lc) = self.table.pod.push_expr_list(&[s_var, pass_e]);
                let c = self.table.pod.push_expr(
                    ExprView::Call {
                        callee: push_str_sym,
                        list_start: ls,
                        arg_count: lc,
                    },
                    full_sp,
                );
                out.push((StmtView::Expr(c), full_sp));
            } else {
                let mut_ref = self.table.pod.push_expr(
                    ExprView::Borrow {
                        kind: BorrowKind::Mutable,
                        target: buf_sym,
                    },
                    fmt_span,
                );
                let (ls, lc) = self.table.pod.push_expr_list(&[mut_ref, expr]);
                let c = self.table.pod.push_expr(
                    ExprView::Call {
                        callee: push_int_sym,
                        list_start: ls,
                        arg_count: lc,
                    },
                    full_sp,
                );
                out.push((StmtView::Expr(c), full_sp));
            }
            return;
        }

        if matches!(spec.kind, FormatKind::Debug | FormatKind::DebugPretty) && is_str {
            self.emit_push_str_lit_to_buf(buf_sym, push_str_sym, "\"", fmt_span, full_sp, out);
            let s_var = self.table.pod.push_expr(ExprView::Var(buf_sym), fmt_span);
            let (ls, lc) = self.table.pod.push_expr_list(&[s_var, expr]);
            let c = self.table.pod.push_expr(
                ExprView::Call {
                    callee: push_str_sym,
                    list_start: ls,
                    arg_count: lc,
                },
                full_sp,
            );
            out.push((StmtView::Expr(c), full_sp));
            self.emit_push_str_lit_to_buf(buf_sym, push_str_sym, "\"", fmt_span, full_sp, out);
            return;
        }

        if matches!(
            spec.kind,
            FormatKind::LowerHexAlt | FormatKind::UpperHexAlt
        ) {
            let pfx = if spec.kind == FormatKind::LowerHexAlt {
                "0x"
            } else {
                "0X"
            };
            self.emit_push_str_lit_to_buf(buf_sym, push_str_sym, pfx, fmt_span, full_sp, out);
        }

        let helper_name = match spec.kind {
            FormatKind::Display if spec.precision.is_some() => "__rux_push_fmt_prec",
            FormatKind::Display => "__rux_push_int",
            FormatKind::Debug | FormatKind::DebugPretty => "__rux_push_debug",
            FormatKind::LowerHex | FormatKind::LowerHexAlt => "__rux_push_hex_lower",
            FormatKind::UpperHex | FormatKind::UpperHexAlt => "__rux_push_hex_upper",
            FormatKind::Binary => "__rux_push_bin",
            FormatKind::Octal => "__rux_push_oct",
            FormatKind::Pointer => "__rux_push_ptr",
        };
        let helper_sym = self.table.symbols.intern(helper_name);
        let mut_ref = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Mutable,
                target: buf_sym,
            },
            fmt_span,
        );
        let extra = spec
            .precision
            .or(spec.width)
            .map(|n| self.table.pod.push_expr(ExprView::IntLit(n as i32), fmt_span));
        let (ls, lc) = if let Some(ex) = extra {
            self.table.pod.push_expr_list(&[mut_ref, expr, ex])
        } else {
            self.table.pod.push_expr_list(&[mut_ref, expr])
        };
        let c = self.table.pod.push_expr(
            ExprView::Call {
                callee: helper_sym,
                list_start: ls,
                arg_count: lc,
            },
            full_sp,
        );
        out.push((StmtView::Expr(c), full_sp));
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::syntax) fn emit_spec_placeholder(
        &mut self,
        buf_sym: SymbolId,
        push_str_sym: SymbolId,
        push_int_sym: SymbolId,
        expr: ExprId,
        is_str: bool,
        spec: FormatSpec,
        width_expr: Option<ExprId>,
        fmt_span: Span,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        if !spec.needs_padding() && width_expr.is_none() {
            self.emit_unpadded_placeholder_to_buf(
                buf_sym,
                push_str_sym,
                push_int_sym,
                expr,
                is_str,
                spec,
                fmt_span,
                full_sp,
                out,
            );
            return;
        }

        let width = spec.width.unwrap_or(0) as i32;
        let fill_ch = spec.effective_fill_char(is_str);
        let align = spec.effective_align(is_str);
        let fill_str = fill_ch.to_string();

        let piece_sym = self.fresh_synth_sym("fmt_piece");
        let str_new = self.table.symbols.intern("String::new");
        let piece_init = self.table.pod.push_expr(
            ExprView::Call {
                callee: str_new,
                list_start: 0,
                arg_count: 0,
            },
            fmt_span,
        );
        out.push((
            StmtView::Let {
                name: piece_sym,
                mutable: true,
                ty: TypeId::STRING,
                init: piece_init,
            },
            full_sp,
        ));
        self.string_vars.insert(piece_sym);

        let inner_spec = FormatSpec {
            width: None,
            align: None,
            zero_pad: false,
            fill: None,
            ..spec
        };
        self.emit_unpadded_placeholder_to_buf(
            piece_sym,
            push_str_sym,
            push_int_sym,
            expr,
            is_str,
            inner_spec,
            fmt_span,
            full_sp,
            out,
        );

        let str_len_sym = self.table.symbols.intern("String::len");
        let pv = self.table.pod.push_expr(ExprView::Var(piece_sym), fmt_span);
        let (lls, llc) = self.table.pod.push_expr_list(&[pv]);
        let raw_len = self.table.pod.push_expr(
            ExprView::Call {
                callee: str_len_sym,
                list_start: lls,
                arg_count: llc,
            },
            fmt_span,
        );
        let len_i32 = self.table.pod.push_expr(
            ExprView::Cast {
                expr: raw_len,
                ty: TypeId::I32,
            },
            fmt_span,
        );
        let w_lit = if let Some(we) = width_expr {
            self.table.pod.push_expr(
                ExprView::Cast {
                    expr: we,
                    ty: TypeId::I32,
                },
                fmt_span,
            )
        } else {
            self.table.pod.push_expr(ExprView::IntLit(width), fmt_span)
        };
        let pad_expr = self.table.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Sub,
                lhs: w_lit,
                rhs: len_i32,
            },
            fmt_span,
        );

        let push_piece_to_buf = |this: &mut Self, out_vec: &mut Vec<(StmtView, Span)>| {
            let bv = this.table.pod.push_expr(ExprView::Var(buf_sym), fmt_span);
            let p_ref = this.table.pod.push_expr(
                ExprView::Borrow {
                    kind: BorrowKind::Shared,
                    target: piece_sym,
                },
                fmt_span,
            );
            let (ls, lc) = this.table.pod.push_expr_list(&[bv, p_ref]);
            let c = this.table.pod.push_expr(
                ExprView::Call {
                    callee: push_str_sym,
                    list_start: ls,
                    arg_count: lc,
                },
                full_sp,
            );
            out_vec.push((StmtView::Expr(c), full_sp));
        };

        match align {
            '<' => {
                push_piece_to_buf(self, out);
                self.emit_pad_loop(buf_sym, push_str_sym, &fill_str, pad_expr, fmt_span, full_sp, out);
            }
            '^' => {
                let pad_sym = self.fresh_synth_sym("pad_tot");
                out.push((
                    StmtView::Let {
                        name: pad_sym,
                        mutable: false,
                        ty: TypeId::I32,
                        init: pad_expr,
                    },
                    full_sp,
                ));
                let p1 = self.table.pod.push_expr(ExprView::Var(pad_sym), fmt_span);
                let two = self.table.pod.push_expr(ExprView::IntLit(2), fmt_span);
                let left_cnt = self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Div,
                        lhs: p1,
                        rhs: two,
                    },
                    fmt_span,
                );
                let p2 = self.table.pod.push_expr(ExprView::Var(pad_sym), fmt_span);
                let p3 = self.table.pod.push_expr(ExprView::Var(pad_sym), fmt_span);
                let two2 = self.table.pod.push_expr(ExprView::IntLit(2), fmt_span);
                let half = self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Div,
                        lhs: p3,
                        rhs: two2,
                    },
                    fmt_span,
                );
                let right_cnt = self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Sub,
                        lhs: p2,
                        rhs: half,
                    },
                    fmt_span,
                );
                self.emit_pad_loop(buf_sym, push_str_sym, &fill_str, left_cnt, fmt_span, full_sp, out);
                push_piece_to_buf(self, out);
                self.emit_pad_loop(buf_sym, push_str_sym, &fill_str, right_cnt, fmt_span, full_sp, out);
            }
            _ => {
                self.emit_pad_loop(buf_sym, push_str_sym, &fill_str, pad_expr, fmt_span, full_sp, out);
                push_piece_to_buf(self, out);
            }
        }
    }
}
