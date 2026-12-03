//! Format specifier parser, positional/named argument resolver, and upgraded
//! macro expansion (`format!`, `println!`, `eprintln!`, `write!`, `writeln!`,
//! `panic!`, `vec!`, and `thread_local!`) for `rux::syntax`.

use super::legacy_builtin::{
    emit_format_string_builder, emit_formatted_prints, unescape_rust_str, PrintHoistAction,
};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::{ParseError, PodParser};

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

/// Parsed format specifier options (`width`, `precision`, `zero_pad`, `align`, `kind`).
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

/// Parses a Rust format template string into literal runs and typed `{...}` placeholders,
/// supporting `{}`, `{:?}`, `{:#?}`, `{:x}`, `{:X}`, `{:#x}`, `{:#X}`, `{:b}`, `{:o}`,
/// `{:p}`, `{:.N}`, `{:0W}`, `{:>W}`, positional `{0}`, named `{name}`, and `{{`/`}}`.
pub(in crate::syntax) fn parse_format_template(fmt: &str) -> Vec<FormatPieceSpec> {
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
                pieces.push(FormatPieceSpec::Literal(std::mem::take(&mut cur_lit)));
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
        pieces.push(FormatPieceSpec::Literal(cur_lit));
    }
    pieces
}

fn parse_placeholder_inner(inside: &str) -> FormatPieceSpec {
    let (arg_part, spec_part) = match inside.split_once(':') {
        Some((a, s)) => (a.trim(), Some(s.trim())),
        None => (inside.trim(), None),
    };
    let selector = if arg_part.is_empty() {
        FormatSelector::Next
    } else if arg_part.bytes().all(|b| b.is_ascii_digit()) {
        FormatSelector::Positional(arg_part.parse::<usize>().unwrap_or(0))
    } else {
        FormatSelector::Named(arg_part.to_string())
    };
    let spec = spec_part.map(parse_format_spec).unwrap_or_default();
    FormatPieceSpec::Placeholder { selector, spec }
}

fn parse_format_spec(raw: &str) -> FormatSpec {
    let mut spec = FormatSpec::default();
    let bytes = raw.as_bytes();
    let mut i = 0usize;

    // Optional `[fill]align`
    if bytes.len() >= 2 && matches!(bytes[1], b'<' | b'>' | b'^') {
        spec.fill = Some(bytes[0] as char);
        spec.align = Some(bytes[1] as char);
        i = 2;
    } else if !bytes.is_empty() && matches!(bytes[0], b'<' | b'>' | b'^') {
        spec.align = Some(bytes[0] as char);
        i = 1;
    }

    // Optional `+` / `-` sign
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }

    // Optional `#` alternate flag
    let mut alt = false;
    if i < bytes.len() && bytes[i] == b'#' {
        alt = true;
        i += 1;
    }

    // Optional `0` zero-padding
    if i < bytes.len() && bytes[i] == b'0' {
        spec.zero_pad = true;
        i += 1;
    }

    // Optional width
    let w_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > w_start {
        if let Ok(w) = raw[w_start..i].parse::<usize>() {
            spec.width = Some(w);
        }
    }

    // Optional `.N` precision
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let p_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i > p_start {
            if let Ok(p) = raw[p_start..i].parse::<usize>() {
                spec.precision = Some(p);
            }
        }
    }

    // Optional format type suffix
    if i < bytes.len() {
        spec.kind = match bytes[i] {
            b'?' => {
                if alt {
                    FormatKind::DebugPretty
                } else {
                    FormatKind::Debug
                }
            }
            b'x' => {
                if alt {
                    FormatKind::LowerHexAlt
                } else {
                    FormatKind::LowerHex
                }
            }
            b'X' => {
                if alt {
                    FormatKind::UpperHexAlt
                } else {
                    FormatKind::UpperHex
                }
            }
            b'b' => FormatKind::Binary,
            b'o' => FormatKind::Octal,
            b'p' => FormatKind::Pointer,
            _ => FormatKind::Display,
        };
    }

    spec
}

#[derive(Debug, Clone)]
struct ResolvedPlaceholder {
    expr: ExprId,
    is_str: bool,
    spec: FormatSpec,
}

enum ResolvedSegment {
    Lit(String),
    Arg(ResolvedPlaceholder),
}

/// Parsed `thread_local!` item descriptor converted into Rux struct + TLS accessor items.
#[derive(Debug, Clone)]
pub(in crate::syntax) struct ThreadLocalDecl {
    pub is_pub: bool,
    pub name: String,
    pub ty_src: String,
    pub init_src: String,
}

/// Parses `thread_local! { [pub] static NAME: TY = [const] INIT; ... }` and synthesizes
/// Rux-compatible `struct NAME` + `__rux_rt_tls_get` accessor methods.
pub(in crate::syntax) fn synthesize_thread_local_source(
    decls: &[ThreadLocalDecl],
) -> String {
    let mut out = String::new();
    for d in decls {
        let vis = if d.is_pub { "pub " } else { "" };
        out.push_str(&format!(
            "{vis}struct {name} {{ pub _tls_key: u64 }}\n\
             impl {name} {{\n\
                 pub fn __rux_tls_init() -> {ty} {{ {init} }}\n\
                 pub fn get_ptr() -> *mut u8 {{\n\
                     let mut key_slot: u64 = 0u64;\n\
                     unsafe {{ __rux_rt_tls_get(&mut key_slot as *mut u64, {name}::__rux_tls_init as usize) }}\n\
                 }}\n\
                 pub fn get() -> {ty} {{\n\
                     let p: *mut {ty} = {name}::get_ptr() as *mut {ty};\n\
                     unsafe {{ core::ptr::read(p) }}\n\
                 }}\n\
             }}\n",
            vis = vis,
            name = d.name,
            ty = d.ty_src,
            init = d.init_src,
        ));
    }
    out
}

impl<'a> PodParser<'a> {
    fn expect_macro_open_delim(&mut self) -> TokenKind {
        match self.peek().kind {
            TokenKind::LParen => {
                self.advance();
                TokenKind::RParen
            }
            TokenKind::LBracket => {
                self.advance();
                TokenKind::RBracket
            }
            TokenKind::LBrace => {
                self.advance();
                TokenKind::RBrace
            }
            _ => {
                self.expect(TokenKind::LParen, "`(`");
                TokenKind::RParen
            }
        }
    }

    fn parse_format_args_until_close(
        &mut self,
        close_kind: TokenKind,
        default_span: Span,
    ) -> (String, Span, Vec<ExprId>, Vec<(String, ExprId)>) {
        if self.peek().kind == close_kind {
            return (String::new(), default_span, Vec::new(), Vec::new());
        }
        let (fmt_str, fmt_span) = if self.peek().kind == TokenKind::StrLit {
            let (ft, ft_idx) = self.advance_idx();
            (unescape_rust_str(self.lex_at(ft_idx)), ft.span)
        } else {
            let expr = (self.parse_expr_hook)(self, 0);
            return (
                "{}".to_string(),
                self.span_of(expr),
                vec![expr],
                Vec::new(),
            );
        };

        let mut positional = Vec::new();
        let mut named = Vec::new();
        let parse_expr = self.parse_expr_hook;
        while self.peek().kind == TokenKind::Comma {
            self.advance();
            if self.peek().kind == close_kind || self.is_eof() {
                break;
            }
            if self.peek().kind == TokenKind::Ident && self.peek_n(1).kind == TokenKind::Eq {
                let (_, name_idx) = self.advance_idx();
                let arg_name = self.lex_at(name_idx).to_string();
                self.advance(); // `=`
                let val = parse_expr(self, 0);
                named.push((arg_name, val));
            } else {
                positional.push(parse_expr(self, 0));
            }
        }
        (fmt_str, fmt_span, positional, named)
    }

    fn classify_str_like_arg(&mut self, arg: ExprId, fmt_span: Span) -> (ExprId, bool) {
        let view = self.table.pod.expr_node(arg).map(|(v, _)| v);
        let is_str_lit = matches!(view, Some(ExprView::StrLit(_) | ExprView::ByteStrLit(_)));
        let is_trim_call = matches!(
            view,
            Some(ExprView::Call { callee, .. }) if self.table.symbols.resolve(callee) == "__rux_str_trim"
        );
        if is_str_lit {
            (arg, true)
        } else if self.is_string_expr(arg) || self.is_slice_expr(arg) || is_trim_call {
            match view {
                Some(ExprView::Var(s)) if self.string_vars.contains(&s) => {
                    let borrowed = self.table.pod.push_expr(
                        ExprView::Borrow {
                            kind: BorrowKind::Shared,
                            target: s,
                        },
                        fmt_span,
                    );
                    (borrowed, true)
                }
                Some(ExprView::BorrowField { base, field, .. }) => {
                    let bvar = self.table.pod.push_expr(ExprView::Var(base), fmt_span);
                    let fa = self.table.pod.push_expr(
                        ExprView::FieldAccess { base: bvar, field },
                        fmt_span,
                    );
                    (fa, true)
                }
                _ => (arg, true),
            }
        } else {
            (arg, false)
        }
    }

    fn resolve_format_segments(
        &mut self,
        pieces: &[FormatPieceSpec],
        fmt_span: Span,
        positional: &[ExprId],
        named: &[(String, ExprId)],
    ) -> Vec<ResolvedSegment> {
        let mut out = Vec::with_capacity(pieces.len());
        let mut next_pos = 0usize;
        for piece in pieces {
            match piece {
                FormatPieceSpec::Literal(s) => out.push(ResolvedSegment::Lit(s.clone())),
                FormatPieceSpec::Placeholder { selector, spec } => {
                    let raw_expr = match selector {
                        FormatSelector::Next => {
                            let e = positional.get(next_pos).copied().unwrap_or_else(|| {
                                self.table.pod.push_expr(ExprView::IntLit(0), fmt_span)
                            });
                            next_pos += 1;
                            e
                        }
                        FormatSelector::Positional(idx) => {
                            positional.get(*idx).copied().unwrap_or_else(|| {
                                self.table.pod.push_expr(ExprView::IntLit(0), fmt_span)
                            })
                        }
                        FormatSelector::Named(name) => {
                            if let Some((_, e)) = named.iter().find(|(k, _)| k == name) {
                                *e
                            } else {
                                let sym = self.table.symbols.intern(name);
                                self.table.pod.push_expr(ExprView::Var(sym), fmt_span)
                            }
                        }
                    };
                    let (expr, is_str) = self.classify_str_like_arg(raw_expr, fmt_span);
                    out.push(ResolvedSegment::Arg(ResolvedPlaceholder {
                        expr,
                        is_str,
                        spec: *spec,
                    }));
                }
            }
        }
        out
    }

    fn is_legacy_plain_format(
        pieces: &[FormatPieceSpec],
        named: &[(String, ExprId)],
    ) -> bool {
        if !named.is_empty() {
            return false;
        }
        pieces.iter().all(|p| match p {
            FormatPieceSpec::Literal(_) => true,
            FormatPieceSpec::Placeholder { selector, spec } => {
                matches!(selector, FormatSelector::Next) && spec.is_plain_display()
            }
        })
    }

    fn emit_format_segments_to_string(
        &mut self,
        segments: Vec<ResolvedSegment>,
        fmt_span: Span,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) -> SymbolId {
        let tmp_sym = self.fresh_synth_sym("fmt");
        let str_new = self.table.symbols.intern("String::new");
        let init_call = self.table.pod.push_expr(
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
            full_sp,
        ));

        let push_str_sym = self.table.symbols.intern("String::push_str");
        let push_int_sym = self.table.symbols.intern("__rux_push_int");

        for seg in segments {
            match seg {
                ResolvedSegment::Lit(lit) => {
                    if !lit.is_empty() {
                        self.emit_push_str_literal(tmp_sym, push_str_sym, &lit, fmt_span, full_sp, out);
                    }
                }
                ResolvedSegment::Arg(ph) => {
                    self.emit_formatted_placeholder(tmp_sym, push_str_sym, push_int_sym, ph, fmt_span, full_sp, out);
                }
            }
        }
        self.string_vars.insert(tmp_sym);
        tmp_sym
    }

    fn emit_push_str_literal(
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

    #[allow(clippy::too_many_arguments)]
    fn emit_formatted_placeholder(
        &mut self,
        buf_sym: SymbolId,
        push_str_sym: SymbolId,
        push_int_sym: SymbolId,
        ph: ResolvedPlaceholder,
        fmt_span: Span,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        let spec = ph.spec;
        if spec.is_plain_display() {
            if ph.is_str {
                let pass_e = match self.table.pod.expr_node(ph.expr).map(|(v, _)| v) {
                    Some(ExprView::Var(sym)) => self.table.pod.push_expr(
                        ExprView::Borrow {
                            kind: BorrowKind::Shared,
                            target: sym,
                        },
                        fmt_span,
                    ),
                    _ => ph.expr,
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
                let (ls, lc) = self.table.pod.push_expr_list(&[mut_ref, ph.expr]);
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

        if matches!(spec.kind, FormatKind::Debug | FormatKind::DebugPretty) && ph.is_str {
            self.emit_push_str_literal(buf_sym, push_str_sym, "\"", fmt_span, full_sp, out);
            let s_var = self.table.pod.push_expr(ExprView::Var(buf_sym), fmt_span);
            let (ls, lc) = self.table.pod.push_expr_list(&[s_var, ph.expr]);
            let c = self.table.pod.push_expr(
                ExprView::Call {
                    callee: push_str_sym,
                    list_start: ls,
                    arg_count: lc,
                },
                full_sp,
            );
            out.push((StmtView::Expr(c), full_sp));
            self.emit_push_str_literal(buf_sym, push_str_sym, "\"", fmt_span, full_sp, out);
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
            self.emit_push_str_literal(buf_sym, push_str_sym, pfx, fmt_span, full_sp, out);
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
            self.table.pod.push_expr_list(&[mut_ref, ph.expr, ex])
        } else {
            self.table.pod.push_expr_list(&[mut_ref, ph.expr])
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

    /// Upgraded `format!(...)` macro expression lowering supporting `{}` / `{:?}` /
    /// `{:x}` / `{:X}` / `{:.N}` and positional/named arguments.
    pub(in crate::syntax) fn parse_upgraded_format_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        let close_kind = self.expect_macro_open_delim();
        let (fmt_str, fmt_span, positional, named) =
            self.parse_format_args_until_close(close_kind, kw_tok.span);
        let close_tok = self.expect(close_kind, "closing macro delimiter");
        let full_sp = Span::new(kw_tok.span.start, close_tok.span.end);

        let pieces = parse_format_template(&fmt_str);
        if Self::is_legacy_plain_format(&pieces, &named) {
            let mut typed_args = Vec::with_capacity(positional.len());
            for arg in positional {
                typed_args.push(self.classify_str_like_arg(arg, fmt_span));
            }
            let tmp_sym = self.fresh_synth_sym("fmt");
            emit_format_string_builder(
                &mut self.table,
                &fmt_str,
                fmt_span,
                full_sp,
                &typed_args,
                tmp_sym,
                &mut self.pending_stmts,
            );
            self.string_vars.insert(tmp_sym);
            return self.table.pod.push_expr(ExprView::Var(tmp_sym), full_sp);
        }

        let segments = self.resolve_format_segments(&pieces, fmt_span, &positional, &named);
        let mut stmts = Vec::new();
        let tmp_sym = self.emit_format_segments_to_string(segments, fmt_span, full_sp, &mut stmts);
        self.pending_stmts.extend(stmts);
        self.table.pod.push_expr(ExprView::Var(tmp_sym), full_sp)
    }

    /// Upgraded `print!` / `println!` statement expansion preserving zero-bloat `#![no_std]`
    /// `StmtView::Print` fast paths while supporting `{:?}` / `{:x}` / `{:X}` / `{:.N}` /
    /// positional / named arguments.
    pub(in crate::syntax) fn expand_upgraded_print_macro(
        &mut self,
        kw: Token,
        newline: bool,
        stderr: bool,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        if self.peek().kind == TokenKind::Bang {
            self.advance();
        }
        let close_kind = self.expect_macro_open_delim();
        if self.peek().kind == close_kind {
            let rp = self.advance();
            let semi_end = self.consume_optional_semi(rp.span.end);
            let empty_sym = self.table.symbols.intern("");
            let empty_expr = self.table.pod.push_expr(ExprView::StrLit(empty_sym), kw.span);
            let full_sp = Span::new(kw.span.start, semi_end);
            self.emit_print_or_eprint_final(empty_expr, newline, stderr, full_sp, out);
            return;
        }

        let (fmt_str, fmt_span, positional, named) =
            self.parse_format_args_until_close(close_kind, kw.span);
        let close_tok = self.expect(close_kind, "closing macro delimiter");
        let semi_end = self.consume_optional_semi(close_tok.span.end);
        let full_sp = Span::new(kw.span.start, semi_end);
        out.extend(self.pending_stmts.drain(..));

        let pieces = parse_format_template(&fmt_str);
        let all_plain = pieces.iter().all(|p| match p {
            FormatPieceSpec::Literal(_) => true,
            FormatPieceSpec::Placeholder { spec, .. } => spec.is_plain_display(),
        });

        if !stderr && all_plain {
            let segments = self.resolve_format_segments(&pieces, fmt_span, &positional, &named);
            let mut normalized_fmt = String::new();
            let mut resolved_args = Vec::new();
            for seg in segments {
                match seg {
                    ResolvedSegment::Lit(lit) => {
                        for ch in lit.chars() {
                            match ch {
                                '{' => normalized_fmt.push_str("{{"),
                                '}' => normalized_fmt.push_str("}}"),
                                _ => normalized_fmt.push(ch),
                            }
                        }
                    }
                    ResolvedSegment::Arg(ph) => {
                        normalized_fmt.push_str("{}");
                        resolved_args.push(ph.expr);
                    }
                }
            }
            let hoist_actions: Vec<PrintHoistAction> = resolved_args
                .iter()
                .map(|&arg| self.classify_print_hoist_for_format(arg))
                .collect();
            emit_formatted_prints(
                &mut self.table,
                &mut self.synth_counter,
                &normalized_fmt,
                fmt_span,
                full_sp,
                resolved_args,
                &hoist_actions,
                newline,
                out,
            );
            return;
        }

        let segments = self.resolve_format_segments(&pieces, fmt_span, &positional, &named);
        let tmp_sym = self.emit_format_segments_to_string(segments, fmt_span, full_sp, out);
        let val_expr = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: tmp_sym,
            },
            fmt_span,
        );
        self.emit_print_or_eprint_final(val_expr, newline, stderr, full_sp, out);
    }

    fn emit_print_or_eprint_final(
        &mut self,
        val_expr: ExprId,
        newline: bool,
        stderr: bool,
        full_sp: Span,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        if !stderr {
            out.push((
                StmtView::Print {
                    value: val_expr,
                    newline,
                },
                full_sp,
            ));
            return;
        }
        let callee = self.table.symbols.intern("__rux_eprint");
        let nl_expr = self.table.pod.push_expr(ExprView::BoolLit(newline), full_sp);
        let (ls, lc) = self.table.pod.push_expr_list(&[val_expr, nl_expr]);
        let call = self.table.pod.push_expr(
            ExprView::Call {
                callee,
                list_start: ls,
                arg_count: lc,
            },
            full_sp,
        );
        out.push((StmtView::Expr(call), full_sp));
    }

    /// Expands `write!(dst, fmt, ...)` or `writeln!(dst, fmt, ...)` into `ExprId`.
    pub(in crate::syntax) fn parse_write_macro_expr(
        &mut self,
        kw_tok: Token,
        newline: bool,
    ) -> ExprId {
        self.advance(); // `!`
        let close_kind = self.expect_macro_open_delim();
        let parse_expr = self.parse_expr_hook;
        let dst_expr = parse_expr(self, 0);
        let (fmt_str, fmt_span, positional, named) = if self.peek().kind == TokenKind::Comma {
            self.advance();
            self.parse_format_args_until_close(close_kind, kw_tok.span)
        } else {
            (String::new(), kw_tok.span, Vec::new(), Vec::new())
        };
        let close_tok = self.expect(close_kind, "closing macro delimiter");
        let full_sp = Span::new(kw_tok.span.start, close_tok.span.end);

        let mut pieces = parse_format_template(&fmt_str);
        if newline {
            pieces.push(FormatPieceSpec::Literal("\n".to_string()));
        }
        let segments = self.resolve_format_segments(&pieces, fmt_span, &positional, &named);
        let mut stmts = Vec::new();
        let tmp_sym = self.emit_format_segments_to_string(segments, fmt_span, full_sp, &mut stmts);
        let tmp_ref = self.table.pod.push_expr(
            ExprView::Borrow {
                kind: BorrowKind::Shared,
                target: tmp_sym,
            },
            fmt_span,
        );
        self.pending_stmts.extend(stmts);

        let is_dst_string = match self.table.pod.expr_node(dst_expr).map(|(v, _)| v) {
            Some(ExprView::Borrow { target, .. }) => self.string_vars.contains(&target),
            Some(ExprView::Var(sym)) => self.string_vars.contains(&sym),
            _ => self.is_string_expr(dst_expr),
        };
        if is_dst_string {
            let push_str = self.table.symbols.intern("String::push_str");
            let (ls, lc) = self.table.pod.push_expr_list(&[dst_expr, tmp_ref]);
            let call = self.table.pod.push_expr(
                ExprView::Call {
                    callee: push_str,
                    list_start: ls,
                    arg_count: lc,
                },
                full_sp,
            );
            self.pending_stmts.push((StmtView::Expr(call), full_sp));
            let _ = crate::syntax::sugar::ensure_builtin_enum(&mut self.table, "Result");
            let res_sym = self.table.symbols.intern("Result");
            let ok_sym = self.table.symbols.intern("Ok");
            let zero = self.table.pod.push_expr(ExprView::IntLit(0), full_sp);
            let (ols, olc) = self.table.pod.push_expr_list(&[zero]);
            return self.table.pod.push_expr(
                ExprView::EnumInit {
                    enum_name: res_sym,
                    variant: ok_sym,
                    list_start: ols,
                    payload_len: olc as u8,
                },
                full_sp,
            );
        }

        let write_sym = self.table.symbols.intern("__rux_write_fmt");
        let (ls, lc) = self.table.pod.push_expr_list(&[dst_expr, tmp_ref]);
        self.table.pod.push_expr(
            ExprView::Call {
                callee: write_sym,
                list_start: ls,
                arg_count: lc,
            },
            full_sp,
        )
    }

    /// Expands `panic!(...)` into a formatted panic message call (`__rux_panic_msg`).
    pub(in crate::syntax) fn parse_panic_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        let close_kind = self.expect_macro_open_delim();
        let (fmt_str, fmt_span, positional, named) =
            self.parse_format_args_until_close(close_kind, kw_tok.span);
        let close_tok = self.expect(close_kind, "closing macro delimiter");
        let full_sp = Span::new(kw_tok.span.start, close_tok.span.end);

        let msg_expr = if fmt_str.is_empty() && positional.is_empty() && named.is_empty() {
            let sym = self.table.symbols.intern("explicit panic");
            self.table.pod.push_expr(ExprView::StrLit(sym), fmt_span)
        } else {
            let pieces = parse_format_template(&fmt_str);
            if pieces.iter().all(|p| matches!(p, FormatPieceSpec::Literal(_))) {
                let lit: String = pieces
                    .into_iter()
                    .filter_map(|p| match p {
                        FormatPieceSpec::Literal(s) => Some(s),
                        FormatPieceSpec::Placeholder { .. } => None,
                    })
                    .collect();
                let sym = self.table.symbols.intern(&lit);
                self.table.pod.push_expr(ExprView::StrLit(sym), fmt_span)
            } else {
                let segments = self.resolve_format_segments(&pieces, fmt_span, &positional, &named);
                let mut stmts = Vec::new();
                let tmp_sym =
                    self.emit_format_segments_to_string(segments, fmt_span, full_sp, &mut stmts);
                self.pending_stmts.extend(stmts);
                self.table.pod.push_expr(
                    ExprView::Borrow {
                        kind: BorrowKind::Shared,
                        target: tmp_sym,
                    },
                    fmt_span,
                )
            }
        };
        let panic_sym = self.table.symbols.intern("__rux_panic_msg");
        let (ls, lc) = self.table.pod.push_expr_list(&[msg_expr]);
        self.table.pod.push_expr(
            ExprView::Call {
                callee: panic_sym,
                list_start: ls,
                arg_count: lc,
            },
            full_sp,
        )
    }

    /// Parses `thread_local! { [pub] static NAME: TY = [const] INIT; ... }` and injects
    /// the synthesized TLS key structs and accessor methods.
    pub(in crate::syntax) fn parse_thread_local_macro(
        &mut self,
        parse_items: fn(&mut PodParser<'_>),
    ) {
        self.advance(); // `thread_local`
        if self.peek().kind == TokenKind::Bang {
            self.advance();
        }
        let close_kind = self.expect_macro_open_delim();
        let mut decls = Vec::new();
        while !self.is_eof() && self.peek().kind != close_kind {
            while self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_flags();
            }
            if self.peek().kind == close_kind || self.is_eof() {
                break;
            }
            let is_pub = if self.peek().kind == TokenKind::KwPub {
                self.advance();
                true
            } else {
                false
            };
            if self.peek().kind == TokenKind::Ident && self.peek_lex() == "static" {
                self.advance();
            } else {
                let tok = self.advance();
                self.errors.push(ParseError {
                    message: "Expected `static` inside `thread_local!`".to_string(),
                    span: tok.span,
                });
                break;
            }
            let (_, name_idx) = self.expect_idx(TokenKind::Ident, "thread_local static name");
            let name = self.lex_at(name_idx).to_string();
            self.expect(TokenKind::Colon, "`:`");
            let mut ty_parts: Vec<String> = Vec::new();
            let mut angle = 0usize;
            while !self.is_eof() {
                let k = self.peek().kind;
                if k == TokenKind::Eq && angle == 0 {
                    break;
                }
                match k {
                    TokenKind::Lt => angle += 1,
                    TokenKind::Gt => angle = angle.saturating_sub(1),
                    TokenKind::Shr => angle = angle.saturating_sub(2),
                    _ => {}
                }
                let (_, tidx) = self.advance_idx();
                ty_parts.push(self.lex_at(tidx).to_string());
            }
            let ty_src = if ty_parts.is_empty() {
                "i32".to_string()
            } else {
                ty_parts.join(" ")
            };
            self.expect(TokenKind::Eq, "`=`");
            if self.peek().kind == TokenKind::KwConst {
                self.advance();
            }
            let mut init_parts: Vec<String> = Vec::new();
            let mut depth = 0usize;
            while !self.is_eof() {
                let k = self.peek().kind;
                if k == TokenKind::Semi && depth == 0 {
                    break;
                }
                match k {
                    TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => depth += 1,
                    TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    }
                    _ => {}
                }
                let (_, iidx) = self.advance_idx();
                init_parts.push(self.lex_at(iidx).to_string());
            }
            let init_src = if init_parts.is_empty() {
                "0".to_string()
            } else {
                init_parts.join(" ")
            };
            if self.peek().kind == TokenKind::Semi {
                self.advance();
            }
            decls.push(ThreadLocalDecl {
                is_pub,
                name,
                ty_src,
                init_src,
            });
        }
        self.expect(close_kind, "closing `thread_local!` delimiter");
        if self.peek().kind == TokenKind::Semi {
            self.advance();
        }
        if decls.is_empty() {
            return;
        }
        let synth_src = synthesize_thread_local_source(&decls);
        let mut sub = self.spawn_sub_parser(&synth_src);
        parse_items(&mut sub);
        self.absorb_sub_parser(sub);
    }

    /// Dispatches expression-position built-in macros (`format!`, `write!`, `writeln!`, `panic!`).
    pub(in crate::syntax) fn try_parse_expr_builtin_macro(
        &mut self,
        ident: &str,
        kw_tok: Token,
    ) -> Option<ExprId> {
        if self.peek().kind != TokenKind::Bang
            || !matches!(
                self.peek_n(1).kind,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace
            )
        {
            return None;
        }
        match ident {
            "format" => Some(self.parse_upgraded_format_macro_expr(kw_tok)),
            "write" => Some(self.parse_write_macro_expr(kw_tok, false)),
            "writeln" => Some(self.parse_write_macro_expr(kw_tok, true)),
            "panic" => Some(self.parse_panic_macro_expr(kw_tok)),
            _ => None,
        }
    }

    fn consume_optional_semi(&mut self, fallback_end: u32) -> u32 {
        if self.peek().kind == TokenKind::Semi {
            self.advance().span.end
        } else if self.peek().kind != TokenKind::RBrace {
            self.expect(TokenKind::Semi, "`;`").span.end
        } else {
            fallback_end
        }
    }
}
