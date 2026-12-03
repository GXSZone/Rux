//! Lock-step macro transcriber, recursive macro expander, and hygienic source renderer.
//!
//! Enforces strict lock-step length equality across repeating metavariables in `$( ... )`,
//! injects fresh `SyntaxContextId` def-site hygiene marks onto template-introduced tokens
//! while preserving captured argument contexts, and protects against infinite recursion
//! with a default depth limit of `128`.

#![cfg_attr(not(test), allow(dead_code))]

use super::fragments::FragmentKind;
use super::hygiene::{HygieneTable, SyntaxContextId};
use super::matcher::{
    match_macro_invocation_with_rule, try_parse_macro_rules_at, BindingValue, MacroBindings,
    MacroRegistry, RepeatOp,
};
use super::tt::{
    is_ident_leaf, is_keyword_kind, is_macro_name_leaf, serialize_flat_tokens, tree_span,
    DelimKind, MacroError, TokenStream, TokenTree,
};
use crate::core::Span;
use crate::syntax::lexer::{Token, TokenKind};
use std::collections::HashSet;

/// Default maximum macro recursion depth matching `rustc`'s standard recursion limit.
pub const DEFAULT_MAX_RECURSION_DEPTH: usize = 128;

#[derive(Debug, Clone)]
enum TemplateElement {
    Literal {
        token: Token,
        ctx: SyntaxContextId,
        lexeme: String,
    },
    Delimited {
        delim: DelimKind,
        open_span: Span,
        close_span: Span,
        elements: Vec<TemplateElement>,
    },
    Metavar {
        name: String,
        span: Span,
    },
    Repeat {
        body: Vec<TemplateElement>,
        sep: Option<(Token, String)>,
        op: RepeatOp,
        span: Span,
    },
}

/// Expands a single `name!(args)` invocation recursively up to `max_depth`.
pub fn expand_invocation_recursive(
    registry: &MacroRegistry,
    hygiene: &mut HygieneTable,
    name: &str,
    args: &TokenStream,
    max_depth: usize,
) -> Result<TokenStream, MacroError> {
    expand_invocation_at_depth(registry, hygiene, name, args, 0, max_depth)
}

/// Recursively expands all registered macro invocations inside `stream`.
pub fn expand_stream_recursive(
    registry: &MacroRegistry,
    hygiene: &mut HygieneTable,
    stream: &TokenStream,
    max_depth: usize,
) -> Result<TokenStream, MacroError> {
    expand_stream_at_depth(registry, hygiene, stream, 0, max_depth)
}

fn expand_invocation_at_depth(
    registry: &MacroRegistry,
    hygiene: &mut HygieneTable,
    name: &str,
    args: &TokenStream,
    depth: usize,
    max_depth: usize,
) -> Result<TokenStream, MacroError> {
    if depth >= max_depth {
        return Err(MacroError::new(
            format!(
                "Macro recursion depth limit ({}) exceeded while expanding `{}!`",
                max_depth, name
            ),
            args.span(),
        ));
    }

    let Some(def) = registry.get(name) else {
        return Err(MacroError::new(
            format!("Undefined macro `{}!`", name),
            args.span(),
        ));
    };

    let (rule_idx, bindings) = match_macro_invocation_with_rule(def, args)?;
    let template_stream = def.rules()[rule_idx].template();
    let compiled = compile_template(template_stream)?;
    let exp_scope = hygiene.fresh_scope();

    let mut transcribed = TokenStream::new();
    transcribe_elements(&compiled, &bindings, hygiene, exp_scope, &mut transcribed)?;

    expand_stream_at_depth(registry, hygiene, &transcribed, depth + 1, max_depth)
}

fn expand_stream_at_depth(
    registry: &MacroRegistry,
    hygiene: &mut HygieneTable,
    stream: &TokenStream,
    depth: usize,
    max_depth: usize,
) -> Result<TokenStream, MacroError> {
    // Support inline and scoped `macro_rules!` definitions by lazily cloning the active registry.
    let mut local_registry: Option<MacroRegistry> = None;
    let mut out = TokenStream::new();
    let mut i = 0usize;

    while let Some(cur_tree) = stream.get(i) {
        if let Some((def, next_idx)) = try_parse_macro_rules_at(stream, i)? {
            local_registry
                .get_or_insert_with(|| registry.clone())
                .register(def);
            i = next_idx;
            continue;
        }

        let active_registry = local_registry.as_ref().unwrap_or(registry);

        if let Some(call) = detect_macro_call(stream, i) {
            let should_expand = if call.is_qualified {
                active_registry
                    .get(call.name)
                    .is_some_and(|d| d.is_exported())
            } else {
                active_registry.contains(call.name)
            };

            if should_expand {
                if depth >= max_depth {
                    return Err(MacroError::new(
                        format!(
                            "Macro recursion depth limit ({}) exceeded while expanding `{}!`",
                            max_depth, call.name
                        ),
                        call.name_span,
                    ));
                }
                let expanded = expand_invocation_at_depth(
                    active_registry,
                    hygiene,
                    call.name,
                    call.args,
                    depth,
                    max_depth,
                )?;
                let prev_kind = last_leaf_kind(&out);
                let next_kind = next_leaf_kind(stream, call.next_idx);
                if should_parenthesize_expanded(&expanded, prev_kind, next_kind) {
                    out.push_delimited(
                        DelimKind::Paren,
                        call.open_span,
                        call.close_span,
                        expanded,
                    );
                } else {
                    out.extend_from_stream(&expanded);
                }
                i = call.next_idx;
                continue;
            }

            if !call.is_qualified {
                let expanded_args = expand_stream_at_depth(
                    active_registry,
                    hygiene,
                    call.args,
                    depth,
                    max_depth,
                )?;
                out.push_leaf(call.name_tok, call.name_ctx, call.name);
                out.push_leaf(call.bang_tok, SyntaxContextId::ROOT, "!");
                out.push_delimited(call.delim, call.open_span, call.close_span, expanded_args);
                i = call.next_idx;
                continue;
            }
        }

        match cur_tree {
            TokenTree::Leaf(tok, ctx) => {
                let lex = stream.lexeme_at(i).unwrap_or("");
                out.push_leaf(*tok, *ctx, lex);
            }
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            } => {
                let expanded_inner =
                    expand_stream_at_depth(active_registry, hygiene, inner, depth, max_depth)?;
                out.push_delimited(*delim, *open_span, *close_span, expanded_inner);
            }
        }
        i += 1;
    }

    Ok(out)
}

struct MacroCallSite<'a> {
    name: &'a str,
    name_tok: Token,
    name_ctx: SyntaxContextId,
    name_span: Span,
    bang_tok: Token,
    delim: DelimKind,
    open_span: Span,
    close_span: Span,
    args: &'a TokenStream,
    next_idx: usize,
    is_qualified: bool,
}

fn detect_macro_call<'a>(stream: &'a TokenStream, idx: usize) -> Option<MacroCallSite<'a>> {
    let TokenTree::Leaf(first_tok, first_ctx) = stream.get(idx)? else {
        return None;
    };
    let first_lex = stream.lexeme_at(idx).unwrap_or("");

    if is_macro_name_leaf(*first_tok, first_lex) {
        if let (
            Some(TokenTree::Leaf(bang_tok @ Token { kind: TokenKind::Bang, .. }, _)),
            Some(TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: args,
            }),
        ) = (stream.get(idx + 1), stream.get(idx + 2))
        {
            return Some(MacroCallSite {
                name: first_lex,
                name_tok: *first_tok,
                name_ctx: *first_ctx,
                name_span: first_tok.span,
                bang_tok: *bang_tok,
                delim: *delim,
                open_span: *open_span,
                close_span: *close_span,
                args,
                next_idx: idx + 3,
                is_qualified: false,
            });
        }
    }

    if !is_ident_leaf(*first_tok, first_lex) {
        return None;
    }
    let mut cur = idx + 1;
    let mut last_tok = *first_tok;
    let mut last_ctx = *first_ctx;
    let mut last_lex = first_lex;
    let mut saw_cc = false;

    while let (
        Some(TokenTree::Leaf(Token { kind: TokenKind::ColonColon, .. }, _)),
        Some(TokenTree::Leaf(seg_tok, seg_ctx)),
    ) = (stream.get(cur), stream.get(cur + 1))
    {
        let seg_lex = stream.lexeme_at(cur + 1).unwrap_or("");
        if !is_macro_name_leaf(*seg_tok, seg_lex) {
            return None;
        }
        saw_cc = true;
        last_tok = *seg_tok;
        last_ctx = *seg_ctx;
        last_lex = seg_lex;
        cur += 2;
    }

    if !saw_cc {
        return None;
    }

    if let (
        Some(TokenTree::Leaf(bang_tok @ Token { kind: TokenKind::Bang, .. }, _)),
        Some(TokenTree::Delimited {
            delim,
            open_span,
            close_span,
            stream: args,
        }),
    ) = (stream.get(cur), stream.get(cur + 1))
    {
        return Some(MacroCallSite {
            name: last_lex,
            name_tok: last_tok,
            name_ctx: last_ctx,
            name_span: last_tok.span,
            bang_tok: *bang_tok,
            delim: *delim,
            open_span: *open_span,
            close_span: *close_span,
            args,
            next_idx: cur + 2,
            is_qualified: true,
        });
    }

    None
}

fn last_leaf_kind(stream: &TokenStream) -> Option<TokenKind> {
    match stream.last() {
        Some(TokenTree::Leaf(tok, _)) => Some(tok.kind),
        _ => None,
    }
}

fn next_leaf_kind(stream: &TokenStream, idx: usize) -> Option<TokenKind> {
    match stream.get(idx) {
        Some(TokenTree::Leaf(tok, _)) => Some(tok.kind),
        _ => None,
    }
}

fn is_expr_op_boundary_prev(kind: Option<TokenKind>) -> bool {
    matches!(
        kind,
        Some(
            TokenKind::Plus
                | TokenKind::Minus
                | TokenKind::Star
                | TokenKind::Slash
                | TokenKind::Percent
                | TokenKind::Amp
                | TokenKind::AmpAmp
                | TokenKind::Pipe
                | TokenKind::PipePipe
                | TokenKind::Caret
                | TokenKind::Shl
                | TokenKind::Shr
                | TokenKind::EqEq
                | TokenKind::BangEq
                | TokenKind::Lt
                | TokenKind::LtEq
                | TokenKind::Gt
                | TokenKind::GtEq
                | TokenKind::Bang
        )
    )
}

fn is_expr_op_boundary_next(kind: Option<TokenKind>) -> bool {
    is_expr_op_boundary_prev(kind)
        || matches!(
            kind,
            Some(TokenKind::Dot | TokenKind::KwAs | TokenKind::Question)
        )
}

fn should_parenthesize_expanded(
    expanded: &TokenStream,
    prev_kind: Option<TokenKind>,
    next_kind: Option<TokenKind>,
) -> bool {
    if expanded.len() <= 1 {
        return false;
    }
    if !is_expr_op_boundary_prev(prev_kind) && !is_expr_op_boundary_next(next_kind) {
        return false;
    }
    if let Some(TokenTree::Leaf(first_tok, _)) = expanded.get(0) {
        if matches!(
            first_tok.kind,
            TokenKind::KwLet
                | TokenKind::KwFn
                | TokenKind::KwStruct
                | TokenKind::KwUnion
                | TokenKind::KwEnum
                | TokenKind::KwImpl
                | TokenKind::KwTrait
                | TokenKind::KwMod
                | TokenKind::KwUse
                | TokenKind::KwConst
                | TokenKind::KwPub
                | TokenKind::Hash
                | TokenKind::KwFor
                | TokenKind::KwWhile
                | TokenKind::KwLoop
                | TokenKind::KwReturn
                | TokenKind::KwBreak
                | TokenKind::KwContinue
        ) {
            return false;
        }
    }
    !expanded.iter().any(|tree| {
        matches!(
            tree,
            TokenTree::Leaf(
                Token {
                    kind: TokenKind::Semi | TokenKind::Comma | TokenKind::FatArrow,
                    ..
                },
                _
            )
        )
    })
}

fn compile_template(stream: &TokenStream) -> Result<Vec<TemplateElement>, MacroError> {
    let mut out = Vec::new();
    let mut i = 0usize;

    while let Some(tree) = stream.get(i) {
        match tree {
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            } => {
                let elements = compile_template(inner)?;
                out.push(TemplateElement::Delimited {
                    delim: *delim,
                    open_span: *open_span,
                    close_span: *close_span,
                    elements,
                });
                i += 1;
            }
            TokenTree::Leaf(tok, ctx) if stream.lexeme_at(i) == Some("$") => {
                let (el, next_idx) = compile_dollar_template(stream, i, *tok, *ctx)?;
                out.push(el);
                i = next_idx;
            }
            TokenTree::Leaf(tok, ctx) => {
                let lex = stream.lexeme_at(i).unwrap_or("").to_string();
                out.push(TemplateElement::Literal {
                    token: *tok,
                    ctx: *ctx,
                    lexeme: lex,
                });
                i += 1;
            }
        }
    }
    Ok(out)
}

fn compile_dollar_template(
    stream: &TokenStream,
    dollar_idx: usize,
    dollar_tok: Token,
    dollar_ctx: SyntaxContextId,
) -> Result<(TemplateElement, usize), MacroError> {
    let Some(next) = stream.get(dollar_idx + 1) else {
        return Err(MacroError::new(
            "Unexpected trailing `$` in macro transcriber template",
            dollar_tok.span,
        ));
    };

    if let TokenTree::Delimited {
        delim: DelimKind::Paren,
        close_span,
        stream: inner,
        ..
    } = next
    {
        let body = compile_template(inner)?;
        let mut idx = dollar_idx + 2;
        let sep = match stream.get(idx) {
            Some(TokenTree::Leaf(tok, _))
                if !matches!(
                    tok.kind,
                    TokenKind::Star | TokenKind::Plus | TokenKind::Question
                ) =>
            {
                let sep_lex = stream.lexeme_at(idx).unwrap_or("").to_string();
                if sep_lex == "$" {
                    return Err(MacroError::new(
                        "`$` cannot be used as a repetition separator in template",
                        tok.span,
                    ));
                }
                idx += 1;
                Some((*tok, sep_lex))
            }
            _ => None,
        };

        let Some(TokenTree::Leaf(op_tok, _)) = stream.get(idx) else {
            return Err(MacroError::new(
                "Expected repetition operator `*`, `+`, or `?` in macro template",
                *close_span,
            ));
        };
        let op = match op_tok.kind {
            TokenKind::Star => RepeatOp::ZeroOrMore,
            TokenKind::Plus => RepeatOp::OneOrMore,
            TokenKind::Question => {
                if sep.is_some() {
                    return Err(MacroError::new(
                        "`?` repetition in macro template cannot have a separator",
                        op_tok.span,
                    ));
                }
                RepeatOp::ZeroOrOne
            }
            _ => {
                return Err(MacroError::new(
                    "Expected repetition operator `*`, `+`, or `?` in macro template",
                    op_tok.span,
                ));
            }
        };

        return Ok((
            TemplateElement::Repeat {
                body,
                sep,
                op,
                span: Span::new(dollar_tok.span.start, op_tok.span.end),
            },
            idx + 1,
        ));
    }

    if let TokenTree::Leaf(next_tok, _) = next {
        let next_lex = stream.lexeme_at(dollar_idx + 1).unwrap_or("");
        if next_lex == "$" {
            return Ok((
                TemplateElement::Literal {
                    token: *next_tok,
                    ctx: dollar_ctx,
                    lexeme: "$".to_string(),
                },
                dollar_idx + 2,
            ));
        }
        if is_ident_leaf(*next_tok, next_lex) || is_keyword_kind(next_tok.kind) {
            return Ok((
                TemplateElement::Metavar {
                    name: next_lex.to_string(),
                    span: Span::new(dollar_tok.span.start, next_tok.span.end),
                },
                dollar_idx + 2,
            ));
        }
    }

    Err(MacroError::new(
        "Invalid `$` metavariable reference in macro transcriber template",
        tree_span(next),
    ))
}

fn template_literal_kind(el: Option<&TemplateElement>) -> Option<TokenKind> {
    match el {
        Some(TemplateElement::Literal { token, .. }) => Some(token.kind),
        _ => None,
    }
}

fn transcribe_elements(
    elements: &[TemplateElement],
    bindings: &MacroBindings,
    hygiene: &mut HygieneTable,
    exp_scope: u32,
    out: &mut TokenStream,
) -> Result<(), MacroError> {
    for (el_idx, el) in elements.iter().enumerate() {
        match el {
            TemplateElement::Literal { token, ctx, lexeme } => {
                let marked = hygiene.extend(*ctx, exp_scope, true);
                out.push_leaf(*token, marked, lexeme);
            }
            TemplateElement::Delimited {
                delim,
                open_span,
                close_span,
                elements: inner,
            } => {
                let mut inner_out = TokenStream::new();
                transcribe_elements(inner, bindings, hygiene, exp_scope, &mut inner_out)?;
                out.push_delimited(*delim, *open_span, *close_span, inner_out);
            }
            TemplateElement::Metavar { name, span } => {
                let Some(val) = bindings.get(name) else {
                    return Err(MacroError::new(
                        format!("Unbound metavariable `${}` in macro template", name),
                        *span,
                    ));
                };
                match val {
                    BindingValue::Fragment { kind, stream } => {
                        let prev_kind = el_idx
                            .checked_sub(1)
                            .and_then(|pi| template_literal_kind(elements.get(pi)));
                        let next_kind = template_literal_kind(elements.get(el_idx + 1));
                        if *kind == FragmentKind::Expr
                            && should_parenthesize_expanded(stream, prev_kind, next_kind)
                        {
                            let fsp = stream.span();
                            out.push_delimited(
                                DelimKind::Paren,
                                Span::new(fsp.start, fsp.start),
                                Span::new(fsp.end, fsp.end),
                                stream.clone(),
                            );
                        } else {
                            // Preserve the captured argument's original SyntaxContextId!
                            out.extend_from_stream(stream);
                        }
                    }
                    BindingValue::Repetition(_) => {
                        return Err(MacroError::new(
                            format!(
                                "Repeating metavariable `${}` must be expanded inside `$( ... )`",
                                name
                            ),
                            *span,
                        ));
                    }
                }
            }
            TemplateElement::Repeat {
                body,
                sep,
                op,
                span,
            } => {
                transcribe_repetition(body, sep.as_ref(), *op, *span, bindings, hygiene, exp_scope, out)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn transcribe_repetition(
    body: &[TemplateElement],
    sep: Option<&(Token, String)>,
    op: RepeatOp,
    span: Span,
    bindings: &MacroBindings,
    hygiene: &mut HygieneTable,
    exp_scope: u32,
    out: &mut TokenStream,
) -> Result<(), MacroError> {
    let mut used_vars = Vec::new();
    let mut seen = HashSet::new();
    collect_template_vars(body, &mut used_vars, &mut seen);

    let mut drivers: Vec<(&str, &[MacroBindings])> = Vec::new();
    for var in &used_vars {
        let Some(val) = bindings.get(var) else {
            return Err(MacroError::new(
                format!("Unbound metavariable `${}` in macro repetition", var),
                span,
            ));
        };
        if let BindingValue::Repetition(rounds) = val {
            drivers.push((var.as_str(), rounds.as_slice()));
        }
    }

    if drivers.is_empty() {
        return Err(MacroError::new(
            "Macro repetition `$( ... )` does not reference any repeating metavariable",
            span,
        ));
    }

    let (first_name, first_rounds) = drivers[0];
    let count = first_rounds.len();
    for &(other_name, other_rounds) in &drivers[1..] {
        if other_rounds.len() != count {
            return Err(MacroError::new(
                format!(
                    "Lock-step repetition length mismatch in macro expansion: `${}` has {} elements, while `${}` has {} elements",
                    first_name,
                    count,
                    other_name,
                    other_rounds.len()
                ),
                span,
            ));
        }
    }

    match op {
        RepeatOp::OneOrMore if count == 0 => {
            return Err(MacroError::new(
                "Repetition `+` requires at least 1 element, got 0",
                span,
            ));
        }
        RepeatOp::ZeroOrOne if count > 1 => {
            return Err(MacroError::new(
                format!("Repetition `?` allows at most 1 element, got {}", count),
                span,
            ));
        }
        _ => {}
    }

    for i in 0..count {
        if i > 0 {
            if let Some((sep_tok, sep_lex)) = sep {
                let marked = hygiene.extend(SyntaxContextId::ROOT, exp_scope, true);
                out.push_leaf(*sep_tok, marked, sep_lex);
            }
        }
        let mut round_bindings = bindings.clone();
        for &(driver_name, rounds) in &drivers {
            if let Some(val) = rounds[i].get(driver_name) {
                round_bindings.insert(driver_name.to_string(), val.clone());
            }
        }
        transcribe_elements(body, &round_bindings, hygiene, exp_scope, out)?;
    }
    Ok(())
}

fn collect_template_vars(
    elements: &[TemplateElement],
    out: &mut Vec<String>,
    seen: &mut HashSet<String>,
) {
    for el in elements {
        match el {
            TemplateElement::Metavar { name, .. } => {
                if seen.insert(name.clone()) {
                    out.push(name.clone());
                }
            }
            TemplateElement::Delimited { elements: inner, .. } => {
                collect_template_vars(inner, out, seen);
            }
            TemplateElement::Repeat { body, .. } => {
                collect_template_vars(body, out, seen);
            }
            TemplateElement::Literal { .. } => {}
        }
    }
}

/// Flattens an expanded `TokenStream` into `(Token, SyntaxContextId, String)` tuples while
/// deterministically renaming macro-introduced local variable bindings and preserving original spans.
pub fn render_hygienic_tokens(
    stream: &TokenStream,
    hygiene: &HygieneTable,
) -> Vec<(Token, SyntaxContextId, String)> {
    let mut scopes: Vec<Vec<(String, SyntaxContextId)>> = vec![Vec::new()];
    let mut flat_renamed: Vec<(Token, SyntaxContextId, String)> = Vec::new();
    let mut pending_for_bindings: Vec<(String, SyntaxContextId)> = Vec::new();
    render_stream_rec(
        stream,
        hygiene,
        &mut scopes,
        &mut pending_for_bindings,
        &mut flat_renamed,
    );
    flat_renamed
}

/// Renders an expanded `TokenStream` into valid source text while deterministically renaming
/// macro-introduced local variable bindings via `HygieneTable::hygienic_ident_name`.
///
/// Caller identifiers (`SyntaxContextId::ROOT`), `$x:ident` arguments passed into macros, and
/// external function/type names not declared inside a macro scope retain their original names.
pub fn render_hygienic_source(stream: &TokenStream, hygiene: &HygieneTable) -> String {
    let flat_renamed = render_hygienic_tokens(stream, hygiene);
    serialize_flat_tokens(&flat_renamed)
}

fn is_pattern_ctor_or_ignored(stream: &TokenStream, idx: usize, lex: &str) -> bool {
    if matches!(lex, "_" | "ref" | "None" | "Some" | "Ok" | "Err") {
        return true;
    }
    match stream.get(idx + 1) {
        Some(TokenTree::Leaf(Token { kind: TokenKind::ColonColon, .. }, _)) => true,
        Some(TokenTree::Delimited {
            delim: DelimKind::Paren | DelimKind::Brace,
            ..
        }) => true,
        _ => false,
    }
}

fn render_stream_rec(
    stream: &TokenStream,
    hygiene: &HygieneTable,
    scopes: &mut Vec<Vec<(String, SyntaxContextId)>>,
    pending_for_bindings: &mut Vec<(String, SyntaxContextId)>,
    out: &mut Vec<(Token, SyntaxContextId, String)>,
) {
    let mut i = 0usize;
    let mut prev_kind: Option<TokenKind> = None;
    let mut pending_fn_scope = false;

    while let Some(tree) = stream.get(i) {
        match tree {
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            } => {
                out.push((
                    Token::new(delim.open_kind(), *open_span),
                    SyntaxContextId::ROOT,
                    delim.open_str().to_string(),
                ));
                if *delim == DelimKind::Brace {
                    if pending_fn_scope {
                        pending_fn_scope = false;
                        let mut fn_scopes = vec![Vec::new()];
                        let mut fn_pending = Vec::new();
                        render_stream_rec(inner, hygiene, &mut fn_scopes, &mut fn_pending, out);
                    } else {
                        let frame = std::mem::take(pending_for_bindings);
                        scopes.push(frame);
                        render_stream_rec(inner, hygiene, scopes, pending_for_bindings, out);
                        scopes.pop();
                    }
                } else {
                    render_stream_rec(inner, hygiene, scopes, pending_for_bindings, out);
                }
                out.push((
                    Token::new(delim.close_kind(), *close_span),
                    SyntaxContextId::ROOT,
                    delim.close_str().to_string(),
                ));
                prev_kind = Some(delim.close_kind());
                i += 1;
            }
            TokenTree::Leaf(tok, ctx) if tok.kind == TokenKind::KwLet => {
                let is_cond_let = matches!(prev_kind, Some(TokenKind::KwIf | TokenKind::KwWhile));
                out.push((*tok, *ctx, "let".to_string()));
                i += 1;
                if let Some(&TokenTree::Leaf(mut_tok, mut_ctx)) = stream.get(i) {
                    if mut_tok.kind == TokenKind::KwMut {
                        out.push((mut_tok, mut_ctx, "mut".to_string()));
                        i += 1;
                    }
                }
                // Record macro-introduced binding identifiers before `:` or `=` or `;`.
                while let Some(pat_tree) = stream.get(i) {
                    match pat_tree {
                        TokenTree::Leaf(btok, _)
                            if matches!(
                                btok.kind,
                                TokenKind::Colon | TokenKind::Eq | TokenKind::Semi
                            ) =>
                        {
                            prev_kind = Some(TokenKind::KwLet);
                            break;
                        }
                        TokenTree::Leaf(btok, bctx) => {
                            let lex = stream.lexeme_at(i).unwrap_or("");
                            if is_ident_leaf(*btok, lex)
                                && *bctx != SyntaxContextId::ROOT
                                && !is_pattern_ctor_or_ignored(stream, i, lex)
                            {
                                if is_cond_let {
                                    pending_for_bindings.push((lex.to_string(), *bctx));
                                } else if let Some(top) = scopes.last_mut() {
                                    top.push((lex.to_string(), *bctx));
                                }
                                let renamed = hygiene.hygienic_ident_name(lex, *bctx);
                                out.push((*btok, *bctx, renamed));
                            } else {
                                out.push((*btok, *bctx, lex.to_string()));
                            }
                            prev_kind = Some(btok.kind);
                            i += 1;
                        }
                        TokenTree::Delimited {
                            delim,
                            open_span,
                            close_span,
                            stream: pat_inner,
                        } => {
                            out.push((
                                Token::new(delim.open_kind(), *open_span),
                                SyntaxContextId::ROOT,
                                delim.open_str().to_string(),
                            ));
                            if is_cond_let {
                                let mut tmp_scopes = vec![Vec::new()];
                                record_pattern_bindings(pat_inner, hygiene, &mut tmp_scopes, out);
                                pending_for_bindings.extend(tmp_scopes.pop().unwrap_or_default());
                            } else {
                                record_pattern_bindings(pat_inner, hygiene, scopes, out);
                            }
                            out.push((
                                Token::new(delim.close_kind(), *close_span),
                                SyntaxContextId::ROOT,
                                delim.close_str().to_string(),
                            ));
                            prev_kind = Some(delim.close_kind());
                            i += 1;
                        }
                    }
                }
            }
            TokenTree::Leaf(tok, ctx) if tok.kind == TokenKind::KwFor => {
                out.push((*tok, *ctx, "for".to_string()));
                prev_kind = Some(TokenKind::KwFor);
                i += 1;
                // Only treat `for` as a loop pattern when followed by `in` before `{` or `;`
                // (distinguishing `for x in iter` from `impl Trait for Type`).
                let mut has_in = false;
                let mut probe = i;
                while let Some(ptree) = stream.get(probe) {
                    match ptree {
                        TokenTree::Leaf(ptok, _) if ptok.kind == TokenKind::KwIn => {
                            has_in = true;
                            break;
                        }
                        TokenTree::Leaf(ptok, _)
                            if matches!(ptok.kind, TokenKind::LBrace | TokenKind::Semi) =>
                        {
                            break;
                        }
                        TokenTree::Delimited {
                            delim: DelimKind::Brace,
                            ..
                        } => break,
                        _ => probe += 1,
                    }
                }
                if has_in {
                    while let Some(TokenTree::Leaf(ftok, fctx)) = stream.get(i) {
                        if ftok.kind == TokenKind::KwIn {
                            break;
                        }
                        let lex = stream.lexeme_at(i).unwrap_or("");
                        if is_ident_leaf(*ftok, lex)
                            && *fctx != SyntaxContextId::ROOT
                            && !is_pattern_ctor_or_ignored(stream, i, lex)
                        {
                            pending_for_bindings.push((lex.to_string(), *fctx));
                            out.push((*ftok, *fctx, hygiene.hygienic_ident_name(lex, *fctx)));
                        } else {
                            out.push((*ftok, *fctx, lex.to_string()));
                        }
                        prev_kind = Some(ftok.kind);
                        i += 1;
                    }
                }
            }
            TokenTree::Leaf(tok, ctx) => {
                if tok.kind == TokenKind::KwFn {
                    pending_fn_scope = true;
                } else if tok.kind == TokenKind::Semi {
                    pending_fn_scope = false;
                }
                let lex = stream.lexeme_at(i).unwrap_or("");
                let is_member_or_path =
                    matches!(prev_kind, Some(TokenKind::Dot | TokenKind::ColonColon));
                let next_is_colon = matches!(
                    stream.get(i + 1),
                    Some(TokenTree::Leaf(Token { kind: TokenKind::Colon, .. }, _))
                );
                let is_label_like = next_is_colon
                    && matches!(
                        prev_kind,
                        None | Some(
                            TokenKind::LBrace
                                | TokenKind::Comma
                                | TokenKind::LParen
                                | TokenKind::Pipe
                        )
                    );
                let rendered = if is_ident_leaf(*tok, lex) && !is_member_or_path && !is_label_like {
                    resolve_hygienic_ident(lex, *ctx, scopes, hygiene)
                } else {
                    lex.to_string()
                };
                out.push((*tok, *ctx, rendered));
                prev_kind = Some(tok.kind);
                i += 1;
            }
        }
    }
}

fn record_pattern_bindings(
    pat: &TokenStream,
    hygiene: &HygieneTable,
    scopes: &mut Vec<Vec<(String, SyntaxContextId)>>,
    out: &mut Vec<(Token, SyntaxContextId, String)>,
) {
    for (tree, lex) in pat.iter_with_lexemes() {
        match tree {
            TokenTree::Leaf(tok, ctx) => {
                if is_ident_leaf(*tok, lex) && *ctx != SyntaxContextId::ROOT && lex != "_" {
                    if let Some(top) = scopes.last_mut() {
                        top.push((lex.to_string(), *ctx));
                    }
                    out.push((*tok, *ctx, hygiene.hygienic_ident_name(lex, *ctx)));
                } else {
                    out.push((*tok, *ctx, lex.to_string()));
                }
            }
            TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            } => {
                out.push((
                    Token::new(delim.open_kind(), *open_span),
                    SyntaxContextId::ROOT,
                    delim.open_str().to_string(),
                ));
                record_pattern_bindings(inner, hygiene, scopes, out);
                out.push((
                    Token::new(delim.close_kind(), *close_span),
                    SyntaxContextId::ROOT,
                    delim.close_str().to_string(),
                ));
            }
        }
    }
}

fn resolve_hygienic_ident(
    lex: &str,
    use_ctx: SyntaxContextId,
    scopes: &[Vec<(String, SyntaxContextId)>],
    hygiene: &HygieneTable,
) -> String {
    for frame in scopes.iter().rev() {
        for (bound_name, def_ctx) in frame.iter().rev() {
            if bound_name == lex && hygiene.is_binding_visible(*def_ctx, use_ctx) {
                return hygiene.hygienic_ident_name(lex, *def_ctx);
            }
        }
    }
    lex.to_string()
}
