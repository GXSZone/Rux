//! Lock-step macro transcriber, recursive macro expander, and hygienic source renderer.
//!
//! Enforces strict lock-step length equality across repeating metavariables in `$( ... )`,
//! injects fresh `SyntaxContextId` def-site hygiene marks onto template-introduced tokens
//! while preserving captured argument contexts, and protects against infinite recursion
//! with a default depth limit of `128`.

#![cfg_attr(not(test), allow(dead_code))]

use super::hygiene::{HygieneTable, SyntaxContextId};
use super::matcher::{
    extract_macro_rules_from_stream, match_macro_invocation_with_rule, BindingValue, MacroBindings,
    MacroRegistry, RepeatOp,
};
use super::tt::{
    is_ident_leaf, is_keyword_kind, serialize_flat_tokens, tree_span, DelimKind, MacroError,
    TokenStream, TokenTree,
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
    // Support local `macro_rules!` definitions inside blocks by scoping them to a cloned registry.
    let (local_defs, cleaned_stream) = extract_macro_rules_from_stream(stream)?;
    let mut local_registry_storage: Option<MacroRegistry> = None;
    if !local_defs.is_empty() {
        let mut cloned = registry.clone();
        for def in local_defs {
            cloned.register(def);
        }
        local_registry_storage = Some(cloned);
    }
    let active_registry = local_registry_storage.as_ref().unwrap_or(registry);

    let mut out = TokenStream::new();
    let mut i = 0usize;

    while let Some(cur_tree) = cleaned_stream.get(i) {
        if let (
            TokenTree::Leaf(name_tok, name_ctx),
            Some(TokenTree::Leaf(
                bang_tok @ Token {
                    kind: TokenKind::Bang,
                    ..
                },
                _,
            )),
            Some(TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: call_args,
            }),
        ) = (cur_tree, cleaned_stream.get(i + 1), cleaned_stream.get(i + 2))
        {
            let macro_name = cleaned_stream.lexeme_at(i).unwrap_or("");
            if is_ident_leaf(*name_tok, macro_name) {
                if active_registry.contains(macro_name) {
                    if depth >= max_depth {
                        return Err(MacroError::new(
                            format!(
                                "Macro recursion depth limit ({}) exceeded while expanding `{}!`",
                                max_depth, macro_name
                            ),
                            name_tok.span,
                        ));
                    }
                    let expanded = expand_invocation_at_depth(
                        active_registry,
                        hygiene,
                        macro_name,
                        call_args,
                        depth,
                        max_depth,
                    )?;
                    out.extend_from_stream(&expanded);
                    i += 3;
                    continue;
                }
                // Built-in or unknown macro: preserve outer invocation and expand nested calls in args.
                let expanded_args = expand_stream_at_depth(
                    active_registry,
                    hygiene,
                    call_args,
                    depth,
                    max_depth,
                )?;
                out.push_leaf(*name_tok, *name_ctx, macro_name);
                out.push_leaf(*bang_tok, SyntaxContextId::ROOT, "!");
                out.push_delimited(*delim, *open_span, *close_span, expanded_args);
                i += 3;
                continue;
            }
        }

        match cur_tree {
            TokenTree::Leaf(tok, ctx) => {
                let lex = cleaned_stream.lexeme_at(i).unwrap_or("");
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

fn transcribe_elements(
    elements: &[TemplateElement],
    bindings: &MacroBindings,
    hygiene: &mut HygieneTable,
    exp_scope: u32,
    out: &mut TokenStream,
) -> Result<(), MacroError> {
    for el in elements {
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
                    BindingValue::Fragment { stream, .. } => {
                        // Preserve the captured argument's original SyntaxContextId!
                        out.extend_from_stream(stream);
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

/// Renders an expanded `TokenStream` into valid source text while deterministically renaming
/// macro-introduced local variable bindings via `HygieneTable::hygienic_ident_name`.
///
/// Caller identifiers (`SyntaxContextId::ROOT`), `$x:ident` arguments passed into macros, and
/// external function/type names not declared inside a macro scope retain their original names.
pub fn render_hygienic_source(stream: &TokenStream, hygiene: &HygieneTable) -> String {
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
    serialize_flat_tokens(&flat_renamed)
}

fn render_stream_rec(
    stream: &TokenStream,
    hygiene: &HygieneTable,
    scopes: &mut Vec<Vec<(String, SyntaxContextId)>>,
    pending_for_bindings: &mut Vec<(String, SyntaxContextId)>,
    out: &mut Vec<(Token, SyntaxContextId, String)>,
) {
    let mut i = 0usize;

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
                    let frame = std::mem::take(pending_for_bindings);
                    scopes.push(frame);
                    render_stream_rec(inner, hygiene, scopes, pending_for_bindings, out);
                    scopes.pop();
                } else {
                    render_stream_rec(inner, hygiene, scopes, pending_for_bindings, out);
                }
                out.push((
                    Token::new(delim.close_kind(), *close_span),
                    SyntaxContextId::ROOT,
                    delim.close_str().to_string(),
                ));
                i += 1;
            }
            TokenTree::Leaf(tok, ctx) if tok.kind == TokenKind::KwLet => {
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
                            break;
                        }
                        TokenTree::Leaf(btok, bctx) => {
                            let lex = stream.lexeme_at(i).unwrap_or("");
                            let next_is_sep = matches!(
                                stream.get(i + 1),
                                Some(TokenTree::Leaf(
                                    Token {
                                        kind: TokenKind::ColonColon,
                                        ..
                                    },
                                    _
                                ))
                            );
                            if is_ident_leaf(*btok, lex) && *bctx != SyntaxContextId::ROOT && !next_is_sep {
                                if let Some(top) = scopes.last_mut() {
                                    top.push((lex.to_string(), *bctx));
                                }
                                let renamed = hygiene.hygienic_ident_name(lex, *bctx);
                                out.push((*btok, *bctx, renamed));
                            } else {
                                out.push((*btok, *bctx, lex.to_string()));
                            }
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
                            record_pattern_bindings(pat_inner, hygiene, scopes, out);
                            out.push((
                                Token::new(delim.close_kind(), *close_span),
                                SyntaxContextId::ROOT,
                                delim.close_str().to_string(),
                            ));
                            i += 1;
                        }
                    }
                }
            }
            TokenTree::Leaf(tok, ctx) if tok.kind == TokenKind::KwFor => {
                out.push((*tok, *ctx, "for".to_string()));
                i += 1;
                while let Some(TokenTree::Leaf(ftok, fctx)) = stream.get(i) {
                    if ftok.kind == TokenKind::KwIn {
                        break;
                    }
                    let lex = stream.lexeme_at(i).unwrap_or("");
                    if is_ident_leaf(*ftok, lex) && *fctx != SyntaxContextId::ROOT {
                        pending_for_bindings.push((lex.to_string(), *fctx));
                        out.push((*ftok, *fctx, hygiene.hygienic_ident_name(lex, *fctx)));
                    } else {
                        out.push((*ftok, *fctx, lex.to_string()));
                    }
                    i += 1;
                }
            }
            TokenTree::Leaf(tok, ctx) => {
                let lex = stream.lexeme_at(i).unwrap_or("");
                let rendered = if is_ident_leaf(*tok, lex) {
                    resolve_hygienic_ident(lex, *ctx, scopes, hygiene)
                } else {
                    lex.to_string()
                };
                out.push((*tok, *ctx, rendered));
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
