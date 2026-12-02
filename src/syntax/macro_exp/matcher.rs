//! `macro_rules!` definition parser, FOLLOW-set validator, and backtracking pattern matcher.
//!
//! Compiles `macro_rules!` rules (including `#[macro_export]`), validates Rust FOLLOW-set
//! ambiguity rules statically, and matches invocations across multiple arms with full
//! backtracking into a recursive `MacroBindings` tree.

#![cfg_attr(not(test), allow(dead_code))]

pub use super::fragments::FragmentKind;
use super::fragments::match_fragment_candidates;
use super::tt::{
    is_ident_leaf, is_keyword_kind, is_macro_name_leaf, tree_span, DelimKind, MacroError,
    TokenStream, TokenTree,
};
use crate::core::Span;
use crate::syntax::lexer::{Token, TokenKind};
use std::collections::{HashMap, HashSet};

const MAX_BACKTRACK_STEPS: usize = 100_000;

/// Repetition quantifier in `$( ... ) sep op`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RepeatOp {
    ZeroOrMore,
    OneOrMore,
    ZeroOrOne,
}

/// Compiled element in a `macro_rules!` arm matcher pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatcherElement {
    Literal {
        token: Token,
        lexeme: String,
    },
    Delimited {
        delim: DelimKind,
        elements: Vec<MatcherElement>,
        span: Span,
    },
    Metavar {
        name: String,
        kind: FragmentKind,
        span: Span,
    },
    Repeat {
        pattern: Vec<MatcherElement>,
        sep: Option<(Token, String)>,
        op: RepeatOp,
        bound_vars: Vec<String>,
        span: Span,
    },
}

/// Single `(matcher) => { transcriber }` arm of a `macro_rules!` definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroRule {
    matcher: Vec<MatcherElement>,
    template: TokenStream,
    span: Span,
}

impl MacroRule {
    /// Returns the compiled matcher elements for this rule arm.
    pub fn matcher(&self) -> &[MatcherElement] {
        &self.matcher
    }

    /// Returns the raw template `TokenStream` for this rule arm.
    pub fn template(&self) -> &TokenStream {
        &self.template
    }

    /// Returns the source span covering this rule arm.
    pub fn span(&self) -> Span {
        self.span
    }
}

/// Compiled `macro_rules!` macro definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroDef {
    name: String,
    is_exported: bool,
    rules: Vec<MacroRule>,
    span: Span,
}

impl MacroDef {
    /// Returns the macro name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns `true` if `#[macro_export]` preceded the definition.
    pub fn is_exported(&self) -> bool {
        self.is_exported
    }

    /// Returns all rule arms in declaration order.
    pub fn rules(&self) -> &[MacroRule] {
        &self.rules
    }

    /// Returns the full source span of the `macro_rules!` definition.
    pub fn span(&self) -> Span {
        self.span
    }
}

/// Registry storing compiled `MacroDef` definitions keyed by macro name.
#[derive(Debug, Default, Clone)]
pub struct MacroRegistry {
    defs: HashMap<String, MacroDef>,
}

impl MacroRegistry {
    /// Creates an empty macro registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a macro definition in the registry.
    pub fn register(&mut self, def: MacroDef) {
        self.defs.insert(def.name.clone(), def);
    }

    /// Looks up a registered macro definition by name.
    pub fn get(&self, name: &str) -> Option<&MacroDef> {
        self.defs.get(name)
    }

    /// Returns `true` if a macro named `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.defs.contains_key(name)
    }

    /// Returns the number of registered macro definitions.
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// Returns `true` if no macros are registered.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }
}

/// Bound value captured for a metavariable during pattern matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingValue {
    Fragment {
        kind: FragmentKind,
        stream: TokenStream,
    },
    Repetition(Vec<MacroBindings>),
}

/// Recursive metavariable binding environment produced by pattern matching.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MacroBindings {
    entries: HashMap<String, BindingValue>,
}

impl MacroBindings {
    /// Creates an empty binding map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a captured binding for `name`.
    pub fn insert(&mut self, name: impl Into<String>, value: BindingValue) {
        self.entries.insert(name.into(), value);
    }

    /// Looks up a binding value by metavariable name.
    pub fn get(&self, name: &str) -> Option<&BindingValue> {
        self.entries.get(name)
    }

    /// Returns `true` if `name` is bound in this scope.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Returns the number of bound metavariables in this frame.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no metavariables are bound in this frame.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over `(metavar_name, binding_value)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &BindingValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// Extracts all `macro_rules!` definitions from `source` and returns `(defs, remaining_stream)`.
pub fn parse_macro_rules_in_source(source: &str) -> Result<(Vec<MacroDef>, TokenStream), MacroError> {
    let stream = TokenStream::from_source(source)?;
    extract_macro_rules_from_stream(&stream)
}

/// Parses `macro_rules!` definitions from a `TokenStream`, returning `(defs, remaining_stream)`.
pub fn extract_macro_rules_from_stream(
    stream: &TokenStream,
) -> Result<(Vec<MacroDef>, TokenStream), MacroError> {
    let mut defs = Vec::new();
    let mut remaining = TokenStream::new();
    let mut i = 0usize;

    while i < stream.len() {
        if let Some((def, next_idx)) = try_parse_macro_rules_at(stream, i)? {
            defs.push(def);
            i = next_idx;
            continue;
        }
        if let Some(tree) = stream.get(i) {
            let lex = stream.lexeme_at(i).unwrap_or("");
            remaining.push_tree(tree, lex);
        }
        i += 1;
    }

    Ok((defs, remaining))
}

pub(super) fn try_parse_macro_rules_at(
    stream: &TokenStream,
    start_idx: usize,
) -> Result<Option<(MacroDef, usize)>, MacroError> {
    let mut idx = start_idx;
    let mut is_exported = false;
    let Some(first_tree) = stream.get(start_idx) else {
        return Ok(None);
    };
    let first_span = tree_span(first_tree);

    while idx + 1 < stream.len() {
        let is_hash = matches!(
            stream.get(idx),
            Some(TokenTree::Leaf(Token { kind: TokenKind::Hash, .. }, _))
        );
        let bracket_stream = match stream.get(idx + 1) {
            Some(TokenTree::Delimited {
                delim: DelimKind::Bracket,
                stream: inner,
                ..
            }) => Some(inner),
            _ => None,
        };
        if is_hash {
            if let Some(attr) = bracket_stream {
                if attr.len() == 1 && attr.lexeme_at(0) == Some("macro_export") {
                    is_exported = true;
                }
                idx += 2;
                continue;
            }
        }
        break;
    }

    let is_macro_rules_kw = matches!(
        stream.get(idx),
        Some(TokenTree::Leaf(Token { kind: TokenKind::Ident, .. }, _))
    ) && stream.lexeme_at(idx) == Some("macro_rules");
    if !is_macro_rules_kw {
        return Ok(None);
    }

    if !matches!(
        stream.get(idx + 1),
        Some(TokenTree::Leaf(Token { kind: TokenKind::Bang, .. }, _))
    ) {
        return Ok(None);
    }

    let name_idx = idx + 2;
    let body_idx = idx + 3;
    let Some(body_tree) = stream.get(body_idx) else {
        return Err(MacroError::new(
            "Expected macro name and body after `macro_rules!`",
            tree_span(stream.get(idx).unwrap_or(first_tree)),
        ));
    };

    let Some(&TokenTree::Leaf(name_tok, _)) = stream.get(name_idx) else {
        return Err(MacroError::new(
            "Expected identifier for `macro_rules!` name",
            stream.get(name_idx).map_or(first_span, tree_span),
        ));
    };
    let name = stream.lexeme_at(name_idx).unwrap_or("");
    if !is_macro_name_leaf(name_tok, name) {
        return Err(MacroError::new(
            format!("Invalid macro name `{}`", name),
            name_tok.span,
        ));
    }

    let (body_delim, body_stream, body_close_span) = match body_tree {
        TokenTree::Delimited {
            delim,
            close_span,
            stream: inner,
            ..
        } => (*delim, inner, *close_span),
        other => {
            return Err(MacroError::new(
                "Expected delimited body `{ ... }`, `( ... )`, or `[ ... ]` for `macro_rules!`",
                tree_span(other),
            ));
        }
    };

    let mut next_idx = body_idx + 1;
    let mut end_pos = body_close_span.end;
    if body_delim != DelimKind::Brace {
        if let Some(semi_tree @ TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _)) =
            stream.get(next_idx)
        {
            end_pos = tree_span(semi_tree).end;
            next_idx += 1;
        }
    }

    let rules = parse_macro_rules_arms(body_stream)?;
    if rules.is_empty() {
        return Err(MacroError::new(
            format!("Macro `{}` must contain at least one rule arm", name),
            Span::new(first_span.start, end_pos),
        ));
    }

    Ok(Some((
        MacroDef {
            name: name.to_string(),
            is_exported,
            rules,
            span: Span::new(first_span.start, end_pos),
        },
        next_idx,
    )))
}

fn parse_macro_rules_arms(body: &TokenStream) -> Result<Vec<MacroRule>, MacroError> {
    let mut rules = Vec::new();
    let mut i = 0usize;

    while let Some(tree) = body.get(i) {
        let (matcher_stream, matcher_span) = match tree {
            TokenTree::Delimited {
                open_span,
                close_span,
                stream: inner,
                ..
            } => (inner, Span::new(open_span.start, close_span.end)),
            other => {
                return Err(MacroError::new(
                    "Expected delimited matcher `( ... )` in `macro_rules!` arm",
                    tree_span(other),
                ));
            }
        };
        i += 1;

        if !matches!(
            body.get(i),
            Some(TokenTree::Leaf(Token { kind: TokenKind::FatArrow, .. }, _))
        ) {
            let err_span = body.get(i).map_or(matcher_span, tree_span);
            return Err(MacroError::new(
                "Expected `=>` after macro matcher pattern",
                err_span,
            ));
        }
        i += 1;

        let (template_stream, template_span) = match body.get(i) {
            Some(TokenTree::Delimited {
                open_span,
                close_span,
                stream: inner,
                ..
            }) => (inner.clone(), Span::new(open_span.start, close_span.end)),
            Some(other) => {
                return Err(MacroError::new(
                    "Expected delimited transcriber `{ ... }` after `=>`",
                    tree_span(other),
                ));
            }
            None => {
                return Err(MacroError::new(
                    "Expected delimited transcriber `{ ... }` after `=>`",
                    matcher_span,
                ));
            }
        };
        i += 1;

        let mut rule_end = template_span.end;
        if let Some(sep_tree) = body.get(i) {
            if matches!(
                sep_tree,
                TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _)
            ) {
                rule_end = tree_span(sep_tree).end;
                i += 1;
            } else {
                return Err(MacroError::new(
                    "Expected `;` between `macro_rules!` arms",
                    tree_span(sep_tree),
                ));
            }
        }

        let matcher = compile_matcher(matcher_stream)?;
        validate_follow_sets(&matcher, &[], true)?;

        rules.push(MacroRule {
            matcher,
            template: template_stream,
            span: Span::new(matcher_span.start, rule_end),
        });
    }

    Ok(rules)
}

fn compile_matcher(stream: &TokenStream) -> Result<Vec<MatcherElement>, MacroError> {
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
                let elements = compile_matcher(inner)?;
                out.push(MatcherElement::Delimited {
                    delim: *delim,
                    elements,
                    span: Span::new(open_span.start, close_span.end),
                });
                i += 1;
            }
            TokenTree::Leaf(tok, _) if stream.lexeme_at(i) == Some("$") => {
                let (elem, next_idx) = compile_dollar_matcher(stream, i, *tok)?;
                out.push(elem);
                i = next_idx;
            }
            TokenTree::Leaf(tok, _) => {
                let lex = stream.lexeme_at(i).unwrap_or("").to_string();
                out.push(MatcherElement::Literal {
                    token: *tok,
                    lexeme: lex,
                });
                i += 1;
            }
        }
    }

    Ok(out)
}

fn compile_dollar_matcher(
    stream: &TokenStream,
    dollar_idx: usize,
    dollar_tok: Token,
) -> Result<(MatcherElement, usize), MacroError> {
    let Some(next) = stream.get(dollar_idx + 1) else {
        return Err(MacroError::new(
            "Unexpected trailing `$` in macro matcher pattern",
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
        let pattern = compile_matcher(inner)?;
        let bound_vars = collect_bound_vars(&pattern);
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
                        "`$` cannot be used as a repetition separator",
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
                "Expected repetition operator `*`, `+`, or `?` after `$( ... )`",
                *close_span,
            ));
        };
        let op = match op_tok.kind {
            TokenKind::Star => RepeatOp::ZeroOrMore,
            TokenKind::Plus => RepeatOp::OneOrMore,
            TokenKind::Question => {
                if sep.is_some() {
                    return Err(MacroError::new(
                        "`?` repetition cannot have a separator token",
                        op_tok.span,
                    ));
                }
                RepeatOp::ZeroOrOne
            }
            _ => {
                return Err(MacroError::new(
                    "Expected repetition operator `*`, `+`, or `?` after `$( ... )`",
                    op_tok.span,
                ));
            }
        };

        return Ok((
            MatcherElement::Repeat {
                pattern,
                sep,
                op,
                bound_vars,
                span: Span::new(dollar_tok.span.start, op_tok.span.end),
            },
            idx + 1,
        ));
    }

    let (name_tok, name_lex) = match next {
        TokenTree::Leaf(tok, _) => (*tok, stream.lexeme_at(dollar_idx + 1).unwrap_or("")),
        other => {
            return Err(MacroError::new(
                "Expected metavariable identifier or `( ... )` after `$`",
                tree_span(other),
            ));
        }
    };
    if !is_ident_leaf(name_tok, name_lex) && !is_keyword_kind(name_tok.kind) {
        return Err(MacroError::new(
            format!("Invalid metavariable name `{}`", name_lex),
            name_tok.span,
        ));
    }

    let colon_idx = dollar_idx + 2;
    let kind_idx = dollar_idx + 3;
    if !matches!(
        stream.get(colon_idx),
        Some(TokenTree::Leaf(Token { kind: TokenKind::Colon, .. }, _))
    ) {
        return Err(MacroError::new(
            format!("Expected `:` fragment specifier after `${}`", name_lex),
            name_tok.span,
        ));
    }
    let Some(TokenTree::Leaf(kind_tok, _)) = stream.get(kind_idx) else {
        return Err(MacroError::new(
            format!("Expected fragment specifier after `${}:`", name_lex),
            name_tok.span,
        ));
    };
    let kind_lex = stream.lexeme_at(kind_idx).unwrap_or("");
    let Some(kind) = FragmentKind::from_name(kind_lex) else {
        return Err(MacroError::new(
            format!(
                "Unknown macro fragment specifier `{}` (expected one of ident, path, ty, expr, stmt, pat, block, item, literal, tt, meta, vis, lifetime)",
                kind_lex
            ),
            kind_tok.span,
        ));
    };

    Ok((
        MatcherElement::Metavar {
            name: name_lex.to_string(),
            kind,
            span: Span::new(dollar_tok.span.start, kind_tok.span.end),
        },
        kind_idx + 1,
    ))
}

fn collect_bound_vars(elements: &[MatcherElement]) -> Vec<String> {
    let mut vars = Vec::new();
    let mut seen = HashSet::new();
    collect_vars_rec(elements, &mut vars, &mut seen);
    vars
}

fn collect_vars_rec(
    elements: &[MatcherElement],
    out: &mut Vec<String>,
    seen: &mut HashSet<String>,
) {
    for el in elements {
        match el {
            MatcherElement::Metavar { name, .. } => {
                if seen.insert(name.clone()) {
                    out.push(name.clone());
                }
            }
            MatcherElement::Delimited { elements, .. } => {
                collect_vars_rec(elements, out, seen);
            }
            MatcherElement::Repeat { bound_vars, .. } => {
                for v in bound_vars {
                    if seen.insert(v.clone()) {
                        out.push(v.clone());
                    }
                }
            }
            MatcherElement::Literal { .. } => {}
        }
    }
}

#[derive(Debug, Clone)]
enum FollowProbe {
    Token(TokenKind, String),
    Delim(DelimKind),
    FragmentStart(FragmentKind),
}

fn collect_first_probes(elements: &[MatcherElement], out: &mut Vec<FollowProbe>) -> bool {
    for el in elements {
        match el {
            MatcherElement::Literal { token, lexeme } => {
                out.push(FollowProbe::Token(token.kind, lexeme.clone()));
                return false;
            }
            MatcherElement::Delimited { delim, .. } => {
                out.push(FollowProbe::Delim(*delim));
                return false;
            }
            MatcherElement::Metavar { kind, .. } => {
                out.push(FollowProbe::FragmentStart(*kind));
                if *kind != FragmentKind::Vis {
                    return false;
                }
            }
            MatcherElement::Repeat { pattern, op, .. } => {
                let pat_nullable = collect_first_probes(pattern, out);
                if matches!(op, RepeatOp::OneOrMore) && !pat_nullable {
                    return false;
                }
            }
        }
    }
    true
}

fn validate_follow_sets(
    elements: &[MatcherElement],
    tail_probes: &[FollowProbe],
    tail_can_end: bool,
) -> Result<(), MacroError> {
    for (idx, el) in elements.iter().enumerate() {
        let mut next_probes = Vec::new();
        let reaches_end = collect_first_probes(&elements[idx + 1..], &mut next_probes);
        if reaches_end {
            next_probes.extend_from_slice(tail_probes);
        }

        match el {
            MatcherElement::Delimited { elements: inner, .. } => {
                validate_follow_sets(inner, &[], true)?;
            }
            MatcherElement::Metavar { kind, span, .. } => {
                check_probes_allowed_after(*kind, *span, &next_probes)?;
            }
            MatcherElement::Repeat {
                pattern,
                sep,
                op,
                span,
                ..
            } => {
                let mut repeat_tail = Vec::new();
                if let Some((sep_tok, sep_lex)) = sep {
                    repeat_tail.push(FollowProbe::Token(sep_tok.kind, sep_lex.clone()));
                } else {
                    if matches!(op, RepeatOp::ZeroOrMore | RepeatOp::OneOrMore) {
                        collect_first_probes(pattern, &mut repeat_tail);
                    }
                    repeat_tail.extend_from_slice(&next_probes);
                }
                validate_follow_sets(pattern, &repeat_tail, tail_can_end || reaches_end)?;

                if sep.is_some() {
                    if let Some(last_kind) = trailing_fragment_of(pattern) {
                        check_probes_allowed_after(last_kind, *span, &next_probes)?;
                    }
                }
            }
            MatcherElement::Literal { .. } => {}
        }
    }
    Ok(())
}

fn trailing_fragment_of(elements: &[MatcherElement]) -> Option<FragmentKind> {
    for el in elements.iter().rev() {
        match el {
            MatcherElement::Metavar { kind, .. } => return Some(*kind),
            MatcherElement::Repeat { pattern, op, .. } => {
                if let Some(found) = trailing_fragment_of(pattern) {
                    return Some(found);
                }
                if !matches!(op, RepeatOp::ZeroOrMore | RepeatOp::ZeroOrOne) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

fn check_probes_allowed_after(
    kind: FragmentKind,
    frag_span: Span,
    probes: &[FollowProbe],
) -> Result<(), MacroError> {
    if matches!(
        kind,
        FragmentKind::Ident
            | FragmentKind::Block
            | FragmentKind::Item
            | FragmentKind::Meta
            | FragmentKind::Tt
            | FragmentKind::Lifetime
            | FragmentKind::Literal
    ) {
        return Ok(());
    }

    for probe in probes {
        let allowed = match probe {
            FollowProbe::Token(tok_kind, lex) => is_token_allowed_after(kind, *tok_kind, lex),
            FollowProbe::Delim(delim) => is_delim_allowed_after(kind, *delim),
            FollowProbe::FragmentStart(_) => false,
        };
        if !allowed {
            let desc = match probe {
                FollowProbe::Token(_, lex) => format!("`{}`", lex),
                FollowProbe::Delim(d) => format!("`{}`", d.open_str()),
                FollowProbe::FragmentStart(fk) => format!("`:{}` fragment", fk.as_str()),
            };
            return Err(MacroError::new(
                format!(
                    "`${}` fragment specifier cannot be followed by {} (ambiguous FOLLOW set)",
                    kind.as_str(),
                    desc
                ),
                frag_span,
            ));
        }
    }
    Ok(())
}

fn is_delim_allowed_after(kind: FragmentKind, delim: DelimKind) -> bool {
    match kind {
        FragmentKind::Path | FragmentKind::Ty => {
            matches!(delim, DelimKind::Brace | DelimKind::Bracket)
        }
        FragmentKind::Expr | FragmentKind::Stmt | FragmentKind::Pat | FragmentKind::Vis => false,
        _ => true,
    }
}

fn is_token_allowed_after(kind: FragmentKind, tok: TokenKind, lex: &str) -> bool {
    match kind {
        FragmentKind::Expr | FragmentKind::Stmt => {
            matches!(tok, TokenKind::FatArrow | TokenKind::Comma | TokenKind::Semi)
        }
        FragmentKind::Pat => matches!(
            tok,
            TokenKind::FatArrow
                | TokenKind::Comma
                | TokenKind::Eq
                | TokenKind::Pipe
                | TokenKind::KwIf
                | TokenKind::KwIn
        ),
        FragmentKind::Path | FragmentKind::Ty => {
            matches!(
                tok,
                TokenKind::LBrace
                    | TokenKind::LBracket
                    | TokenKind::FatArrow
                    | TokenKind::Comma
                    | TokenKind::Gt
                    | TokenKind::Eq
                    | TokenKind::Colon
                    | TokenKind::Semi
                    | TokenKind::Pipe
                    | TokenKind::KwAs
            ) || lex == "where"
        }
        FragmentKind::Vis => {
            tok == TokenKind::Comma
                || is_keyword_kind(tok)
                || is_ident_leaf(Token::new(tok, Span::default()), lex)
        }
        _ => true,
    }
}

/// Matches invocation argument `TokenStream` against compiled `MacroDef` arms in order,
/// returning `(matched_rule_index, MacroBindings)` on success.
pub fn match_macro_invocation_with_rule(
    def: &MacroDef,
    args: &TokenStream,
) -> Result<(usize, MacroBindings), MacroError> {
    let mut last_err: Option<MacroError> = None;
    for (rule_idx, rule) in def.rules.iter().enumerate() {
        let mut steps = 0usize;
        match match_sequence(&rule.matcher, args, 0, &mut steps) {
            Ok(Some((end_pos, bindings))) if end_pos == args.len() => {
                return Ok((rule_idx, bindings));
            }
            Ok(Some((end_pos, _))) => {
                let err_span = args.get(end_pos).map_or(args.span(), tree_span);
                last_err = Some(MacroError::new(
                    format!(
                        "Unexpected trailing tokens in invocation of macro `{}!`",
                        def.name
                    ),
                    err_span,
                ));
            }
            Ok(None) => {
                last_err = Some(MacroError::new(
                    format!("No rules expected the tokens passed to macro `{}!`", def.name),
                    args.span(),
                ));
            }
            Err(e) => {
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| {
        MacroError::new(
            format!("Macro `{}!` invocation failed to match any rule", def.name),
            args.span(),
        )
    }))
}

/// Matches invocation argument `TokenStream` against compiled `MacroDef` arms in order.
pub fn match_macro_invocation(def: &MacroDef, args: &TokenStream) -> Result<MacroBindings, MacroError> {
    match_macro_invocation_with_rule(def, args).map(|(_, bindings)| bindings)
}

fn match_sequence(
    elements: &[MatcherElement],
    stream: &TokenStream,
    pos: usize,
    steps: &mut usize,
) -> Result<Option<(usize, MacroBindings)>, MacroError> {
    *steps += 1;
    if *steps > MAX_BACKTRACK_STEPS {
        return Err(MacroError::new(
            "Macro pattern matching exceeded backtracking step limit",
            stream.span(),
        ));
    }

    let Some((first, rest)) = elements.split_first() else {
        return Ok(Some((pos, MacroBindings::new())));
    };

    match first {
        MatcherElement::Literal { lexeme, token } => {
            let Some(TokenTree::Leaf(actual_tok, _)) = stream.get(pos) else {
                return Ok(None);
            };
            let actual_lex = stream.lexeme_at(pos).unwrap_or("");
            if actual_lex != lexeme || (actual_tok.kind != token.kind && actual_lex != lexeme) {
                return Ok(None);
            }
            match_sequence(rest, stream, pos + 1, steps)
        }
        MatcherElement::Delimited {
            delim,
            elements: inner_elems,
            ..
        } => {
            let Some(TokenTree::Delimited {
                delim: actual_delim,
                stream: inner_stream,
                ..
            }) = stream.get(pos)
            else {
                return Ok(None);
            };
            if actual_delim != delim {
                return Ok(None);
            }
            let Some((inner_end, inner_bindings)) =
                match_sequence(inner_elems, inner_stream, 0, steps)?
            else {
                return Ok(None);
            };
            if inner_end != inner_stream.len() {
                return Ok(None);
            }
            let Some((tail_end, mut tail_bindings)) =
                match_sequence(rest, stream, pos + 1, steps)?
            else {
                return Ok(None);
            };
            merge_bindings(&mut tail_bindings, inner_bindings);
            Ok(Some((tail_end, tail_bindings)))
        }
        MatcherElement::Metavar { name, kind, .. } => {
            let candidates = match_fragment_candidates(stream, pos, *kind);
            for end_pos in candidates {
                if let Some((tail_end, mut tail_bindings)) =
                    match_sequence(rest, stream, end_pos, steps)?
                {
                    let captured = stream.slice(pos, end_pos);
                    tail_bindings.insert(
                        name.clone(),
                        BindingValue::Fragment {
                            kind: *kind,
                            stream: captured,
                        },
                    );
                    return Ok(Some((tail_end, tail_bindings)));
                }
            }
            Ok(None)
        }
        MatcherElement::Repeat {
            pattern,
            sep,
            op,
            bound_vars,
            ..
        } => {
            let mut rounds: Vec<(usize, Vec<MacroBindings>)> = Vec::new();
            collect_repetition_rounds(
                pattern,
                sep.as_ref(),
                *op,
                stream,
                pos,
                Vec::new(),
                &mut rounds,
                steps,
            )?;

            for (rep_end, iter_bindings) in rounds.into_iter().rev() {
                if let Some((tail_end, mut tail_bindings)) =
                    match_sequence(rest, stream, rep_end, steps)?
                {
                    insert_repetition_bindings(&mut tail_bindings, bound_vars, &iter_bindings);
                    return Ok(Some((tail_end, tail_bindings)));
                }
            }
            Ok(None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_repetition_rounds(
    pattern: &[MatcherElement],
    sep: Option<&(Token, String)>,
    op: RepeatOp,
    stream: &TokenStream,
    pos: usize,
    acc: Vec<MacroBindings>,
    out: &mut Vec<(usize, Vec<MacroBindings>)>,
    steps: &mut usize,
) -> Result<(), MacroError> {
    *steps += 1;
    if *steps > MAX_BACKTRACK_STEPS {
        return Err(MacroError::new(
            "Macro repetition matching exceeded backtracking step limit",
            stream.span(),
        ));
    }

    let count = acc.len();
    let count_ok = match op {
        RepeatOp::ZeroOrMore => true,
        RepeatOp::OneOrMore => count >= 1,
        RepeatOp::ZeroOrOne => count <= 1,
    };
    if count_ok {
        out.push((pos, acc.clone()));
    }
    if matches!(op, RepeatOp::ZeroOrOne) && count >= 1 {
        return Ok(());
    }

    let mut next_start = pos;
    if count > 0 {
        if let Some((_, sep_lex)) = sep {
            if !matches!(stream.get(next_start), Some(TokenTree::Leaf(_, _)))
                || stream.lexeme_at(next_start) != Some(sep_lex.as_str())
            {
                return Ok(());
            }
            next_start += 1;
        }
    }

    if let Some((iter_end, iter_bindings)) = match_sequence(pattern, stream, next_start, steps)? {
        if iter_end > next_start || (count == 0 && sep.is_none()) {
            if iter_end == next_start && matches!(op, RepeatOp::ZeroOrMore | RepeatOp::OneOrMore) {
                if count == 0 {
                    let mut next_acc = acc;
                    next_acc.push(iter_bindings);
                    if matches!(op, RepeatOp::OneOrMore) {
                        out.push((iter_end, next_acc));
                    }
                }
                return Ok(());
            }
            let mut next_acc = acc;
            next_acc.push(iter_bindings);
            collect_repetition_rounds(pattern, sep, op, stream, iter_end, next_acc, out, steps)?;
        }
    }
    Ok(())
}

fn merge_bindings(dst: &mut MacroBindings, src: MacroBindings) {
    for (k, v) in src.entries {
        dst.entries.insert(k, v);
    }
}

fn insert_repetition_bindings(
    dst: &mut MacroBindings,
    bound_vars: &[String],
    iter_bindings: &[MacroBindings],
) {
    for var in bound_vars {
        let mut per_round = Vec::with_capacity(iter_bindings.len());
        for round in iter_bindings {
            let mut frame = MacroBindings::new();
            if let Some(val) = round.get(var) {
                frame.insert(var.clone(), val.clone());
            }
            per_round.push(frame);
        }
        dst.insert(var.clone(), BindingValue::Repetition(per_round));
    }
}
