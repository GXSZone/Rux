//! Zero-dependency token-level generic monomorphization (`struct<T>`, `enum<T>`, `impl<T>`)
//! and trait default-method specialization for `rux::syntax`.

use crate::core::cold_meta::InlineHint;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use crate::syntax::state::{
    GenericFnTemplate, GenericTemplate, TraitDefaultMethodTemplate, TraitImplDefaultCandidate,
};
use std::collections::{HashMap, HashSet};

/// Captures raw token lexemes and whether each token is a substitutable type identifier.
pub(in crate::syntax) fn snapshot_body_tokens(
    source: &str,
    tokens: &[Token],
    token_lexemes: Option<&[String]>,
    start_tok: usize,
    end_tok: usize,
) -> Vec<(bool, String)> {
    let lex_of = |i: usize, tok: Token| -> &str {
        if let Some(lexs) = token_lexemes {
            lexs.get(i).map(String::as_str).unwrap_or("")
        } else {
            tok.lexeme(source)
        }
    };
    let limit = end_tok.min(tokens.len().saturating_sub(1));
    let mut out = Vec::with_capacity(limit.saturating_sub(start_tok) + 1);
    let mut idx = start_tok;
    while idx <= limit {
        let tok = tokens[idx];
        let lx = lex_of(idx, tok);
        if matches!(tok.kind, TokenKind::IntLit(_)) && lx.starts_with('\'') && !lx.ends_with('\'') {
            let mut merged = lx.to_string();
            let mut last_end = tok.span.end;
            let mut j = idx + 1;
            while j <= limit {
                let nxt = tokens[j];
                if nxt.span.start != last_end {
                    break;
                }
                let nlx = lex_of(j, nxt);
                if nlx.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    merged.push_str(nlx);
                    last_end = nxt.span.end;
                    j += 1;
                } else {
                    break;
                }
            }
            out.push((false, merged));
            idx = j;
            continue;
        }
        let is_ident = tok.kind == TokenKind::Ident && !lx.starts_with('\'');
        out.push((is_ident, lx.to_string()));
        idx += 1;
    }
    out
}

/// Sanitizes a concrete Rust type string into a valid monomorphized identifier suffix.
pub(in crate::syntax) fn mangle_generic_name(base: &str, type_args: &[String]) -> String {
    let mut out = String::from(base);
    for arg in type_args {
        out.push_str("__");
        for ch in arg.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
    }
    out
}

/// Rewrites a generic `struct`/`enum` definition and its attached `impl<...>` blocks into
/// monomorphized standard Rust source ready for `SwarLexer` + `PodParser`.
pub(in crate::syntax) fn build_monomorphized_source(
    tmpl: &GenericTemplate,
    type_args: &[String],
    mangled: &str,
) -> String {
    let mut subs: HashMap<String, String> = HashMap::new();
    for (idx, param) in tmpl.type_params.iter().enumerate() {
        let arg = type_args
            .get(idx)
            .cloned()
            .unwrap_or_else(|| "i32".to_string());
        subs.insert(param.clone(), arg);
    }

    let mut out = String::with_capacity(512);
    if tmpl.is_copy && !tmpl.is_enum {
        out.push_str("#[derive(Copy, Clone)]\n");
    }
    out.push_str(if tmpl.is_enum { "enum " } else { "struct " });
    out.push_str(mangled);
    out.push(' ');
    rewrite_token_range(&tmpl.body_tokens, &tmpl.name, mangled, &subs, &mut out);
    out.push('\n');

    for imp in &tmpl.impl_blocks {
        let mut imp_subs = subs.clone();
        for (idx, param) in imp.impl_type_params.iter().enumerate() {
            let arg = type_args
                .get(idx)
                .cloned()
                .unwrap_or_else(|| "i32".to_string());
            imp_subs.insert(param.clone(), arg);
        }
        out.push_str("impl ");
        if let Some(ref tr) = imp.trait_prefix {
            out.push_str(tr);
            out.push_str(" for ");
        }
        out.push_str(mangled);
        out.push(' ');
        rewrite_token_range(&imp.body_tokens, &tmpl.name, mangled, &imp_subs, &mut out);
        out.push('\n');
    }
    out
}

fn rewrite_token_range(
    tokens: &[(bool, String)],
    tmpl_name: &str,
    mangled: &str,
    subs: &HashMap<String, String>,
    out: &mut String,
) {
    let mut i = 0usize;
    while i < tokens.len() {
        let (is_ident, ref lx) = tokens[i];
        if is_ident && lx == tmpl_name {
            out.push_str(mangled);
            out.push(' ');
            let look = i + 1;
            if look < tokens.len() && tokens[look].1 == "::" {
                let after_cc = look + 1;
                if after_cc < tokens.len() && tokens[after_cc].1 == "<" {
                    i = skip_balanced_angles_lexeme(tokens, after_cc);
                    continue;
                }
            }
            if look < tokens.len() && tokens[look].1 == "<" {
                i = skip_balanced_angles_lexeme(tokens, look);
                continue;
            }
            i += 1;
            continue;
        }
        if is_ident {
            if let Some(rep) = subs.get(lx) {
                out.push_str(rep);
            } else {
                out.push_str(lx);
            }
        } else {
            out.push_str(lx);
        }
        out.push(' ');
        i += 1;
    }
}

fn skip_balanced_angles_lexeme(tokens: &[(bool, String)], lt_idx: usize) -> usize {
    let mut i = lt_idx + 1;
    let mut depth = 1usize;
    while i < tokens.len() && depth > 0 {
        match tokens[i].1.as_str() {
            "<" => depth += 1,
            ">" => depth -= 1,
            ">>" => depth = depth.saturating_sub(2),
            _ => {}
        }
        i += 1;
    }
    i
}

pub(in crate::syntax) fn canonicalize_type_str(raw: &str) -> String {
    let toks = tokenize_type_str_raw(raw);
    if toks.is_empty() {
        return raw.trim().to_string();
    }
    join_type_tokens(&toks)
}

fn tokenize_type_str_raw(raw: &str) -> Vec<String> {
    let toks = SwarLexer::tokenize(raw);
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0usize;
    while i < toks.len() {
        let tok = toks[i];
        if tok.kind == TokenKind::Eof {
            break;
        }
        let lx = tok.lexeme(raw);
        if tok.kind == TokenKind::Amp {
            out.push("&".to_string());
            i += 1;
            if i < toks.len() {
                let lt = toks[i];
                let llx = lt.lexeme(raw);
                if matches!(lt.kind, TokenKind::IntLit(_))
                    && llx.starts_with('\'')
                    && !llx.ends_with('\'')
                {
                    let mut last_end = lt.span.end;
                    i += 1;
                    while i < toks.len() {
                        let nxt = toks[i];
                        if nxt.span.start != last_end {
                            break;
                        }
                        let nlx = nxt.lexeme(raw);
                        if nlx.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                            last_end = nxt.span.end;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
            continue;
        }
        out.push(lx.to_string());
        i += 1;
    }
    out
}

fn tokenize_type_str_split(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for t in tokenize_type_str_raw(raw) {
        if t == ">>" {
            out.push(">".to_string());
            out.push(">".to_string());
        } else {
            out.push(t);
        }
    }
    out
}

fn join_type_tokens(toks: &[String]) -> String {
    if toks.is_empty() {
        return "i32".to_string();
    }
    let mut out = String::new();
    for (idx, tok) in toks.iter().enumerate() {
        if idx > 0 {
            let prev = toks[idx - 1].as_str();
            if matches!(prev, "mut" | "," | ";" | ":") {
                out.push(' ');
            }
        }
        out.push_str(tok);
    }
    out
}

fn split_shr_pats(tokens: &[(bool, String)]) -> Vec<(bool, String)> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        let (is_id, ref lx) = tokens[i];
        if lx == ">>" {
            out.push((false, ">".to_string()));
            out.push((false, ">".to_string()));
            i += 1;
        } else if lx == "&" {
            out.push((false, "&".to_string()));
            i += 1;
            if i < tokens.len()
                && !tokens[i].0
                && tokens[i].1.starts_with('\'')
                && !tokens[i].1.ends_with('\'')
            {
                i += 1;
            }
        } else {
            out.push((is_id, lx.clone()));
            i += 1;
        }
    }
    out
}

fn split_top_level_commas_pat(tokens: &[(bool, String)]) -> Vec<&[(bool, String)]> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut angle = 0usize;
    let mut paren = 0usize;
    let mut brack = 0usize;
    for (i, (_, lx)) in tokens.iter().enumerate() {
        match lx.as_str() {
            "<" => angle += 1,
            ">" => angle = angle.saturating_sub(1),
            "(" => paren += 1,
            ")" => paren = paren.saturating_sub(1),
            "[" => brack += 1,
            "]" => brack = brack.saturating_sub(1),
            "," if angle == 0 && paren == 0 && brack == 0 => {
                parts.push(&tokens[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        parts.push(&tokens[start..]);
    }
    parts
}

fn split_top_level_commas_str(tokens: &[String]) -> Vec<&[String]> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut angle = 0usize;
    let mut paren = 0usize;
    let mut brack = 0usize;
    for (i, lx) in tokens.iter().enumerate() {
        match lx.as_str() {
            "<" => angle += 1,
            ">" => angle = angle.saturating_sub(1),
            "(" => paren += 1,
            ")" => paren = paren.saturating_sub(1),
            "[" => brack += 1,
            "]" => brack = brack.saturating_sub(1),
            "," if angle == 0 && paren == 0 && brack == 0 => {
                parts.push(&tokens[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        parts.push(&tokens[start..]);
    }
    parts
}

fn unify_pattern(
    pat: &[(bool, String)],
    arg: &[String],
    tp_set: &HashSet<String>,
    bindings: &mut HashMap<String, String>,
) {
    if pat.is_empty() || arg.is_empty() {
        return;
    }
    if pat.len() == 1 && pat[0].0 && tp_set.contains(&pat[0].1) {
        let joined = join_type_tokens(arg);
        let key = &pat[0].1;
        match bindings.get(key) {
            None => {
                bindings.insert(key.clone(), joined);
            }
            Some(prev) if prev == "i32" && joined != "i32" => {
                bindings.insert(key.clone(), joined);
            }
            _ => {}
        }
        return;
    }
    if pat.len() >= 2 && pat[0].1 == "&" && pat[1].1 == "mut" {
        if arg.len() >= 2 && arg[0] == "&" && arg[1] == "mut" {
            unify_pattern(&pat[2..], &arg[2..], tp_set, bindings);
        }
        return;
    }
    if pat[0].1 == "&" {
        if arg.len() >= 2 && arg[0] == "&" && arg[1] == "mut" {
            unify_pattern(&pat[1..], &arg[2..], tp_set, bindings);
        } else if arg[0] == "&" {
            unify_pattern(&pat[1..], &arg[1..], tp_set, bindings);
        }
        return;
    }
    if pat.len() >= 2
        && pat[0].1 == "("
        && pat.last().map(|t| t.1.as_str()) == Some(")")
        && arg.len() >= 2
        && arg[0] == "("
        && arg.last().map(|s| s.as_str()) == Some(")")
    {
        let p_parts = split_top_level_commas_pat(&pat[1..pat.len() - 1]);
        let a_parts = split_top_level_commas_str(&arg[1..arg.len() - 1]);
        for (pp, ap) in p_parts.iter().zip(a_parts.iter()) {
            unify_pattern(pp, ap, tp_set, bindings);
        }
        return;
    }
    if pat.len() >= 2
        && pat[0].1 == "["
        && pat.last().map(|t| t.1.as_str()) == Some("]")
        && arg.len() >= 2
        && arg[0] == "["
        && arg.last().map(|s| s.as_str()) == Some("]")
    {
        let p_semi = pat.iter().position(|t| t.1 == ";");
        let a_semi = arg.iter().position(|s| s == ";");
        if let (Some(ps), Some(as_)) = (p_semi, a_semi) {
            unify_pattern(&pat[1..ps], &arg[1..as_], tp_set, bindings);
        }
        return;
    }
    if pat.len() >= 4
        && pat[0].1 == "fn"
        && pat[1].1 == "("
        && arg.len() >= 4
        && arg[0] == "fn"
        && arg[1] == "("
    {
        if let (Some(p_rp), Some(a_rp)) = (
            pat.iter().position(|t| t.1 == ")"),
            arg.iter().position(|s| s == ")"),
        ) {
            let p_params = split_top_level_commas_pat(&pat[2..p_rp]);
            let a_params = split_top_level_commas_str(&arg[2..a_rp]);
            for (pp, ap) in p_params.iter().zip(a_params.iter()) {
                unify_pattern(pp, ap, tp_set, bindings);
            }
            if p_rp + 2 < pat.len()
                && pat[p_rp + 1].1 == "->"
                && a_rp + 2 < arg.len()
                && arg[a_rp + 1] == "->"
            {
                unify_pattern(&pat[p_rp + 2..], &arg[a_rp + 2..], tp_set, bindings);
            }
        }
        return;
    }
    if pat.len() >= 4
        && pat[1].1 == "<"
        && pat.last().map(|t| t.1.as_str()) == Some(">")
        && arg.len() >= 4
        && arg[0] == pat[0].1
        && arg[1] == "<"
        && arg.last().map(|s| s.as_str()) == Some(">")
    {
        let p_parts = split_top_level_commas_pat(&pat[2..pat.len() - 1]);
        let a_parts = split_top_level_commas_str(&arg[2..arg.len() - 1]);
        for (pp, ap) in p_parts.iter().zip(a_parts.iter()) {
            unify_pattern(pp, ap, tp_set, bindings);
        }
    }
}

pub(in crate::syntax) fn unify_generic_type_args(
    tmpl: &GenericFnTemplate,
    explicit_targs: &[String],
    arg_type_srcs: &[String],
) -> Vec<String> {
    let tp_set: HashSet<String> = tmpl.type_params.iter().cloned().collect();
    let mut bindings: HashMap<String, String> = HashMap::new();
    for (idx, targ) in explicit_targs.iter().enumerate() {
        let ct = canonicalize_type_str(targ);
        if ct != "_" && !ct.is_empty() {
            if let Some(tp) = tmpl.type_params.get(idx) {
                bindings.insert(tp.clone(), ct);
            }
        }
    }
    for (pat_raw, arg_src) in tmpl.param_type_tokens.iter().zip(arg_type_srcs.iter()) {
        let pat = split_shr_pats(pat_raw);
        let arg_toks = tokenize_type_str_split(arg_src);
        unify_pattern(&pat, &arg_toks, &tp_set, &mut bindings);
    }
    tmpl.type_params
        .iter()
        .map(|tp| bindings.get(tp).cloned().unwrap_or_else(|| "i32".to_string()))
        .collect()
}

pub(in crate::syntax) fn build_monomorphized_fn_source(
    tmpl: &GenericFnTemplate,
    type_args: &[String],
    mangled_short: &str,
) -> String {
    let mut subs: HashMap<String, String> = HashMap::new();
    for (idx, param) in tmpl.type_params.iter().enumerate() {
        let arg = type_args
            .get(idx)
            .cloned()
            .unwrap_or_else(|| "i32".to_string());
        subs.insert(param.clone(), arg);
    }
    let mut out = String::with_capacity(512);
    if tmpl.is_cfg_test {
        out.push_str("#[cfg(test)]\n");
    }
    match tmpl.inline_hint {
        InlineHint::Always => out.push_str("#[inline(always)]\n"),
        InlineHint::Never => out.push_str("#[inline(never)]\n"),
        InlineHint::None => {}
    }
    if tmpl.is_cold {
        out.push_str("#[cold]\n");
    }
    if tmpl.is_intrinsic {
        out.push_str("#[rustc_intrinsic]\n");
    }
    let tokens = &tmpl.fn_tokens;
    if tokens.len() < 2 {
        return out;
    }
    if tmpl.is_unsafe {
        out.push_str("unsafe ");
    }
    out.push_str("fn ");
    out.push_str(mangled_short);
    out.push(' ');
    let mut i = 2usize;
    if i < tokens.len() && tokens[i].1 == "<" {
        i = skip_balanced_angles_lexeme(tokens, i);
    }
    while i < tokens.len() {
        let (is_ident, ref lx) = tokens[i];
        let prev_lx = if i > 0 { tokens[i - 1].1.as_str() } else { "" };
        if is_ident && prev_lx != "." && prev_lx != "let" {
            if let Some(rep) = subs.get(lx) {
                out.push_str(rep);
            } else {
                out.push_str(lx);
            }
        } else {
            out.push_str(lx);
        }
        out.push(' ');
        i += 1;
    }
    out.push('\n');
    out
}

/// Builds monomorphized Rust source for an omitted trait default method specialized to `cand`.
pub(in crate::syntax) fn build_trait_default_method_source(
    tmpl: &TraitDefaultMethodTemplate,
    cand: &TraitImplDefaultCandidate,
    assoc_defaults: &HashMap<String, String>,
) -> String {
    let mut subs: HashMap<String, String> = HashMap::new();
    for (idx, param) in tmpl.trait_type_params.iter().enumerate() {
        let arg = cand
            .trait_type_args
            .get(idx)
            .cloned()
            .unwrap_or_else(|| "i32".to_string());
        subs.insert(param.clone(), arg);
    }

    let mut assoc_map = assoc_defaults.clone();
    for (k, v) in &cand.assoc_type_srcs {
        assoc_map.insert(k.clone(), v.clone());
    }

    let mut out = String::with_capacity(512);
    out.push_str("impl ");
    out.push_str(&cand.target_src);
    out.push_str(" {\n");
    if tmpl.is_unsafe {
        out.push_str("unsafe ");
    }

    let toks = &tmpl.fn_tokens;
    let mut i = 0usize;
    while i < toks.len() {
        let (is_ident, ref lx) = toks[i];

        if lx == "<"
            && i + 6 < toks.len()
            && toks[i + 1].1 == "Self"
            && toks[i + 2].1 == "as"
            && toks[i + 4].1 == ">"
            && toks[i + 5].1 == "::"
            && toks[i + 6].0
        {
            if let Some(rep) = assoc_map.get(&toks[i + 6].1) {
                out.push_str(rep);
                out.push(' ');
                i += 7;
                if i < toks.len() && toks[i].1 == "<" {
                    i = skip_balanced_angles_lexeme(toks, i);
                }
                continue;
            }
        }

        if is_ident && lx == "Self" && i + 2 < toks.len() && toks[i + 1].1 == "::" && toks[i + 2].0
        {
            let member = &toks[i + 2].1;
            if let Some(rep) = assoc_map.get(member) {
                out.push_str(rep);
                out.push(' ');
                i += 3;
                if i < toks.len() && toks[i].1 == "<" {
                    i = skip_balanced_angles_lexeme(toks, i);
                }
                continue;
            }
            out.push_str(&cand.target_prefix);
            out.push_str("::");
            out.push_str(member);
            out.push(' ');
            i += 3;
            continue;
        }

        if is_ident && lx == "Self" {
            out.push_str(&cand.target_src);
            out.push(' ');
            i += 1;
            continue;
        }

        let prev_lx = if i > 0 { toks[i - 1].1.as_str() } else { "" };
        if is_ident && prev_lx != "." && prev_lx != "let" && !tmpl.method_type_params.contains(lx) {
            if let Some(rep) = subs.get(lx) {
                out.push_str(rep);
                out.push(' ');
                i += 1;
                continue;
            }
        }

        out.push_str(lx);
        out.push(' ');
        i += 1;
    }

    out.push_str("\n}\n");
    out
}

