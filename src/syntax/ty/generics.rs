//! Zero-dependency token-level generic monomorphization (`struct<T>`, `enum<T>`, `impl<T>`)
//! and trait default-method specialization for `rux::syntax`.

use crate::core::cold_meta::InlineHint;
use crate::core::{BorrowKind, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use crate::syntax::state::{
    ClosureBinding, GenericFnTemplate, GenericTemplate, ParsedAttrFlags, PodParser,
    TraitDefaultMethodTemplate, TraitImplDefaultCandidate,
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
            if matches!(prev, "mut" | "const" | "dyn" | "impl" | "," | ";" | ":") {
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
        && arg.last().map(|s| s.as_str()) == Some(">")
    {
        if let Some(a_lt) = arg.iter().position(|s| s == "<") {
            if a_lt >= 1 && arg[a_lt - 1] == pat[0].1 {
                let p_parts = split_top_level_commas_pat(&pat[2..pat.len() - 1]);
                let a_parts = split_top_level_commas_str(&arg[a_lt + 1..arg.len() - 1]);
                for (pp, ap) in p_parts.iter().zip(a_parts.iter()) {
                    unify_pattern(pp, ap, tp_set, bindings);
                }
            }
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

fn extract_impl_method_param_tokens(
    tokens: &[(bool, String)],
    method_name: &str,
    tmpl_name: &str,
    type_params: &[String],
) -> Option<Vec<Vec<(bool, String)>>> {
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let lx = tokens[i].1.as_str();
        if lx == "{" {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if lx == "}" {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 1 && lx == "fn" && i + 2 < tokens.len() && tokens[i + 1].1 == method_name {
            let mut cur = i + 2;
            if cur < tokens.len() && tokens[cur].1 == "<" {
                cur = skip_balanced_angles_lexeme(tokens, cur);
            }
            if cur >= tokens.len() || tokens[cur].1 != "(" {
                i += 1;
                continue;
            }
            cur += 1;
            let mut params = Vec::new();
            let mut cur_toks: Vec<(bool, String)> = Vec::new();
            let mut angle = 0usize;
            let mut paren = 0usize;
            let mut brack = 0usize;
            while cur < tokens.len() {
                let (is_id, ref plx) = tokens[cur];
                if angle == 0 && paren == 0 && brack == 0 && (plx == ")" || plx == ",") {
                    if !cur_toks.is_empty() {
                        if let Some(ci) = cur_toks.iter().position(|(_, s)| s == ":") {
                            params.push(cur_toks[(ci + 1)..].to_vec());
                        } else if cur_toks.iter().any(|(_, s)| s == "self") {
                            let mut expanded = Vec::new();
                            let short = tmpl_name.rsplit("::").next().unwrap_or(tmpl_name);
                            for (tid, ts) in &cur_toks {
                                if ts == "self" {
                                    expanded.push((true, short.to_string()));
                                    if !type_params.is_empty() {
                                        expanded.push((false, "<".to_string()));
                                        for (ti, tp) in type_params.iter().enumerate() {
                                            if ti > 0 { expanded.push((false, ",".to_string())); }
                                            expanded.push((true, tp.clone()));
                                        }
                                        expanded.push((false, ">".to_string()));
                                    }
                                } else {
                                    expanded.push((*tid, ts.clone()));
                                }
                            }
                            params.push(expanded);
                        }
                        cur_toks.clear();
                    }
                    if plx == ")" {
                        break;
                    }
                    cur += 1;
                    continue;
                }
                match plx.as_str() {
                    "<" => angle += 1,
                    ">" => angle = angle.saturating_sub(1),
                    ">>" => angle = angle.saturating_sub(2),
                    "(" => paren += 1,
                    ")" => paren = paren.saturating_sub(1),
                    "[" => brack += 1,
                    "]" => brack = brack.saturating_sub(1),
                    _ => {}
                }
                cur_toks.push((is_id, plx.clone()));
                cur += 1;
            }
            return Some(params);
        }
        i += 1;
    }
    None
}

/// Infers struct generic type arguments from an associated constructor/function call like `BufWriter::new(wf)`.
pub(in crate::syntax) fn infer_struct_type_args_from_method(
    tmpl: &GenericTemplate,
    method_name: &str,
    arg_type_srcs: &[String],
) -> Option<Vec<String>> {
    if tmpl.type_params.is_empty() || arg_type_srcs.is_empty() {
        return None;
    }
    let tp_set: HashSet<String> = tmpl.type_params.iter().cloned().collect();
    for imp in &tmpl.impl_blocks {
        if imp.trait_prefix.is_some() {
            continue;
        }
        let Some(param_toks) = extract_impl_method_param_tokens(
            &imp.body_tokens, method_name, &tmpl.name, &tmpl.type_params,
        ) else {
            continue;
        };
        if param_toks.len() != arg_type_srcs.len() {
            continue;
        }
        let mut bindings: HashMap<String, String> = HashMap::new();
        for (pat_raw, arg_src) in param_toks.iter().zip(arg_type_srcs.iter()) {
            let pat = split_shr_pats(pat_raw);
            let arg_toks = tokenize_type_str_split(arg_src);
            unify_pattern(&pat, &arg_toks, &tp_set, &mut bindings);
        }
        if tmpl.type_params.iter().all(|tp| bindings.contains_key(tp)) {
            return Some(
                tmpl.type_params
                    .iter()
                    .map(|tp| bindings[tp].clone())
                    .collect(),
            );
        }
    }
    None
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
    if tmpl.is_async {
        out.push_str("async ");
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

        if is_ident && lx == "Self" && i + 2 < toks.len() && toks[i + 1].1 == "::" && toks[i + 2].0 {
            let member = &toks[i + 2].1;
            if let Some(rep) = assoc_map.get(member) {
                out.push_str(rep);
                out.push(' ');
                i += 3;
                if i < toks.len() && toks[i].1 == "<" { i = skip_balanced_angles_lexeme(toks, i); }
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

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_generic_param_names(&mut self) -> Vec<String> {
        let mut params = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return params;
        }
        self.advance();
        let mut depth = 1usize;
        let mut paren = 0usize;
        let mut expect_param = true;
        while !self.is_eof() && depth > 0 {
            if depth == 1 && paren == 0 && self.try_parse_lifetime_sym().is_some() {
                expect_param = false;
                continue;
            }
            let (tok, tok_idx) = self.advance_idx();
            match tok.kind {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => depth -= 1,
                TokenKind::Shr => depth = depth.saturating_sub(2),
                TokenKind::LParen => paren += 1,
                TokenKind::RParen => paren = paren.saturating_sub(1),
                TokenKind::Comma if depth == 1 && paren == 0 => expect_param = true,
                TokenKind::Colon if depth == 1 && paren == 0 => expect_param = false,
                TokenKind::Ident if depth == 1 && paren == 0 && expect_param => {
                    params.push(self.lex_at(tok_idx).to_string());
                    expect_param = false;
                }
                _ => {}
            }
        }
        params
    }

    pub(in crate::syntax) fn collect_param_type_tokens(&mut self) -> Vec<Vec<(bool, String)>> {
        let mut out = Vec::new();
        if self.peek().kind != TokenKind::LParen {
            return out;
        }
        self.advance();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            let mut param_toks: Vec<(bool, String)> = Vec::new();
            let mut angle = 0usize;
            let mut paren = 0usize;
            let mut brack = 0usize;
            let mut colon_idx: Option<usize> = None;
            while !self.is_eof() {
                let tk = self.peek();
                if angle == 0 && paren == 0 && brack == 0 {
                    if tk.kind == TokenKind::RParen || tk.kind == TokenKind::Comma {
                        break;
                    }
                    if tk.kind == TokenKind::Colon && colon_idx.is_none() {
                        colon_idx = Some(param_toks.len());
                    }
                }
                let lx = self.peek_lex().to_string();
                if matches!(tk.kind, TokenKind::IntLit(_))
                    && lx.starts_with('\'')
                    && !lx.ends_with('\'')
                {
                    let mut merged = lx;
                    let mut last_end = tk.span.end;
                    self.advance();
                    while !self.is_eof() {
                        let nxt = self.peek();
                        if nxt.span.start != last_end {
                            break;
                        }
                        let nlx = self.peek_lex();
                        if nlx.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                            merged.push_str(nlx);
                            last_end = nxt.span.end;
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    param_toks.push((false, merged));
                    continue;
                }
                match tk.kind {
                    TokenKind::Lt => angle += 1,
                    TokenKind::Gt => angle = angle.saturating_sub(1),
                    TokenKind::Shr => angle = angle.saturating_sub(2),
                    TokenKind::LParen => paren += 1,
                    TokenKind::RParen => paren = paren.saturating_sub(1),
                    TokenKind::LBracket => brack += 1,
                    TokenKind::RBracket => brack = brack.saturating_sub(1),
                    _ => {}
                }
                self.advance();
                param_toks.push((tk.kind == TokenKind::Ident && !lx.starts_with('\''), lx));
            }
            if let Some(ci) = colon_idx {
                out.push(param_toks[(ci + 1)..].to_vec());
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        if self.peek().kind == TokenKind::RParen {
            self.advance();
        }
        out
    }

    pub(in crate::syntax) fn capture_generic_fn_template(&mut self, attrs: ParsedAttrFlags) {
        let mut is_async = false;
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "async" {
            is_async = true;
            self.advance();
        }
        self.capture_generic_fn_template_with_async(attrs, is_async);
    }

    pub(in crate::syntax) fn capture_generic_fn_template_with_async(
        &mut self,
        attrs: ParsedAttrFlags,
        is_async: bool,
    ) {
        let is_cfg_test = attrs.is_cfg_test || self.in_cfg_test_mod;
        let mut is_unsafe = false;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
            self.advance();
            if self.peek().kind == TokenKind::StrLit {
                self.advance();
            }
        }
        let fn_start = self.cursor;
        if self.peek().kind != TokenKind::KwFn {
            return;
        }
        self.advance();
        if self.peek().kind != TokenKind::Ident {
            return;
        }
        let (_, name_idx) = self.advance_idx();
        let raw_name = self.lex_at(name_idx).to_string();
        let type_params = self.parse_generic_param_names();
        let param_type_tokens = self.collect_param_type_tokens();
        let mut brack = 0usize;
        let mut paren = 0usize;
        while !self.is_eof() {
            let k = self.peek().kind;
            if brack == 0 && paren == 0 && matches!(k, TokenKind::LBrace | TokenKind::Semi) {
                break;
            }
            match k {
                TokenKind::LBracket => brack += 1,
                TokenKind::RBracket => brack = brack.saturating_sub(1),
                TokenKind::LParen => paren += 1,
                TokenKind::RParen => paren = paren.saturating_sub(1),
                _ => {}
            }
            self.advance();
        }
        if self.peek().kind != TokenKind::LBrace {
            if self.peek().kind == TokenKind::Semi {
                self.advance();
            }
            return;
        }
        self.advance();
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            match self.advance().kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => depth -= 1,
                _ => {}
            }
        }
        let fn_end = self.cursor.saturating_sub(1);
        let fn_tokens = snapshot_body_tokens(
            self.source,
            &self.tokens,
            self.token_lexemes.as_deref(),
            fn_start,
            fn_end,
        );
        let impl_struct = self
            .current_impl
            .as_ref()
            .and_then(|c| c.struct_idx.map(|sidx| (sidx, c.target_name.clone())));
        let mod_prefix = if impl_struct.is_none() && !self.mod_stack.is_empty() {
            Some(self.mod_stack.join("::"))
        } else {
            None
        };
        let tmpl_key = if let Some((_, ref sname)) = impl_struct {
            format!("{}::{}", sname, raw_name)
        } else if let Some(ref mp) = mod_prefix {
            let qual = format!("{}::{}", mp, raw_name);
            self.mod_local_fns.insert(raw_name.clone(), qual.clone());
            qual
        } else {
            raw_name.clone()
        };
        self.generic_fn_templates.insert(
            tmpl_key,
            GenericFnTemplate {
                name: raw_name,
                mod_prefix,
                impl_struct,
                is_cfg_test,
                is_async,
                is_unsafe,
                inline_hint: attrs.inline_hint,
                is_cold: attrs.is_cold,
                is_intrinsic: attrs.is_intrinsic,
                type_params,
                param_type_tokens,
                fn_tokens,
            },
        );
    }

    pub(in crate::syntax) fn register_param_var_in_scope(&mut self, p_sym: SymbolId, p_ty: TypeId) {
        let base_p_ty = p_ty.strip_ref();
        if base_p_ty == TypeId::STR {
            self.str_vars.insert(p_sym);
            self.slice_vars.insert(p_sym);
        } else if base_p_ty == TypeId::BYTES {
            self.slice_vars.insert(p_sym);
        } else if let TypeKind::ArrayI32(arr_len) = p_ty.classify() {
            self.array_vars.insert(p_sym, arr_len as u32);
        } else if let TypeKind::Vec(elem_ty) = p_ty.classify() {
            self.vec_vars.insert(p_sym, elem_ty);
        } else if let TypeKind::Map(k_ty, v_ty) = p_ty.classify() {
            self.map_vars.insert(p_sym, (k_ty, v_ty));
        } else if base_p_ty == TypeId::STRING {
            self.string_vars.insert(p_sym);
        } else if let TypeKind::Enum(eidx) = p_ty.classify() {
            self.local_enums.insert(p_sym, eidx);
            if self
                .table
                .enums
                .get(eidx)
                .map(|e| {
                    let en = self.table.symbols.resolve(e.name);
                    en == "Result" || en.starts_with("__Result_")
                })
                .unwrap_or(false)
            {
                self.result_vars.insert(p_sym);
            }
        } else if let TypeKind::Struct(sidx) = p_ty.classify() {
            self.local_structs.insert(p_sym, sidx);
            if let Some(&(cidx, _, ref fn_name)) = self.closure_env_by_struct.get(&sidx) {
                self.closure_vars.insert(
                    p_sym,
                    ClosureBinding {
                        fn_name: fn_name.clone(),
                        env_struct_idx: Some(sidx),
                        closure_idx: cidx,
                        fn_ptr_adapter: None,
                    },
                );
            }
        } else if let TypeKind::Union(uidx) = p_ty.classify() {
            self.local_unions.insert(p_sym, uidx);
        } else {
            if p_ty.is_fn_ptr() {
                self.fn_ptr_vars.insert(p_sym, p_ty);
            } else {
                self.scoped_scalars.insert(p_sym);
            }
            if p_ty != TypeId::UNKNOWN {
                self.scalar_var_types.insert(p_sym, p_ty);
            }
        }
    }

    pub(in crate::syntax) fn try_parse_impl_self_param(
        &mut self,
        params: &mut Vec<(SymbolId, TypeId)>,
        param_borrows: &mut Vec<Option<BorrowKind>>,
        param_muts: &mut Vec<bool>,
    ) -> bool {
        let Some((_, impl_ty)) = self
            .current_impl
            .as_ref()
            .map(|c| (c.struct_idx, c.target_ty))
        else {
            return false;
        };
        let saved = self.cursor;
        let (bkind, is_mut_recv) = if self.peek().kind == TokenKind::Amp {
            self.advance();
            let _ = self.try_parse_lifetime_sym();
            if self.peek().kind == TokenKind::KwMut && self.peek_n_lex(1) == "self" {
                self.advance();
                (Some(BorrowKind::Mutable), true)
            } else if self.peek_lex() == "self" {
                (Some(BorrowKind::Shared), false)
            } else {
                self.cursor = saved;
                return false;
            }
        } else if self.peek_lex() == "self" && self.peek_n(1).kind != TokenKind::Colon {
            (None, false)
        } else if self.peek().kind == TokenKind::KwMut
            && self.peek_n_lex(1) == "self"
            && self.peek_n(2).kind != TokenKind::Colon
        {
            self.advance();
            (None, true)
        } else {
            return false;
        };
        let (_, self_idx) = self.advance_idx();
        let self_sym = self.intern_at(self_idx);
        if let Some(bk) = bkind {
            self.ref_params.insert(self_sym);
            self.ref_param_kinds.insert(self_sym, bk);
        }
        self.register_param_var_in_scope(self_sym, impl_ty);
        params.push((self_sym, impl_ty));
        param_borrows.push(bkind);
        param_muts.push(is_mut_recv);
        true
    }
}

