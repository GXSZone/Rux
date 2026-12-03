//! Zero-dependency token-level generic monomorphization (`struct<T>`, `enum<T>`, `impl<T>`)
//! and free-variable capture analysis for zero-cost Rust closures.

use crate::core::cold_meta::InlineHint;
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId};
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use crate::syntax::state::{
    ClosureBinding, GenericFnTemplate, GenericTemplate, TraitDefaultMethodTemplate,
    TraitImplDefaultCandidate,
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

/// Scans closure AST statements for free scalar variables declared in the enclosing function.
pub(in crate::syntax) fn collect_closure_free_vars(
    table: &AstTable,
    stmts: &[(StmtView, crate::core::Span)],
    params: &[(SymbolId, crate::core::TypeId)],
    scoped_scalars: &HashSet<SymbolId>,
) -> Vec<SymbolId> {
    let mut bound: HashSet<SymbolId> = params.iter().map(|&(s, _)| s).collect();
    let mut out = Vec::new();
    let mut seen_out = HashSet::new();
    for &(stmt, _) in stmts {
        scan_stmt_free(table, stmt, scoped_scalars, &mut bound, &mut seen_out, &mut out);
    }
    out
}

fn scan_stmt_free(
    table: &AstTable,
    stmt: StmtView,
    scoped_scalars: &HashSet<SymbolId>,
    bound: &mut HashSet<SymbolId>,
    seen_out: &mut HashSet<SymbolId>,
    out: &mut Vec<SymbolId>,
) {
    match stmt {
        StmtView::Let { name, init, .. } => {
            scan_expr_free(table, init, scoped_scalars, bound, seen_out, out);
            bound.insert(name);
        }
        StmtView::Assign { target, value }
        | StmtView::DerefAssign { target, value }
        | StmtView::FieldAssign { base: target, value, .. } => {
            if !bound.contains(&target) && scoped_scalars.contains(&target) && seen_out.insert(target)
            {
                out.push(target);
            }
            scan_expr_free(table, value, scoped_scalars, bound, seen_out, out);
        }
        StmtView::IndexAssign { base, index, value } => {
            if !bound.contains(&base) && scoped_scalars.contains(&base) && seen_out.insert(base) {
                out.push(base);
            }
            scan_expr_free(table, index, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, value, scoped_scalars, bound, seen_out, out);
        }
        StmtView::PathFieldAssign { target_expr, value }
        | StmtView::RawDerefAssign {
            ptr_expr: target_expr,
            value,
        } => {
            scan_expr_free(table, target_expr, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, value, scoped_scalars, bound, seen_out, out);
        }
        StmtView::While { cond, body_start, body_len } => {
            scan_expr_free(table, cond, scoped_scalars, bound, seen_out, out);
            scan_stmt_slice_free(table, body_start as usize, body_len as usize, scoped_scalars, bound, seen_out, out);
        }
        StmtView::IfStmt { cond, then_start, then_len, else_len } => {
            scan_expr_free(table, cond, scoped_scalars, bound, seen_out, out);
            scan_stmt_slice_free(table, then_start as usize, then_len as usize, scoped_scalars, bound, seen_out, out);
            if else_len > 0 {
                scan_stmt_slice_free(table, then_start as usize + then_len as usize, else_len as usize, scoped_scalars, bound, seen_out, out);
            }
        }
        StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
            scan_expr_free(table, value, scoped_scalars, bound, seen_out, out);
        }
        StmtView::Move { source, dest } => {
            if !bound.contains(&source) && scoped_scalars.contains(&source) && seen_out.insert(source)
            {
                out.push(source);
            }
            bound.insert(dest);
        }
        StmtView::Break | StmtView::Continue => {}
    }
}

fn scan_stmt_slice_free(
    table: &AstTable,
    start: usize,
    len: usize,
    scoped_scalars: &HashSet<SymbolId>,
    bound: &mut HashSet<SymbolId>,
    seen_out: &mut HashSet<SymbolId>,
    out: &mut Vec<SymbolId>,
) {
    for idx in start..(start + len) {
        if let Some((st, _)) = table.pod.stmt_node(StmtId(idx as u32)) {
            scan_stmt_free(table, st, scoped_scalars, bound, seen_out, out);
        }
    }
}

fn scan_expr_free(
    table: &AstTable,
    eid: ExprId,
    scoped_scalars: &HashSet<SymbolId>,
    bound: &HashSet<SymbolId>,
    seen_out: &mut HashSet<SymbolId>,
    out: &mut Vec<SymbolId>,
) {
    if eid == ExprId::NONE {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return;
    };
    match view {
        ExprView::Var(sym) => {
            if !bound.contains(&sym) && scoped_scalars.contains(&sym) && seen_out.insert(sym) {
                out.push(sym);
            }
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr_free(table, lhs, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, rhs, scoped_scalars, bound, seen_out, out);
        }
        ExprView::Borrow { target, .. } | ExprView::BorrowField { base: target, .. } => {
            if !bound.contains(&target) && scoped_scalars.contains(&target) && seen_out.insert(target)
            {
                out.push(target);
            }
        }
        ExprView::Deref(e)
        | ExprView::SliceLen(e)
        | ExprView::Try(e)
        | ExprView::UnaryNeg(e)
        | ExprView::UnsafeBlock(e)
        | ExprView::RawAddrOf { target: e, .. }
        | ExprView::UnionInit { value: e, .. }
        | ExprView::Cast { expr: e, .. }
        | ExprView::Transmute { expr: e, .. } => {
            scan_expr_free(table, e, scoped_scalars, bound, seen_out, out);
        }
        ExprView::FieldAccess { base, .. } => {
            scan_expr_free(table, base, scoped_scalars, bound, seen_out, out);
        }
        ExprView::ArrayIndex { base, index } => {
            if !bound.contains(&base) && scoped_scalars.contains(&base) && seen_out.insert(base) {
                out.push(base);
            }
            scan_expr_free(table, index, scoped_scalars, bound, seen_out, out);
        }
        ExprView::SliceIndex { base, index } => {
            scan_expr_free(table, base, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, index, scoped_scalars, bound, seen_out, out);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_free(table, base, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, start, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, end, scoped_scalars, bound, seen_out, out);
        }
        ExprView::If { cond, then_expr, else_expr, .. } => {
            scan_expr_free(table, cond, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, then_expr, scoped_scalars, bound, seen_out, out);
            scan_expr_free(table, else_expr, scoped_scalars, bound, seen_out, out);
        }
        ExprView::Call { list_start, arg_count, .. } => {
            let list = table.pod.expr_list(list_start, arg_count).to_vec();
            for a in list {
                scan_expr_free(table, a, scoped_scalars, bound, seen_out, out);
            }
        }
        ExprView::StructInit { list_start, list_len, .. } => {
            let list = table.pod.expr_list(list_start, list_len).to_vec();
            for a in list {
                scan_expr_free(table, a, scoped_scalars, bound, seen_out, out);
            }
        }
        ExprView::EnumInit { list_start, payload_len, .. } => {
            let list = table.pod.expr_list(list_start, payload_len as u16).to_vec();
            for a in list {
                scan_expr_free(table, a, scoped_scalars, bound, seen_out, out);
            }
        }
        ExprView::Match { scrutinee, arm_start, arm_count } => {
            scan_expr_free(table, scrutinee, scoped_scalars, bound, seen_out, out);
            let arms = table.pod.match_arms(arm_start, arm_count).to_vec();
            for arm in arms {
                let mut sub = bound.clone();
                for bi in 0..(arm.binding_count as usize).min(arm.bindings.len()) {
                    if arm.bindings[bi] != SymbolId::NONE {
                        sub.insert(arm.bindings[bi]);
                    }
                }
                scan_expr_free(table, arm.body, scoped_scalars, &sub, seen_out, out);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            let mut sub = bound.clone();
            scan_stmt_slice_free(
                table,
                stmt_start as usize,
                stmt_len as usize,
                scoped_scalars,
                &mut sub,
                seen_out,
                out,
            );
            scan_expr_free(table, tail, scoped_scalars, &sub, seen_out, out);
        }
        ExprView::ArrayLit { list_start, list_len } => {
            let list = table.pod.expr_list(list_start, list_len).to_vec();
            for a in list {
                scan_expr_free(table, a, scoped_scalars, bound, seen_out, out);
            }
        }
        ExprView::InlineAsm(asm_idx) => {
            if let Some(spec) = table.cold.inline_asm(asm_idx).cloned() {
                for op in &spec.operands {
                    scan_expr_free(table, op.expr, scoped_scalars, bound, seen_out, out);
                    if let Some(target_sym) = op.out_target {
                        if !bound.contains(&target_sym)
                            && scoped_scalars.contains(&target_sym)
                            && seen_out.insert(target_sym)
                        {
                            out.push(target_sym);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Synthesizes either a free top-level closure function (when `free_vars` is empty)
/// or a stack-allocated `#[derive(Copy)]` environment struct + `&self` method (`__ClosureEnv_N::call`).
#[allow(clippy::too_many_arguments)]
pub(in crate::syntax) fn build_closure_items(
    table: &mut AstTable,
    closure_id: u32,
    params: Vec<(SymbolId, TypeId)>,
    return_ty: TypeId,
    mut body_stmts: Vec<(StmtView, Span)>,
    free_vars: Vec<SymbolId>,
    span: Span,
) -> (ClosureBinding, ExprId) {
    if let Some((StmtView::Expr(e), sp)) = body_stmts.last().copied() {
        let len = body_stmts.len();
        body_stmts[len - 1] = (StmtView::Return(e), sp);
    }

    if free_vars.is_empty() {
        let fn_name = format!("__closure_{}", closure_id);
        let fn_sym = table.symbols.intern(&fn_name);
        let (stmt_start, stmt_len) = table.pod.push_stmts(&body_stmts);
        table.functions.push(FunctionDef {
            name: fn_sym,
            name_span: span,
            params,
            return_ty,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span,
        });
        let placeholder = table.pod.push_expr(ExprView::IntLit(0), span);
        return (
            ClosureBinding {
                fn_name,
                env_struct_idx: None,
            },
            placeholder,
        );
    }

    let env_name = format!("__ClosureEnv_{}", closure_id);
    let env_sym = table.symbols.intern(&env_name);
    let sidx = table.structs.len();
    let mut fields = Vec::with_capacity(free_vars.len());
    for (slot_idx, &cap_sym) in free_vars.iter().enumerate() {
        fields.push(StructFieldDef {
            name: cap_sym,
            ty: TypeId::I32,
            offset_bytes: (slot_idx as u32) * 4,
            slot_index: slot_idx as u32,
            span,
        });
    }
    let total_slots = (free_vars.len() as u32).max(1);
    table.structs.push(StructDef {
        name: env_sym,
        name_span: span,
        fields,
        size_bytes: total_slots * 4,
        align_bytes: 4,
        total_slots,
        is_copy: true,
        span,
    });

    let self_sym = table.symbols.intern("self");
    let mut method_params = Vec::with_capacity(1 + params.len());
    method_params.push((self_sym, TypeId::struct_type(sidx as u32)));
    method_params.extend(params);

    let mut full_body = Vec::with_capacity(free_vars.len() + body_stmts.len());
    for &cap_sym in &free_vars {
        let self_e = table.pod.push_expr(ExprView::Var(self_sym), span);
        let fld_e = table.pod.push_expr(
            ExprView::FieldAccess {
                base: self_e,
                field: cap_sym,
            },
            span,
        );
        full_body.push((
            StmtView::Let {
                name: cap_sym,
                mutable: false,
                ty: TypeId::I32,
                init: fld_e,
            },
            span,
        ));
    }
    full_body.extend(body_stmts);

    let fn_name = format!("{}::call", env_name);
    let fn_sym = table.symbols.intern(&fn_name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&full_body);
    table.functions.push(FunctionDef {
        name: fn_sym,
        name_span: span,
        params: method_params,
        return_ty,
        is_generic: false,
        receiver_struct: Some(sidx),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span,
    });

    let init_args: Vec<ExprId> = free_vars
        .iter()
        .map(|&s| table.pod.push_expr(ExprView::Var(s), span))
        .collect();
    let (list_start, list_len) = table.pod.push_expr_list(&init_args);
    let env_init = table.pod.push_expr(
        ExprView::StructInit {
            struct_name: env_sym,
            list_start,
            list_len,
        },
        span,
    );
    (
        ClosureBinding {
            fn_name,
            env_struct_idx: Some(sidx),
        },
        env_init,
    )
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

