//! Zero-dependency token-level generic monomorphization (`struct<T>`, `enum<T>`, `impl<T>`)
//! and free-variable capture analysis for zero-cost Rust closures.

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId};
use crate::syntax::lexer::{Token, TokenKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub(super) struct GenericImplTemplate {
    pub(super) trait_prefix: Option<String>,
    pub(super) impl_type_params: Vec<String>,
    pub(super) body_tokens: Vec<(bool, String)>,
}

#[derive(Debug, Clone)]
pub(super) struct GenericTemplate {
    pub(super) name: String,
    pub(super) is_copy: bool,
    pub(super) is_enum: bool,
    pub(super) type_params: Vec<String>,
    pub(super) body_tokens: Vec<(bool, String)>,
    pub(super) impl_blocks: Vec<GenericImplTemplate>,
}

#[derive(Debug, Clone)]
pub(super) struct ClosureBinding {
    pub(super) fn_name: String,
    pub(super) env_struct_idx: Option<usize>,
}

/// Captures raw token lexemes and whether each token is a substitutable type identifier.
pub(super) fn snapshot_body_tokens(
    source: &str,
    tokens: &[Token],
    start_tok: usize,
    end_tok: usize,
) -> Vec<(bool, String)> {
    let limit = end_tok.min(tokens.len().saturating_sub(1));
    let mut out = Vec::with_capacity(limit.saturating_sub(start_tok) + 1);
    for tok in &tokens[start_tok..=limit] {
        let is_ident = tok.kind == TokenKind::Ident;
        out.push((is_ident, tok.lexeme(source).to_string()));
    }
    out
}

/// Sanitizes a concrete Rust type string into a valid monomorphized identifier suffix.
pub(super) fn mangle_generic_name(base: &str, type_args: &[String]) -> String {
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
pub(super) fn build_monomorphized_source(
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

/// Scans closure AST statements for free scalar variables declared in the enclosing function.
pub(super) fn collect_closure_free_vars(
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
        ExprView::Deref(e) | ExprView::SliceLen(e) | ExprView::Try(e) => {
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
                for bi in 0..(arm.binding_count as usize).min(2) {
                    if arm.bindings[bi] != SymbolId::NONE {
                        sub.insert(arm.bindings[bi]);
                    }
                }
                scan_expr_free(table, arm.body, scoped_scalars, &sub, seen_out, out);
            }
        }
        ExprView::ArrayLit { list_start, list_len } => {
            let list = table.pod.expr_list(list_start, list_len).to_vec();
            for a in list {
                scan_expr_free(table, a, scoped_scalars, bound, seen_out, out);
            }
        }
        _ => {}
    }
}

/// Synthesizes either a free top-level closure function (when `free_vars` is empty)
/// or a stack-allocated `#[derive(Copy)]` environment struct + `&self` method (`__ClosureEnv_N::call`).
#[allow(clippy::too_many_arguments)]
pub(super) fn build_closure_items(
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

