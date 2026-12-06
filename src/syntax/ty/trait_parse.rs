//! Structured `trait` item, `impl` header/target, and associated-type parsing
//! helpers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `state`, and `ty::generics`.

use crate::core::cold_meta::{AssocTypeSpec, GenericParamKind, TraitMethodSig};
use crate::core::{BorrowKind, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::snapshot_body_tokens;
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{PodParser, TraitDefaultMethodTemplate};
use std::collections::HashMap;

pub(in crate::syntax) struct ParsedImplTarget {
    pub(in crate::syntax) struct_idx: Option<usize>,
    pub(in crate::syntax) target_ty: TypeId,
    pub(in crate::syntax) target_sym: SymbolId,
    pub(in crate::syntax) target_src: String,
    pub(in crate::syntax) target_prefix: String,
    pub(in crate::syntax) is_concrete: bool,
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn type_contains_generic(ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        if ty == TypeId::GENERIC_T {
            return true;
        }
        if ty.is_explicit_ref() {
            return Self::type_contains_generic(ty.strip_one_ref(), depth + 1);
        }
        if let Some((inner, _)) = ty.strip_one_raw_ptr() {
            return Self::type_contains_generic(inner, depth + 1);
        }
        match ty.classify() {
            TypeKind::Vec(e) | TypeKind::Array(e, _) => Self::type_contains_generic(e, depth + 1),
            TypeKind::Map(k, v) => {
                Self::type_contains_generic(k, depth + 1)
                    || Self::type_contains_generic(v, depth + 1)
            }
            _ => false,
        }
    }

    pub(in crate::syntax) fn parse_trait_assoc_type_item(
        &mut self,
        assoc_default_srcs: &mut HashMap<String, String>,
    ) -> AssocTypeSpec {
        let kw_tok = self.advance(); // `type`
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "associated type name");
        let raw_name = self.lex_at(name_idx).to_string();
        self.known_assoc_type_names.insert(raw_name.clone());
        let name = self.table.symbols.intern(&raw_name);

        let saved_active = self.active_generic_params.clone();
        let generic_params = self.parse_generic_params_spec();
        let bounds = if self.peek().kind == TokenKind::Colon {
            self.advance();
            self.parse_trait_bound_list().0
        } else {
            Vec::new()
        };
        let mut where_clauses = self.parse_where_clauses();
        let default_ty = if self.peek().kind == TokenKind::Eq {
            self.advance();
            let ty_start = self.cursor;
            let ty = self.parse_elem_type_preserving_borrow();
            let ty_end = self.cursor;
            let src = self.capture_type_tokens_as_string(ty_start, ty_end);
            if !src.is_empty() {
                assoc_default_srcs.insert(raw_name, src);
            }
            Some(ty)
        } else {
            None
        };
        where_clauses.extend(self.parse_where_clauses());
        self.active_generic_params = saved_active;
        let semi = self.expect(TokenKind::Semi, "`;`");
        AssocTypeSpec {
            name,
            generic_params,
            bounds,
            where_clauses,
            default_ty,
            assigned_ty: None,
            span: Span::new(kw_tok.span.start, semi.span.end),
        }
    }

    pub(in crate::syntax) fn parse_impl_assoc_type_item(
        &mut self,
        assoc_srcs: &mut HashMap<String, String>,
    ) -> AssocTypeSpec {
        let kw_tok = self.advance(); // `type`
        let (_, name_idx) = self.expect_idx(TokenKind::Ident, "associated type name");
        let raw_name = self.lex_at(name_idx).to_string();
        self.known_assoc_type_names.insert(raw_name.clone());
        let name = self.table.symbols.intern(&raw_name);

        let saved_active = self.active_generic_params.clone();
        let generic_params = self.parse_generic_params_spec();
        let gat_type_params: Vec<String> = generic_params
            .iter()
            .filter(|p| p.kind == GenericParamKind::Type)
            .map(|p| self.table.symbols.resolve(p.name).to_string())
            .collect();
        let mut where_clauses = self.parse_where_clauses();
        let mut captured_src: Option<String> = None;
        let assigned_ty = if self.peek().kind == TokenKind::Eq {
            self.advance();
            let ty_start = self.cursor;
            let ty = self.parse_elem_type_preserving_borrow();
            let ty_end = self.cursor;
            let src = self.capture_type_tokens_as_string(ty_start, ty_end);
            if !src.is_empty() {
                assoc_srcs.insert(raw_name.clone(), src.clone());
                captured_src = Some(src.clone());
                if let Some(ref mut ctx) = self.current_impl {
                    ctx.assoc_type_srcs.insert(raw_name.clone(), src);
                }
            }
            Some(ty)
        } else {
            None
        };
        if let Some(target_ty) = self.current_impl.as_ref().map(|c| c.target_ty) {
            if let Some(src) = captured_src {
                self.known_impl_assoc_srcs
                    .insert((target_ty, raw_name.clone()), (src, gat_type_params.clone()));
            }
        }
        if !gat_type_params.is_empty() {
            if let Some(ref mut ctx) = self.current_impl {
                ctx.assoc_type_params.insert(raw_name, gat_type_params);
            }
        }
        where_clauses.extend(self.parse_where_clauses());
        self.active_generic_params = saved_active;
        let semi = self.expect(TokenKind::Semi, "`;`");
        AssocTypeSpec {
            name,
            generic_params,
            bounds: Vec::new(),
            where_clauses,
            default_ty: None,
            assigned_ty,
            span: Span::new(kw_tok.span.start, semi.span.end),
        }
    }

    fn try_consume_self_receiver(&mut self) -> Option<(Option<BorrowKind>, bool)> {
        if self.peek().kind == TokenKind::Amp {
            let saved = self.cursor;
            self.advance();
            let _ = self.try_parse_lifetime_sym();
            if self.peek().kind == TokenKind::KwMut && self.peek_lex() == "mut" && self.peek_n_lex(1) == "self" {
                self.advance();
                self.advance();
                return Some((Some(BorrowKind::Mutable), false));
            }
            if self.peek_lex() == "self" {
                self.advance();
                return Some((Some(BorrowKind::Shared), false));
            }
            self.cursor = saved;
            return None;
        }
        if self.peek_lex() == "self" {
            self.advance();
            if self.peek().kind == TokenKind::Colon {
                self.advance();
                let ty = self.parse_elem_type_preserving_borrow();
                if let Some(inner) = ty.pin_inner_ty() {
                    return Some((inner.borrow_kind().or(Some(BorrowKind::Mutable)), false));
                }
            }
            return Some((None, true));
        }
        if self.peek().kind == TokenKind::KwMut && self.peek_n_lex(1) == "self" {
            self.advance();
            self.advance();
            return Some((None, true));
        }
        None
    }

    pub(in crate::syntax) fn parse_trait_method_item(
        &mut self,
        trait_type_params: &[String],
        required_methods: &mut Vec<SymbolId>,
        default_methods: &mut HashMap<String, TraitDefaultMethodTemplate>,
    ) -> TraitMethodSig {
        let mut is_unsafe = false;
        let start_span = self.peek().span;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        let fn_kw_cursor = self.cursor;
        self.expect(TokenKind::KwFn, "`fn`");
        let (_, m_idx) = self.expect_idx(TokenKind::Ident, "trait method name");
        let m_raw = self.lex_at(m_idx).to_string();
        let m_sym = self.table.symbols.intern(&m_raw);

        let saved_active = self.active_generic_params.clone();
        let generic_params = self.parse_generic_params_spec();
        let method_type_params: Vec<String> = generic_params
            .iter()
            .filter(|p| p.kind == crate::core::cold_meta::GenericParamKind::Type)
            .map(|p| self.table.symbols.resolve(p.name).to_string())
            .collect();

        self.expect(TokenKind::LParen, "`(`");
        let mut receiver_borrow = None;
        let mut takes_self_value = false;
        let mut param_names = Vec::new();
        let mut param_types = Vec::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if let Some((rb, takes_val)) = self.try_consume_self_receiver() {
                receiver_borrow = rb;
                takes_self_value = takes_val;
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                continue;
            }
            if self.peek().kind == TokenKind::KwMut {
                self.advance();
            }
            let (_, p_idx) = self.expect_idx(TokenKind::Ident, "parameter name");
            let p_sym = self.intern_at(p_idx);
            self.expect(TokenKind::Colon, "`:`");
            let p_ty = self.parse_elem_type_preserving_borrow();
            param_names.push(p_sym);
            param_types.push(p_ty);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen, "`)`");

        let return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            let prev_ret = self.in_return_type_pos;
            self.in_return_type_pos = true;
            let ty = self.parse_elem_type_preserving_borrow();
            self.in_return_type_pos = prev_ret;
            ty
        } else {
            TypeId::UNIT
        };

        let where_clauses = self.parse_where_clauses();
        self.active_generic_params = saved_active;

        let mut end_pos = self.previous_tok_end(start_span.end);
        let default_body_tokens = if self.peek().kind == TokenKind::Semi {
            end_pos = self.advance().span.end;
            required_methods.push(m_sym);
            None
        } else if self.peek().kind == TokenKind::LBrace {
            let body_start = self.cursor;
            self.advance(); // `{`
            let mut depth = 1usize;
            while !self.is_eof() && depth > 0 {
                match self.advance().kind {
                    TokenKind::LBrace => depth += 1,
                    TokenKind::RBrace => depth -= 1,
                    _ => {}
                }
            }
            let body_end = self.cursor.saturating_sub(1);
            end_pos = self.previous_tok_end(end_pos);
            let body_toks = snapshot_body_tokens(
                self.source,
                &self.tokens,
                self.token_lexemes.as_deref(),
                body_start,
                body_end,
            );
            let fn_tokens = snapshot_body_tokens(
                self.source,
                &self.tokens,
                self.token_lexemes.as_deref(),
                fn_kw_cursor,
                body_end,
            );
            let body_str = body_toks
                .iter()
                .map(|(_, s)| s.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            default_methods.insert(
                m_raw,
                TraitDefaultMethodTemplate {
                    trait_type_params: trait_type_params.to_vec(),
                    method_type_params,
                    is_unsafe,
                    fn_tokens,
                },
            );
            Some(body_str)
        } else {
            required_methods.push(m_sym);
            None
        };

        TraitMethodSig {
            name: m_sym,
            generic_params,
            receiver_borrow,
            takes_self_value,
            param_names,
            param_types,
            return_ty,
            where_clauses,
            default_body_tokens,
            is_unsafe,
            span: Span::new(start_span.start, end_pos),
        }
    }

    pub(in crate::syntax) fn parse_impl_target_type(
        &mut self,
        has_generic_params: bool,
    ) -> ParsedImplTarget {
        let ty_start = self.cursor;
        if Self::is_ident_like(self.peek().kind) {
            let raw_head = self.peek_lex().to_string();
            let qual_head = self.qualify_in_mod(&raw_head);
            let tmpl_key = if self.generic_templates.contains_key(&qual_head) {
                Some(qual_head)
            } else if self.generic_templates.contains_key(&raw_head) {
                Some(raw_head.clone())
            } else {
                None
            };
            if let Some(resolved_head) = tmpl_key {
                if self.peek_n(1).kind == TokenKind::Lt {
                    let saved = self.cursor;
                    self.advance();
                    let targs = self.parse_angle_type_args();
                    let has_gen_arg = targs
                        .iter()
                        .any(|a| self.active_generic_params.contains(a.trim()));
                    if !has_gen_arg {
                        if let Some(mangled) = self.ensure_monomorphized(&resolved_head, &targs) {
                            let sym = self.table.symbols.intern(&mangled);
                            if let Some((sidx, _)) = self.lookup_struct(sym) {
                                return ParsedImplTarget {
                                    struct_idx: Some(sidx),
                                    target_ty: TypeId::struct_type(sidx as u32),
                                    target_sym: sym,
                                    target_src: mangled.clone(),
                                    target_prefix: mangled,
                                    is_concrete: true,
                                };
                            }
                            if let Some((eidx, _)) = self.lookup_enum(sym) {
                                return ParsedImplTarget {
                                    struct_idx: None,
                                    target_ty: TypeId::enum_type(eidx as u32),
                                    target_sym: sym,
                                    target_src: mangled.clone(),
                                    target_prefix: mangled,
                                    is_concrete: true,
                                };
                            }
                        }
                    } else {
                        let target_sym = self.table.symbols.intern(&resolved_head);
                        let target_src = self.capture_type_tokens_as_string(saved, self.cursor);
                        return ParsedImplTarget {
                            struct_idx: None,
                            target_ty: TypeId::UNKNOWN,
                            target_sym,
                            target_src,
                            target_prefix: resolved_head,
                            is_concrete: false,
                        };
                    }
                    self.cursor = saved;
                }
            }
        }

        let (parsed_ty, parsed_bor) = self.parse_type_with_borrow();
        let eff_ty = match parsed_bor {
            Some(bk) if !parsed_ty.is_explicit_ref() => TypeId::ref_of_elem(parsed_ty, bk),
            _ => parsed_ty,
        };
        let ty_end = self.cursor;
        let raw_src = self.capture_type_tokens_as_string(ty_start, ty_end);
        let contains_gen = Self::type_contains_generic(eff_ty, 0);
        let is_concrete = !has_generic_params && !contains_gen;

        match eff_ty.classify() {
            TypeKind::Struct(sidx) if parsed_bor.is_none() && !eff_ty.is_explicit_ref() => {
                let sym = self.table.structs[sidx].name;
                let sname = self.table.symbols.resolve(sym).to_string();
                ParsedImplTarget {
                    struct_idx: Some(sidx),
                    target_ty: eff_ty,
                    target_sym: sym,
                    target_src: sname.clone(),
                    target_prefix: sname,
                    is_concrete,
                }
            }
            TypeKind::Enum(eidx) if parsed_bor.is_none() && !eff_ty.is_explicit_ref() => {
                let sym = self.table.enums[eidx].name;
                let ename = self.table.symbols.resolve(sym).to_string();
                ParsedImplTarget {
                    struct_idx: None,
                    target_ty: eff_ty,
                    target_sym: sym,
                    target_src: ename.clone(),
                    target_prefix: ename,
                    is_concrete,
                }
            }
            TypeKind::Union(uidx) if parsed_bor.is_none() && !eff_ty.is_explicit_ref() => {
                let sym = self
                    .table
                    .cold
                    .union_def(uidx)
                    .map(|u| u.name)
                    .unwrap_or_else(|| self.table.symbols.intern(&raw_src));
                let uname = self.table.symbols.resolve(sym).to_string();
                ParsedImplTarget {
                    struct_idx: None,
                    target_ty: eff_ty,
                    target_sym: sym,
                    target_src: uname.clone(),
                    target_prefix: uname,
                    is_concrete,
                }
            }
            _ => {
                let compact = Self::compact_type_display(&raw_src);
                let target_prefix = Self::canonical_target_prefix(&compact, eff_ty);
                let target_sym = self.table.symbols.intern(&compact);
                ParsedImplTarget {
                    struct_idx: None,
                    target_ty: eff_ty,
                    target_sym,
                    target_src: compact,
                    target_prefix,
                    is_concrete,
                }
            }
        }
    }

    fn compact_type_display(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len());
        for part in raw.split_whitespace() {
            if out.is_empty()
                || matches!(out.as_bytes().last(), Some(b'&' | b'*' | b'<' | b'(' | b'['))
                || matches!(part, ">" | ")" | "]" | "," | ";")
            {
                out.push_str(part);
            } else if out.ends_with("*const")
                || out.ends_with("*mut")
                || out.ends_with("&mut")
                || out.ends_with(',')
                || out.ends_with(';')
            {
                out.push(' ');
                out.push_str(part);
            } else {
                out.push_str(part);
            }
        }
        out
    }

    pub(in crate::syntax) fn infer_rpit_concrete_ty(
        &self,
        items: &[(crate::core::pod_ast::StmtView, Span)],
    ) -> Option<TypeId> {
        let try_expr = |e: crate::core::ExprId| {
            self.resolve_expr_type(e)
                .filter(|&ty| ty != TypeId::UNKNOWN && ty != TypeId::UNIT && !ty.is_impl_trait())
        };
        if let Some((
            crate::core::pod_ast::StmtView::Expr(e) | crate::core::pod_ast::StmtView::Return(e),
            _,
        )) = items.last()
        {
            if let Some(ty) = try_expr(*e) {
                return Some(ty);
            }
        }
        items.iter().find_map(|&(stmt, _)| match stmt {
            crate::core::pod_ast::StmtView::Return(e) => try_expr(e),
            _ => None,
        })
    }

    pub(in crate::syntax) fn collect_called_methods_in_stmt(
        &self,
        stmt: crate::core::pod_ast::StmtView,
        prefix: &str,
        candidates: &[String],
        out: &mut Vec<String>,
    ) {
        use crate::core::pod_ast::StmtView;
        let (e1, e2) = match stmt {
            StmtView::Let { init, .. }
            | StmtView::Assign { value: init, .. }
            | StmtView::DerefAssign { value: init, .. }
            | StmtView::FieldAssign { value: init, .. }
            | StmtView::Return(init)
            | StmtView::Print { value: init, .. }
            | StmtView::Expr(init) => (init, crate::core::ExprId::NONE),
            StmtView::RawDerefAssign { ptr_expr, value } => (ptr_expr, value),
            _ => return,
        };
        self.collect_called_methods_in_expr(e1, prefix, candidates, out, 0);
        if e2 != crate::core::ExprId::NONE {
            self.collect_called_methods_in_expr(e2, prefix, candidates, out, 0);
        }
    }

    fn collect_called_methods_in_expr(
        &self,
        expr: crate::core::ExprId,
        prefix: &str,
        candidates: &[String],
        out: &mut Vec<String>,
        depth: usize,
    ) {
        use crate::core::pod_ast::ExprView;
        if expr == crate::core::ExprId::NONE || depth > 24 {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr) else {
            return;
        };
        match view {
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                if let Some((p, m)) = self.table.symbols.resolve(callee).rsplit_once("::") {
                    if p == prefix
                        && candidates.iter().any(|c| c == m)
                        && !out.iter().any(|x| x == m)
                    {
                        out.push(m.to_string());
                    }
                }
                for a in self.table.pod.expr_list(list_start, arg_count).to_vec() {
                    self.collect_called_methods_in_expr(a, prefix, candidates, out, depth + 1);
                }
            }
            ExprView::Binary { lhs, rhs, .. } => {
                self.collect_called_methods_in_expr(lhs, prefix, candidates, out, depth + 1);
                self.collect_called_methods_in_expr(rhs, prefix, candidates, out, depth + 1);
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                self.collect_called_methods_in_expr(cond, prefix, candidates, out, depth + 1);
                self.collect_called_methods_in_expr(then_expr, prefix, candidates, out, depth + 1);
                if has_else {
                    self.collect_called_methods_in_expr(
                        else_expr,
                        prefix,
                        candidates,
                        out,
                        depth + 1,
                    );
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                for off in 0..stmt_len as usize {
                    if let Some((st, _)) = self
                        .table
                        .pod
                        .stmt_node(crate::core::StmtId(stmt_start + off as u32))
                    {
                        self.collect_called_methods_in_stmt(st, prefix, candidates, out);
                    }
                }
                self.collect_called_methods_in_expr(tail, prefix, candidates, out, depth + 1);
            }
            _ => {}
        }
    }
}

fn parse_fn_trait_in_tokens(toks: &[(bool, String)]) -> Option<(Vec<String>, Option<String>)> {
    let mut i = 0usize;
    while i < toks.len() {
        if matches!(toks[i].1.as_str(), "Fn" | "FnMut" | "FnOnce")
            && toks.get(i + 1).is_some_and(|(_, s)| s == "(")
        {
            let lp = i + 1;
            let mut paren = 1usize;
            let mut j = lp + 1;
            while j < toks.len() && paren > 0 {
                match toks[j].1.as_str() {
                    "(" => paren += 1,
                    ")" => paren -= 1,
                    _ => {}
                }
                if paren == 0 {
                    break;
                }
                j += 1;
            }
            if paren != 0 {
                return None;
            }
            let inner = &toks[lp + 1..j];
            let mut arg_srcs = Vec::new();
            let mut start = 0usize;
            let (mut p, mut a, mut b) = (0usize, 0usize, 0usize);
            for (k, (_, s)) in inner.iter().enumerate() {
                match s.as_str() {
                    "(" => p += 1,
                    ")" => p = p.saturating_sub(1),
                    "<" => a += 1,
                    ">" => a = a.saturating_sub(1),
                    ">>" => a = a.saturating_sub(2),
                    "[" => b += 1,
                    "]" => b = b.saturating_sub(1),
                    "," if p == 0 && a == 0 && b == 0 => {
                        if k > start {
                            arg_srcs.push(
                                inner[start..k].iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>().join(" "),
                            );
                        }
                        start = k + 1;
                    }
                    _ => {}
                }
            }
            if start < inner.len() {
                arg_srcs.push(
                    inner[start..].iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>().join(" "),
                );
            }
            let mut ret_src = None;
            if toks.get(j + 1).is_some_and(|(_, s)| s == "->") {
                let mut r_toks = Vec::new();
                let (mut rp, mut ra, mut rb) = (0usize, 0usize, 0usize);
                for (_, s) in &toks[j + 2..] {
                    if rp == 0 && ra == 0 && rb == 0 && matches!(s.as_str(), "+" | "," | ">" | ";" | "{") {
                        break;
                    }
                    match s.as_str() {
                        "(" => rp += 1,
                        ")" => rp = rp.saturating_sub(1),
                        "<" => ra += 1,
                        ">" => ra = ra.saturating_sub(1),
                        ">>" => {
                            if rp == 0 && rb == 0 && ra <= 1 {
                                break;
                            }
                            ra = ra.saturating_sub(2);
                        }
                        "[" => rb += 1,
                        "]" => rb = rb.saturating_sub(1),
                        _ => {}
                    }
                    r_toks.push(s.as_str());
                }
                if !r_toks.is_empty() {
                    ret_src = Some(r_toks.join(" "));
                }
            }
            if !arg_srcs.is_empty() {
                return Some((arg_srcs, ret_src));
            }
            return None;
        }
        i += 1;
    }
    None
}

/// Extracts `(param_type_srcs, return_type_src)` from an `Fn`/`FnMut`/`FnOnce` bound
/// either directly on `param_toks` or on a bounded generic parameter of `tmpl`.
pub(in crate::syntax) fn extract_fn_trait_bound_srcs(
    tmpl: &crate::syntax::state::GenericFnTemplate,
    param_toks: &[(bool, String)],
) -> Option<(Vec<String>, Option<String>)> {
    if let Some(direct) = parse_fn_trait_in_tokens(param_toks) {
        return Some(direct);
    }
    let mut k = 0usize;
    while k < param_toks.len() {
        let s = param_toks[k].1.as_str();
        if matches!(s, "&" | "mut") || (s.starts_with('\'') && !s.ends_with('\'')) {
            k += 1;
        } else {
            break;
        }
    }
    let tp_name = param_toks
        .get(k)
        .filter(|(is_id, _)| *is_id && k + 1 == param_toks.len())
        .map(|(_, s)| s.as_str())
        .filter(|tp| tmpl.type_params.iter().any(|p| p == tp))?;

    let sig = &tmpl.fn_tokens;
    let mut in_param_parens = false;
    let mut paren = 0usize;
    let mut angle = 0usize;
    let mut brack = 0usize;
    let mut seen_fn_params = false;
    let mut i = 0usize;
    while i < sig.len() {
        let (_, ref lx) = sig[i];
        if paren == 0 && angle == 0 && brack == 0 {
            if lx == "{" {
                break;
            }
            if lx == "(" && !seen_fn_params {
                in_param_parens = true;
            }
        }
        let in_generic_header = !seen_fn_params && !in_param_parens && angle > 0;
        let in_where_section = seen_fn_params && paren == 0 && angle == 0 && brack == 0;
        if (in_generic_header || in_where_section)
            && sig[i].0
            && lx == tp_name
            && sig.get(i + 1).is_some_and(|(_, s)| s == ":")
        {
            let (mut bp, mut ba, mut bb) = (0usize, 0usize, 0usize);
            let mut end = i + 2;
            while end < sig.len() {
                let bs = sig[end].1.as_str();
                if bp == 0 && ba == 0 && bb == 0 && matches!(bs, "," | ">" | ";" | "{") {
                    break;
                }
                match bs {
                    "(" => bp += 1,
                    ")" => bp = bp.saturating_sub(1),
                    "<" => ba += 1,
                    ">" => ba = ba.saturating_sub(1),
                    ">>" => {
                        if bp == 0 && bb == 0 && ba <= 1 {
                            break;
                        }
                        ba = ba.saturating_sub(2);
                    }
                    "[" => bb += 1,
                    "]" => bb = bb.saturating_sub(1),
                    _ => {}
                }
                end += 1;
            }
            if let Some(found) = parse_fn_trait_in_tokens(&sig[i + 2..end]) {
                return Some(found);
            }
        }
        match lx.as_str() {
            "(" => paren += 1,
            ")" => {
                paren = paren.saturating_sub(1);
                if in_param_parens && paren == 0 {
                    in_param_parens = false;
                    seen_fn_params = true;
                }
            }
            "<" => angle += 1,
            ">" => angle = angle.saturating_sub(1),
            ">>" => angle = angle.saturating_sub(2),
            "[" => brack += 1,
            "]" => brack = brack.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    None
}
