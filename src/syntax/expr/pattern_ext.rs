//! Extended pattern parsing (`MatchPatKind`: N-tuples, `|` or-patterns,
//! char/byte/integer ranges `..=` / `..`, guards, and `matches!`) for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `sugar`, `state`, `parser`, and `types`.

use crate::core::cold_meta::{MatchArmExtMeta, MatchPatKind};
use crate::core::pod_ast::{ExprView, MatchArm};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::expr::iter_chain::SavedIterVarBinding;
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, resolve_prelude_variant};

#[derive(Debug, Clone, Copy)]
pub(in crate::syntax) struct PatBindingInfo {
    pub sym: SymbolId,
    pub ty: TypeId,
    pub is_mut: bool,
    pub is_ref: bool,
    pub is_borrowed_payload: bool,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct ParsedMatchPat {
    pub kind: MatchPatKind,
    pub bindings: Vec<PatBindingInfo>,
    pub legacy_enum_name: SymbolId,
    pub legacy_variant_name: SymbolId,
    pub legacy_is_wildcard: bool,
    pub legacy_bindings: [SymbolId; 8],
    pub legacy_binding_count: u8,
    pub legacy_mut_mask: u8,
    pub legacy_ref_mask: u8,
}

fn push_unique_binding(bindings: &mut Vec<PatBindingInfo>, info: PatBindingInfo) {
    if info.sym == SymbolId::NONE {
        return;
    }
    if let Some(existing) = bindings.iter_mut().find(|b| b.sym == info.sym) {
        if existing.ty == TypeId::UNKNOWN || existing.ty == TypeId::I32 {
            existing.ty = info.ty;
        }
        existing.is_mut |= info.is_mut;
        existing.is_ref |= info.is_ref;
        existing.is_borrowed_payload |= info.is_borrowed_payload;
    } else {
        bindings.push(info);
    }
}

fn strip_std_enum_prefix(path: &str) -> &str {
    match path {
        "std::option::Option" | "core::option::Option" | "option::Option" => "Option",
        "std::result::Result" | "core::result::Result" | "result::Result" => "Result",
        "std::task::Poll" | "core::task::Poll" | "task::Poll" => "Poll",
        _ => path,
    }
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn resolve_scrutinee_concrete_enum(
        &self,
        scrutinee: ExprId,
        parsed_enum: SymbolId,
    ) -> SymbolId {
        let Some(ty) = self.resolve_expr_type(scrutinee) else {
            return parsed_enum;
        };
        let TypeKind::Enum(eidx) = ty.classify() else {
            return parsed_enum;
        };
        let Some(edef) = self.table.enums.get(eidx) else {
            return parsed_enum;
        };
        let scrut_sym = edef.name;
        if parsed_enum == SymbolId::NONE {
            return scrut_sym;
        }
        let parsed_name = self.table.symbols.resolve(parsed_enum);
        let scrut_name = self.table.symbols.resolve(scrut_sym);
        if (parsed_name == "Option"
            && (scrut_name == "Option" || scrut_name.starts_with("__Option_")))
            || (parsed_name == "Result"
                && (scrut_name == "Result" || scrut_name.starts_with("__Result_")))
            || (parsed_name == "Poll"
                && (scrut_name == "Poll" || scrut_name.starts_with("__Poll_")))
        {
            return scrut_sym;
        }
        parsed_enum
    }

    pub(in crate::syntax) fn infer_scrutinee_pat_type(&self, scrutinee: ExprId) -> Option<TypeId> {
        self.resolve_expr_type(scrutinee)
            .filter(|&t| t != TypeId::UNKNOWN)
            .or_else(|| {
                let t = self.infer_expr_type_hint(scrutinee);
                (t != TypeId::UNKNOWN).then_some(t)
            })
    }

    fn resolve_enum_name_for_pat(
        &mut self,
        scrutinee: ExprId,
        raw_base: Option<&str>,
        variant_str: &str,
        expected_ty: Option<TypeId>,
    ) -> SymbolId {
        if let Some(base) = raw_base {
            let short = strip_std_enum_prefix(base);
            if matches!(short, "Option" | "Result") {
                let _ = ensure_builtin_enum(&mut self.table, short);
                let parsed = self.table.symbols.intern(short);
                return self.resolve_scrutinee_concrete_enum(scrutinee, parsed);
            }
            if short == "Poll" {
                let _ = self.ensure_poll_enum(TypeId::I32);
                let parsed = self.table.symbols.intern("Poll");
                return self.resolve_scrutinee_concrete_enum(scrutinee, parsed);
            }
            if let Some((_, ed)) = self.lookup_enum_by_name(base) {
                return ed.name;
            }
            if let Some(aliased) = self.use_aliases.get(base).cloned() {
                if let Some((_, ed)) = self.lookup_enum_by_name(&aliased) {
                    return ed.name;
                }
            }
            let parsed = self.table.symbols.intern(base);
            return self.resolve_scrutinee_concrete_enum(scrutinee, parsed);
        }

        if let Some(exp) = expected_ty {
            if let TypeKind::Enum(eidx) = exp.strip_ref().classify() {
                if let Some(ed) = self.table.enums.get(eidx) {
                    return ed.name;
                }
            }
        }
        if let Some((e_str, _, _)) = resolve_prelude_variant(variant_str) {
            let _ = ensure_builtin_enum(&mut self.table, e_str);
            let parsed = self.table.symbols.intern(e_str);
            return self.resolve_scrutinee_concrete_enum(scrutinee, parsed);
        }
        if let Some((ExprView::Var(ssym), _)) = self.table.pod.expr_node(scrutinee) {
            if let Some(&eidx) = self.local_enums.get(&ssym) {
                if let Some(ed) = self.table.enums.get(eidx) {
                    return ed.name;
                }
            }
        }
        self.resolve_scrutinee_concrete_enum(scrutinee, SymbolId::NONE)
    }

    fn resolve_variant_subpat_types(
        &self,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
        enum_name: SymbolId,
        variant_name: SymbolId,
        sub_count: usize,
    ) -> Vec<(TypeId, bool)> {
        if sub_count == 0 {
            return Vec::new();
        }
        if let Some(exp) = expected_ty {
            if let TypeKind::Enum(eidx) = exp.strip_ref().classify() {
                if let Some(edef) = self.table.enums.get(eidx) {
                    let ename = strip_std_enum_prefix(self.table.symbols.resolve(edef.name));
                    if ename != "Option" && ename != "Result" {
                        if let Some(vdef) = edef.variants.iter().find(|v| v.name == variant_name) {
                            let bor = exp.is_explicit_ref()
                                || (scrutinee != ExprId::NONE
                                    && self.expr_is_borrowed_scrutinee(scrutinee));
                            return (0..sub_count)
                                .map(|i| {
                                    let pty = vdef
                                        .payload_types
                                        .get(i)
                                        .copied()
                                        .filter(|&t| t != TypeId::UNKNOWN)
                                        .unwrap_or(TypeId::I32);
                                    (pty, bor)
                                })
                                .collect();
                        }
                    }
                }
            }
        }
        let mut out = self.infer_arm_binding_types(scrutinee, enum_name, variant_name, sub_count);
        if out.len() < sub_count {
            out.resize(sub_count, (TypeId::I32, false));
        }
        out
    }

    fn is_known_enum_unit_variant(
        &self,
        ident: &str,
        expected_ty: Option<TypeId>,
    ) -> Option<(Option<String>, String)> {
        if let Some((e_str, v_str, _)) = resolve_prelude_variant(ident) {
            return Some((Some(e_str.to_string()), v_str.to_string()));
        }
        if let Some(exp) = expected_ty {
            if let TypeKind::Enum(eidx) = exp.strip_ref().classify() {
                if let Some(edef) = self.table.enums.get(eidx) {
                    if edef
                        .variants
                        .iter()
                        .any(|v| self.table.symbols.resolve(v.name) == ident)
                    {
                        let ename = self.table.symbols.resolve(edef.name).to_string();
                        return Some((Some(ename), ident.to_string()));
                    }
                }
            }
        }
        if let Some(aliased) = self.use_aliases.get(ident) {
            if let Some((epath, vname)) = aliased.rsplit_once("::") {
                if self.lookup_enum_by_name(epath).is_some() {
                    return Some((Some(epath.to_string()), vname.to_string()));
                }
            }
        }
        None
    }

    fn peek_pat_literal_value(&mut self) -> Option<(i64, bool)> {
        match self.peek().kind {
            TokenKind::Minus => {
                let next = self.peek_n(1);
                match next.kind {
                    TokenKind::IntLit(v) | TokenKind::TypedIntLit(v, _) => {
                        self.advance();
                        self.advance();
                        Some((-(v as i64), false))
                    }
                    TokenKind::Int64Lit(v, _) => {
                        self.advance();
                        self.advance();
                        Some((-(v as i64), false))
                    }
                    _ => None,
                }
            }
            TokenKind::IntLit(v) => {
                let is_char = {
                    let lx = self.peek_lex();
                    lx.starts_with('\'') && lx.ends_with('\'')
                };
                self.advance();
                Some((v as i64, is_char))
            }
            TokenKind::TypedIntLit(v, _) => {
                self.advance();
                Some((v as i64, false))
            }
            TokenKind::Int64Lit(v, _) => {
                self.advance();
                Some((v as i64, false))
            }
            _ => None,
        }
    }

    fn try_peek_range_bound(&mut self) -> Option<i64> {
        if let Some((val, _)) = self.peek_pat_literal_value() {
            return Some(val);
        }
        if self.peek().kind == TokenKind::Ident {
            let lex = self.peek_lex().to_string();
            let sym = self.table.symbols.intern(&lex);
            if let Some(&v) = self.const_values.get(&sym) {
                self.advance();
                return Some(v as i64);
            }
            if let Some(&(v, _)) = self.const_int64_values.get(&sym) {
                self.advance();
                return Some(v as i64);
            }
        }
        None
    }

    fn parse_pat_atom(
        &mut self,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
        bindings: &mut Vec<PatBindingInfo>,
    ) -> MatchPatKind {
        while self.peek().kind == TokenKind::Amp {
            self.advance();
            if self.peek().kind == TokenKind::KwMut {
                self.advance();
            }
        }

        if self.peek().kind == TokenKind::LParen {
            self.advance();
            if self.peek().kind == TokenKind::RParen {
                self.advance();
                return MatchPatKind::Tuple(Vec::new());
            }
            let tup_elem_tys: Vec<TypeId> = expected_ty
                .and_then(|t| t.strip_ref().tuple_idx())
                .and_then(|tidx| self.table.cold.tuple_meta(tidx))
                .map(|m| m.elem_types.clone())
                .unwrap_or_default();

            let first_exp = tup_elem_tys.first().copied();
            let first = self.parse_pat_with_expected(scrutinee, first_exp, bindings);
            if self.peek().kind != TokenKind::Comma {
                self.expect(TokenKind::RParen, "`)`");
                return first;
            }
            self.advance();
            let mut elems = vec![first];
            let mut idx = 1usize;
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                let elem_exp = tup_elem_tys.get(idx).copied();
                elems.push(self.parse_pat_with_expected(scrutinee, elem_exp, bindings));
                idx += 1;
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(TokenKind::RParen, "`)`");
            return MatchPatKind::Tuple(elems);
        }

        if matches!(self.peek().kind, TokenKind::KwTrue | TokenKind::KwFalse) {
            let b = self.advance().kind == TokenKind::KwTrue;
            return MatchPatKind::BoolLit(b);
        }

        if matches!(self.peek().kind, TokenKind::StrLit | TokenKind::ByteStrLit) {
            let unescaped =
                crate::syntax::macro_exp::builtin::legacy::unescape_rust_str(self.peek_lex());
            self.advance();
            let sym = self.table.symbols.intern(&unescaped);
            return MatchPatKind::StrLit(sym);
        }

        if let Some((start_val, is_char)) = self.peek_pat_literal_value() {
            if matches!(self.peek().kind, TokenKind::DotDotEq | TokenKind::DotDot) {
                let inclusive = self.advance().kind == TokenKind::DotDotEq;
                let end_val = self.try_peek_range_bound().unwrap_or(i64::MAX);
                return MatchPatKind::Range {
                    start: start_val,
                    end: end_val,
                    inclusive,
                };
            }
            return if is_char {
                MatchPatKind::CharLit(start_val as u32)
            } else {
                MatchPatKind::IntLit(start_val)
            };
        }

        if matches!(self.peek().kind, TokenKind::DotDotEq | TokenKind::DotDot) {
            let inclusive = self.advance().kind == TokenKind::DotDotEq;
            let end_val = self.try_peek_range_bound().unwrap_or(i64::MAX);
            return MatchPatKind::Range {
                start: i64::MIN,
                end: end_val,
                inclusive,
            };
        }

        let mut is_mut = false;
        let mut is_ref = false;
        loop {
            if self.peek().kind == TokenKind::KwMut {
                is_mut = true;
                self.advance();
            } else if self.peek().kind == TokenKind::Ident && self.peek_lex() == "ref" {
                is_ref = true;
                self.advance();
            } else {
                break;
            }
        }

        if self.peek().kind != TokenKind::Ident {
            if !matches!(
                self.peek().kind,
                TokenKind::FatArrow
                    | TokenKind::KwIf
                    | TokenKind::Eq
                    | TokenKind::Comma
                    | TokenKind::RParen
                    | TokenKind::RBrace
                    | TokenKind::Pipe
            ) && !self.is_eof()
            {
                self.advance();
            }
            return MatchPatKind::Wildcard;
        }

        let (_, first_idx) = self.advance_idx();
        let first_lex = self.lex_at(first_idx).to_string();
        if first_lex == "_" && !is_mut && !is_ref && self.peek().kind != TokenKind::ColonColon {
            return MatchPatKind::Wildcard;
        }

        let resolved_first = if first_lex == "Self" {
            self.current_impl
                .as_ref()
                .map(|c| c.target_name.clone())
                .unwrap_or_else(|| first_lex.clone())
        } else {
            first_lex.clone()
        };
        let mut segs = vec![resolved_first];
        while self.peek().kind == TokenKind::ColonColon {
            self.advance();
            let (_, seg_idx) = self.expect_idx(TokenKind::Ident, "pattern path segment");
            segs.push(self.lex_at(seg_idx).to_string());
        }

        let has_path = segs.len() >= 2;
        let has_tuple_args = self.peek().kind == TokenKind::LParen;
        let has_struct_args = self.peek().kind == TokenKind::LBrace;

        if has_path || has_tuple_args || has_struct_args {
            return self.parse_variant_or_struct_pat(
                scrutinee,
                expected_ty,
                segs,
                has_tuple_args,
                has_struct_args,
                bindings,
            );
        }

        if !is_mut && !is_ref {
            if let Some((raw_base, var_str)) =
                self.is_known_enum_unit_variant(&first_lex, expected_ty)
            {
                let enum_name = self.resolve_enum_name_for_pat(
                    scrutinee,
                    raw_base.as_deref(),
                    &var_str,
                    expected_ty,
                );
                let variant_name = self.table.symbols.intern(&var_str);
                return MatchPatKind::Variant {
                    enum_name,
                    variant_name,
                    subpats: Vec::new(),
                };
            }
            let raw_sym = self.table.symbols.intern(&first_lex);
            if first_lex.bytes().all(|b| b.is_ascii_uppercase() || b == b'_' || b.is_ascii_digit()) {
                if let Some(&cv) = self.const_values.get(&raw_sym) {
                    if matches!(self.peek().kind, TokenKind::DotDotEq | TokenKind::DotDot) {
                        let inclusive = self.advance().kind == TokenKind::DotDotEq;
                        let end_val = self.try_peek_range_bound().unwrap_or(i64::MAX);
                        return MatchPatKind::Range {
                            start: cv as i64,
                            end: end_val,
                            inclusive,
                        };
                    }
                    return MatchPatKind::IntLit(cv as i64);
                }
            }
        }

        let sym = self.table.symbols.intern(&first_lex);
        let bind_ty = expected_ty.unwrap_or(TypeId::I32);
        let is_borrowed_payload =
            is_ref || expected_ty.is_some_and(|t| t.is_explicit_ref());
        push_unique_binding(
            bindings,
            PatBindingInfo {
                sym,
                ty: bind_ty,
                is_mut,
                is_ref,
                is_borrowed_payload,
            },
        );
        MatchPatKind::Binding(sym)
    }

    fn parse_variant_or_struct_pat(
        &mut self,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
        mut segs: Vec<String>,
        has_tuple_args: bool,
        has_struct_args: bool,
        bindings: &mut Vec<PatBindingInfo>,
    ) -> MatchPatKind {
        let var_str = segs.pop().unwrap_or_default();
        let raw_base = (!segs.is_empty()).then(|| segs.join("::"));
        if !has_tuple_args && !has_struct_args {
            if let Some(ref rb) = raw_base {
                let const_sym = self.table.symbols.intern(&format!("{}::{}", rb, var_str));
                if expected_ty.is_some_and(|t| t.strip_ref().is_integer()) {
                    if let Some(&v) = self.const_values.get(&const_sym) {
                        return MatchPatKind::IntLit(v as i64);
                    } else if let Some(&(bits, _)) = self.const_int64_values.get(&const_sym) {
                        return MatchPatKind::IntLit(bits as i64);
                    }
                }
                if let Some((_, sdef)) = self.lookup_struct_by_name(rb) {
                    let (sname, vname) = (sdef.name, self.table.symbols.intern(&var_str));
                    return MatchPatKind::Variant { enum_name: sname, variant_name: vname, subpats: Vec::new() };
                }
            }
        }
        let enum_name =
            self.resolve_enum_name_for_pat(scrutinee, raw_base.as_deref(), &var_str, expected_ty);
        let variant_name = self.table.symbols.intern(&var_str);

        if has_tuple_args {
            self.advance(); // `(`
            let mut raw_subpats = Vec::new();
            let sub_start_bindings = bindings.len();
            let expected_sub_tys = self.resolve_variant_subpat_types(
                scrutinee,
                expected_ty,
                enum_name,
                variant_name,
                8,
            );
            let mut pos = 0usize;
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                let sub_exp = expected_sub_tys.get(pos).map(|&(t, _)| t);
                let sub = self.parse_pat_with_expected(scrutinee, sub_exp, bindings);
                raw_subpats.push(sub);
                pos += 1;
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(TokenKind::RParen, "`)`");
            let refined_tys = self.resolve_variant_subpat_types(
                scrutinee,
                expected_ty,
                enum_name,
                variant_name,
                raw_subpats.len(),
            );
            for (i, sub) in raw_subpats.iter().enumerate() {
                if let MatchPatKind::Binding(bsym) = sub {
                    if let Some(&(pty, is_bor)) = refined_tys.get(i) {
                        if let Some(info) = bindings[sub_start_bindings..]
                            .iter_mut()
                            .find(|b| b.sym == *bsym)
                        {
                            info.ty = pty;
                            info.is_borrowed_payload |= is_bor;
                        }
                    }
                }
            }
            return MatchPatKind::Variant {
                enum_name,
                variant_name,
                subpats: raw_subpats,
            };
        }

        if has_struct_args {
            self.advance(); // `{`
            let variant_field_names = self
                .enum_variant_fields
                .get(&(enum_name, variant_name))
                .cloned()
                .unwrap_or_default();
            let variant_payload_tys: Vec<TypeId> = self
                .lookup_enum(enum_name)
                .and_then(|(_, ed)| ed.variants.iter().find(|v| v.name == variant_name))
                .map(|v| v.payload_types.clone())
                .unwrap_or_default();
            let struct_fields: Vec<(SymbolId, TypeId)> = if !variant_field_names.is_empty() {
                variant_field_names
                    .iter()
                    .enumerate()
                    .map(|(i, &fn_sym)| {
                        (
                            fn_sym,
                            variant_payload_tys.get(i).copied().unwrap_or(TypeId::I32),
                        )
                    })
                    .collect()
            } else {
                self.lookup_struct_by_name(&var_str)
                    .or_else(|| {
                        raw_base
                            .as_deref()
                            .and_then(|b| self.lookup_struct_by_name(&format!("{}::{}", b, var_str)))
                    })
                    .map(|(_, sd)| sd.fields.iter().map(|f| (f.name, f.ty)).collect())
                    .unwrap_or_default()
            };
            let mut named_subpats: Vec<(SymbolId, MatchPatKind)> = Vec::new();
            while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                if self.peek().kind == TokenKind::DotDot {
                    self.advance();
                    break;
                }
                let mut is_mut = false;
                let mut is_ref = false;
                while matches!(self.peek().kind, TokenKind::KwMut)
                    || (self.peek().kind == TokenKind::Ident && self.peek_lex() == "ref")
                {
                    if self.peek().kind == TokenKind::KwMut {
                        is_mut = true;
                    } else {
                        is_ref = true;
                    }
                    self.advance();
                }
                if self.peek().kind != TokenKind::Ident {
                    self.advance();
                    continue;
                }
                let (_, f_idx) = self.advance_idx();
                let fname = self.lex_at(f_idx).to_string();
                let fsym = self.table.symbols.intern(&fname);
                let field_ty = struct_fields
                    .iter()
                    .find(|(n, _)| *n == fsym)
                    .map(|(_, t)| *t);
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    let sub = self.parse_pat_with_expected(scrutinee, field_ty, bindings);
                    named_subpats.push((fsym, sub));
                } else {
                    let fty = field_ty.unwrap_or(TypeId::I32);
                    push_unique_binding(
                        bindings,
                        PatBindingInfo {
                            sym: fsym,
                            ty: fty,
                            is_mut,
                            is_ref,
                            is_borrowed_payload: is_ref || fty.is_explicit_ref(),
                        },
                    );
                    named_subpats.push((fsym, MatchPatKind::Binding(fsym)));
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(TokenKind::RBrace, "`}`");
            let subpats: Vec<MatchPatKind> = if variant_field_names.is_empty() {
                named_subpats.into_iter().map(|(_, p)| p).collect()
            } else {
                variant_field_names
                    .iter()
                    .map(|&fn_sym| {
                        named_subpats
                            .iter()
                            .find(|&&(k, _)| k == fn_sym)
                            .map(|(_, p)| p.clone())
                            .unwrap_or(MatchPatKind::Wildcard)
                    })
                    .collect()
            };
            return MatchPatKind::Variant {
                enum_name,
                variant_name,
                subpats,
            };
        }

        MatchPatKind::Variant {
            enum_name,
            variant_name,
            subpats: Vec::new(),
        }
    }

    pub(in crate::syntax) fn parse_pat_with_expected(
        &mut self,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
        bindings: &mut Vec<PatBindingInfo>,
    ) -> MatchPatKind {
        if self.peek().kind == TokenKind::Pipe {
            self.advance();
        }
        let first = self.parse_pat_atom(scrutinee, expected_ty, bindings);
        if self.peek().kind != TokenKind::Pipe {
            return first;
        }
        let mut alts = vec![first];
        while self.peek().kind == TokenKind::Pipe {
            self.advance();
            alts.push(self.parse_pat_atom(scrutinee, expected_ty, bindings));
        }
        MatchPatKind::Or(alts)
    }

    pub(in crate::syntax) fn parse_match_pat_kind(
        &mut self,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
    ) -> ParsedMatchPat {
        let mut bindings = Vec::new();
        let eff_expected = expected_ty.or_else(|| self.infer_scrutinee_pat_type(scrutinee));
        let kind = self.parse_pat_with_expected(scrutinee, eff_expected, &mut bindings);
        self.build_parsed_match_pat(kind, bindings)
    }

    /// Re-resolves `if let` enum names and binding types once `scrutinee` has been parsed.
    pub(in crate::syntax) fn finalize_if_let_match_pat(
        &mut self,
        raw: ParsedMatchPat,
        scrutinee: ExprId,
    ) -> ParsedMatchPat {
        let mut_flags: Vec<(SymbolId, bool, bool)> = raw
            .bindings
            .iter()
            .map(|b| (b.sym, b.is_mut, b.is_ref))
            .collect();
        let kind = match raw.kind {
            MatchPatKind::Variant {
                enum_name,
                variant_name,
                subpats,
            } => MatchPatKind::Variant {
                enum_name: self.resolve_scrutinee_concrete_enum(scrutinee, enum_name),
                variant_name,
                subpats,
            },
            other => other,
        };
        let scrut_ty = self.infer_scrutinee_pat_type(scrutinee);
        let mut refined = Vec::new();
        self.collect_pat_bindings_refined(&kind, scrutinee, scrut_ty, &mut_flags, &mut refined);
        self.build_parsed_match_pat(kind, refined)
    }

    fn collect_pat_bindings_refined(
        &self,
        pat: &MatchPatKind,
        scrutinee: ExprId,
        expected_ty: Option<TypeId>,
        is_mut_map: &[(SymbolId, bool, bool)],
        out: &mut Vec<PatBindingInfo>,
    ) {
        let lookup_flags = |sym: SymbolId| -> (bool, bool) {
            is_mut_map
                .iter()
                .find(|(s, _, _)| *s == sym)
                .map(|&(_, m, r)| (m, r))
                .unwrap_or((false, false))
        };
        match pat {
            MatchPatKind::Wildcard
            | MatchPatKind::IntLit(_)
            | MatchPatKind::CharLit(_)
            | MatchPatKind::BoolLit(_)
            | MatchPatKind::StrLit(_)
            | MatchPatKind::Range { .. } => {}
            MatchPatKind::Binding(sym) => {
                if *sym == SymbolId::NONE {
                    return;
                }
                let (is_mut, is_ref) = lookup_flags(*sym);
                let ty = expected_ty.unwrap_or(TypeId::I32);
                push_unique_binding(
                    out,
                    PatBindingInfo {
                        sym: *sym,
                        ty,
                        is_mut,
                        is_ref,
                        is_borrowed_payload: is_ref || ty.is_explicit_ref(),
                    },
                );
            }
            MatchPatKind::Or(alts) => {
                for alt in alts {
                    self.collect_pat_bindings_refined(alt, scrutinee, expected_ty, is_mut_map, out);
                }
            }
            MatchPatKind::Tuple(elems) => {
                let elem_tys: Vec<TypeId> = expected_ty
                    .and_then(|t| t.strip_ref().tuple_idx())
                    .and_then(|tidx| self.table.cold.tuple_meta(tidx))
                    .map(|m| m.elem_types.clone())
                    .unwrap_or_default();
                for (idx, sub) in elems.iter().enumerate() {
                    let sub_ty = elem_tys.get(idx).copied();
                    self.collect_pat_bindings_refined(sub, ExprId::NONE, sub_ty, is_mut_map, out);
                }
            }
            MatchPatKind::Variant {
                enum_name,
                variant_name,
                subpats,
            } => {
                let mut sub_infos = Vec::new();
                if let Some(exp) = expected_ty {
                    if let TypeKind::Enum(eidx) = exp.strip_ref().classify() {
                        if let Some(edef) = self.table.enums.get(eidx) {
                            let ename = strip_std_enum_prefix(self.table.symbols.resolve(edef.name));
                            if ename != "Option" && ename != "Result" {
                                if let Some(vdef) =
                                    edef.variants.iter().find(|v| v.name == *variant_name)
                                {
                                    let bor = exp.is_explicit_ref()
                                        || (scrutinee != ExprId::NONE
                                            && self.expr_is_borrowed_scrutinee(scrutinee));
                                    sub_infos = vdef.payload_types.iter().map(|&t| (t, bor)).collect();
                                }
                            }
                        }
                    }
                }
                if sub_infos.is_empty() && scrutinee != ExprId::NONE {
                    sub_infos = self.infer_arm_binding_types(
                        scrutinee,
                        *enum_name,
                        *variant_name,
                        subpats.len(),
                    );
                }
                for (idx, sub) in subpats.iter().enumerate() {
                    let (pty, is_bor) = sub_infos.get(idx).copied().unwrap_or((TypeId::I32, false));
                    let before = out.len();
                    self.collect_pat_bindings_refined(sub, ExprId::NONE, Some(pty), is_mut_map, out);
                    if is_bor {
                        for b in &mut out[before..] {
                            b.is_borrowed_payload = true;
                        }
                    }
                }
            }
        }
    }

    fn build_parsed_match_pat(
        &mut self,
        kind: MatchPatKind,
        bindings: Vec<PatBindingInfo>,
    ) -> ParsedMatchPat {

        let mut legacy_enum_name = SymbolId::NONE;
        let mut legacy_variant_name = SymbolId::NONE;
        let mut legacy_is_wildcard = false;
        let mut legacy_bindings = [SymbolId::NONE; 8];
        let mut legacy_binding_count = 0u8;
        let mut legacy_mut_mask = 0u8;
        let mut legacy_ref_mask = 0u8;

        match &kind {
            MatchPatKind::Wildcard => {
                legacy_is_wildcard = true;
            }
            MatchPatKind::IntLit(v) => {
                legacy_variant_name = self.table.symbols.intern(&v.to_string());
            }
            MatchPatKind::CharLit(c) => {
                legacy_variant_name = self.table.symbols.intern(&c.to_string());
            }
            MatchPatKind::BoolLit(b) => {
                legacy_variant_name = self.table.symbols.intern(if *b { "1" } else { "0" });
            }
            MatchPatKind::StrLit(s) => {
                legacy_variant_name = *s;
            }
            MatchPatKind::Variant {
                enum_name,
                variant_name,
                subpats,
            } => {
                legacy_enum_name = *enum_name;
                legacy_variant_name = *variant_name;
                let direct_only = subpats
                    .iter()
                    .all(|p| matches!(p, MatchPatKind::Wildcard | MatchPatKind::Binding(_)));
                if direct_only {
                    for sub in subpats {
                        if (legacy_binding_count as usize) >= legacy_bindings.len() {
                            break;
                        }
                        let slot = legacy_binding_count as usize;
                        match sub {
                            MatchPatKind::Wildcard => {
                                legacy_bindings[slot] = SymbolId::NONE;
                            }
                            MatchPatKind::Binding(sym) => {
                                legacy_bindings[slot] = *sym;
                                if let Some(info) = bindings.iter().find(|b| b.sym == *sym) {
                                    if info.is_mut {
                                        legacy_mut_mask |= 1u8 << slot;
                                    }
                                    if info.is_ref {
                                        legacy_ref_mask |= 1u8 << slot;
                                    }
                                }
                            }
                            _ => {}
                        }
                        legacy_binding_count += 1;
                    }
                } else {
                    for (slot, info) in bindings.iter().take(8).enumerate() {
                        legacy_bindings[slot] = info.sym;
                        if info.is_mut {
                            legacy_mut_mask |= 1u8 << slot;
                        }
                        if info.is_ref {
                            legacy_ref_mask |= 1u8 << slot;
                        }
                        legacy_binding_count += 1;
                    }
                }
            }
            MatchPatKind::Binding(_)
            | MatchPatKind::Range { .. }
            | MatchPatKind::Or(_)
            | MatchPatKind::Tuple(_) => {
                legacy_is_wildcard = matches!(kind, MatchPatKind::Binding(_) | MatchPatKind::Tuple(_));
                for (slot, info) in bindings.iter().take(8).enumerate() {
                    legacy_bindings[slot] = info.sym;
                    if info.is_mut {
                        legacy_mut_mask |= 1u8 << slot;
                    }
                    if info.is_ref {
                        legacy_ref_mask |= 1u8 << slot;
                    }
                    legacy_binding_count += 1;
                }
            }
        }

        ParsedMatchPat {
            kind,
            bindings,
            legacy_enum_name,
            legacy_variant_name,
            legacy_is_wildcard,
            legacy_bindings,
            legacy_binding_count,
            legacy_mut_mask,
            legacy_ref_mask,
        }
    }

    pub(in crate::syntax) fn bind_pattern_vars_scoped(
        &mut self,
        bindings: &[PatBindingInfo],
    ) -> Vec<SavedIterVarBinding> {
        let mut saved = Vec::with_capacity(bindings.len());
        for b in bindings {
            if b.sym == SymbolId::NONE {
                continue;
            }
            let is_borrowed =
                (b.is_borrowed_payload || b.is_ref) && !self.is_copy_type_syntax(b.ty);
            saved.push(self.save_and_bind_iter_var_borrowed(b.sym, b.ty, is_borrowed));
        }
        saved
    }

    pub(in crate::syntax) fn register_pattern_vars_in_scope(&mut self, bindings: &[PatBindingInfo]) {
        for b in bindings {
            if b.sym == SymbolId::NONE {
                continue;
            }
            let is_borrowed =
                (b.is_borrowed_payload || b.is_ref) && !self.is_copy_type_syntax(b.ty);
            if is_borrowed || b.ty.is_explicit_ref() {
                self.ref_params.insert(b.sym);
                let bk = b.ty.borrow_kind().unwrap_or(BorrowKind::Shared);
                self.ref_param_kinds.insert(b.sym, bk);
            } else {
                self.ref_params.remove(&b.sym);
                self.ref_param_kinds.remove(&b.sym);
            }
            let dummy = ExprId::NONE;
            let _ = self.register_let_binding_types(b.sym, b.ty, dummy);
        }
    }

    /// Parses `matches!(expr, pat [if guard])` into a two-arm `ExprView::Match` with
    /// full `MatchArmExtMeta` registration.
    pub(in crate::syntax) fn parse_matches_macro_expr(&mut self, kw_tok: Token) -> ExprId {
        self.advance(); // `!`
        let close_kind = match self.peek().kind {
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
        };
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        let scrutinee = self.parse_sub_expr(0);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;

        self.expect(TokenKind::Comma, "`,`");
        let pat_start = self.peek().span.start;
        let parsed = self.parse_match_pat_kind(scrutinee, None);
        let saved_bind = self.bind_pattern_vars_scoped(&parsed.bindings);
        let guard = if self.peek().kind == TokenKind::KwIf {
            self.advance();
            Some(self.parse_sub_expr(0))
        } else {
            None
        };
        if self.peek().kind == TokenKind::Comma {
            self.advance();
        }
        self.restore_iter_var_bindings(saved_bind);
        let close_tok = self.expect(close_kind, "closing `matches!` delimiter");
        let full_sp = Span::new(kw_tok.span.start, close_tok.span.end);

        let t_expr = self.table.pod.push_expr(ExprView::BoolLit(true), full_sp);
        let f_expr = self.table.pod.push_expr(ExprView::BoolLit(false), full_sp);
        let arm0_sp = Span::new(pat_start, close_tok.span.start);
        let arm1_sp = Span::new(close_tok.span.start, close_tok.span.end);

        self.table.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: arm0_sp,
            guard,
            pat: parsed.kind,
        });
        self.table.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: arm1_sp,
            guard: None,
            pat: MatchPatKind::Wildcard,
        });

        let arms = [
            MatchArm {
                enum_name: parsed.legacy_enum_name,
                variant_name: parsed.legacy_variant_name,
                is_wildcard: parsed.legacy_is_wildcard,
                bindings: parsed.legacy_bindings,
                binding_count: parsed.legacy_binding_count,
                body: t_expr,
                span: arm0_sp,
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: f_expr,
                span: arm1_sp,
            },
        ];
        let (arm_start, arm_count) = self.table.pod.push_match_arms_with_muts_and_refs(
            &arms,
            &[parsed.legacy_mut_mask, 0],
            &[parsed.legacy_ref_mask, 0],
        );
        self.table.pod.push_expr(
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            },
            full_sp,
        )
    }
}
