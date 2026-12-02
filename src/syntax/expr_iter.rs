//! Iterator adapter chain parsing (`iter().copied().enumerate().filter().map().{sum,count,fold,collect}`)
//! and loop variable binding scopes for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `iter`, `lexer`,
//! `state`, and `parser` (never referencing `expr`, `stmt`, or `items` upward).

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::ClosureBinding;
use crate::syntax::iter::{
    emit_fused_iter_plan, IterFusionPlan, IterSourceKind, IterStage, IterTerminal,
};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{PendingForIterChain, PodParser};
use std::collections::{HashMap, HashSet};

pub(super) struct ParserLexicalSnapshot {
    slice_vars: HashSet<SymbolId>,
    array_vars: HashMap<SymbolId, u32>,
    vec_vars: HashMap<SymbolId, TypeId>,
    untyped_vec_vars: HashSet<SymbolId>,
    map_vars: HashMap<SymbolId, (TypeId, TypeId)>,
    string_vars: HashSet<SymbolId>,
    bytes_alias_str: HashMap<SymbolId, SymbolId>,
    result_vars: HashSet<SymbolId>,
    local_structs: HashMap<SymbolId, usize>,
    local_enums: HashMap<SymbolId, usize>,
    ref_params: HashSet<SymbolId>,
    ref_param_kinds: HashMap<SymbolId, BorrowKind>,
    closure_vars: HashMap<SymbolId, ClosureBinding>,
    scoped_scalars: HashSet<SymbolId>,
    scalar_var_types: HashMap<SymbolId, TypeId>,
}

pub(super) struct SavedIterVarBinding {
    sym: SymbolId,
    was_scalar: bool,
    prev_scalar_ty: Option<TypeId>,
    was_ref_param: bool,
    prev_ref_kind: Option<BorrowKind>,
    prev_struct: Option<usize>,
    prev_enum: Option<usize>,
    prev_vec: Option<TypeId>,
    was_untyped_vec: bool,
    prev_array: Option<u32>,
    prev_map: Option<(TypeId, TypeId)>,
    was_string: bool,
    was_slice: bool,
    was_str_var: bool,
    was_result_var: bool,
    prev_bytes_alias: Option<SymbolId>,
}

impl<'a> PodParser<'a> {
    pub(super) fn save_lexical_scope(&self) -> ParserLexicalSnapshot {
        ParserLexicalSnapshot {
            slice_vars: self.slice_vars.clone(),
            array_vars: self.array_vars.clone(),
            vec_vars: self.vec_vars.clone(),
            untyped_vec_vars: self.untyped_vec_vars.clone(),
            map_vars: self.map_vars.clone(),
            string_vars: self.string_vars.clone(),
            bytes_alias_str: self.bytes_alias_str.clone(),
            result_vars: self.result_vars.clone(),
            local_structs: self.local_structs.clone(),
            local_enums: self.local_enums.clone(),
            ref_params: self.ref_params.clone(),
            ref_param_kinds: self.ref_param_kinds.clone(),
            closure_vars: self.closure_vars.clone(),
            scoped_scalars: self.scoped_scalars.clone(),
            scalar_var_types: self.scalar_var_types.clone(),
        }
    }

    pub(super) fn restore_lexical_scope(&mut self, snap: ParserLexicalSnapshot) {
        self.slice_vars = snap.slice_vars;
        self.array_vars = snap.array_vars;
        self.vec_vars = snap.vec_vars;
        self.untyped_vec_vars = snap.untyped_vec_vars;
        self.map_vars = snap.map_vars;
        self.string_vars = snap.string_vars;
        self.bytes_alias_str = snap.bytes_alias_str;
        self.result_vars = snap.result_vars;
        self.local_structs = snap.local_structs;
        self.local_enums = snap.local_enums;
        self.ref_params = snap.ref_params;
        self.ref_param_kinds = snap.ref_param_kinds;
        self.closure_vars = snap.closure_vars;
        self.scoped_scalars = snap.scoped_scalars;
        self.scalar_var_types = snap.scalar_var_types;
    }

    pub(super) fn save_and_bind_iter_var(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
    ) -> SavedIterVarBinding {
        self.save_and_bind_iter_var_borrowed(sym, ty, false)
    }

    pub(super) fn save_and_bind_iter_var_borrowed(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
        is_borrowed_ref: bool,
    ) -> SavedIterVarBinding {
        let saved = SavedIterVarBinding {
            sym,
            was_scalar: self.scoped_scalars.contains(&sym),
            prev_scalar_ty: self.scalar_var_types.remove(&sym),
            was_ref_param: self.ref_params.remove(&sym),
            prev_ref_kind: self.ref_param_kinds.remove(&sym),
            prev_struct: self.local_structs.remove(&sym),
            prev_enum: self.local_enums.remove(&sym),
            prev_vec: self.vec_vars.remove(&sym),
            was_untyped_vec: self.untyped_vec_vars.remove(&sym),
            prev_array: self.array_vars.remove(&sym),
            prev_map: self.map_vars.remove(&sym),
            was_string: self.string_vars.remove(&sym),
            was_slice: self.slice_vars.remove(&sym),
            was_str_var: self.str_vars.remove(&sym),
            was_result_var: self.result_vars.remove(&sym),
            prev_bytes_alias: self.bytes_alias_str.remove(&sym),
        };
        if is_borrowed_ref || ty.is_explicit_ref() {
            self.ref_params.insert(sym);
            if let Some(bk) = ty.borrow_kind() {
                self.ref_param_kinds.insert(sym, bk);
            }
        }
        let base_ty = ty.strip_ref();
        if base_ty == TypeId::STRING {
            self.string_vars.insert(sym);
            self.scoped_scalars.remove(&sym);
        } else if matches!(base_ty, TypeId::BYTES | TypeId::STR) {
            self.slice_vars.insert(sym);
            if base_ty == TypeId::STR {
                self.str_vars.insert(sym);
            }
            self.scoped_scalars.remove(&sym);
        } else if let TypeKind::Struct(sidx) = ty.classify() {
            self.local_structs.insert(sym, sidx);
            self.scoped_scalars.remove(&sym);
        } else if let TypeKind::Enum(eidx) = ty.classify() {
            self.local_enums.insert(sym, eidx);
            if self.table.enums.get(eidx).is_some_and(|e| {
                let en = self.table.symbols.resolve(e.name);
                en == "Result" || en.starts_with("__Result_")
            }) {
                self.result_vars.insert(sym);
            }
            self.scoped_scalars.remove(&sym);
        } else if let TypeKind::Vec(elem) = ty.classify() {
            self.vec_vars.insert(sym, elem);
            self.scoped_scalars.remove(&sym);
        } else if let TypeKind::ArrayI32(n) = ty.classify() {
            self.array_vars.insert(sym, n as u32);
            self.scoped_scalars.remove(&sym);
        } else if let TypeKind::Array(_, _) = ty.classify() {
            self.scalar_var_types.insert(sym, ty);
            self.scoped_scalars.remove(&sym);
        } else if let TypeKind::Map(k, v) = ty.classify() {
            self.map_vars.insert(sym, (k, v));
            self.scoped_scalars.remove(&sym);
        } else {
            self.scoped_scalars.insert(sym);
        }
        saved
    }

    pub(super) fn restore_iter_var_bindings(&mut self, saved_list: Vec<SavedIterVarBinding>) {
        for saved in saved_list {
            let sym = saved.sym;
            self.local_structs.remove(&sym);
            self.local_enums.remove(&sym);
            self.vec_vars.remove(&sym);
            self.untyped_vec_vars.remove(&sym);
            self.array_vars.remove(&sym);
            self.map_vars.remove(&sym);
            self.string_vars.remove(&sym);
            self.slice_vars.remove(&sym);
            self.str_vars.remove(&sym);
            self.result_vars.remove(&sym);
            self.bytes_alias_str.remove(&sym);
            self.scoped_scalars.remove(&sym);
            self.scalar_var_types.remove(&sym);
            self.ref_params.remove(&sym);
            self.ref_param_kinds.remove(&sym);

            if saved.was_scalar {
                self.scoped_scalars.insert(sym);
            }
            if let Some(sty) = saved.prev_scalar_ty {
                self.scalar_var_types.insert(sym, sty);
            }
            if saved.was_ref_param {
                self.ref_params.insert(sym);
            }
            if let Some(rk) = saved.prev_ref_kind {
                self.ref_param_kinds.insert(sym, rk);
            }
            if let Some(s) = saved.prev_struct {
                self.local_structs.insert(sym, s);
            }
            if let Some(e) = saved.prev_enum {
                self.local_enums.insert(sym, e);
            }
            if let Some(v) = saved.prev_vec {
                self.vec_vars.insert(sym, v);
            }
            if saved.was_untyped_vec {
                self.untyped_vec_vars.insert(sym);
            }
            if let Some(a) = saved.prev_array {
                self.array_vars.insert(sym, a);
            }
            if let Some(m) = saved.prev_map {
                self.map_vars.insert(sym, m);
            }
            if saved.was_string {
                self.string_vars.insert(sym);
            }
            if saved.was_slice {
                self.slice_vars.insert(sym);
            }
            if saved.was_str_var {
                self.str_vars.insert(sym);
            }
            if saved.was_result_var {
                self.result_vars.insert(sym);
            }
            if let Some(ba) = saved.prev_bytes_alias {
                self.bytes_alias_str.insert(sym, ba);
            }
        }
    }

    fn parse_iter_pattern_atom(&mut self) -> (Option<SymbolId>, SymbolId) {
        while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
            self.advance();
        }
        if self.peek().kind == TokenKind::LParen {
            self.advance();
            if matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
                self.advance();
            }
            let idx_tok = self.expect(TokenKind::Ident, "tuple index variable");
            let idx_sym = if idx_tok.lexeme(self.source) == "_" {
                None
            } else {
                Some(self.intern_tok(idx_tok))
            };
            self.expect(TokenKind::Comma, "`,`");
            while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
                self.advance();
            }
            let val_tok = self.expect(TokenKind::Ident, "tuple element variable");
            let val_sym = if val_tok.lexeme(self.source) == "_" {
                self.fresh_synth_sym("iter_unused")
            } else {
                self.intern_tok(val_tok)
            };
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
            self.expect(TokenKind::RParen, "`)`");
            return (idx_sym, val_sym);
        }
        while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
            self.advance();
        }
        let p_tok = self.expect(TokenKind::Ident, "closure parameter");
        let p_sym = if p_tok.lexeme(self.source) == "_" {
            self.fresh_synth_sym("iter_unused")
        } else {
            self.intern_tok(p_tok)
        };
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            let _ = self.parse_type();
        }
        (None, p_sym)
    }

    fn parse_iter_closure_body(&mut self) -> ExprId {
        let parse_expr = self.parse_expr_hook;
        if self.peek().kind == TokenKind::LBrace {
            self.advance();
            let body = parse_expr(self, 0);
            self.expect(TokenKind::RBrace, "`}`");
            body
        } else {
            parse_expr(self, 0)
        }
    }

    fn resolve_iter_source_kind(&self, coll_expr: ExprId) -> Option<IterSourceKind> {
        if self.is_slice_expr(coll_expr) {
            return Some(IterSourceKind::Slice);
        }
        let rty = self.resolve_expr_type(coll_expr)?;
        match rty.classify() {
            TypeKind::Vec(elem_ty) => Some(IterSourceKind::Vec(elem_ty)),
            TypeKind::ArrayI32(n) => Some(IterSourceKind::Array(TypeId::I32, n as u32)),
            TypeKind::Array(elem_ty, n) => Some(IterSourceKind::Array(elem_ty, n as u32)),
            _ => None,
        }
    }

    pub(super) fn parse_iter_chain_stages(
        &mut self,
        mut cur_elem_ty: TypeId,
        is_slice: bool,
    ) -> (Vec<IterStage>, TypeId, Option<SymbolId>, bool) {
        let mut stages = Vec::new();
        let mut last_enum_idx: Option<SymbolId> = None;
        let mut is_borrowed_elem = !is_slice && !self.is_copy_type_syntax(cur_elem_ty);

        while self.peek().kind == TokenKind::Dot && self.peek_n(1).kind == TokenKind::Ident {
            let mname = self.peek_n(1).lexeme(self.source);
            if !matches!(mname, "copied" | "cloned" | "enumerate" | "filter" | "map") {
                break;
            }
            let method = mname.to_string();
            self.advance(); // `.`
            self.advance(); // method
            if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt {
                self.advance();
                self.skip_angle_args();
            }
            self.expect(TokenKind::LParen, "`(`");
            match method.as_str() {
                "copied" | "cloned" => {
                    self.expect(TokenKind::RParen, "`)`");
                    stages.push(IterStage::Copied);
                }
                "enumerate" => {
                    self.expect(TokenKind::RParen, "`)`");
                    let idx_sym = self.fresh_synth_sym("enum_idx");
                    last_enum_idx = Some(idx_sym);
                    stages.push(IterStage::Enumerate { idx_sym });
                }
                "filter" | "map" => {
                    self.expect(TokenKind::Pipe, "`|`");
                    let (opt_idx, elem_sym) = self.parse_iter_pattern_atom();
                    self.expect(TokenKind::Pipe, "`|`");

                    let mut saved = vec![self.save_and_bind_iter_var_borrowed(
                        elem_sym,
                        cur_elem_ty,
                        is_borrowed_elem,
                    )];
                    if let Some(user_idx_sym) = opt_idx {
                        if last_enum_idx.is_some() {
                            stages.push(IterStage::BindEnumIdx {
                                idx_sym: user_idx_sym,
                            });
                        }
                        saved.push(self.save_and_bind_iter_var(user_idx_sym, TypeId::I32));
                    }

                    let body_expr = self.parse_iter_closure_body();
                    self.expect(TokenKind::RParen, "`)`");

                    if method == "filter" {
                        stages.push(IterStage::Filter {
                            elem_sym,
                            pred_expr: body_expr,
                        });
                    } else {
                        let out_ty = self.resolve_expr_type(body_expr).unwrap_or(TypeId::I32);
                        stages.push(IterStage::Map {
                            elem_sym,
                            map_expr: body_expr,
                            out_ty,
                        });
                        cur_elem_ty = out_ty;
                        is_borrowed_elem = false;
                    }
                    self.restore_iter_var_bindings(saved);
                }
                _ => break,
            }
        }
        (stages, cur_elem_ty, last_enum_idx, is_borrowed_elem)
    }

    fn resolve_collect_elem_type(&mut self, targs: &[String], fallback: TypeId) -> TypeId {
        let Some(first) = targs.first() else {
            return fallback;
        };
        let Some(inner) = first
            .strip_prefix("Vec<")
            .and_then(|s| s.strip_suffix('>'))
            .map(str::trim)
        else {
            return fallback;
        };
        match inner {
            "_" | "" => fallback,
            "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "isize" | "usize" | "char" => {
                TypeId::I32
            }
            "i64" | "u64" => TypeId::I64,
            "bool" => TypeId::BOOL,
            "String" => TypeId::STRING,
            "&str" => TypeId::STR,
            "&[u8]" => TypeId::BYTES,
            other => self
                .lookup_struct_by_name(other)
                .map(|(i, _)| TypeId::struct_type(i as u32))
                .or_else(|| {
                    self.lookup_enum_by_name(other)
                        .map(|(i, _)| TypeId::enum_type(i as u32))
                })
                .unwrap_or(fallback),
        }
    }

    pub(super) fn parse_for_iter_chain_pending(&mut self, expr: ExprId) -> Option<ExprId> {
        let source_kind = self.resolve_iter_source_kind(expr)?;
        self.expect(TokenKind::LParen, "`(`");
        self.expect(TokenKind::RParen, "`)`");
        let (is_slice, init_elem_ty, array_len) = match source_kind {
            IterSourceKind::Slice => (true, TypeId::I32, None),
            IterSourceKind::Vec(et) => (false, et, None),
            IterSourceKind::Array(et, n) => (false, et, Some(n)),
        };
        let (stages, out_elem_ty, enum_idx_sym, _is_borrowed) =
            self.parse_iter_chain_stages(init_elem_ty, is_slice);
        let stages_raw = stages
            .into_iter()
            .map(|st| match st {
                IterStage::Copied => (0u8, SymbolId::NONE, ExprId::NONE, TypeId::UNIT),
                IterStage::Enumerate { idx_sym } => (1u8, idx_sym, ExprId::NONE, TypeId::I32),
                IterStage::Filter { elem_sym, pred_expr } => {
                    (2u8, elem_sym, pred_expr, TypeId::BOOL)
                }
                IterStage::Map {
                    elem_sym,
                    map_expr,
                    out_ty,
                } => (3u8, elem_sym, map_expr, out_ty),
                IterStage::BindEnumIdx { idx_sym } => (4u8, idx_sym, ExprId::NONE, TypeId::I32),
            })
            .collect();
        self.pending_for_iter = Some(PendingForIterChain {
            coll_expr: expr,
            elem_ty: out_elem_ty,
            enum_idx_sym,
            stages_raw,
            is_slice,
            array_len,
        });
        Some(expr)
    }

    pub(super) fn try_parse_fused_iter_chain(&mut self, coll_expr: ExprId) -> Option<ExprId> {
        let saved_cursor = self.cursor;
        let saved_err_len = self.errors.len();
        let saved_pending_len = self.pending_stmts.len();

        // Consume `()` after `.iter`
        self.expect(TokenKind::LParen, "`(`");
        self.expect(TokenKind::RParen, "`)`");

        let Some(source_kind) = self.resolve_iter_source_kind(coll_expr) else {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            return None;
        };

        let (is_slice, init_elem_ty) = match source_kind {
            IterSourceKind::Slice => (true, TypeId::I32),
            IterSourceKind::Vec(ty) | IterSourceKind::Array(ty, _) => (false, ty),
        };
        let (mut stages, cur_elem_ty, last_enum_idx, is_borrowed_elem) =
            self.parse_iter_chain_stages(init_elem_ty, is_slice);

        if self.peek().kind != TokenKind::Dot || self.peek_n(1).kind != TokenKind::Ident {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            return None;
        }
        let term_name = self.peek_n(1).lexeme(self.source).to_string();
        if !matches!(term_name.as_str(), "fold" | "sum" | "count" | "collect") {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            return None;
        }

        self.advance(); // `.`
        let term_tok = self.advance();
        let term_targs = if self.peek().kind == TokenKind::ColonColon
            && self.peek_n(1).kind == TokenKind::Lt
        {
            self.advance();
            self.parse_angle_type_args()
        } else {
            Vec::new()
        };
        self.expect(TokenKind::LParen, "`(`");

        let sp = Span::new(self.span_of(coll_expr).start, term_tok.span.end);
        let terminal = match term_name.as_str() {
            "sum" => {
                self.expect(TokenKind::RParen, "`)`");
                let acc_sym = self.fresh_synth_sym("iter_sum");
                IterTerminal::Sum { acc_sym }
            }
            "count" => {
                self.expect(TokenKind::RParen, "`)`");
                let acc_sym = self.fresh_synth_sym("iter_cnt");
                IterTerminal::Count { acc_sym }
            }
            "collect" => {
                self.expect(TokenKind::RParen, "`)`");
                let out_sym = self.fresh_synth_sym("iter_vec");
                let out_elem_ty = self.resolve_collect_elem_type(&term_targs, cur_elem_ty);
                self.vec_vars.insert(out_sym, out_elem_ty);
                IterTerminal::CollectVec {
                    out_sym,
                    elem_ty: out_elem_ty,
                }
            }
            "fold" => {
                let parse_expr = self.parse_expr_hook;
                let init_expr = parse_expr(self, 0);
                let acc_ty = self.resolve_expr_type(init_expr).unwrap_or(TypeId::I32);
                self.expect(TokenKind::Comma, "`,`");
                self.expect(TokenKind::Pipe, "`|`");
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let acc_tok = self.expect(TokenKind::Ident, "fold accumulator");
                let acc_sym = self.intern_tok(acc_tok);
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    let _ = self.parse_type();
                }
                self.expect(TokenKind::Comma, "`,`");
                let (opt_idx, elem_sym) = self.parse_iter_pattern_atom();
                self.expect(TokenKind::Pipe, "`|`");

                let mut saved = vec![
                    self.save_and_bind_iter_var(acc_sym, acc_ty),
                    self.save_and_bind_iter_var_borrowed(elem_sym, cur_elem_ty, is_borrowed_elem),
                ];
                if let Some(user_idx_sym) = opt_idx {
                    if last_enum_idx.is_some() {
                        stages.push(IterStage::BindEnumIdx {
                            idx_sym: user_idx_sym,
                        });
                    }
                    saved.push(self.save_and_bind_iter_var(user_idx_sym, TypeId::I32));
                }

                let step_expr = self.parse_iter_closure_body();
                self.restore_iter_var_bindings(saved);
                self.expect(TokenKind::RParen, "`)`");
                let _ = last_enum_idx;
                IterTerminal::Fold {
                    acc_sym,
                    acc_ty,
                    elem_sym,
                    init_expr,
                    step_expr,
                }
            }
            _ => {
                self.cursor = saved_cursor;
                self.errors.truncate(saved_err_len);
                self.pending_stmts.truncate(saved_pending_len);
                return None;
            }
        };

        let coll_sym = match self.table.pod.expr_node(coll_expr).map(|(v, _)| v) {
            Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => s,
            _ => {
                let tmp = self.fresh_synth_sym("iter_src");
                let coll_ty = match source_kind {
                    IterSourceKind::Slice => TypeId::BYTES,
                    IterSourceKind::Vec(et) => TypeId::vec_of(et),
                    IterSourceKind::Array(elem_ty, n) => TypeId::array_of(elem_ty, n),
                };
                self.pending_stmts.push((
                    StmtView::Let {
                        name: tmp,
                        mutable: false,
                        ty: coll_ty,
                        init: coll_expr,
                    },
                    sp,
                ));
                tmp
            }
        };

        let plan = IterFusionPlan {
            coll_sym,
            source_kind,
            idx_sym: self.fresh_synth_sym("it_i"),
            cur_sym: self.fresh_synth_sym("it_c"),
            end_sym: self.fresh_synth_sym("it_e"),
            item_sym: self.fresh_synth_sym("it_v"),
            stages,
            terminal,
            span: sp,
        };
        Some(emit_fused_iter_plan(
            &mut self.table,
            &plan,
            &mut self.pending_stmts,
        ))
    }
}

#[cfg(test)]
mod tests {
    use crate::core::pod_ast::{ExprView, StmtView};
    use crate::core::StmtId;
    use crate::syntax::PodParser;

    #[test]
    fn test_parse_slice_param_local_and_non_copy_iter_chains() {
        let src = r#"
struct Guard { id: i32 }
impl Drop for Guard { fn drop(&mut self) {} }

fn sum_slice(s: &[i32]) -> i32 {
    return s.iter().copied().filter(|x| x > 0).map(|x| x * 2).sum();
}

fn sum_guards(gs: &[Guard]) -> i32 {
    let mut acc = 0;
    for g in gs.iter() {
        acc += g.id;
    }
    acc
}

fn driver(b: &[u8]) -> i32 {
    let mut xs = vec![-2, 3, 5];
    let local_s: &[i32] = &xs;
    let a = sum_slice(&xs) + local_s.iter().copied().sum();
    let mut gs: Vec<Guard> = Vec::new();
    gs.push(Guard { id: 7 });
    let c = sum_guards(&gs);
    let d = b.iter().copied().filter(|ch| ch > 97).count();
    let arr: [i32; 3] = [1, 2, 3];
    let e = arr.iter().copied().sum();
    a + c + d + e
}
"#;
        let table = PodParser::parse_module(src).expect("slice & non-copy iter must parse");
        assert!(
            !table.pod.exprs_iter_has_self_iter(&table),
            "No unfused `Self::iter` calls should remain"
        );
        for fname in ["sum_slice", "sum_guards", "driver"] {
            let f = table
                .functions
                .iter()
                .find(|f| table.symbols.resolve(f.name) == fname)
                .unwrap();
            let has_while = (0..f.stmt_len).any(|off| {
                matches!(
                    table.pod.stmt_node(StmtId(f.stmt_start + off)),
                    Some((StmtView::While { .. }, _))
                )
            });
            assert!(has_while, "Expected fused While loop in `{}`", fname);
        }
    }

    trait ExprScanExt {
        fn exprs_iter_has_self_iter(&self, table: &crate::core::pod_ast::AstTable) -> bool;
    }
    impl ExprScanExt for crate::core::pod_ast::PodPool {
        fn exprs_iter_has_self_iter(&self, table: &crate::core::pod_ast::AstTable) -> bool {
            for f in &table.functions {
                for off in 0..f.stmt_len {
                    if let Some((StmtView::Expr(e) | StmtView::Return(e) | StmtView::Let { init: e, .. }, _)) =
                        self.stmt_node(StmtId(f.stmt_start + off))
                    {
                        if let Some((ExprView::Call { callee, .. }, _)) = self.expr_node(e) {
                            if table.symbols.resolve(callee) == "Self::iter" {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }
    }
}
