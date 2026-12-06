//! Iterator adapter chain parsing (`iter().copied().enumerate().filter().map().{sum,count,fold,collect}`)
//! and loop variable binding scopes for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `iter`, `lexer`,
//! `state`, and `parser` (never referencing `expr`, `stmt`, or `items` upward).

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::ClosureBinding;
use crate::syntax::parser::iter_fuse::{
    emit_fused_iter_plan, IterFusionPlan, IterSourceKind, IterStage, IterTerminal,
};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use std::collections::{HashMap, HashSet};

pub(in crate::syntax) struct ParserLexicalSnapshot {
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
    local_unions: HashMap<SymbolId, usize>,
    ref_params: HashSet<SymbolId>,
    ref_param_kinds: HashMap<SymbolId, BorrowKind>,
    closure_vars: HashMap<SymbolId, ClosureBinding>,
    scoped_scalars: HashSet<SymbolId>,
    scalar_var_types: HashMap<SymbolId, TypeId>,
    outer_untyped_sets: HashSet<SymbolId>,
}

pub(in crate::syntax) struct SavedIterVarBinding {
    sym: SymbolId,
    was_scalar: bool,
    prev_scalar_ty: Option<TypeId>,
    was_ref_param: bool,
    prev_ref_kind: Option<BorrowKind>,
    prev_struct: Option<usize>,
    prev_enum: Option<usize>,
    prev_union: Option<usize>,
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
    pub(in crate::syntax) fn save_lexical_scope(&self) -> ParserLexicalSnapshot {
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
            local_unions: self.local_unions.clone(),
            ref_params: self.ref_params.clone(),
            ref_param_kinds: self.ref_param_kinds.clone(),
            closure_vars: self.closure_vars.clone(),
            scoped_scalars: self.scoped_scalars.clone(),
            scalar_var_types: self.scalar_var_types.clone(),
            outer_untyped_sets: self.untyped_set_vars.clone(),
        }
    }

    pub(in crate::syntax) fn restore_lexical_scope(&mut self, mut snap: ParserLexicalSnapshot) {
        for sym in &snap.outer_untyped_sets {
            if !self.untyped_set_vars.contains(sym) {
                if let Some(&sidx) = self.local_structs.get(sym) {
                    snap.local_structs.insert(*sym, sidx);
                }
            }
        }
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
        self.local_unions = snap.local_unions;
        self.ref_params = snap.ref_params;
        self.ref_param_kinds = snap.ref_param_kinds;
        self.closure_vars = snap.closure_vars;
        self.scoped_scalars = snap.scoped_scalars;
        self.scalar_var_types = snap.scalar_var_types;
    }

    pub(in crate::syntax) fn save_and_bind_iter_var(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
    ) -> SavedIterVarBinding {
        self.save_and_bind_iter_var_borrowed(sym, ty, false)
    }

    pub(in crate::syntax) fn save_and_bind_iter_var_borrowed(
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
            prev_union: self.local_unions.remove(&sym),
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
        } else if let TypeKind::Union(uidx) = ty.classify() {
            self.local_unions.insert(sym, uidx);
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
            if ty != TypeId::UNKNOWN {
                self.scalar_var_types.insert(sym, ty);
            }
        }
        saved
    }

    pub(in crate::syntax) fn restore_iter_var_bindings(&mut self, saved_list: Vec<SavedIterVarBinding>) {
        for saved in saved_list {
            let sym = saved.sym;
            self.local_structs.remove(&sym);
            self.local_enums.remove(&sym);
            self.local_unions.remove(&sym);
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
            if let Some(u) = saved.prev_union {
                self.local_unions.insert(sym, u);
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

    fn parse_iter_pattern_atom(&mut self) -> (Option<SymbolId>, SymbolId, Vec<Option<SymbolId>>) {
        while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
            self.advance();
        }
        if self.peek().kind == TokenKind::LParen {
            self.advance();
            let mut elems = Vec::new();
            while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
                while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
                    self.advance();
                }
                let (_, p_i) = self.expect_idx(TokenKind::Ident, "tuple element variable");
                let p_sym = if self.lex_at(p_i) == "_" {
                    None
                } else {
                    Some(self.intern_at(p_i))
                };
                elems.push(p_sym);
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(TokenKind::RParen, "`)`");
            if elems.len() == 2 {
                let second = elems[1].unwrap_or_else(|| self.fresh_synth_sym("iter_unused"));
                return (elems[0], second, elems);
            }
            let tup = self.fresh_synth_sym("tup_elem");
            return (None, tup, elems);
        }
        while matches!(self.peek().kind, TokenKind::Amp | TokenKind::KwMut) {
            self.advance();
        }
        let (_, p_i) = self.expect_idx(TokenKind::Ident, "closure parameter");
        let p_sym = if self.lex_at(p_i) == "_" {
            self.fresh_synth_sym("iter_unused")
        } else {
            self.intern_at(p_i)
        };
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            let _ = self.parse_type();
        }
        (None, p_sym, Vec::new())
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
            let et = self
                .resolve_expr_type(coll_expr)
                .and_then(|t| t.strip_ref().slice_elem_ty())
                .filter(|&t| t != TypeId::UNKNOWN);
            return Some(et.map_or(IterSourceKind::Slice, IterSourceKind::SliceTyped));
        }
        let rty = self.resolve_expr_type(coll_expr)?;
        match rty.classify() {
            TypeKind::Vec(elem_ty) => Some(IterSourceKind::Vec(elem_ty)),
            TypeKind::ArrayI32(n) => Some(IterSourceKind::Array(TypeId::I32, n as u32)),
            TypeKind::Array(elem_ty, n) => Some(IterSourceKind::Array(elem_ty, n as u32)),
            _ => None,
        }
    }

    pub(in crate::syntax) fn parse_iter_chain_stages(
        &mut self,
        mut cur_elem_ty: TypeId,
        is_slice: bool,
        starts_enumerated: bool,
        is_into_iter: bool,
    ) -> (Vec<IterStage>, TypeId, Option<SymbolId>, bool) {
        let mut stages = Vec::new();
        if is_into_iter {
            stages.push(IterStage::IntoIter);
        }
        let mut last_enum_idx: Option<SymbolId> = None;
        if starts_enumerated {
            let idx_sym = self.fresh_synth_sym("enum_idx");
            last_enum_idx = Some(idx_sym);
            stages.push(IterStage::Enumerate { idx_sym });
        }
        let mut is_borrowed_elem =
            !is_into_iter && !is_slice && !self.is_copy_type_syntax(cur_elem_ty);

        while self.peek().kind == TokenKind::Dot && self.peek_n(1).kind == TokenKind::Ident {
            let mname = self.peek_n_lex(1);
            if !matches!(
                mname,
                "copied" | "cloned" | "enumerate" | "filter" | "map" | "filter_map" | "rev" | "take" | "skip"
            ) {
                break;
            }
            let method = mname.to_string();
            let method_saved_cursor = self.cursor;
            let method_saved_err = self.errors.len();
            let method_saved_pending = self.pending_stmts.len();
            let method_saved_fns = self.table.functions.len();
            let method_saved_structs = self.table.structs.len();
            self.advance(); // `.`
            self.advance(); // method
            if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt {
                self.advance();
                self.skip_angle_args();
            }
            if self.peek().kind != TokenKind::LParen {
                self.cursor = method_saved_cursor;
                break;
            }
            self.advance();
            match method.as_str() {
                "copied" | "cloned" => {
                    self.expect(TokenKind::RParen, "`)`");
                    stages.push(IterStage::Copied);
                }
                "rev" => {
                    self.expect(TokenKind::RParen, "`)`");
                    stages.push(IterStage::Rev);
                }
                "take" | "skip" => {
                    let prev_int = self.expected_int_ty;
                    self.expected_int_ty = Some(TypeId::USIZE);
                    let n_expr = self.parse_sub_expr(0);
                    self.expected_int_ty = prev_int;
                    self.expect(TokenKind::RParen, "`)`");
                    stages.push(if method == "take" { IterStage::Take(n_expr) } else { IterStage::Skip(n_expr) });
                }
                "enumerate" => {
                    self.expect(TokenKind::RParen, "`)`");
                    let idx_sym = self.fresh_synth_sym("enum_idx");
                    last_enum_idx = Some(idx_sym);
                    stages.push(IterStage::Enumerate { idx_sym });
                }
                "filter" | "map" => {
                    if self.peek().kind != TokenKind::Pipe {
                        self.cursor = method_saved_cursor;
                        self.errors.truncate(method_saved_err);
                        self.pending_stmts.truncate(method_saved_pending);
                        break;
                    }
                    self.advance();
                    let (opt_idx, mut elem_sym, tuple_pats) = self.parse_iter_pattern_atom();
                    if self.peek().kind != TokenKind::Pipe {
                        self.cursor = method_saved_cursor;
                        self.errors.truncate(method_saved_err);
                        self.pending_stmts.truncate(method_saved_pending);
                        break;
                    }
                    self.advance();

                    let tuple_elems = if !tuple_pats.is_empty() && (last_enum_idx.is_none() || tuple_pats.len() > 2) {
                        cur_elem_ty
                            .strip_ref()
                            .tuple_idx()
                            .and_then(|ti| self.table.cold.tuple_meta(ti))
                            .filter(|m| m.elem_types.len() == tuple_pats.len())
                            .map(|m| m.elem_types.clone())
                    } else {
                        None
                    };
                    let mut saved = Vec::new();
                    if let Some(t_types) = tuple_elems {
                        let tup_sym = self.fresh_synth_sym("tup_elem");
                        elem_sym = tup_sym;
                        saved.push(self.save_and_bind_iter_var_borrowed(tup_sym, cur_elem_ty, is_borrowed_elem));
                        for (opt_s, fty) in tuple_pats.iter().zip(t_types.iter()) {
                            if let Some(fsym) = *opt_s {
                                saved.push(self.save_and_bind_iter_var_borrowed(fsym, *fty, is_borrowed_elem));
                            }
                        }
                        stages.push(IterStage::DestructureTuple {
                            elem_sym: tup_sym,
                            field_syms: tuple_pats,
                            tuple_ty: cur_elem_ty.strip_ref(),
                        });
                    } else {
                        saved.push(self.save_and_bind_iter_var_borrowed(
                            elem_sym,
                            cur_elem_ty,
                            is_borrowed_elem,
                        ));
                        if let Some(user_idx_sym) = opt_idx {
                            if last_enum_idx.is_some() {
                                stages.push(IterStage::BindEnumIdx {
                                    idx_sym: user_idx_sym,
                                });
                            }
                            saved.push(self.save_and_bind_iter_var(user_idx_sym, TypeId::I32));
                        }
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
                "filter_map" => {
                    let arg_elem_ty = if is_borrowed_elem && !cur_elem_ty.is_explicit_ref() {
                        TypeId::ref_of_elem(cur_elem_ty, BorrowKind::Shared)
                    } else {
                        cur_elem_ty
                    };
                    let is_enumerated = last_enum_idx.is_some();
                    let (tuple_ty, exp_params) = if is_enumerated {
                        let t_ty = self.intern_tuple_type(
                            vec![TypeId::USIZE, arg_elem_ty],
                            self.peek().span,
                        );
                        (t_ty, vec![t_ty])
                    } else {
                        (TypeId::UNIT, vec![arg_elem_ty])
                    };
                    let prev_sig = self.expected_fn_sig.take();
                    let prev_last_closure = self.last_closure_expr.take();
                    self.expected_fn_sig = Some((exp_params, TypeId::UNKNOWN));
                    let parse_expr = self.parse_expr_hook;
                    let closure_init = parse_expr(self, 0);
                    self.expected_fn_sig = prev_sig;
                    let closure_bind = self.last_closure_expr.take();
                    self.last_closure_expr = prev_last_closure;
                    self.expect(TokenKind::RParen, "`)`");
                    let Some((_, binding)) = closure_bind else {
                        self.cursor = method_saved_cursor;
                        self.errors.truncate(method_saved_err);
                        self.pending_stmts.truncate(method_saved_pending);
                        self.truncate_synth_items(method_saved_fns, method_saved_structs);
                        break;
                    };
                    let Some(meta) = self.table.cold.closure_meta(binding.closure_idx).cloned()
                    else {
                        self.cursor = method_saved_cursor;
                        self.errors.truncate(method_saved_err);
                        self.pending_stmts.truncate(method_saved_pending);
                        self.truncate_synth_items(method_saved_fns, method_saved_structs);
                        break;
                    };
                    let env_ty = meta
                        .env_struct_idx
                        .map(|sidx| TypeId::struct_type(sidx as u32))
                        .unwrap_or(TypeId::I32);
                    let out_enum_ty = meta.return_ty;
                    let out_elem_ty = self
                        .extract_option_some_payload(out_enum_ty)
                        .unwrap_or(TypeId::I32);
                    let (call_fn, use_mut_env) = if meta.call_fn_name != SymbolId::NONE {
                        (meta.call_fn_name, false)
                    } else if meta.call_mut_fn_name != SymbolId::NONE {
                        (meta.call_mut_fn_name, true)
                    } else {
                        (meta.call_once_fn_name, false)
                    };
                    stages.push(IterStage::FilterMap {
                        closure_init,
                        call_fn,
                        env_ty,
                        tuple_ty,
                        out_enum_ty,
                        out_elem_ty,
                        is_enumerated,
                        use_mut_env,
                    });
                    cur_elem_ty = out_elem_ty;
                    is_borrowed_elem = false;
                }
                _ => break,
            }
        }
        (stages, cur_elem_ty, last_enum_idx, is_borrowed_elem)
    }

    fn extract_option_some_payload(&self, opt_ty: TypeId) -> Option<TypeId> {
        let TypeKind::Enum(eidx) = opt_ty.strip_ref().classify() else {
            return None;
        };
        let edef = self.table.enums.get(eidx)?;
        edef.variants
            .iter()
            .find(|v| self.table.symbols.resolve(v.name) == "Some")
            .and_then(|v| v.payload_types.first().copied())
            .filter(|&t| t != TypeId::UNKNOWN)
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
            "&str" => TypeId::STR,
            "&[u8]" => TypeId::BYTES,
            other => crate::syntax::types::primitive_type_by_name(other)
                .or_else(|| {
                    self.lookup_struct_by_name(other)
                        .map(|(i, _)| TypeId::struct_type(i as u32))
                })
                .or_else(|| {
                    self.lookup_enum_by_name(other)
                        .map(|(i, _)| TypeId::enum_type(i as u32))
                })
                .unwrap_or(fallback),
        }
    }

    fn truncate_synth_items(&mut self, fn_len: usize, struct_len: usize) {
        self.table.functions.truncate(fn_len);
        self.table.fn_attrs.truncate(fn_len);
        self.table.fn_param_borrows.truncate(fn_len);
        self.table.fn_param_muts.truncate(fn_len);
        self.table.fn_ret_borrows.truncate(fn_len);
        self.table.structs.truncate(struct_len);
        self.table.struct_has_drop.truncate(struct_len);
        self.table.struct_field_borrows.truncate(struct_len);
    }

    pub(in crate::syntax) fn parse_for_iter_chain_pending(
        &mut self,
        expr: ExprId,
        starts_enumerated: bool,
        is_into_iter: bool,
    ) -> Option<ExprId> {
        let saved_cursor = self.cursor;
        let saved_err_len = self.errors.len();
        let saved_pending_len = self.pending_stmts.len();
        let saved_fns = self.table.functions.len();
        let saved_structs = self.table.structs.len();
        let Some(source_kind) = self.resolve_iter_source_kind(expr) else {
            return None;
        };
        self.expect(TokenKind::LParen, "`(`");
        self.expect(TokenKind::RParen, "`)`");
        let (is_slice, init_elem_ty, array_len) = match source_kind {
            IterSourceKind::Slice => (true, TypeId::I32, None),
            IterSourceKind::SliceTyped(et) => (true, et, None),
            IterSourceKind::Vec(et) => (false, et, None),
            IterSourceKind::Array(et, n) => (false, et, Some(n)),
        };
        let (stages, out_elem_ty, enum_idx_sym, _is_borrowed) =
            self.parse_iter_chain_stages(init_elem_ty, is_slice, starts_enumerated, is_into_iter);
        if self.peek().kind == TokenKind::Dot
            || stages
                .iter()
                .any(|st| matches!(st, IterStage::FilterMap { .. } | IterStage::DestructureTuple { .. }))
        {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            self.truncate_synth_items(saved_fns, saved_structs);
            return None;
        }
        let stages_raw = stages
            .into_iter()
            .map(|st| match st {
                IterStage::IntoIter => (8u8, SymbolId::NONE, ExprId::NONE, TypeId::UNIT),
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
                IterStage::Rev => (5u8, SymbolId::NONE, ExprId::NONE, TypeId::UNIT),
                IterStage::Take(n) => (6u8, SymbolId::NONE, n, TypeId::USIZE),
                IterStage::Skip(n) => (7u8, SymbolId::NONE, n, TypeId::USIZE),
                IterStage::FilterMap { .. } | IterStage::DestructureTuple { .. } => unreachable!(),
            })
            .collect();
        self.pending_for_iter = Some(crate::syntax::state::PendingForIterChain {
            coll_expr: expr,
            elem_ty: out_elem_ty,
            enum_idx_sym,
            stages_raw,
            is_slice,
            array_len,
            chunks_size: None,
            zip_rhs: None,
        });
        Some(expr)
    }

    pub(in crate::syntax) fn try_parse_for_chunks_or_zip_pending(
        &mut self,
        expr: ExprId,
        mname: &str,
    ) -> Option<ExprId> {
        let sk = self.resolve_iter_source_kind(expr)?;
        let elem_ty = match sk {
            IterSourceKind::Slice => TypeId::U8,
            IterSourceKind::SliceTyped(et) | IterSourceKind::Vec(et) | IterSourceKind::Array(et, _) => et,
        };
        let (is_slice, array_len) = match sk {
            IterSourceKind::Slice | IterSourceKind::SliceTyped(_) => (true, None),
            IterSourceKind::Vec(_) => (false, None),
            IterSourceKind::Array(_, n) => (false, Some(n)),
        };
        if mname == "chunks_exact" {
            self.expect(TokenKind::LParen, "`(`");
            let prev_int = self.expected_int_ty;
            self.expected_int_ty = Some(TypeId::USIZE);
            let sz = self.parse_sub_expr(0);
            self.expected_int_ty = prev_int;
            self.expect(TokenKind::RParen, "`)`");
            self.pending_for_iter = Some(crate::syntax::state::PendingForIterChain {
                coll_expr: expr,
                elem_ty: if elem_ty == TypeId::U8 { TypeId::BYTES } else { TypeId::slice_of(elem_ty) },
                enum_idx_sym: None,
                stages_raw: Vec::new(),
                is_slice,
                array_len,
                chunks_size: Some(sz),
                zip_rhs: None,
            });
            return Some(expr);
        }
        if mname == "iter_mut" {
            let saved = self.cursor;
            self.expect(TokenKind::LParen, "`(`");
            self.expect(TokenKind::RParen, "`)`");
            if self.peek().kind == TokenKind::Dot && self.peek_n_lex(1) == "zip" {
                self.advance();
                self.advance();
                self.expect(TokenKind::LParen, "`(`");
                let rhs = self.parse_sub_expr(0);
                self.expect(TokenKind::RParen, "`)`");
                let rhs_ty = self
                    .resolve_expr_type(rhs)
                    .and_then(|t| match t.strip_ref().classify() {
                        TypeKind::Vec(et) | TypeKind::Array(et, _) => Some(et),
                        TypeKind::ArrayI32(_) => Some(TypeId::I32),
                        _ => t.strip_ref().slice_elem_ty(),
                    })
                    .unwrap_or(elem_ty);
                let tup_ty = self.intern_tuple_type(
                    vec![TypeId::ref_of_elem(elem_ty, crate::core::BorrowKind::Mutable), rhs_ty],
                    self.span_of(expr),
                );
                self.pending_for_iter = Some(crate::syntax::state::PendingForIterChain {
                    coll_expr: expr,
                    elem_ty: tup_ty,
                    enum_idx_sym: None,
                    stages_raw: Vec::new(),
                    is_slice,
                    array_len,
                    chunks_size: None,
                    zip_rhs: Some(rhs),
                });
                return Some(expr);
            }
            self.cursor = saved;
        }
        None
    }

    pub(in crate::syntax) fn try_parse_fused_iter_chain(
        &mut self,
        coll_expr: ExprId,
        starts_enumerated: bool,
        is_into_iter: bool,
    ) -> Option<ExprId> {
        let saved_cursor = self.cursor;
        let saved_err_len = self.errors.len();
        let saved_pending_len = self.pending_stmts.len();
        let saved_fns = self.table.functions.len();
        let saved_structs = self.table.structs.len();

        // Consume `()` after `.iter` or `.enumerate`
        self.expect(TokenKind::LParen, "`(`");
        self.expect(TokenKind::RParen, "`)`");

        let Some(source_kind) = self.resolve_iter_source_kind(coll_expr) else {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            self.truncate_synth_items(saved_fns, saved_structs);
            return None;
        };

        let (is_slice, init_elem_ty) = match source_kind {
            IterSourceKind::Slice => (true, TypeId::I32),
            IterSourceKind::SliceTyped(ty) | IterSourceKind::Vec(ty) | IterSourceKind::Array(ty, _) => (
                matches!(source_kind, IterSourceKind::SliceTyped(_)),
                ty,
            ),
        };
        let (mut stages, cur_elem_ty, last_enum_idx, is_borrowed_elem) =
            self.parse_iter_chain_stages(init_elem_ty, is_slice, starts_enumerated, is_into_iter);

        if self.peek().kind != TokenKind::Dot || self.peek_n(1).kind != TokenKind::Ident {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            self.truncate_synth_items(saved_fns, saved_structs);
            return None;
        }
        let term_name = self.peek_n_lex(1).to_string();
        if !matches!(term_name.as_str(), "fold" | "sum" | "count" | "collect" | "min" | "max") {
            self.cursor = saved_cursor;
            self.errors.truncate(saved_err_len);
            self.pending_stmts.truncate(saved_pending_len);
            self.truncate_synth_items(saved_fns, saved_structs);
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
            "min" | "max" => {
                self.expect(TokenKind::RParen, "`)`");
                let opt_eidx = self.ensure_option_enum(cur_elem_ty);
                let enum_name = self.table.enums[opt_eidx].name;
                IterTerminal::MinMax {
                    has_sym: self.fresh_synth_sym("iter_mm_has"),
                    best_sym: self.fresh_synth_sym("iter_mm_val"),
                    elem_ty: cur_elem_ty,
                    enum_name,
                    is_max: term_name == "max",
                }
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
                let (_, acc_idx) = self.expect_idx(TokenKind::Ident, "fold accumulator");
                let acc_sym = self.intern_at(acc_idx);
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    let _ = self.parse_type();
                }
                self.expect(TokenKind::Comma, "`,`");
                let (opt_idx, elem_sym, _) = self.parse_iter_pattern_atom();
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

        let force_owned_tmp =
            is_into_iter && matches!(source_kind, IterSourceKind::Vec(_));
        let coll_sym = match self.table.pod.expr_node(coll_expr).map(|(v, _)| v) {
            Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) if !force_owned_tmp => s,
            _ => {
                let tmp = self.fresh_synth_sym("iter_src");
                let coll_ty = match source_kind {
                    IterSourceKind::Slice => TypeId::BYTES,
                    IterSourceKind::SliceTyped(et) => TypeId::slice_of(et),
                    IterSourceKind::Vec(et) => TypeId::vec_of(et),
                    IterSourceKind::Array(elem_ty, n) => TypeId::array_of(elem_ty, n),
                };
                self.pending_stmts.push((
                    StmtView::Let {
                        name: tmp,
                        mutable: force_owned_tmp,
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

