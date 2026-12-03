//! Free-variable capture analysis, minimal capture-mode inference, AST body
//! rewriting, and `__ClosureEnv_N` + `Fn`/`FnMut`/`FnOnce` synthesis for `rux::syntax`.

use crate::core::cold_meta::{TraitExtEntry};
use super::closure_rewrite::rewrite_stmts_for_closure;
use crate::core::cold_meta::{
    AssocTypeSpec, CaptureMode, ClosureCaptureSpec, ClosureFnKind, ClosureMeta, TraitImplExt,
};
use crate::core::pod_ast::{ExprView, FunctionDef, StmtView, TraitImplDef};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::Token;
use crate::syntax::parser::layout::ParsedStructField;
use crate::syntax::state::{ClosureBinding, PodParser};
use std::collections::{HashMap, HashSet};

pub(in crate::syntax) struct ScopeSnapshot {
    slice_vars: HashSet<SymbolId>,
    str_vars: HashSet<SymbolId>,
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
    fn_ptr_vars: HashMap<SymbolId, TypeId>,
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn snapshot_scope(&self) -> ScopeSnapshot {
        ScopeSnapshot {
            slice_vars: self.slice_vars.clone(),
            str_vars: self.str_vars.clone(),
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
            fn_ptr_vars: self.fn_ptr_vars.clone(),
        }
    }

    pub(in crate::syntax) fn restore_scope(&mut self, snap: ScopeSnapshot) {
        self.slice_vars = snap.slice_vars;
        self.str_vars = snap.str_vars;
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
        self.fn_ptr_vars = snap.fn_ptr_vars;
    }

    pub(in crate::syntax) fn register_closure_param_in_scope(
        &mut self,
        p_sym: SymbolId,
        p_ty: TypeId,
    ) {
        self.slice_vars.remove(&p_sym);
        self.str_vars.remove(&p_sym);
        self.array_vars.remove(&p_sym);
        self.vec_vars.remove(&p_sym);
        self.map_vars.remove(&p_sym);
        self.string_vars.remove(&p_sym);
        self.result_vars.remove(&p_sym);
        self.local_structs.remove(&p_sym);
        self.local_enums.remove(&p_sym);
        self.local_unions.remove(&p_sym);
        self.ref_params.remove(&p_sym);
        self.ref_param_kinds.remove(&p_sym);
        self.closure_vars.remove(&p_sym);
        self.scoped_scalars.remove(&p_sym);
        self.scalar_var_types.remove(&p_sym);
        self.fn_ptr_vars.remove(&p_sym);

        if p_ty.is_explicit_ref() {
            self.ref_params.insert(p_sym);
        }
        if let Some(bk) = p_ty.borrow_kind() {
            self.ref_param_kinds.insert(p_sym, bk);
        }
        let base_ty = p_ty.strip_ref();
        if base_ty == TypeId::STR {
            self.str_vars.insert(p_sym);
            self.slice_vars.insert(p_sym);
        } else if base_ty == TypeId::BYTES {
            self.slice_vars.insert(p_sym);
        } else if base_ty == TypeId::STRING {
            self.string_vars.insert(p_sym);
        } else if p_ty.is_fn_ptr() {
            self.fn_ptr_vars.insert(p_sym, p_ty);
            self.scalar_var_types.insert(p_sym, p_ty);
        } else {
            match p_ty.classify() {
                TypeKind::Vec(elem) => {
                    self.vec_vars.insert(p_sym, elem);
                }
                TypeKind::Map(k, v) => {
                    self.map_vars.insert(p_sym, (k, v));
                }
                TypeKind::ArrayI32(n) => {
                    self.array_vars.insert(p_sym, n as u32);
                }
                TypeKind::Struct(sidx) => {
                    self.local_structs.insert(p_sym, sidx);
                    if let Some(&(cidx, _, ref fn_name)) =
                        self.closure_env_by_struct.get(&sidx)
                    {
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
                }
                TypeKind::Enum(eidx) => {
                    self.local_enums.insert(p_sym, eidx);
                }
                TypeKind::Union(uidx) => {
                    self.local_unions.insert(p_sym, uidx);
                }
                _ => {
                    self.scoped_scalars.insert(p_sym);
                    if p_ty != TypeId::UNKNOWN {
                        self.scalar_var_types.insert(p_sym, p_ty);
                    }
                }
            }
        }
    }

    pub(in crate::syntax) fn collect_outer_scope_locals(&self) -> HashMap<SymbolId, TypeId> {
        let mut syms: HashSet<SymbolId> = HashSet::new();
        syms.extend(self.local_structs.keys().copied());
        syms.extend(self.local_enums.keys().copied());
        syms.extend(self.local_unions.keys().copied());
        syms.extend(self.vec_vars.keys().copied());
        syms.extend(self.array_vars.keys().copied());
        syms.extend(self.map_vars.keys().copied());
        syms.extend(self.string_vars.iter().copied());
        syms.extend(self.str_vars.iter().copied());
        syms.extend(self.slice_vars.iter().copied());
        syms.extend(self.result_vars.iter().copied());
        syms.extend(self.scoped_scalars.iter().copied());
        syms.extend(self.scalar_var_types.keys().copied());
        syms.extend(self.fn_ptr_vars.keys().copied());

        let empty_ov = HashMap::new();
        let mut out = HashMap::with_capacity(syms.len());
        for sym in syms {
            if let Some(mut ty) = self.resolve_sym_type_with_overrides(sym, &empty_ov) {
                if !ty.is_explicit_ref() {
                    if let Some(&bk) = self.ref_param_kinds.get(&sym) {
                        if !matches!(ty, TypeId::STR | TypeId::BYTES) || bk == BorrowKind::Mutable {
                            ty = TypeId::ref_of_elem(ty, bk);
                        }
                    }
                }
                out.insert(sym, ty);
            }
        }
        out
    }

    pub(in crate::syntax) fn infer_closure_return_ty(
        &self,
        body_stmts: &[(StmtView, Span)],
    ) -> TypeId {
        if let Some((StmtView::Return(e) | StmtView::Expr(e), _)) = body_stmts.last().copied() {
            return self.resolve_expr_type(e).unwrap_or(TypeId::I32);
        }
        for &(stmt, _) in body_stmts {
            if let StmtView::Return(e) = stmt {
                if let Some(ty) = self.resolve_expr_type(e) {
                    return ty;
                }
            }
        }
        TypeId::UNIT
    }

    pub(in crate::syntax) fn synthesize_closure(
        &mut self,
        closure_id: u32,
        params: Vec<(SymbolId, TypeId)>,
        return_ty: TypeId,
        mut body_stmts: Vec<(StmtView, Span)>,
        outer_locals: &HashMap<SymbolId, TypeId>,
        is_move: bool,
        span: Span,
    ) -> (ClosureBinding, ExprId) {
        if let Some((StmtView::Expr(e), sp)) = body_stmts.last().copied() {
            let len = body_stmts.len();
            body_stmts[len - 1] = (StmtView::Return(e), sp);
        }

        let analysis = self.analyze_closure_captures(&body_stmts, &params, outer_locals, is_move);
        let env_name = format!("__ClosureEnv_{}", closure_id);
        let env_sym = self.table.symbols.intern(&env_name);
        let sidx = self.table.structs.len();

        let mut parsed_fields = Vec::with_capacity(analysis.captures.len());
        let mut field_borrows = Vec::with_capacity(analysis.captures.len());
        let mut cap_specs = Vec::with_capacity(analysis.captures.len());
        let mut init_args = Vec::with_capacity(analysis.captures.len());
        let dummy_tok = Token::new(crate::syntax::lexer::TokenKind::Ident, span);

        for (fi, &(cap_sym, cap_ty, mode)) in analysis.captures.iter().enumerate() {
            let (raw_ty, f_borrow, init_expr) = match mode {
                CaptureMode::ByRef => {
                    if let Some(bk) = cap_ty.borrow_kind() {
                        let stored_ty = if bk == BorrowKind::Mutable {
                            TypeId::ref_of_elem(cap_ty.strip_one_ref(), BorrowKind::Shared)
                        } else {
                            cap_ty
                        };
                        (
                            stored_ty,
                            Some(BorrowKind::Shared),
                            self.table.pod.push_expr(ExprView::Var(cap_sym), span),
                        )
                    } else {
                        (
                            TypeId::ref_of_elem(cap_ty, BorrowKind::Shared),
                            Some(BorrowKind::Shared),
                            self.table.pod.push_expr(
                                ExprView::Borrow {
                                    kind: BorrowKind::Shared,
                                    target: cap_sym,
                                },
                                span,
                            ),
                        )
                    }
                }
                CaptureMode::ByMutRef => {
                    if cap_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                        (
                            cap_ty,
                            Some(BorrowKind::Mutable),
                            self.table.pod.push_expr(ExprView::Var(cap_sym), span),
                        )
                    } else {
                        (
                            TypeId::ref_of_elem(cap_ty, BorrowKind::Mutable),
                            Some(BorrowKind::Mutable),
                            self.table.pod.push_expr(
                                ExprView::Borrow {
                                    kind: BorrowKind::Mutable,
                                    target: cap_sym,
                                },
                                span,
                            ),
                        )
                    }
                }
                CaptureMode::ByMove => (
                    cap_ty,
                    cap_ty.borrow_kind(),
                    self.table.pod.push_expr(ExprView::Var(cap_sym), span),
                ),
            };
            let mut f_ty = raw_ty;
            if f_borrow.is_some() && f_ty.is_explicit_ref() {
                f_ty = f_ty.strip_one_ref();
            }
            parsed_fields.push(ParsedStructField {
                tok: dummy_tok,
                name: cap_sym,
                ty: f_ty,
                borrow: f_borrow,
                raw_ty,
            });
            field_borrows.push(f_borrow);
            init_args.push(init_expr);
            cap_specs.push(ClosureCaptureSpec {
                name: cap_sym,
                ty: raw_ty,
                mode,
                field_idx: fi as u32,
                span,
            });
        }

        let env_is_copy = analysis.captures.iter().all(|&(_, cap_ty, mode)| match mode {
            CaptureMode::ByRef => true,
            CaptureMode::ByMutRef => false,
            CaptureMode::ByMove => self.is_copy_type_syntax(cap_ty),
        });
        self.finalize_struct_def(
            sidx,
            env_sym,
            span,
            span,
            env_is_copy,
            crate::core::layout::ReprSpec::of(crate::core::layout::ReprKind::Rust),
            &parsed_fields,
            field_borrows,
        );
        let actual_copy = self
            .table
            .structs
            .get(sidx)
            .is_some_and(|sd| sd.is_copy);

        let self_sym = self.table.symbols.intern("self");
        let env_struct_ty = TypeId::struct_type(sidx as u32);
        let param_names: Vec<SymbolId> = params.iter().map(|&(n, _)| n).collect();
        let param_types: Vec<TypeId> = params.iter().map(|&(_, t)| t).collect();

        let fn_ptr_adapter_name = if analysis.captures.is_empty() {
            let adapter_name = format!("__closure_{}", closure_id);
            let adapter_sym = self.table.symbols.intern(&adapter_name);
            let (stmt_start, stmt_len) = self.table.pod.push_stmts(&body_stmts);
            self.table.functions.push(FunctionDef {
                name: adapter_sym,
                name_span: span,
                params: params.clone(),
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
            adapter_sym
        } else {
            SymbolId::NONE
        };

        let rewritten_body = if analysis.captures.is_empty() {
            body_stmts
        } else {
            let cap_map: HashMap<SymbolId, (TypeId, CaptureMode)> = analysis
                .captures
                .iter()
                .map(|&(s, t, m)| (s, (t, m)))
                .collect();
            let bound: HashSet<SymbolId> = params.iter().map(|&(s, _)| s).collect();
            rewrite_stmts_for_closure(&mut self.table, &body_stmts, self_sym, &cap_map, &bound)
        };

        let mut call_fn_name = SymbolId::NONE;
        let mut call_mut_fn_name = SymbolId::NONE;
        let call_once_fn_name = self.table.symbols.intern(&format!("{}::call_once", env_name));

        let primary_borrow = match analysis.fn_kind {
            ClosureFnKind::Fn => {
                let s = self.table.symbols.intern(&format!("{}::call", env_name));
                call_fn_name = s;
                call_mut_fn_name = self.table.symbols.intern(&format!("{}::call_mut", env_name));
                Some(BorrowKind::Shared)
            }
            ClosureFnKind::FnMut => {
                call_mut_fn_name = self.table.symbols.intern(&format!("{}::call_mut", env_name));
                Some(BorrowKind::Mutable)
            }
            ClosureFnKind::FnOnce => None,
        };

        let primary_sym = match analysis.fn_kind {
            ClosureFnKind::Fn => call_fn_name,
            ClosureFnKind::FnMut => call_mut_fn_name,
            ClosureFnKind::FnOnce => call_once_fn_name,
        };
        self.push_closure_method(
            primary_sym,
            sidx,
            env_struct_ty,
            self_sym,
            primary_borrow,
            &params,
            return_ty,
            &rewritten_body,
            span,
        );

        if analysis.fn_kind == ClosureFnKind::Fn {
            self.push_closure_forwarding_method(
                call_mut_fn_name,
                sidx,
                env_struct_ty,
                self_sym,
                Some(BorrowKind::Mutable),
                primary_sym,
                &params,
                return_ty,
                span,
            );
        }
        if analysis.fn_kind != ClosureFnKind::FnOnce {
            let forward_target = if analysis.fn_kind == ClosureFnKind::Fn {
                call_fn_name
            } else {
                call_mut_fn_name
            };
            self.push_closure_forwarding_method(
                call_once_fn_name,
                sidx,
                env_struct_ty,
                self_sym,
                None,
                forward_target,
                &params,
                return_ty,
                span,
            );
        }

        self.register_closure_trait_impls(
            env_sym,
            env_struct_ty,
            analysis.fn_kind,
            &param_types,
            return_ty,
            span,
        );

        let meta = ClosureMeta {
            closure_idx: 0,
            env_struct_idx: Some(sidx),
            env_struct_name: env_sym,
            fn_kind: analysis.fn_kind,
            is_move,
            is_copy: actual_copy,
            param_names,
            param_types,
            return_ty,
            captures: cap_specs,
            call_fn_name,
            call_mut_fn_name,
            call_once_fn_name,
            fn_ptr_adapter_name,
            span,
        };
        let (closure_idx, _) = self.table.cold.push_closure(meta);
        let primary_name_str = self.table.symbols.resolve(primary_sym).to_string();
        self.closure_env_by_struct
            .insert(sidx, (closure_idx, analysis.fn_kind, primary_name_str.clone()));

        let (list_start, list_len) = self.table.pod.push_expr_list(&init_args);
        let env_init = self.table.pod.push_expr(
            ExprView::StructInit {
                struct_name: env_sym,
                list_start,
                list_len,
            },
            span,
        );
        let closure_expr = self.table.pod.push_expr(
            ExprView::Closure {
                closure_idx,
                env_init,
                is_move,
            },
            span,
        );
        let fn_ptr_adapter = (fn_ptr_adapter_name != SymbolId::NONE)
            .then(|| self.table.symbols.resolve(fn_ptr_adapter_name).to_string());
        (
            ClosureBinding {
                fn_name: primary_name_str,
                env_struct_idx: Some(sidx),
                closure_idx,
                fn_ptr_adapter,
            },
            closure_expr,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_closure_method(
        &mut self,
        fn_sym: SymbolId,
        sidx: usize,
        env_struct_ty: TypeId,
        self_sym: SymbolId,
        receiver_borrow: Option<BorrowKind>,
        params: &[(SymbolId, TypeId)],
        return_ty: TypeId,
        body_stmts: &[(StmtView, Span)],
        span: Span,
    ) {
        let mut method_params = Vec::with_capacity(1 + params.len());
        method_params.push((self_sym, env_struct_ty));
        method_params.extend_from_slice(params);
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(body_stmts);
        let fn_idx = self.table.functions.len();
        self.table.functions.push(FunctionDef {
            name: fn_sym,
            name_span: span,
            params: method_params,
            return_ty,
            is_generic: false,
            receiver_struct: Some(sidx),
            receiver_borrow,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span,
        });
        let mut param_borrows = vec![receiver_borrow];
        param_borrows.extend(params.iter().map(|&(_, ty)| ty.borrow_kind()));
        self.table.set_fn_param_borrows(fn_idx, param_borrows);
        let self_is_mut = receiver_borrow != Some(BorrowKind::Shared);
        let mut param_muts = vec![self_is_mut];
        param_muts.extend(
            params
                .iter()
                .map(|&(_, ty)| ty.borrow_kind() == Some(BorrowKind::Mutable)),
        );
        self.table.set_fn_param_muts(fn_idx, param_muts);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_closure_forwarding_method(
        &mut self,
        fn_sym: SymbolId,
        sidx: usize,
        env_struct_ty: TypeId,
        self_sym: SymbolId,
        receiver_borrow: Option<BorrowKind>,
        target_sym: SymbolId,
        params: &[(SymbolId, TypeId)],
        return_ty: TypeId,
        span: Span,
    ) {
        let mut call_args = Vec::with_capacity(1 + params.len());
        call_args.push(self.table.pod.push_expr(ExprView::Var(self_sym), span));
        for &(p_sym, _) in params {
            call_args.push(self.table.pod.push_expr(ExprView::Var(p_sym), span));
        }
        let (list_start, arg_count) = self.table.pod.push_expr_list(&call_args);
        let call_expr = self.table.pod.push_expr(
            ExprView::Call {
                callee: target_sym,
                list_start,
                arg_count,
            },
            span,
        );
        let body = vec![(StmtView::Return(call_expr), span)];
        self.push_closure_method(
            fn_sym,
            sidx,
            env_struct_ty,
            self_sym,
            receiver_borrow,
            params,
            return_ty,
            &body,
            span,
        );
    }

    fn register_closure_trait_impls(
        &mut self,
        env_sym: SymbolId,
        env_struct_ty: TypeId,
        fn_kind: ClosureFnKind,
        param_types: &[TypeId],
        return_ty: TypeId,
        span: Span,
    ) {
        let out_sym = self.table.symbols.intern("Output");
        let mut traits: Vec<(&'static str, &'static str)> = vec![("FnOnce", "call_once")];
        if fn_kind != ClosureFnKind::FnOnce {
            traits.push(("FnMut", "call_mut"));
        }
        if fn_kind == ClosureFnKind::Fn {
            traits.push(("Fn", "call"));
        }
        for (trait_str, method_str) in traits {
            let trait_name = self.table.symbols.intern(trait_str);
            let method_sym = self.table.symbols.intern(method_str);
            let impl_idx = self.table.trait_impls.len() as u32;
            self.table.trait_impls.push(TraitImplDef {
                trait_name,
                struct_name: env_sym,
                implemented_methods: vec![method_sym],
                span,
            });
            self.table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
                impl_idx,
                trait_name,
                trait_args: param_types.to_vec(),
                target_ty: env_struct_ty,
                target_name: env_sym,
                generic_params: Vec::new(),
                where_clauses: Vec::new(),
                assoc_types: vec![AssocTypeSpec {
                    name: out_sym,
                    generic_params: Vec::new(),
                    bounds: Vec::new(),
                    where_clauses: Vec::new(),
                    default_ty: None,
                    assigned_ty: Some(return_ty),
                    span,
                }],
                is_negative: false,
                is_unsafe: false,
                span,
            }));
        }
    }
}

