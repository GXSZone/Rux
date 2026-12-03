//! `dyn Trait` parsing, unsize coercion (`DynCoerce`), `VTableMeta` synthesis,
//! and dynamic method dispatch (`DynCall`) lowering for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `parser`, and `state`.

use crate::core::cold_meta::{
    DynCallMeta, DynTraitSpec, TraitDefExt, TraitExtKey, TraitMethodSig, VTableMeta,
};
use crate::core::pod_ast::{ExprView, FnAttrFlags, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::{ParseError, PodParser};

fn strip_trait_short(name: &str) -> &str {
    name.rsplit_once("::").map(|(_, s)| s).unwrap_or(name)
}

fn sanitize_ident_part(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

impl<'a> PodParser<'a> {
    /// Parses a `dyn Trait<Args, Assoc = Ty> + Send + Sync + 'a` type into `TypeId::dyn_trait`.
    pub(in crate::syntax::ty) fn parse_dyn_trait_type(&mut self) -> TypeId {
        let dyn_tok = self.advance();
        let (bounds, lifetime_bounds) = self.parse_trait_bound_list();
        let end_pos = self.previous_tok_end(dyn_tok.span.end);
        let sp = Span::new(dyn_tok.span.start, end_pos);
        let Some(primary) = bounds.first() else {
            self.errors.push(ParseError {
                message: "Expected trait bound after `dyn`".to_string(),
                span: sp,
            });
            return TypeId::UNKNOWN;
        };
        let auto_bounds: Vec<SymbolId> = bounds.iter().skip(1).map(|b| b.trait_name).collect();
        let lifetime_bound = lifetime_bounds.first().copied();
        self.table.cold.intern_dyn_trait(DynTraitSpec {
            trait_name: primary.trait_name,
            trait_args: primary.type_args.clone(),
            assoc_bindings: primary.assoc_bindings.clone(),
            auto_bounds,
            lifetime_bound,
            span: sp,
        })
    }

    /// Returns `true` when `ty` implements `Drop` or recursively owns drop-needing fields.
    pub(in crate::syntax::ty) fn type_needs_drop(&self, ty: TypeId, depth: usize) -> bool {
        if depth >= 16 || ty.is_explicit_ref() || ty.is_raw_ptr() || ty.is_fn_ptr() {
            return false;
        }
        if ty.is_dyn_trait() || ty.is_dyn_fat_ptr() {
            return false;
        }
        if ty == TypeId::STRING {
            return true;
        }
        if let Some(tidx) = ty.tuple_idx() {
            return self.table.cold.tuple_meta(tidx).is_some_and(|m| {
                m.elem_types
                    .iter()
                    .any(|&et| self.type_needs_drop(et, depth + 1))
            });
        }
        if let Some(cidx) = ty.closure_idx() {
            return self
                .table
                .cold
                .closure_meta(cidx)
                .and_then(|m| m.env_struct_idx)
                .is_some_and(|sidx| self.struct_needs_drop(sidx, depth + 1));
        }
        match ty.classify() {
            TypeKind::Vec(_) | TypeKind::Map(_, _) => true,
            TypeKind::Array(elem, _) => self.type_needs_drop(elem, depth + 1),
            TypeKind::Struct(sidx) => self.struct_needs_drop(sidx, depth + 1),
            TypeKind::Enum(eidx) => self.table.enums.get(eidx).is_some_and(|ed| {
                ed.variants.iter().any(|v| {
                    v.payload_types
                        .iter()
                        .any(|&pt| self.type_needs_drop(pt, depth + 1))
                })
            }),
            _ => false,
        }
    }

    fn struct_needs_drop(&self, sidx: usize, depth: usize) -> bool {
        if depth >= 16 {
            return false;
        }
        if self.table.struct_has_drop(sidx) {
            return true;
        }
        let Some(sdef) = self.table.structs.get(sidx) else {
            return false;
        };
        if self.table.trait_impls.iter().any(|imp| {
            imp.struct_name == sdef.name && self.table.symbols.resolve(imp.trait_name) == "Drop"
        }) {
            return true;
        }
        sdef.fields.iter().enumerate().any(|(fi, f)| {
            self.table.struct_field_borrow(sidx, fi).is_none()
                && self.type_needs_drop(f.ty, depth + 1)
        })
    }

    fn is_agg_vtable_self_ty(&self, ty: TypeId) -> bool {
        if ty.is_explicit_ref() || ty.is_raw_ptr() || ty.is_fn_ptr() {
            return false;
        }
        if ty.is_tuple() || ty.is_closure_ty() || ty.is_atomic() {
            return true;
        }
        if matches!(ty, TypeId::STRING | TypeId::STR | TypeId::BYTES) {
            return true;
        }
        matches!(
            ty.classify(),
            TypeKind::Struct(_)
                | TypeKind::Enum(_)
                | TypeKind::Union(_)
                | TypeKind::Vec(_)
                | TypeKind::Map(_, _)
                | TypeKind::Array(_, _)
                | TypeKind::ArrayI32(_)
        )
    }

    fn resolve_dyn_trait_ext(&self, trait_name: SymbolId) -> Option<&TraitDefExt> {
        if let Some(ext) = self.table.cold.find_trait_ext(TraitExtKey::Name(trait_name)) {
            return Some(ext);
        }
        let short = strip_trait_short(self.table.symbols.resolve(trait_name));
        self.table.cold.pools().trait_exts.iter().find(|ext| {
            let candidate = self.table.symbols.resolve(ext.name);
            strip_trait_short(candidate) == short
        })
    }

    fn substitute_dyn_sig_ty(&self, ty: TypeId, spec: &DynTraitSpec) -> TypeId {
        if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
            let sub = self.substitute_dyn_sig_ty(inner, spec);
            return if sub == inner {
                ty
            } else {
                TypeId::raw_ptr_of(sub, mutable)
            };
        }
        if ty.is_explicit_ref() {
            let bk = ty.borrow_kind().unwrap_or(BorrowKind::Shared);
            let inner = ty.strip_one_ref();
            let sub = self.substitute_dyn_sig_ty(inner, spec);
            return if sub == inner {
                ty
            } else {
                TypeId::ref_of_elem(sub, bk)
            };
        }
        if ty == TypeId::GENERIC_T {
            return spec.trait_args.first().copied().unwrap_or(ty);
        }
        if let Some(proj) = self.table.cold.find_assoc_proj_by_type(ty) {
            if let Some(ab) = spec
                .assoc_bindings
                .iter()
                .find(|b| b.name == proj.assoc_name)
            {
                return ab.ty;
            }
            if let Some(resolved) = proj.resolved_ty {
                return resolved;
            }
        }
        match ty.classify() {
            TypeKind::Vec(elem) => {
                let sub = self.substitute_dyn_sig_ty(elem, spec);
                if sub == elem { ty } else { TypeId::vec_of(sub) }
            }
            TypeKind::Array(elem, len) => {
                let sub = self.substitute_dyn_sig_ty(elem, spec);
                if sub == elem {
                    ty
                } else {
                    TypeId::array_of(sub, len as u32)
                }
            }
            _ => ty,
        }
    }

    fn concrete_ty_to_prefix(&self, concrete_ty: TypeId) -> String {
        match concrete_ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                .unwrap_or_default(),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|ed| self.table.symbols.resolve(ed.name).to_string())
                .unwrap_or_default(),
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|ud| self.table.symbols.resolve(ud.name).to_string())
                .unwrap_or_default(),
            TypeKind::Vec(_) => "Vec".to_string(),
            TypeKind::Map(_, _) => "HashMap".to_string(),
            _ => self.type_id_to_rust_src(concrete_ty),
        }
    }

    fn push_synthesized_fn(
        &mut self,
        name: SymbolId,
        params: Vec<(SymbolId, TypeId)>,
        return_ty: TypeId,
        stmts: Vec<(StmtView, Span)>,
        span: Span,
    ) {
        let param_count = params.len();
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
        let fn_idx = self.table.functions.len();
        self.table.functions.push(FunctionDef {
            name,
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
        self.table.set_fn_attrs(fn_idx, FnAttrFlags::default());
        self.table.set_fn_param_borrows(fn_idx, vec![None; param_count]);
        self.table.set_fn_param_muts(fn_idx, vec![false; param_count]);
        self.table.set_fn_ret_borrow(fn_idx, None);
    }

    fn synthesize_vtable_drop_fn(&mut self, concrete_ty: TypeId, span: Span) -> Option<SymbolId> {
        if !self.type_needs_drop(concrete_ty, 0) {
            return None;
        }
        if let TypeKind::Struct(sidx) = concrete_ty.classify() {
            if self.table.struct_has_drop(sidx) {
                if let Some(sdef) = self.table.structs.get(sidx) {
                    let drop_name = format!("{}::drop", self.table.symbols.resolve(sdef.name));
                    let drop_sym = self.table.symbols.intern(&drop_name);
                    if self.table.functions.iter().any(|f| f.name == drop_sym) {
                        return Some(drop_sym);
                    }
                }
            }
        }
        let thunk_name = format!("__vtable_drop_in_place_{}", self.format_type_mangle(concrete_ty));
        let thunk_sym = self.table.symbols.intern(&thunk_name);
        if self.table.functions.iter().any(|f| f.name == thunk_sym) {
            return Some(thunk_sym);
        }

        let raw_sym = self.table.symbols.intern("raw");
        let raw_ty = TypeId::raw_ptr_of(concrete_ty, true);
        let raw_var = self.table.pod.push_expr(ExprView::Var(raw_sym), span);
        let (list_start, arg_count) = self.table.pod.push_expr_list(&[raw_var]);
        let read_callee = self.table.symbols.intern("ptr::read");
        let read_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: read_callee,
                list_start,
                arg_count,
            },
            span,
        );
        let unsafe_read = self
            .table
            .pod
            .push_expr(ExprView::UnsafeBlock(read_call), span);
        let drop_val_sym = self.table.symbols.intern("_drop_val");
        let stmts = vec![(
            StmtView::Let {
                name: drop_val_sym,
                mutable: false,
                ty: concrete_ty,
                init: unsafe_read,
            },
            span,
        )];
        self.push_synthesized_fn(thunk_sym, vec![(raw_sym, raw_ty)], TypeId::UNIT, stmts, span);
        Some(thunk_sym)
    }

    fn synthesize_scalar_vtable_method_thunk(
        &mut self,
        concrete_ty: TypeId,
        trait_name: SymbolId,
        target_fn_sym: SymbolId,
        sig: &TraitMethodSig,
        resolved_params: &[TypeId],
        resolved_ret: TypeId,
        span: Span,
    ) -> SymbolId {
        let trait_short = sanitize_ident_part(strip_trait_short(self.table.symbols.resolve(trait_name)));
        let m_str = sanitize_ident_part(self.table.symbols.resolve(sig.name));
        let thunk_name = format!(
            "__vtable_m_{}_{}_{}",
            self.format_type_mangle(concrete_ty),
            trait_short,
            m_str
        );
        let thunk_sym = self.table.symbols.intern(&thunk_name);
        if self.table.functions.iter().any(|f| f.name == thunk_sym) {
            return thunk_sym;
        }

        let is_mut = sig.receiver_borrow == Some(BorrowKind::Mutable);
        let raw_sym = self.table.symbols.intern("raw");
        let raw_ty = TypeId::raw_ptr_of(concrete_ty, is_mut);
        let mut params = Vec::with_capacity(1 + resolved_params.len());
        params.push((raw_sym, raw_ty));
        let mut arg_syms = Vec::with_capacity(resolved_params.len());
        for (idx, &pty) in resolved_params.iter().enumerate() {
            let psym = sig
                .param_names
                .get(idx)
                .copied()
                .filter(|&s| s != SymbolId::NONE)
                .unwrap_or_else(|| self.table.symbols.intern(&format!("_arg{}", idx)));
            params.push((psym, pty));
            arg_syms.push(psym);
        }

        let raw_var = self.table.pod.push_expr(ExprView::Var(raw_sym), span);
        let (r_ls, r_ac) = self.table.pod.push_expr_list(&[raw_var]);
        let read_call = self.table.pod.push_expr(
            ExprView::Call {
                callee: self.table.symbols.intern("ptr::read"),
                list_start: r_ls,
                arg_count: r_ac,
            },
            span,
        );
        let unsafe_read = self
            .table
            .pod
            .push_expr(ExprView::UnsafeBlock(read_call), span);
        let self_val_sym = self.table.symbols.intern("_self_val");
        let mut stmts = vec![(
            StmtView::Let {
                name: self_val_sym,
                mutable: is_mut,
                ty: concrete_ty,
                init: unsafe_read,
            },
            span,
        )];

        let mut call_args = Vec::with_capacity(1 + arg_syms.len());
        if is_mut {
            call_args.push(self.table.pod.push_expr(
                ExprView::Borrow {
                    kind: BorrowKind::Mutable,
                    target: self_val_sym,
                },
                span,
            ));
        } else {
            call_args.push(self.table.pod.push_expr(ExprView::Var(self_val_sym), span));
        }
        for asym in arg_syms {
            call_args.push(self.table.pod.push_expr(ExprView::Var(asym), span));
        }
        let (c_ls, c_ac) = self.table.pod.push_expr_list(&call_args);
        let call_expr = self.table.pod.push_expr(
            ExprView::Call {
                callee: target_fn_sym,
                list_start: c_ls,
                arg_count: c_ac,
            },
            span,
        );
        if is_mut {
            let raw_var_w = self.table.pod.push_expr(ExprView::Var(raw_sym), span);
            let self_val_w = self.table.pod.push_expr(ExprView::Var(self_val_sym), span);
            let (w_ls, w_ac) = self.table.pod.push_expr_list(&[raw_var_w, self_val_w]);
            let write_call = self.table.pod.push_expr(
                ExprView::Call {
                    callee: self.table.symbols.intern("ptr::write"),
                    list_start: w_ls,
                    arg_count: w_ac,
                },
                span,
            );
            let unsafe_write = self
                .table
                .pod
                .push_expr(ExprView::UnsafeBlock(write_call), span);
            if resolved_ret == TypeId::UNIT {
                stmts.push((StmtView::Expr(call_expr), span));
                stmts.push((StmtView::Expr(unsafe_write), span));
            } else {
                let ret_sym = self.table.symbols.intern("_ret_val");
                stmts.push((
                    StmtView::Let {
                        name: ret_sym,
                        mutable: false,
                        ty: resolved_ret,
                        init: call_expr,
                    },
                    span,
                ));
                stmts.push((StmtView::Expr(unsafe_write), span));
                let ret_var = self.table.pod.push_expr(ExprView::Var(ret_sym), span);
                stmts.push((StmtView::Return(ret_var), span));
            }
        } else if resolved_ret == TypeId::UNIT {
            stmts.push((StmtView::Expr(call_expr), span));
        } else {
            stmts.push((StmtView::Return(call_expr), span));
        }
        self.push_synthesized_fn(thunk_sym, params, resolved_ret, stmts, span);
        thunk_sym
    }

    fn ensure_vtable_for_concrete_and_dyn(
        &mut self,
        concrete_ty: TypeId,
        dyn_ty: TypeId,
        sp: Span,
    ) -> u32 {
        let Some(dyn_spec_idx) = dyn_ty.dyn_trait_idx() else {
            return 0;
        };
        let Some(spec) = self
            .table
            .cold
            .pools()
            .dyn_traits
            .get(dyn_spec_idx as usize)
            .cloned()
        else {
            return 0;
        };

        if let Some(existing_idx) = self
            .table
            .cold
            .pools()
            .vtable_specs
            .iter()
            .position(|vt| {
                vt.concrete_ty == concrete_ty
                    && vt.dyn_ty == dyn_ty
                    && vt.trait_name == spec.trait_name
            })
        {
            return existing_idx as u32;
        }

        let trait_short =
            strip_trait_short(self.table.symbols.resolve(spec.trait_name)).to_string();
        let target_prefix = self
            .trait_impl_candidates
            .iter()
            .find(|c| {
                c.target_ty == concrete_ty && strip_trait_short(&c.trait_name) == trait_short
            })
            .map(|c| c.target_prefix.clone())
            .unwrap_or_else(|| self.concrete_ty_to_prefix(concrete_ty));

        let trait_methods: Vec<TraitMethodSig> = self
            .resolve_dyn_trait_ext(spec.trait_name)
            .map(|ext| ext.methods.clone())
            .unwrap_or_default();

        let use_direct_agg = self.is_agg_vtable_self_ty(concrete_ty);
        let mut method_fn_names = Vec::with_capacity(trait_methods.len());
        for m_sig in &trait_methods {
            let mname = self.table.symbols.resolve(m_sig.name).to_string();
            let _ = self.ensure_trait_default_method_monomorphized(&target_prefix, &mname);
            let full_name = format!("{}::{}", target_prefix, mname);
            let full_sym = self.table.symbols.intern(&full_name);
            let fn_exists = self.table.functions.iter().any(|f| f.name == full_sym);
            if fn_exists {
                if use_direct_agg {
                    method_fn_names.push(full_sym);
                } else {
                    let resolved_params: Vec<TypeId> = m_sig
                        .param_types
                        .iter()
                        .map(|&pt| self.substitute_dyn_sig_ty(pt, &spec))
                        .collect();
                    let resolved_ret = self.substitute_dyn_sig_ty(m_sig.return_ty, &spec);
                    let thunk_sym = self.synthesize_scalar_vtable_method_thunk(
                        concrete_ty,
                        spec.trait_name,
                        full_sym,
                        m_sig,
                        &resolved_params,
                        resolved_ret,
                        sp,
                    );
                    method_fn_names.push(thunk_sym);
                }
            }
        }

        let (concrete_size, concrete_align) = self.resolve_field_size_align(concrete_ty, None);
        let drop_fn_name = self.synthesize_vtable_drop_fn(concrete_ty, sp);
        let symbol_name = format!(
            "__vtable_{}_{}_{}",
            self.format_type_mangle(concrete_ty),
            sanitize_ident_part(&trait_short),
            dyn_spec_idx
        );
        self.table.cold.intern_vtable_spec(VTableMeta {
            symbol_name,
            concrete_ty,
            dyn_ty,
            trait_name: spec.trait_name,
            drop_fn_name,
            method_fn_names,
            concrete_size,
            concrete_align: concrete_align.max(1),
            span: sp,
        })
    }

    /// Coerces an expression (or composite literal elements) when an expected type requires
    /// concrete-to-`dyn Trait` unsizing.
    pub(in crate::syntax) fn coerce_expr_for_expected_ty(
        &mut self,
        expr: ExprId,
        expected_ty: TypeId,
        sp: Span,
    ) -> ExprId {
        if expr == ExprId::NONE || expected_ty == TypeId::UNKNOWN {
            return expr;
        }
        if expected_ty.is_dyn_fat_ptr() {
            return self.coerce_expr_to_dyn(expr, expected_ty, sp);
        }
        if let TypeKind::Array(elem_ty, _) = expected_ty.classify() {
            if elem_ty.is_dyn_fat_ptr() {
                if let Some((
                    ExprView::ArrayLit {
                        list_start,
                        list_len,
                    },
                    node_sp,
                )) = self.table.pod.expr_node(expr)
                {
                    let elems = self.table.pod.expr_list(list_start, list_len).to_vec();
                    let mut changed = false;
                    let mut new_elems = Vec::with_capacity(elems.len());
                    for e in elems {
                        let c = self.coerce_expr_to_dyn(e, elem_ty, self.span_of(e));
                        if c != e {
                            changed = true;
                        }
                        new_elems.push(c);
                    }
                    if changed {
                        let (ns, nl) = self.table.pod.push_expr_list(&new_elems);
                        return self.table.pod.push_expr(
                            ExprView::ArrayLit {
                                list_start: ns,
                                list_len: nl,
                            },
                            node_sp,
                        );
                    }
                }
            }
        }
        if let Some(tidx) = expected_ty.tuple_idx() {
            if let Some(elem_types) = self
                .table
                .cold
                .tuple_meta(tidx)
                .map(|m| m.elem_types.clone())
            {
                if elem_types.iter().any(|t| t.is_dyn_fat_ptr()) {
                    if let Some((
                        ExprView::TupleLit {
                            list_start,
                            list_len,
                        },
                        node_sp,
                    )) = self.table.pod.expr_node(expr)
                    {
                        let elems = self.table.pod.expr_list(list_start, list_len).to_vec();
                        let mut changed = false;
                        let mut new_elems = Vec::with_capacity(elems.len());
                        for (i, e) in elems.into_iter().enumerate() {
                            let c = if let Some(&et) = elem_types.get(i) {
                                self.coerce_expr_for_expected_ty(e, et, self.span_of(e))
                            } else {
                                e
                            };
                            if c != e {
                                changed = true;
                            }
                            new_elems.push(c);
                        }
                        if changed {
                            let (ns, nl) = self.table.pod.push_expr_list(&new_elems);
                            return self.table.pod.push_expr(
                                ExprView::TupleLit {
                                    list_start: ns,
                                    list_len: nl,
                                },
                                node_sp,
                            );
                        }
                    }
                }
            }
        }
        expr
    }

    /// Coerces an expression to a target `dyn Trait` fat-pointer type when applicable,
    /// recursively handling `if`, block, and `unsafe` control-flow wrappers.
    pub(in crate::syntax) fn coerce_expr_to_dyn(
        &mut self,
        expr: ExprId,
        target_ty: TypeId,
        sp: Span,
    ) -> ExprId {
        if expr == ExprId::NONE || !target_ty.is_dyn_fat_ptr() {
            return expr;
        }
        let (target_dyn_ty, target_is_mut) = if target_ty.is_explicit_ref() {
            (
                target_ty.strip_one_ref(),
                target_ty.borrow_kind() == Some(BorrowKind::Mutable),
            )
        } else if let Some((inner, mutable)) = target_ty.strip_one_raw_ptr() {
            (inner, mutable)
        } else {
            return expr;
        };

        if let Some((view, node_sp)) = self.table.pod.expr_node(expr) {
            match view {
                ExprView::If {
                    cond,
                    then_expr,
                    else_expr,
                    has_else,
                } => {
                    let new_then =
                        self.coerce_expr_to_dyn(then_expr, target_ty, self.span_of(then_expr));
                    let new_else = if has_else && else_expr != ExprId::NONE {
                        self.coerce_expr_to_dyn(else_expr, target_ty, self.span_of(else_expr))
                    } else {
                        else_expr
                    };
                    if new_then != then_expr || new_else != else_expr {
                        return self.table.pod.push_expr(
                            ExprView::If {
                                cond,
                                then_expr: new_then,
                                else_expr: new_else,
                                has_else,
                            },
                            node_sp,
                        );
                    }
                    return expr;
                }
                ExprView::Block {
                    stmt_start,
                    stmt_len,
                    tail,
                } if tail != ExprId::NONE => {
                    let new_tail = self.coerce_expr_to_dyn(tail, target_ty, self.span_of(tail));
                    if new_tail != tail {
                        return self.table.pod.push_expr(
                            ExprView::Block {
                                stmt_start,
                                stmt_len,
                                tail: new_tail,
                            },
                            node_sp,
                        );
                    }
                    return expr;
                }
                ExprView::UnsafeBlock(inner) => {
                    let new_inner =
                        self.coerce_expr_to_dyn(inner, target_ty, self.span_of(inner));
                    if new_inner != inner {
                        return self
                            .table
                            .pod
                            .push_expr(ExprView::UnsafeBlock(new_inner), node_sp);
                    }
                    return expr;
                }
                _ => {}
            }
        }

        let src_ty = self
            .resolve_elem_expr_type_preserving_borrow(expr)
            .or_else(|| self.resolve_expr_type(expr));

        if let Some(st) = src_ty {
            if st.is_dyn_fat_ptr() {
                let (src_dyn_ty, src_is_mut, src_is_raw) = if st.is_explicit_ref() {
                    (
                        st.strip_one_ref(),
                        st.borrow_kind() == Some(BorrowKind::Mutable),
                        false,
                    )
                } else {
                    let (inner, m) = st.strip_one_raw_ptr().unwrap_or((st, false));
                    (inner, m, true)
                };
                let target_is_raw = target_ty.is_raw_ptr();
                let mut_ok = !target_is_mut || src_is_mut;
                let kind_ok = !src_is_raw || target_is_raw;
                let dyn_compatible = if src_dyn_ty == target_dyn_ty {
                    true
                } else if let (Some(si), Some(ti)) =
                    (src_dyn_ty.dyn_trait_idx(), target_dyn_ty.dyn_trait_idx())
                {
                    let pool = &self.table.cold.pools().dyn_traits;
                    match (pool.get(si as usize), pool.get(ti as usize)) {
                        (Some(ss), Some(ts)) => {
                            ss.trait_name == ts.trait_name
                                && ss.trait_args == ts.trait_args
                                && ss.assoc_bindings.len() == ts.assoc_bindings.len()
                                && ss
                                    .assoc_bindings
                                    .iter()
                                    .zip(ts.assoc_bindings.iter())
                                    .all(|(a, b)| a.name == b.name && a.ty == b.ty)
                                && ts.auto_bounds.iter().all(|ab| ss.auto_bounds.contains(ab))
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if dyn_compatible && mut_ok && kind_ok {
                    return expr;
                }
            }
        }

        let concrete_ty = match src_ty {
            Some(st) if st.is_raw_ptr() => {
                st.strip_one_raw_ptr().map(|(inner, _)| inner).unwrap_or(st)
            }
            Some(st) if st.is_explicit_ref() => st.strip_one_ref(),
            Some(st)
                if matches!(
                    self.table.pod.expr_node(expr).map(|(v, _)| v),
                    Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. })
                ) =>
            {
                st.strip_ref()
            }
            Some(st) => st,
            None => TypeId::UNKNOWN,
        };

        let vtable_spec_idx =
            self.ensure_vtable_for_concrete_and_dyn(concrete_ty, target_dyn_ty, sp);
        self.table.pod.push_expr(
            ExprView::DynCoerce {
                expr,
                vtable_spec_idx,
                is_mut: target_is_mut,
            },
            sp,
        )
    }

    /// Resolves expected explicit argument types when calling `mname` on a `dyn Trait` fat pointer.
    pub(in crate::syntax) fn dyn_call_expected_params(
        &self,
        recv_ty: TypeId,
        mname: &str,
    ) -> Option<Vec<TypeId>> {
        let dyn_ty = if recv_ty.is_explicit_ref() {
            recv_ty.strip_one_ref()
        } else if let Some((inner, _)) = recv_ty.strip_one_raw_ptr() {
            inner
        } else {
            return None;
        };
        let dyn_spec_idx = dyn_ty.dyn_trait_idx()?;
        let spec = self.table.cold.pools().dyn_traits.get(dyn_spec_idx as usize)?;
        let trait_ext = self.resolve_dyn_trait_ext(spec.trait_name)?;
        let m_sig = trait_ext
            .methods
            .iter()
            .find(|m| self.table.symbols.resolve(m.name) == mname)?;
        Some(
            m_sig
                .param_types
                .iter()
                .map(|&pt| self.substitute_dyn_sig_ty(pt, spec))
                .collect(),
        )
    }

    /// Lowers a method call on `&dyn Trait` / `&mut dyn Trait` (or raw dyn pointer) into `ExprView::DynCall`.
    pub(in crate::syntax) fn lower_dyn_method_call(
        &mut self,
        receiver: ExprId,
        recv_ty: TypeId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> ExprId {
        let dyn_ty = if recv_ty.is_explicit_ref() {
            recv_ty.strip_one_ref()
        } else {
            recv_ty.strip_one_raw_ptr().map(|(i, _)| i).unwrap_or(recv_ty)
        };
        let m_sym = self.table.symbols.intern(mname);
        let (trait_name, method_slot, receiver_borrow, param_types, return_ty) = if let Some(spec) =
            dyn_ty
                .dyn_trait_idx()
                .and_then(|idx| self.table.cold.pools().dyn_traits.get(idx as usize))
                .cloned()
        {
            if let Some(trait_ext) = self.resolve_dyn_trait_ext(spec.trait_name) {
                if let Some((slot, m_sig)) = trait_ext
                    .methods
                    .iter()
                    .enumerate()
                    .find(|(_, m)| self.table.symbols.resolve(m.name) == mname)
                {
                    let params = m_sig
                        .param_types
                        .iter()
                        .map(|&pt| self.substitute_dyn_sig_ty(pt, &spec))
                        .collect();
                    let ret = self.substitute_dyn_sig_ty(m_sig.return_ty, &spec);
                    (
                        spec.trait_name,
                        slot as u16,
                        m_sig.receiver_borrow.unwrap_or(BorrowKind::Shared),
                        params,
                        ret,
                    )
                } else {
                    (
                        spec.trait_name,
                        u16::MAX,
                        BorrowKind::Shared,
                        Vec::new(),
                        TypeId::UNKNOWN,
                    )
                }
            } else {
                (
                    spec.trait_name,
                    u16::MAX,
                    BorrowKind::Shared,
                    Vec::new(),
                    TypeId::UNKNOWN,
                )
            }
        } else {
            (
                SymbolId::NONE,
                u16::MAX,
                BorrowKind::Shared,
                Vec::new(),
                TypeId::UNKNOWN,
            )
        };

        let dyn_call_idx = self.table.cold.push_dyn_call(DynCallMeta {
            dyn_ty,
            trait_name,
            method_name: m_sym,
            method_slot,
            receiver_borrow,
            param_types,
            return_ty,
            span: sp,
        });
        let (list_start, arg_count) = self.table.pod.push_expr_list(args);
        self.table.pod.push_expr(
            ExprView::DynCall {
                dyn_call_idx,
                receiver,
                list_start,
                arg_count,
            },
            sp,
        )
    }
}
