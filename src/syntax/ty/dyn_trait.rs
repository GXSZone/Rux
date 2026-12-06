//! `dyn Trait` parsing, unsize coercion (`DynCoerce`), `VTableMeta` synthesis,
//! and dynamic method dispatch (`DynCall`) lowering for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `parser`, and `state`.

use crate::core::cold_meta::{
    DynTraitSpec, TraitDefExt, TraitExtKey, TraitMethodSig, VTableMeta,
};
use crate::core::pod_ast::{ExprView, FnAttrFlags, FunctionDef, StmtView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::{ParseError, PodParser};

pub(super) fn strip_trait_short(name: &str) -> &str {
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

    pub(super) fn resolve_dyn_trait_ext(&self, trait_name: SymbolId) -> Option<&TraitDefExt> {
        if let Some(ext) = self.table.cold.find_trait_ext(TraitExtKey::Name(trait_name)) {
            return Some(ext);
        }
        let short = strip_trait_short(self.table.symbols.resolve(trait_name));
        self.table.cold.pools().trait_exts.iter().find(|ext| {
            let candidate = self.table.symbols.resolve(ext.name);
            strip_trait_short(candidate) == short
        })
    }

    pub(super) fn substitute_dyn_sig_ty(&self, ty: TypeId, spec: &DynTraitSpec) -> TypeId {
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
                    if let Some(ext_link) = self
                        .table
                        .cold
                        .pools()
                        .ext
                        .view()
                        .extern_fns
                        .iter()
                        .find(|ef| ef.local_name == drop_sym)
                        .map(|ef| ef.link_name.clone())
                    {
                        return Some(self.table.symbols.intern(&ext_link));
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

        let use_direct_agg = self.is_agg_vtable_self_ty(concrete_ty);
        let mut method_fn_names = Vec::new();
        let closure_idx_opt = concrete_ty.closure_idx().or_else(|| {
            if let TypeKind::Struct(sidx) = concrete_ty.classify() {
                self.closure_env_by_struct.get(&sidx).map(|&(cidx, _, _)| cidx)
            } else {
                None
            }
        });
        if let Some(cidx) = closure_idx_opt {
            if matches!(trait_short.as_str(), "Fn" | "FnMut" | "FnOnce") {
                if let Some(cm) = self.table.cold.closure_meta(cidx) {
                    let target_fn = match trait_short.as_str() {
                        "Fn" => cm.call_fn_name,
                        "FnMut" => cm.call_mut_fn_name,
                        _ => cm.call_once_fn_name,
                    };
                    if target_fn != SymbolId::NONE {
                        method_fn_names.push(target_fn);
                    }
                }
            }
        }
        if method_fn_names.is_empty() {
            let trait_methods: Vec<TraitMethodSig> = self
                .resolve_dyn_trait_ext(spec.trait_name)
                .map(|ext| ext.methods.clone())
                .unwrap_or_default();

            method_fn_names.reserve(trait_methods.len());
            for m_sig in &trait_methods {
                let mname = self.table.symbols.resolve(m_sig.name).to_string();
                let _ = self.ensure_trait_default_method_monomorphized(&target_prefix, &mname);
                let full_name = format!("{}::{}", target_prefix, mname);
                let full_sym = self.table.symbols.intern(&full_name);
                let fn_exists_local = self.table.functions.iter().any(|f| f.name == full_sym);
                let ext_link_name = if fn_exists_local {
                    None
                } else {
                    self.table
                        .cold
                        .pools()
                        .ext
                        .view()
                        .extern_fns
                        .iter()
                        .find(|ef| ef.local_name == full_sym)
                        .map(|ef| ef.link_name.clone())
                };
                if fn_exists_local || ext_link_name.is_some() {
                    if use_direct_agg {
                        let target_sym = match ext_link_name {
                            Some(link) => self.table.symbols.intern(&link),
                            None => full_sym,
                        };
                        method_fn_names.push(target_sym);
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

    pub(super) fn unwrap_box_dyn_trait_syntax(&self, ty: TypeId) -> Option<TypeId> {
        let TypeKind::Struct(sidx) = ty.strip_ref().classify() else {
            return None;
        };
        let sd = self.table.structs.get(sidx)?;
        let sn = self.table.symbols.resolve(sd.name);
        let short = sn.rsplit("::").next().unwrap_or(sn);
        if !(short == "Box" || short.starts_with("Box__") || short.starts_with("Box<")) {
            return None;
        }
        sd.fields
            .first()
            .and_then(|f| f.ty.strip_one_raw_ptr())
            .map(|(pt, _)| pt)
            .filter(|pt| pt.is_dyn_trait())
    }

    fn unwrap_box_concrete_syntax(&self, ty: TypeId) -> Option<TypeId> {
        let TypeKind::Struct(sidx) = ty.strip_ref().classify() else {
            return None;
        };
        let sd = self.table.structs.get(sidx)?;
        let sn = self.table.symbols.resolve(sd.name);
        let short = sn.rsplit("::").next().unwrap_or(sn);
        if !(short == "Box" || short.starts_with("Box__") || short.starts_with("Box<")) {
            return None;
        }
        sd.fields
            .first()
            .and_then(|f| f.ty.strip_one_raw_ptr())
            .map(|(pt, _)| pt)
            .filter(|pt| !pt.is_dyn_trait())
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
        if let Some(resolved_default) = self.try_resolve_default_call_for_ty(expr, expected_ty, sp) {
            return resolved_default;
        }
        let expected_vec_elem = match expected_ty.strip_ref().classify() {
            TypeKind::Vec(e) if e != TypeId::UNKNOWN && e != TypeId::I32 => Some(e),
            _ if expected_ty.strip_ref() == TypeId::BYTES => Some(TypeId::U8),
            _ => expected_ty
                .strip_ref()
                .slice_elem_ty()
                .filter(|&e| e != TypeId::UNKNOWN && e != TypeId::I32),
        };
        if let Some(elem_ty) = expected_vec_elem {
            let mut targets = Vec::new();
            self.collect_expr_untyped_vec_roots(expr, &mut targets, 0);
            if !targets.is_empty() {
                self.backpatch_untyped_vec_vars(
                    &targets,
                    elem_ty,
                    PodParser::resolve_expr_type,
                    PodParser::resolve_elem_expr_type_preserving_borrow,
                );
            }
        }
        if expected_ty == TypeId::USIZE {
            let is_len_call = match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                Some(ExprView::SliceLen(_)) => true,
                Some(ExprView::Call { callee, .. }) => matches!(
                    self.table.symbols.resolve(callee),
                    "Vec::len" | "String::len" | "HashMap::len"
                ),
                _ => false,
            };
            if is_len_call {
                return self.table.pod.push_expr(
                    ExprView::Cast {
                        expr,
                        ty: TypeId::USIZE,
                    },
                    sp,
                );
            }
        }
        if expected_ty.is_dyn_fat_ptr() || self.unwrap_box_dyn_trait_syntax(expected_ty).is_some() {
            return self.coerce_expr_to_dyn(expr, expected_ty, sp);
        }
        if expected_ty.strip_ref() == TypeId::STR {
            if let Some(act_ty) = self.resolve_expr_type(expr) {
                if let TypeKind::Struct(sidx) = act_ty.strip_ref().classify() {
                    if let Some(sname) = self
                        .table
                        .structs
                        .get(sidx)
                        .map(|s| self.table.symbols.resolve(s.name).to_string())
                    {
                        let short = sname.rsplit("::").next().unwrap_or(&sname);
                        if matches!(short, "Path" | "PathBuf") {
                            return self.push_recv_call(
                                &format!("{}::as_str", sname),
                                expr,
                                &[],
                                sp,
                            );
                        }
                    }
                }
            }
        }
        if let TypeKind::Vec(elem_ty) = expected_ty.strip_ref().classify() {
            if let Some((ExprView::ArrayLit { list_start, list_len }, node_sp)) =
                self.table.pod.expr_node(expr)
            {
                let elems = self.table.pod.expr_list(list_start, list_len).to_vec();
                let tmp_sym = self.fresh_synth_sym("slice_vec");
                self.vec_vars.insert(tmp_sym, elem_ty);
                let new_callee = self.table.symbols.intern("Vec::new");
                let init_call = self.table.pod.push_expr(
                    ExprView::Call {
                        callee: new_callee,
                        list_start: 0,
                        arg_count: 0,
                    },
                    node_sp,
                );
                self.pending_stmts.push((
                    crate::core::pod_ast::StmtView::Let {
                        name: tmp_sym,
                        mutable: true,
                        ty: TypeId::vec_of(elem_ty),
                        init: init_call,
                    },
                    node_sp,
                ));
                for el in elems {
                    let eff_el = self.coerce_expr_for_expected_ty(el, elem_ty, self.span_of(el));
                    self.pending_stmts.push(crate::syntax::sugar::emit_vec_push_stmt(
                        &mut self.table,
                        tmp_sym,
                        eff_el,
                        node_sp,
                    ));
                }
                if let Some(bk) = expected_ty.borrow_kind() {
                    return self
                        .table
                        .pod
                        .push_expr(ExprView::Borrow { kind: bk, target: tmp_sym }, sp);
                }
                return self.table.pod.push_expr(ExprView::Var(tmp_sym), sp);
            }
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
                if elem_types
                    .iter()
                    .any(|t| t.is_dyn_fat_ptr() || t.is_integer() || *t == TypeId::F32)
                {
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
                            let new_tup = self.table.pod.push_expr(
                                ExprView::TupleLit {
                                    list_start: ns,
                                    list_len: nl,
                                },
                                node_sp,
                            );
                            self.tuple_lit_types.insert(new_tup, expected_ty);
                            return new_tup;
                        }
                    }
                }
            }
        }
        if expected_ty.is_integer() && expected_ty != TypeId::I32 {
            if let Some((ExprView::IntLit(v), node_sp)) = self.table.pod.expr_node(expr) {
                if Self::is_64bit_int_ty(expected_ty) {
                    return self.push_int64_expr(v as i64 as u64, expected_ty, node_sp);
                }
                return self.table.pod.push_expr(ExprView::Cast { expr, ty: expected_ty }, node_sp);
            }
        }
        if let Some((ExprView::Match { scrutinee, arm_start, arm_count }, node_sp)) =
            self.table.pod.expr_node(expr)
        {
            let mut arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
            let mut changed = false;
            for arm in &mut arms {
                let nb = self.coerce_expr_for_expected_ty(arm.body, expected_ty, arm.span);
                if nb != arm.body {
                    arm.body = nb;
                    changed = true;
                }
            }
            if changed {
                let m_masks = self.table.pod.match_arm_mut_masks(arm_start, arm_count).to_vec();
                let r_masks = self.table.pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
                let (ns, nc) = self.table.pod.push_match_arms_with_muts_and_refs(&arms, &m_masks, &r_masks);
                return self.table.pod.push_expr(ExprView::Match { scrutinee, arm_start: ns, arm_count: nc }, node_sp);
            }
        }
        if let TypeKind::Struct(sidx) = expected_ty.strip_ref().classify() {
            let sname = self.table.symbols.resolve(self.table.structs[sidx].name);
            if sname.rsplit("::").next().unwrap_or(sname).starts_with("HashSet__") {
                if let Some((ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }, _)) =
                    self.table.pod.expr_node(expr)
                {
                    if self.untyped_set_vars.remove(&sym) {
                        self.local_structs.insert(sym, sidx);
                    }
                }
            }
        }
        if let TypeKind::Enum(eidx) = expected_ty.strip_ref().classify() {
            let ename = self.table.symbols.resolve(self.table.enums[eidx].name);
            if ename.starts_with("__Option_")
                || ename.starts_with("__Result_")
                || ename.starts_with("__Poll_")
            {
                if let Some((ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }, _)) =
                    self.table.pod.expr_node(expr)
                {
                    if self.inferred_let_vars.contains(&sym)
                        && self.local_enums.get(&sym).is_some_and(|&ce| {
                            matches!(
                                self.table.symbols.resolve(self.table.enums[ce].name),
                                "Option" | "Result" | "Poll"
                            )
                        })
                    {
                        self.local_enums.insert(sym, eidx);
                        self.scalar_var_types.insert(sym, TypeId::enum_type(eidx as u32));
                    }
                }
            }
        }
        expr
    }

    pub(in crate::syntax) fn coerce_args_for_expected_params(
        &mut self,
        args: &mut [ExprId],
        expected_params: &[TypeId],
    ) {
        for (arg, &exp_ty) in args.iter_mut().zip(expected_params.iter()) {
            if exp_ty != TypeId::UNKNOWN {
                *arg = self.coerce_expr_for_expected_ty(*arg, exp_ty, self.span_of(*arg));
            }
        }
    }

    /// Coerces an expression to a target `dyn Trait` fat-pointer type when applicable,
    /// recursively handling `if`, block, and `unsafe` control-flow wrappers.
    pub(in crate::syntax) fn coerce_expr_to_dyn(
        &mut self,
        expr: ExprId,
        target_ty: TypeId,
        sp: Span,
    ) -> ExprId {
        if expr == ExprId::NONE
            || (!target_ty.is_dyn_fat_ptr()
                && self.unwrap_box_dyn_trait_syntax(target_ty).is_none())
        {
            return expr;
        }
        let (target_dyn_ty, target_is_mut) = if let Some(dyn_inner) =
            self.unwrap_box_dyn_trait_syntax(target_ty)
        {
            (dyn_inner, true)
        } else if target_ty.is_explicit_ref() {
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
            Some(st) if self.unwrap_box_concrete_syntax(st).is_some() => {
                self.unwrap_box_concrete_syntax(st).unwrap_or(st)
            }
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
}
