//! Builtin method call lowering, `let` binding type registration, and indexing
//! desugaring for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `sugar`,
//! `state`, and `expr_infer` (never referencing `types`, `expr`, `stmt`, or `items`).

mod expr_infer;

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, lower_adt_method_sugar};

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn infer_arm_binding_types(
        &self,
        scrutinee: ExprId,
        enum_name: SymbolId,
        variant_name: SymbolId,
        binding_count: usize,
    ) -> Vec<(TypeId, bool)> {
        if binding_count == 0 {
            return Vec::new();
        }
        let is_borrowed = self.expr_is_borrowed_scrutinee(scrutinee);
        let edef_opt = self
            .resolve_expr_type(scrutinee)
            .and_then(|t| match t.classify() {
                TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                _ => None,
            })
            .or_else(|| self.lookup_enum(enum_name).map(|(_, d)| d));

        if let Some(edef) = edef_opt {
            let ename = self.table.symbols.resolve(edef.name);
            let is_generic_adt = ename == "Option" || ename == "Result";
            if is_generic_adt {
                if let Some((dyn_ty, dyn_bor)) = self.infer_pattern_payload_info(scrutinee) {
                    if dyn_ty != TypeId::I32 || dyn_bor {
                        let mut out = Vec::with_capacity(binding_count);
                        for bi in 0..binding_count {
                            if bi == 0 {
                                out.push((dyn_ty, dyn_bor || is_borrowed));
                            } else {
                                out.push((TypeId::I32, is_borrowed));
                            }
                        }
                        return out;
                    }
                }
            }
            if let Some(vdef) = edef.variants.iter().find(|v| v.name == variant_name) {
                return (0..binding_count)
                    .map(|bi| {
                        let pty = vdef
                            .payload_types
                            .get(bi)
                            .copied()
                            .filter(|&t| t != TypeId::UNKNOWN)
                            .unwrap_or(TypeId::I32);
                        (pty, is_borrowed)
                    })
                    .collect();
            }
        }

        if let Some((pty, bor)) = self.infer_pattern_payload_info(scrutinee) {
            return (0..binding_count)
                .map(|bi| {
                    if bi == 0 {
                        (pty, bor || is_borrowed)
                    } else {
                        (TypeId::I32, is_borrowed)
                    }
                })
                .collect();
        }
        Vec::new()
    }

    pub(in crate::syntax) fn is_map_expr(&self, expr: ExprId) -> bool {
        matches!(
            self.resolve_expr_type(expr).map(|t| t.classify()),
            Some(TypeKind::Map(_, _))
        )
    }

    pub(in crate::syntax) fn is_vec_expr(&self, expr: ExprId) -> bool {
        matches!(
            self.resolve_expr_type(expr).map(|t| t.classify()),
            Some(TypeKind::Vec(_))
        )
    }

    pub(in crate::syntax) fn is_array_expr(&self, expr: ExprId) -> Option<(TypeId, u32)> {
        match self.resolve_expr_type(expr).map(|t| t.classify()) {
            Some(TypeKind::ArrayI32(n)) => Some((TypeId::I32, n as u32)),
            Some(TypeKind::Array(elem, n)) => Some((elem, n as u32)),
            _ => None,
        }
    }

    pub(in crate::syntax) fn is_result_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) if self.result_vars.contains(&sym) => true,
            Some(ExprView::EnumInit { enum_name, .. }) => {
                let en = self.table.symbols.resolve(enum_name);
                en == "Result" || en.starts_with("__Result_")
            }
            Some(ExprView::Call { callee, .. })
                if matches!(
                    self.table.symbols.resolve(callee),
                    "__rux_str_parse_i32" | "__rux_fs_read_to_string" | "__rux_fs_read"
                ) =>
            {
                true
            }
            _ => matches!(
                self.resolve_expr_type(expr).map(|t| t.classify()),
                Some(TypeKind::Enum(eidx))
                    if self
                        .table
                        .enums
                        .get(eidx)
                        .map(|e| {
                            let en = self.table.symbols.resolve(e.name);
                            en == "Result" || en.starts_with("__Result_")
                        })
                        .unwrap_or(false)
            ),
        }
    }

    pub(in crate::syntax) fn is_slice_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_) | ExprView::SubSlice { .. }) => {
                true
            }
            Some(ExprView::Call { callee, .. })
                if matches!(
                    self.table.symbols.resolve(callee),
                    "String::as_str" | "String::as_bytes"
                ) =>
            {
                true
            }
            Some(ExprView::Call {
                callee,
                list_start,
                arg_count,
            }) if self.table.symbols.resolve(callee) == "__rux_str_trim" => {
                if arg_count >= 1 {
                    let arg0 = self.table.pod.expr_list(list_start, arg_count)[0];
                    !self.is_string_expr(arg0)
                } else {
                    true
                }
            }
            _ => matches!(
                self.resolve_expr_type(expr).map(|t| t.strip_ref()),
                Some(TypeId::BYTES | TypeId::STR)
            ),
        }
    }

    pub(in crate::syntax) fn push_recv_call(
        &mut self,
        callee: &str,
        recv: ExprId,
        args: &[ExprId],
        sp: Span,
    ) -> ExprId {
        let callee_sym = self.table.symbols.intern(callee);
        let mut full = Vec::with_capacity(1 + args.len());
        full.push(recv);
        full.extend_from_slice(args);
        let (list_start, arg_count) = self.table.pod.push_expr_list(&full);
        self.table.pod.push_expr(
            ExprView::Call {
                callee: callee_sym,
                list_start,
                arg_count,
            },
            sp,
        )
    }

    pub(in crate::syntax) fn fold_compound_rhs(
        &mut self,
        op_kind: TokenKind,
        lhs_view: ExprView,
        lhs_span: Span,
        rhs: ExprId,
    ) -> ExprId {
        let bop = match op_kind {
            TokenKind::PlusEq => BinaryOp::Add,
            TokenKind::MinusEq => BinaryOp::Sub,
            TokenKind::StarEq => BinaryOp::Mul,
            _ => return rhs,
        };
        let lhs_id = self.table.pod.push_expr(lhs_view, lhs_span);
        let sp = Span::new(lhs_span.start, self.span_of(rhs).end);
        self.table.pod.push_expr(
            ExprView::Binary { op: bop, lhs: lhs_id, rhs },
            sp,
        )
    }

    pub(in crate::syntax) fn resolve_unqualified_call_name(&self, raw: &str) -> String {
        if let Some(aliased) = self.use_aliases.get(raw) {
            return aliased.clone();
        }
        if let Some(mod_fn) = self.mod_local_fns.get(raw) {
            return mod_fn.clone();
        }
        raw.to_string()
    }

    fn eq_zero_expr(&mut self, lhs: ExprId, sp: Span) -> ExprId {
        let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        self.table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Eq, lhs, rhs: z },
            sp,
        )
    }

    pub(in crate::syntax) fn try_lower_builtin_method_call(
        &mut self,
        expr: ExprId,
        mname: &str,
        method_targs: &[String],
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if (self.is_string_expr(expr) || self.is_slice_expr(expr))
            && (mname == "trim"
                || mname == "starts_with"
                || mname == "parse")
        {
            if mname == "trim" && args.is_empty() {
                return Some(self.push_recv_call("__rux_str_trim", expr, &[], sp));
            }
            if mname == "starts_with" && args.len() == 1 {
                return Some(self.push_recv_call("__rux_str_starts_with", expr, args, sp));
            }
            if mname == "parse"
                && args.is_empty()
                && method_targs
                    .first()
                    .map(|t| matches!(t.as_str(), "i32" | "isize" | "i64" | "_"))
                    .unwrap_or(true)
            {
                let _ = ensure_builtin_enum(&mut self.table, "Result");
                return Some(self.push_recv_call("__rux_str_parse_i32", expr, &[], sp));
            }
        }
        if mname == "len" && args.is_empty() && (self.is_slice_expr(expr) || self.is_array_expr(expr).is_some()) {
            return Some(self.table.pod.push_expr(ExprView::SliceLen(expr), sp));
        }
        if mname == "is_empty" && args.is_empty() && (self.is_slice_expr(expr) || self.is_array_expr(expr).is_some()) {
            let slen = self.table.pod.push_expr(ExprView::SliceLen(expr), sp);
            return Some(self.eq_zero_expr(slen, sp));
        }
        if mname == "as_bytes" && args.is_empty() {
            return Some(if self.is_string_expr(expr) {
                self.push_recv_call("String::as_bytes", expr, &[], sp)
            } else {
                expr
            });
        }
        if mname == "as_str" && args.is_empty() {
            return Some(if self.is_string_expr(expr) {
                self.push_recv_call("String::as_str", expr, &[], sp)
            } else {
                expr
            });
        }
        if self.is_string_expr(expr)
            && matches!(mname, "push_str" | "push" | "len" | "is_empty" | "clear")
        {
            if mname == "is_empty" {
                let slen = self.push_recv_call("String::len", expr, &[], sp);
                return Some(self.eq_zero_expr(slen, sp));
            }
            let mapped = if mname == "push" {
                "String::push_byte".to_string()
            } else {
                format!("String::{}", mname)
            };
            return Some(self.push_recv_call(&mapped, expr, args, sp));
        }
        if args.is_empty() && matches!(mname, "len" | "is_empty") {
            if let Some((ExprView::Var(bs), _)) = self.table.pod.expr_node(expr) {
                if let Some(&str_sym) = self.bytes_alias_str.get(&bs) {
                    let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                    let slen = self.push_recv_call("String::len", s_var, &[], sp);
                    return Some(if mname == "is_empty" {
                        self.eq_zero_expr(slen, sp)
                    } else {
                        slen
                    });
                }
            }
        }
        if self.is_vec_expr(expr) && matches!(mname, "push" | "pop" | "len" | "is_empty" | "clear") {
            if mname == "push" && args.len() == 1 {
                self.record_untyped_push_link(expr, args[0]);
                let mut targets = Vec::new();
                self.collect_expr_untyped_vec_roots(expr, &mut targets, 0);
                if !targets.is_empty() {
                    if let Some(elem_ty) = self
                        .resolve_elem_expr_type_preserving_borrow(args[0])
                        .filter(|&t| t != TypeId::UNKNOWN)
                    {
                        self.backpatch_untyped_vec_vars(
                            &targets,
                            elem_ty,
                            PodParser::resolve_expr_type,
                            PodParser::resolve_elem_expr_type_preserving_borrow,
                        );
                    }
                }
            }
            if mname == "pop" {
                if let Some(TypeKind::Vec(elem_ty)) =
                    self.resolve_expr_type(expr).map(|t| t.classify())
                {
                    let _ = self.ensure_option_enum(elem_ty);
                } else {
                    let _ = ensure_builtin_enum(&mut self.table, "Option");
                }
            }
            if mname == "is_empty" {
                let vlen = self.push_recv_call("Vec::len", expr, &[], sp);
                return Some(self.eq_zero_expr(vlen, sp));
            }
            return Some(self.push_recv_call(&format!("Vec::{}", mname), expr, args, sp));
        }
        if self.is_map_expr(expr)
            && matches!(
                mname,
                "insert" | "get" | "contains_key" | "remove" | "len" | "is_empty" | "clear"
            )
        {
            if matches!(mname, "insert" | "get" | "remove") {
                if let Some(TypeKind::Map(_, val_ty)) =
                    self.resolve_expr_type(expr).map(|t| t.classify())
                {
                    if mname != "get" || self.is_copy_type_syntax(val_ty) {
                        let _ = self.ensure_option_enum(val_ty);
                    } else {
                        let _ = ensure_builtin_enum(&mut self.table, "Option");
                    }
                } else {
                    let _ = ensure_builtin_enum(&mut self.table, "Option");
                }
            }
            if mname == "is_empty" {
                let mlen = self.push_recv_call("HashMap::len", expr, &[], sp);
                return Some(self.eq_zero_expr(mlen, sp));
            }
            return Some(self.push_recv_call(&format!("HashMap::{}", mname), expr, args, sp));
        }
        if matches!(mname, "copied" | "cloned") && args.is_empty() {
            return Some(expr);
        }
        if matches!(
            mname,
            "is_some" | "is_none" | "is_ok" | "is_err" | "unwrap" | "unwrap_or"
        ) {
            let resolved_enum = self
                .resolve_expr_type(expr)
                .and_then(|t| match t.classify() {
                    TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                    _ => None,
                })
                .map(|e| self.table.symbols.resolve(e.name).to_string());
            let enum_str = resolved_enum.unwrap_or_else(|| {
                if matches!(mname, "is_ok" | "is_err")
                    || (matches!(mname, "unwrap" | "unwrap_or") && self.is_result_expr(expr))
                {
                    "Result".to_string()
                } else {
                    "Option".to_string()
                }
            });
            let bind_sym = self.fresh_synth_sym("adt_v");
            if let Some(sugared) = lower_adt_method_sugar(
                &mut self.table,
                expr,
                mname,
                args.first().copied(),
                &enum_str,
                sp,
                bind_sym,
            ) {
                return Some(sugared);
            }
        }
        None
    }

    pub(in crate::syntax) fn register_let_binding_types(
        &mut self,
        name: SymbolId,
        mut ty: TypeId,
        init: ExprId,
    ) -> TypeId {
        let had_explicit_ty = ty != TypeId::UNKNOWN;
        if had_explicit_ty {
            self.inferred_let_vars.remove(&name);
        } else {
            self.inferred_let_vars.insert(name);
        }
        if ty == TypeId::UNKNOWN {
            if let Some(inferred) = self.resolve_expr_type(init) {
                ty = inferred;
            }
        }
        if let TypeKind::Struct(sidx) = ty.classify() {
            self.local_structs.insert(name, sidx);
        } else if let TypeKind::Enum(eidx) = ty.classify() {
            self.local_enums.insert(name, eidx);
        } else if let Some(sidx) = self.infer_expr_struct_idx(init) {
            self.local_structs.insert(name, sidx);
            if ty == TypeId::UNKNOWN {
                ty = TypeId::struct_type(sidx as u32);
            }
        } else if let Some((ExprView::EnumInit { enum_name, .. }, _)) =
            self.table.pod.expr_node(init)
        {
            if let Some((eidx, _)) = self.lookup_enum(enum_name) {
                self.local_enums.insert(name, eidx);
                if ty == TypeId::UNKNOWN {
                    ty = TypeId::enum_type(eidx as u32);
                }
            }
        }
        if matches!(ty.classify(), TypeKind::Map(_, _)) || self.is_map_expr(init) {
            let (k_ty, v_ty) = match ty.classify() {
                TypeKind::Map(k, v) => (k, v),
                _ => (TypeId::I32, TypeId::I32),
            };
            self.map_vars.insert(name, (k_ty, v_ty));
            if ty == TypeId::UNKNOWN {
                ty = TypeId::map_of(k_ty, v_ty);
            }
        }
        if matches!(ty.classify(), TypeKind::Vec(_)) || self.is_vec_expr(init) {
            let elem_ty = match ty.classify() {
                TypeKind::Vec(e) => e,
                _ => match self.resolve_expr_type(init).map(|t| t.classify()) {
                    Some(TypeKind::Vec(e)) => e,
                    _ => TypeId::I32,
                },
            };
            self.vec_vars.insert(name, elem_ty);
            let is_new_vec_call = matches!(
                self.table.pod.expr_node(init).map(|(v, _)| v),
                Some(ExprView::Call { callee, .. })
                    if matches!(self.table.symbols.resolve(callee), "Vec::new" | "Vec::with_capacity")
            );
            if !had_explicit_ty && is_new_vec_call {
                self.untyped_vec_vars.insert(name);
            } else {
                self.untyped_vec_vars.remove(&name);
            }
            if ty == TypeId::UNKNOWN {
                ty = TypeId::vec_of(elem_ty);
            }
        } else {
            self.untyped_vec_vars.remove(&name);
        }
        if matches!(ty.classify(), TypeKind::ArrayI32(_) | TypeKind::Array(_, _))
            || self.is_array_expr(init).is_some()
        {
            let (elem_ty, arr_len) = match ty.classify() {
                TypeKind::ArrayI32(n) => (TypeId::I32, n as u32),
                TypeKind::Array(elem, n) => (elem, n as u32),
                _ => self.is_array_expr(init).unwrap_or((TypeId::I32, 1)),
            };
            if elem_ty == TypeId::I32 {
                self.array_vars.insert(name, arr_len);
                self.scalar_var_types.remove(&name);
                if ty == TypeId::UNKNOWN {
                    ty = TypeId::array_i32(arr_len);
                }
            } else {
                self.array_vars.remove(&name);
                if ty == TypeId::UNKNOWN {
                    ty = TypeId::array_of(elem_ty, arr_len);
                }
            }
        }
        if ty.strip_ref() == TypeId::STRING || self.is_string_expr(init) {
            self.string_vars.insert(name);
            if ty == TypeId::UNKNOWN {
                ty = self.resolve_expr_type(init).unwrap_or(TypeId::STRING);
            }
            if let Some(bk) = ty.borrow_kind() {
                self.ref_params.insert(name);
                self.ref_param_kinds.insert(name, bk);
            }
        }
        if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
            self.table.pod.expr_node(init)
        {
            if self.table.symbols.resolve(callee) == "String::as_bytes" && arg_count >= 1 {
                let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                if let Some((ExprView::Var(str_sym), _)) = self.table.pod.expr_node(recv) {
                    self.bytes_alias_str.insert(name, str_sym);
                }
            }
        }
        if self.is_result_expr(init)
            || matches!(
                ty.classify(),
                TypeKind::Enum(eidx)
                    if self
                        .table
                        .enums
                        .get(eidx)
                        .map(|e| {
                            let en = self.table.symbols.resolve(e.name);
                            en == "Result" || en.starts_with("__Result_")
                        })
                        .unwrap_or(false)
            )
        {
            self.result_vars.insert(name);
            if !self.local_enums.contains_key(&name) {
                if let Some((eidx, _)) = self.lookup_enum_by_name("Result") {
                    self.local_enums.insert(name, eidx);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::enum_type(eidx as u32);
                    }
                }
            }
        }
        if ty.strip_ref() == TypeId::STR {
            self.str_vars.insert(name);
            self.slice_vars.insert(name);
        } else if ty.strip_ref() == TypeId::BYTES
            || (!self.is_string_expr(init) && self.is_slice_expr(init))
        {
            self.slice_vars.insert(name);
            if ty == TypeId::UNKNOWN {
                let init_ty = self.resolve_expr_type(init);
                if matches!(init_ty.map(|t| t.strip_ref()), Some(TypeId::STR)) {
                    self.str_vars.insert(name);
                    ty = init_ty.unwrap_or(TypeId::STR);
                } else {
                    ty = init_ty.unwrap_or(TypeId::BYTES);
                }
            }
        }
        if !self.local_structs.contains_key(&name)
            && !self.vec_vars.contains_key(&name)
            && !self.array_vars.contains_key(&name)
            && !self.map_vars.contains_key(&name)
            && !self.string_vars.contains(&name)
            && !self.slice_vars.contains(&name)
        {
            self.scoped_scalars.insert(name);
            if ty != TypeId::UNKNOWN {
                self.scalar_var_types.insert(name, ty);
            }
        }
        if let Some(bk) = ty
            .is_explicit_ref()
            .then(|| ty.borrow_kind())
            .flatten()
            .or_else(|| self.infer_expr_borrow_hint(init))
        {
            self.ref_param_kinds.insert(name, bk);
        } else {
            self.ref_param_kinds.remove(&name);
        }
        self.untyped_push_links.remove(&name);
        let mut linked_untyped = Vec::new();
        self.collect_expr_untyped_vec_roots(init, &mut linked_untyped, 0);
        if linked_untyped.is_empty() {
            self.untyped_vec_links.remove(&name);
        } else {
            self.untyped_vec_links.insert(name, (init, linked_untyped));
        }
        ty
    }

    pub(in crate::syntax) fn lower_index_postfix(
        &mut self,
        expr: ExprId,
        index: ExprId,
        sp: Span,
    ) -> ExprId {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Call {
                callee,
                list_start,
                arg_count,
            }) if self.table.symbols.resolve(callee) == "String::as_bytes" && arg_count >= 1 => {
                let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                self.push_recv_call("String::byte_at", recv, &[index], sp)
            }
            Some(ExprView::Var(bs)) if self.bytes_alias_str.contains_key(&bs) => {
                let str_sym = self.bytes_alias_str[&bs];
                let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                self.push_recv_call("String::byte_at", s_var, &[index], sp)
            }
            _ if self.is_map_expr(expr) => {
                self.push_recv_call("HashMap::index", expr, &[index], sp)
            }
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. })
                if !self.slice_vars.contains(&sym) =>
            {
                self.table
                    .pod
                    .push_expr(ExprView::ArrayIndex { base: sym, index }, sp)
            }
            _ => self
                .table
                .pod
                .push_expr(ExprView::SliceIndex { base: expr, index }, sp),
        }
    }
}
