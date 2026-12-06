//! Extended `Option`/`Result` combinator and integer wrapping method desugaring for `rux::syntax::parser`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `crate::syntax::state`,
//! and `crate::syntax::sugar` (zero cyclic imports upward).

use crate::core::cold_meta::{MatchArmExtMeta, MatchPatKind};
use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::lower_adt_method_sugar;

#[inline]
fn is_wrapping_int_ty(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::I8
            | TypeId::I16
            | TypeId::I32
            | TypeId::I64
            | TypeId::ISIZE
            | TypeId::U8
            | TypeId::U16
            | TypeId::U32
            | TypeId::U64
            | TypeId::USIZE
    )
}

impl<'a> PodParser<'a> {
    /// Lowers `wrapping_{add,sub,mul}` and `Option`/`Result` combinators (`map`, `map_or`,
    /// `map_or_else`, `and_then`, `or_else`, `flatten`, `is_some_and`, `unwrap_or_else`,
    /// `map_err`, `unwrap_or_default`).
    pub(super) fn try_lower_adt_method_call_ext(
        &mut self,
        expr: ExprId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if let Some(recv_ty) = self.resolve_expr_type(expr).map(|t| t.strip_ref()) {
            let wrap_op = match mname {
                "wrapping_add" => Some(BinaryOp::Add),
                "wrapping_sub" => Some(BinaryOp::Sub),
                "wrapping_mul" => Some(BinaryOp::Mul),
                _ => None,
            };
            if let (Some(op), Some(&rhs)) = (wrap_op, args.first()) {
                if is_wrapping_int_ty(recv_ty) && args.len() == 1 {
                    let lhs_val = if self.resolve_expr_type(expr).is_some_and(|t| t.is_explicit_ref())
                    {
                        self.table.pod.push_expr(ExprView::Deref(expr), sp)
                    } else {
                        expr
                    };
                    let bin = self
                        .table
                        .pod
                        .push_expr(ExprView::Binary { op, lhs: lhs_val, rhs }, sp);
                    return Some(
                        self.table
                            .pod
                            .push_expr(ExprView::Cast { expr: bin, ty: recv_ty }, sp),
                    );
                }
            }
        }
        if mname == "map_err" && args.len() == 1 {
            if let Some(sugared) = self.try_desugar_result_map_err(expr, args[0], sp) {
                return Some(sugared);
            }
        }
        if matches!(
            mname,
            "map"
                | "map_or"
                | "map_or_else"
                | "and_then"
                | "or_else"
                | "ok_or_else"
                | "flatten"
                | "is_some_and"
                | "unwrap_or_else"
                | "ok"
                | "err"
        ) {
            if let Some(sugared) = self.try_desugar_option_or_result_combinator(expr, mname, args, sp) {
                return Some(sugared);
            }
        }
        if mname == "unwrap_or_default" && args.is_empty() {
            if let Some(def_expr) = self.build_adt_ok_default_expr(expr, sp) {
                let resolved_enum = self
                    .resolve_expr_type(expr)
                    .and_then(|t| match t.classify() {
                        TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                        _ => None,
                    })
                    .map(|e| self.table.symbols.resolve(e.name).to_string());
                let enum_str = resolved_enum.unwrap_or_else(|| {
                    if self.is_result_expr(expr) {
                        "Result".to_string()
                    } else {
                        "Option".to_string()
                    }
                });
                let bind_sym = self.fresh_synth_sym("adt_v");
                if let Some(sugared) = lower_adt_method_sugar(
                    &mut self.table,
                    expr,
                    "unwrap_or",
                    Some(def_expr),
                    &enum_str,
                    sp,
                    bind_sym,
                ) {
                    return Some(sugared);
                }
            }
        }
        None
    }

    /// Synthesizes a default value expression for a known concrete type (used by
    /// `Default::default()` and `Option`/`Result::unwrap_or_default()`).
    pub(in crate::syntax) fn default_expr_for_expected_ty(
        &mut self,
        expected_ty: TypeId,
        sp: Span,
    ) -> Option<ExprId> {
        self.default_expr_for_ty_impl(expected_ty, sp, false, 0)
    }

    fn default_expr_for_ty_impl(
        &mut self,
        expected_ty: TypeId,
        sp: Span,
        allow_struct_field_fallback: bool,
        depth: usize,
    ) -> Option<ExprId> {
        if depth > 8 || expected_ty == TypeId::UNKNOWN || expected_ty.is_explicit_ref() {
            return None;
        }
        let call0 = |this: &mut Self, name: &str| {
            let cal = this.table.symbols.intern(name);
            this.table
                .pod
                .push_expr(ExprView::Call { callee: cal, list_start: 0, arg_count: 0 }, sp)
        };
        if expected_ty == TypeId::I32 || expected_ty == TypeId::UNIT {
            return Some(self.table.pod.push_expr(ExprView::IntLit(0), sp));
        }
        if Self::is_64bit_int_ty(expected_ty) {
            return Some(self.push_int64_expr(0, expected_ty, sp));
        }
        if expected_ty.is_integer() || expected_ty == TypeId::CHAR {
            return Some(self.push_cast_int_lit(0, expected_ty, sp));
        }
        if matches!(expected_ty, TypeId::F32 | TypeId::F64) {
            let pool_idx = self
                .table
                .cold
                .intern_const64(crate::core::cold_meta::Const64Kind::Float, 0);
            return Some(self.table.pod.push_expr(
                ExprView::FloatLit { is_f64: expected_ty == TypeId::F64, pool_idx },
                sp,
            ));
        }
        if expected_ty == TypeId::BOOL {
            return Some(self.table.pod.push_expr(ExprView::BoolLit(false), sp));
        }
        if expected_ty == TypeId::STR {
            let empty = self.table.symbols.intern("");
            return Some(self.table.pod.push_expr(ExprView::StrLit(empty), sp));
        }
        if expected_ty == TypeId::STRING {
            return Some(call0(self, "String::new"));
        }
        if let Some(tidx) = expected_ty.tuple_idx() {
            let elem_tys = self.table.cold.tuple_meta(tidx).map(|m| m.elem_types.clone())?;
            let mut items = Vec::with_capacity(elem_tys.len());
            for et in elem_tys {
                items.push(self.default_expr_for_ty_impl(et, sp, allow_struct_field_fallback, depth + 1)?);
            }
            let (ls, ll) = self.table.pod.push_expr_list(&items);
            return Some(self.table.pod.push_expr(ExprView::TupleLit { list_start: ls, list_len: ll }, sp));
        }
        match expected_ty.classify() {
            TypeKind::Vec(_) => Some(call0(self, "Vec::new")),
            TypeKind::Map(_, _) => Some(call0(self, "HashMap::new")),
            TypeKind::Array(elem_ty, len) if len <= 32 => {
                let mut items = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    items.push(self.default_expr_for_ty_impl(elem_ty, sp, allow_struct_field_fallback, depth + 1)?);
                }
                let (ls, ll) = self.table.pod.push_expr_list(&items);
                Some(self.table.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ll }, sp))
            }
            TypeKind::ArrayI32(len) if len <= 32 => {
                let mut items = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    items.push(self.table.pod.push_expr(ExprView::IntLit(0), sp));
                }
                let (ls, ll) = self.table.pod.push_expr_list(&items);
                Some(self.table.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ll }, sp))
            }
            TypeKind::Struct(sidx) => {
                let (ssym, sname, fields) = self.table.structs.get(sidx).map(|s| {
                    (s.name, self.table.symbols.resolve(s.name).to_string(), s.fields.clone())
                })?;
                let def_fn = format!("{sname}::default");
                if !allow_struct_field_fallback
                    || self.table.functions.iter().any(|f| self.table.symbols.resolve(f.name) == def_fn)
                {
                    return Some(call0(self, &def_fn));
                }
                let mut field_exprs = Vec::with_capacity(fields.len());
                for f in fields {
                    field_exprs.push(self.default_expr_for_ty_impl(f.ty, sp, true, depth + 1)?);
                }
                let (ls, ll) = self.table.pod.push_expr_list(&field_exprs);
                Some(self.table.pod.push_expr(
                    ExprView::StructInit { struct_name: ssym, list_start: ls, list_len: ll },
                    sp,
                ))
            }
            TypeKind::Enum(eidx) => {
                let ed = self.table.enums.get(eidx)?;
                let ename = self.table.symbols.resolve(ed.name).to_string();
                let short = ename.rsplit("::").next().unwrap_or(&ename);
                if short == "Option" || short.starts_with("__Option_") {
                    let enum_name = ed.name;
                    let none_sym = self.table.symbols.intern("None");
                    return Some(self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 },
                        sp,
                    ));
                }
                Some(call0(self, &format!("{ename}::default")))
            }
            _ => None,
        }
    }

    fn build_adt_ok_default_expr(&mut self, recv: ExprId, sp: Span) -> Option<ExprId> {
        let recv_ty = self.resolve_expr_type(recv)?.strip_ref();
        let TypeKind::Enum(eidx) = recv_ty.classify() else {
            return Some(self.table.pod.push_expr(ExprView::IntLit(0), sp));
        };
        let ed = self.table.enums.get(eidx)?;
        let ok_ty = ed
            .variants
            .iter()
            .find(|v| matches!(self.table.symbols.resolve(v.name), "Ok" | "Some"))
            .and_then(|v| v.payload_types.first().copied())
            .unwrap_or(TypeId::I32)
            .strip_ref();
        self.default_expr_for_ty_impl(ok_ty, sp, true, 0)
            .or_else(|| Some(self.table.pod.push_expr(ExprView::IntLit(0), sp)))
    }

    fn invoke_callback_expr(&mut self, cb: ExprId, args: &[ExprId], sp: Span) -> Option<(ExprId, TypeId)> {
        match self.table.pod.expr_node(cb).map(|(v, _)| v) {
            Some(ExprView::Closure { closure_idx, .. }) => {
                let meta = self.table.cold.closure_meta(closure_idx)?.clone();
                let (callee, env_borrow) = if meta.call_fn_name != SymbolId::NONE {
                    (meta.call_fn_name, Some(BorrowKind::Shared))
                } else if meta.call_mut_fn_name != SymbolId::NONE {
                    (meta.call_mut_fn_name, Some(BorrowKind::Mutable))
                } else {
                    (meta.call_once_fn_name, None)
                };
                let mut call_args = Vec::with_capacity(args.len() + 1);
                let mut env_stmt = None;
                if let Some(sidx) = meta.env_struct_idx {
                    let env_ty = TypeId::struct_type(sidx as u32);
                    let env_sym = self.fresh_synth_sym("adt_env");
                    env_stmt = Some((
                        StmtView::Let {
                            name: env_sym,
                            mutable: env_borrow == Some(BorrowKind::Mutable),
                            ty: env_ty,
                            init: cb,
                        },
                        sp,
                    ));
                    let env_arg = match env_borrow {
                        Some(kind) => self.table.pod.push_expr(ExprView::Borrow { kind, target: env_sym }, sp),
                        None => self.table.pod.push_expr(ExprView::Var(env_sym), sp),
                    };
                    call_args.push(env_arg);
                }
                call_args.extend_from_slice(args);
                let (als, alc) = self.table.pod.push_expr_list(&call_args);
                let call = self.table.pod.push_expr(ExprView::Call { callee, list_start: als, arg_count: alc }, sp);
                let expr = if let Some(st) = env_stmt {
                    let (ss, sl) = self.table.pod.push_stmts(&[st]);
                    self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail: call }, sp)
                } else {
                    call
                };
                Some((expr, meta.return_ty))
            }
            Some(ExprView::Var(fn_sym)) => {
                let raw_name = self.table.symbols.resolve(fn_sym);
                let suffix = format!("::{}", raw_name);
                let found_fn = self
                    .table
                    .functions
                    .iter()
                    .find(|f| f.name == fn_sym)
                    .or_else(|| {
                        let mut matches = self.table.functions.iter().filter(|f| {
                            self.table.symbols.resolve(f.name).ends_with(&suffix)
                        });
                        let first = matches.next()?;
                        matches.next().is_none().then_some(first)
                    });
                if let Some(fdef) = found_fn {
                    let (target_sym, ret_ty) = (fdef.name, fdef.return_ty);
                    let (als, alc) = self.table.pod.push_expr_list(args);
                    let call = self.table.pod.push_expr(
                        ExprView::Call { callee: target_sym, list_start: als, arg_count: alc },
                        sp,
                    );
                    Some((call, ret_ty))
                } else {
                    let (als, alc) = self.table.pod.push_expr_list(args);
                    let call = self.table.pod.push_expr(
                        ExprView::FnPtrCall { fn_expr: cb, list_start: als, arg_count: alc },
                        sp,
                    );
                    let ret_ty = self
                        .resolve_expr_type(cb)
                        .and_then(|t| t.fn_ptr_idx())
                        .and_then(|i| self.table.cold.fn_ptr_sig(i))
                        .map(|s| s.return_ty)
                        .unwrap_or(TypeId::I32);
                    Some((call, ret_ty))
                }
            }
            Some(ExprView::EnumInit { enum_name, variant, payload_len: 0, .. }) => {
                if let Some((eidx, ed)) = self.lookup_enum(enum_name) {
                    if let Some(vd) = ed.variants.iter().find(|v| v.name == variant) {
                        if !vd.payload_types.is_empty() && vd.payload_types.len() == args.len() {
                            let (ls, plen) = self.table.pod.push_expr_list(args);
                            let init = self.table.pod.push_expr(
                                ExprView::EnumInit { enum_name, variant, list_start: ls, payload_len: plen as u8 },
                                sp,
                            );
                            return Some((init, TypeId::enum_type(eidx as u32)));
                        }
                    }
                }
                None
            }
            _ => {
                let (als, alc) = self.table.pod.push_expr_list(args);
                let call = self.table.pod.push_expr(
                    ExprView::FnPtrCall { fn_expr: cb, list_start: als, arg_count: alc },
                    sp,
                );
                let ret_ty = self
                    .resolve_expr_type(cb)
                    .and_then(|t| t.fn_ptr_idx())
                    .and_then(|i| self.table.cold.fn_ptr_sig(i))
                    .map(|s| s.return_ty)
                    .unwrap_or(TypeId::I32);
                Some((call, ret_ty))
            }
        }
    }

    fn build_two_arm_enum_match(
        &mut self,
        recv: ExprId,
        orig_enum_sym: SymbolId,
        v0: SymbolId,
        b0: Option<SymbolId>,
        body0: ExprId,
        v1: SymbolId,
        b1: Option<SymbolId>,
        body1: ExprId,
        sp: Span,
    ) -> ExprId {
        let (arm0_sp, arm1_sp) = self.table.cold.alloc_synthetic_arm_spans(sp);
        let mk_pat = |vname: SymbolId, b: Option<SymbolId>| MatchPatKind::Variant {
            enum_name: orig_enum_sym,
            variant_name: vname,
            subpats: b.into_iter().map(MatchPatKind::Binding).collect(),
        };
        self.table.cold.push_match_arm_ext(MatchArmExtMeta { arm_span: arm0_sp, guard: None, pat: mk_pat(v0, b0) });
        self.table.cold.push_match_arm_ext(MatchArmExtMeta { arm_span: arm1_sp, guard: None, pat: mk_pat(v1, b1) });
        let mut binds0 = [SymbolId::NONE; 8];
        if let Some(s) = b0 { binds0[0] = s; }
        let mut binds1 = [SymbolId::NONE; 8];
        if let Some(s) = b1 { binds1[0] = s; }
        let arms = [
            MatchArm {
                enum_name: orig_enum_sym,
                variant_name: v0,
                is_wildcard: false,
                bindings: binds0,
                binding_count: u8::from(b0.is_some()),
                body: body0,
                span: arm0_sp,
            },
            MatchArm {
                enum_name: orig_enum_sym,
                variant_name: v1,
                is_wildcard: false,
                bindings: binds1,
                binding_count: u8::from(b1.is_some()),
                body: body1,
                span: arm1_sp,
            },
        ];
        let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
        self.table.pod.push_expr(ExprView::Match { scrutinee: recv, arm_start, arm_count }, sp)
    }

    fn try_desugar_option_or_result_combinator(
        &mut self,
        recv: ExprId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        let recv_ty = self.resolve_expr_type(recv)?.strip_ref();
        let TypeKind::Enum(eidx) = recv_ty.classify() else {
            return None;
        };
        let (orig_enum_sym, is_opt, ok_var_name, fail_var_name, ok_payload_ty) = {
            let ed = self.table.enums.get(eidx)?;
            let ename = self.table.symbols.resolve(ed.name);
            let is_opt = ename == "Option" || ename.starts_with("__Option_");
            let is_res = ename == "Result" || ename.starts_with("__Result_");
            if !is_opt && !is_res {
                return None;
            }
            let (ok_vn, fail_vn) = if is_opt { ("Some", "None") } else { ("Ok", "Err") };
            let ok_ty = ed
                .variants
                .iter()
                .find(|v| self.table.symbols.resolve(v.name) == ok_vn)
                .and_then(|v| v.payload_types.first().copied())
                .unwrap_or(TypeId::I32);
            (ed.name, is_opt, ok_vn, fail_vn, ok_ty)
        };
        let ok_sym = self.table.symbols.intern(ok_var_name);
        let fail_sym = self.table.symbols.intern(fail_var_name);
        let v_sym = self.fresh_synth_sym("adt_ok");
        let v_var = self.table.pod.push_expr(ExprView::Var(v_sym), sp);

        match mname {
            "ok" if !is_opt && args.is_empty() => {
                let out_eidx = self.ensure_option_enum(ok_payload_ty);
                let out_enum = self.table.enums[out_eidx].name;
                let some_sym = self.table.symbols.intern("Some");
                let none_sym = self.table.symbols.intern("None");
                let (sls, sln) = self.table.pod.push_expr_list(&[v_var]);
                let some_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: some_sym, list_start: sls, payload_len: sln as u8 },
                    sp,
                );
                let none_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: none_sym, list_start: 0, payload_len: 0 },
                    sp,
                );
                let e_sym = self.fresh_synth_sym("adt_err");
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, Some(v_sym), some_b, fail_sym, Some(e_sym), none_b, sp,
                ))
            }
            "err" if !is_opt && args.is_empty() => {
                let err_ty = self.table.enums.get(eidx)?
                    .variants.iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Err")
                    .and_then(|v| v.payload_types.first().copied())
                    .unwrap_or(TypeId::I32);
                let out_eidx = self.ensure_option_enum(err_ty);
                let out_enum = self.table.enums[out_eidx].name;
                let some_sym = self.table.symbols.intern("Some");
                let none_sym = self.table.symbols.intern("None");
                let e_sym = self.fresh_synth_sym("adt_err");
                let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);
                let (els, eln) = self.table.pod.push_expr_list(&[e_var]);
                let some_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: some_sym, list_start: els, payload_len: eln as u8 },
                    sp,
                );
                let none_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: none_sym, list_start: 0, payload_len: 0 },
                    sp,
                );
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, None, none_b, fail_sym, Some(e_sym), some_b, sp,
                ))
            }
            "unwrap_or_else" if args.len() == 1 => {
                if is_opt {
                    let (fb_call, _) = self.invoke_callback_expr(args[0], &[], sp)?;
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), v_var, fail_sym, None, fb_call, sp,
                    ))
                } else {
                    let is_guard_ok = matches!(ok_payload_ty.strip_ref().classify(), TypeKind::Struct(si) if {
                        let sn = self.table.symbols.resolve(self.table.structs[si].name);
                        let short = sn.rsplit("::").next().unwrap_or(sn);
                        short.starts_with("RwLockReadGuard") || short.starts_with("RwLockWriteGuard") || short.starts_with("MutexGuard")
                    });
                    let e_sym = self.fresh_synth_sym("adt_err");
                    let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);
                    let fb_call = if is_guard_ok {
                        let abort_sym = self.table.symbols.intern("intrinsic::abort");
                        let ac = self.table.pod.push_expr(ExprView::Call { callee: abort_sym, list_start: 0, arg_count: 0 }, sp);
                        self.table.pod.push_expr(ExprView::UnsafeBlock(ac), sp)
                    } else {
                        self.invoke_callback_expr(args[0], &[e_var], sp)?.0
                    };
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), v_var, fail_sym, Some(e_sym), fb_call, sp,
                    ))
                }
            }
            "map" if args.len() == 1 => {
                let (mapped_call, out_ty) = self.invoke_callback_expr(args[0], &[v_var], sp)?;
                if is_opt {
                    let out_eidx = self.ensure_option_enum(out_ty);
                    let out_enum = self.table.enums[out_eidx].name;
                    let (sls, sln) = self.table.pod.push_expr_list(&[mapped_call]);
                    let some_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: ok_sym, list_start: sls, payload_len: sln as u8 },
                        sp,
                    );
                    let none_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: fail_sym, list_start: 0, payload_len: 0 },
                        sp,
                    );
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), some_b, fail_sym, None, none_b, sp,
                    ))
                } else {
                    let err_ty = self.table.enums.get(eidx)?
                        .variants.iter()
                        .find(|v| self.table.symbols.resolve(v.name) == "Err")
                        .and_then(|v| v.payload_types.first().copied())
                        .unwrap_or(TypeId::I32);
                    let out_eidx = self.ensure_result_enum(out_ty, err_ty);
                    let out_enum = self.table.enums[out_eidx].name;
                    let e_sym = self.fresh_synth_sym("adt_err");
                    let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);
                    let (ols, oln) = self.table.pod.push_expr_list(&[mapped_call]);
                    let ok_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: ok_sym, list_start: ols, payload_len: oln as u8 },
                        sp,
                    );
                    let (els, eln) = self.table.pod.push_expr_list(&[e_var]);
                    let err_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: fail_sym, list_start: els, payload_len: eln as u8 },
                        sp,
                    );
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), ok_b, fail_sym, Some(e_sym), err_b, sp,
                    ))
                }
            }
            "map_or" if is_opt && args.len() == 2 => {
                let (mapped_call, _) = self.invoke_callback_expr(args[1], &[v_var], sp)?;
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, Some(v_sym), mapped_call, fail_sym, None, args[0], sp,
                ))
            }
            "map_or_else" if is_opt && args.len() == 2 => {
                let (def_call, _) = self.invoke_callback_expr(args[0], &[], sp)?;
                let (mapped_call, _) = self.invoke_callback_expr(args[1], &[v_var], sp)?;
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, Some(v_sym), mapped_call, fail_sym, None, def_call, sp,
                ))
            }
            "and_then" if args.len() == 1 => {
                let (mapped_call, ret_adt_ty) = self.invoke_callback_expr(args[0], &[v_var], sp)?;
                let out_enum = match ret_adt_ty.strip_ref().classify() {
                    TypeKind::Enum(oe) => self.table.enums.get(oe).map(|e| e.name).unwrap_or(orig_enum_sym),
                    _ => orig_enum_sym,
                };
                if is_opt {
                    let none_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: fail_sym, list_start: 0, payload_len: 0 },
                        sp,
                    );
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), mapped_call, fail_sym, None, none_b, sp,
                    ))
                } else {
                    let e_sym = self.fresh_synth_sym("adt_err");
                    let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);
                    let (els, eln) = self.table.pod.push_expr_list(&[e_var]);
                    let err_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: fail_sym, list_start: els, payload_len: eln as u8 },
                        sp,
                    );
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), mapped_call, fail_sym, Some(e_sym), err_b, sp,
                    ))
                }
            }
            "or_else" if args.len() == 1 => {
                if is_opt {
                    let (fb_call, _) = self.invoke_callback_expr(args[0], &[], sp)?;
                    let (sls, sln) = self.table.pod.push_expr_list(&[v_var]);
                    let some_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: orig_enum_sym, variant: ok_sym, list_start: sls, payload_len: sln as u8 },
                        sp,
                    );
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), some_b, fail_sym, None, fb_call, sp,
                    ))
                } else {
                    let e_sym = self.fresh_synth_sym("adt_err");
                    let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);
                    let (fb_call, ret_res_ty) = self.invoke_callback_expr(args[0], &[e_var], sp)?;
                    let out_enum = match ret_res_ty.strip_ref().classify() {
                        TypeKind::Enum(oe) => self.table.enums.get(oe).map(|e| e.name).unwrap_or(orig_enum_sym),
                        _ => orig_enum_sym,
                    };
                    let (ols, oln) = self.table.pod.push_expr_list(&[v_var]);
                    let ok_b = self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: out_enum, variant: ok_sym, list_start: ols, payload_len: oln as u8 },
                        sp,
                    );
                    Some(self.build_two_arm_enum_match(
                        recv, orig_enum_sym, ok_sym, Some(v_sym), ok_b, fail_sym, Some(e_sym), fb_call, sp,
                    ))
                }
            }
            "ok_or_else" if is_opt && args.len() == 1 => {
                let (err_call, err_ty) = self.invoke_callback_expr(args[0], &[], sp)?;
                let out_eidx = self.ensure_result_enum(ok_payload_ty, err_ty);
                let out_enum = self.table.enums[out_eidx].name;
                let res_ok_sym = self.table.symbols.intern("Ok");
                let res_err_sym = self.table.symbols.intern("Err");
                let (ols, oln) = self.table.pod.push_expr_list(&[v_var]);
                let ok_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: res_ok_sym, list_start: ols, payload_len: oln as u8 },
                    sp,
                );
                let (els, eln) = self.table.pod.push_expr_list(&[err_call]);
                let err_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: res_err_sym, list_start: els, payload_len: eln as u8 },
                    sp,
                );
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, Some(v_sym), ok_b, fail_sym, None, err_b, sp,
                ))
            }
            "is_some_and" if is_opt && args.len() == 1 => {
                let (pred_call, _) = self.invoke_callback_expr(args[0], &[v_var], sp)?;
                let false_b = self.table.pod.push_expr(ExprView::BoolLit(false), sp);
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, Some(v_sym), pred_call, fail_sym, None, false_b, sp,
                ))
            }
            "flatten" if is_opt && args.is_empty() => {
                let inner_bare = ok_payload_ty.strip_ref();
                let TypeKind::Enum(inner_eidx) = inner_bare.classify() else {
                    return None;
                };
                let out_enum = self.table.enums.get(inner_eidx)?.name;
                let some_b = if ok_payload_ty.is_explicit_ref() {
                    self.table.pod.push_expr(ExprView::Deref(v_var), sp)
                } else {
                    v_var
                };
                let none_b = self.table.pod.push_expr(
                    ExprView::EnumInit { enum_name: out_enum, variant: fail_sym, list_start: 0, payload_len: 0 },
                    sp,
                );
                Some(self.build_two_arm_enum_match(
                    recv, orig_enum_sym, ok_sym, Some(v_sym), some_b, fail_sym, None, none_b, sp,
                ))
            }
            _ => None,
        }
    }

    fn try_desugar_result_map_err(
        &mut self,
        recv: ExprId,
        mapper_expr: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let recv_ty = self.resolve_expr_type(recv)?.strip_ref();
        let TypeKind::Enum(eidx) = recv_ty.classify() else {
            return None;
        };
        let (orig_enum_sym, ok_ty) = {
            let ed = self.table.enums.get(eidx)?;
            let ename = self.table.symbols.resolve(ed.name);
            if ename != "Result" && !ename.starts_with("__Result_") {
                return None;
            }
            let ok_ty = ed
                .variants
                .iter()
                .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                .and_then(|v| v.payload_types.first().copied())
                .unwrap_or(TypeId::I32);
            (ed.name, ok_ty)
        };

        let ok_sym = self.table.symbols.intern("Ok");
        let err_sym = self.table.symbols.intern("Err");
        let v_sym = self.fresh_synth_sym("me_ok");
        let e_sym = self.fresh_synth_sym("me_err");
        let e_var = self.table.pod.push_expr(ExprView::Var(e_sym), sp);

        let (mapped_err_call, new_err_ty) = self.invoke_callback_expr(mapper_expr, &[e_var], sp)?;

        let new_eidx = self.ensure_result_enum(ok_ty, new_err_ty);
        let new_enum_sym = self.table.enums[new_eidx].name;

        let v_var = self.table.pod.push_expr(ExprView::Var(v_sym), sp);
        let (ok_ls, ok_len) = self.table.pod.push_expr_list(&[v_var]);
        let ok_body = self.table.pod.push_expr(
            ExprView::EnumInit {
                enum_name: new_enum_sym,
                variant: ok_sym,
                list_start: ok_ls,
                payload_len: ok_len as u8,
            },
            sp,
        );

        let (err_ls, err_len) = self.table.pod.push_expr_list(&[mapped_err_call]);
        let err_body = self.table.pod.push_expr(
            ExprView::EnumInit {
                enum_name: new_enum_sym,
                variant: err_sym,
                list_start: err_ls,
                payload_len: err_len as u8,
            },
            sp,
        );

        let (arm0_sp, arm1_sp) = self.table.cold.alloc_synthetic_arm_spans(sp);
        self.table.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: arm0_sp,
            guard: None,
            pat: MatchPatKind::Variant {
                enum_name: orig_enum_sym,
                variant_name: ok_sym,
                subpats: vec![MatchPatKind::Binding(v_sym)],
            },
        });
        self.table.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: arm1_sp,
            guard: None,
            pat: MatchPatKind::Variant {
                enum_name: orig_enum_sym,
                variant_name: err_sym,
                subpats: vec![MatchPatKind::Binding(e_sym)],
            },
        });
        let mut ok_binds = [SymbolId::NONE; 8];
        ok_binds[0] = v_sym;
        let mut err_binds = [SymbolId::NONE; 8];
        err_binds[0] = e_sym;
        let arms = [
            MatchArm {
                enum_name: orig_enum_sym,
                variant_name: ok_sym,
                is_wildcard: false,
                bindings: ok_binds,
                binding_count: 1,
                body: ok_body,
                span: arm0_sp,
            },
            MatchArm {
                enum_name: orig_enum_sym,
                variant_name: err_sym,
                is_wildcard: false,
                bindings: err_binds,
                binding_count: 1,
                body: err_body,
                span: arm1_sp,
            },
        ];
        let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
        Some(self.table.pod.push_expr(
            ExprView::Match {
                scrutinee: recv,
                arm_start,
                arm_count,
            },
            sp,
        ))
    }

    pub(in crate::syntax) fn push_cast_int_lit(&mut self, v: i32, ty: TypeId, sp: Span) -> ExprId {
        let lit = self.table.pod.push_expr(ExprView::IntLit(v), sp);
        if ty == TypeId::I32 { lit } else { self.table.pod.push_expr(ExprView::Cast { expr: lit, ty }, sp) }
    }

    /// Rewrites an unqualified `Default::default()` call when `expected_ty` identifies a concrete type.
    pub(in crate::syntax) fn try_resolve_default_call_for_ty(&mut self, expr: ExprId, expected_ty: TypeId, sp: Span) -> Option<ExprId> {
        let Some((ExprView::Call { callee, arg_count: 0, .. }, _)) = self.table.pod.expr_node(expr) else {
            return None;
        };
        if !matches!(self.table.symbols.resolve(callee), "Default::default" | "std::default::Default::default" | "core::default::Default::default") {
            return None;
        }
        self.default_expr_for_expected_ty(expected_ty, sp)
    }

    fn if_stmt_to_tail_expr(&mut self, stmt: StmtView, sp: Span) -> Option<ExprId> {
        let StmtView::IfStmt {
            cond,
            then_start,
            then_len,
            else_len,
        } = stmt
        else {
            return None;
        };
        if else_len == 0 {
            return None;
        }
        let (then_tail, else_tail) =
            self.tail_if_meta.remove(&(then_start, then_len, else_len))?;
        let collect_slice = |start: u32, len: u16| -> (Vec<(StmtView, Span)>, Span) {
            let items: Vec<(StmtView, Span)> = (0..len as u32)
                .filter_map(|i| self.table.pod.stmt_node(crate::core::StmtId(start + i)))
                .collect();
            let slice_sp = match (items.first(), items.last()) {
                (Some(first), Some(last)) => Span::new(first.1.start, last.1.end),
                _ => sp,
            };
            (items, slice_sp)
        };
        let (then_items, then_sp) = collect_slice(then_start, then_len);
        let (else_items, else_sp) = collect_slice(then_start + then_len as u32, else_len);
        let then_expr = self.stmts_to_block_expr_inner(then_items, then_sp, then_tail, true);
        let else_expr = self.stmts_to_block_expr_inner(else_items, else_sp, else_tail, true);
        Some(self.table.pod.push_expr(
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else: true,
            },
            sp,
        ))
    }

    pub(in crate::syntax) fn stmts_to_brace_block_expr(
        &mut self,
        stmts: Vec<(StmtView, Span)>,
        sp: Span,
        has_tail: bool,
    ) -> ExprId {
        self.stmts_to_block_expr_inner(stmts, sp, has_tail, true)
    }

    pub(in crate::syntax) fn stmts_to_block_expr(
        &mut self,
        stmts: Vec<(StmtView, Span)>,
        sp: Span,
        has_tail: bool,
    ) -> ExprId {
        self.stmts_to_block_expr_inner(stmts, sp, has_tail, false)
    }

    fn stmts_to_block_expr_inner(
        &mut self,
        mut stmts: Vec<(StmtView, Span)>,
        sp: Span,
        has_tail: bool,
        unwrap_single_expr: bool,
    ) -> ExprId {
        if stmts.is_empty() {
            return self.table.pod.push_expr(ExprView::IntLit(0), sp);
        }
        if stmts.len() == 1 {
            if let StmtView::Expr(e) = stmts[0].0 {
                if unwrap_single_expr
                    || matches!(
                        self.table.pod.expr_node(e).map(|(v, _)| v),
                        Some(ExprView::Match { .. })
                    )
                {
                    return e;
                }
            }
        }
        let tail = if has_tail {
            if let Some((StmtView::Expr(tail_e), _)) = stmts.last().copied() {
                stmts.pop();
                tail_e
            } else if let Some((last_st, last_sp)) = stmts.last().copied() {
                if let Some(if_e) = self.if_stmt_to_tail_expr(last_st, last_sp) {
                    stmts.pop();
                    if stmts.is_empty() {
                        return if_e;
                    }
                    if_e
                } else {
                    ExprId::NONE
                }
            } else {
                ExprId::NONE
            }
        } else {
            ExprId::NONE
        };
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
        self.table.pod.push_expr(
            ExprView::Block {
                stmt_start,
                stmt_len: stmt_len as u16,
                tail,
            },
            sp,
        )
    }
}
