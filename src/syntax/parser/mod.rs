//! Builtin method call lowering, `let` binding type registration, and indexing
//! desugaring for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `sugar`,
//! `state`, and `expr_infer` (never referencing `types`, `expr`, `stmt`, or `items`).

mod adt_sugar;
mod attrs;
mod expr_infer;
mod expr_kinds;
pub(in crate::syntax) mod item_ext;
pub(in crate::syntax) mod iter_fuse;
pub(in crate::syntax) mod layout;
mod prescan;
pub(in crate::syntax) mod state;
pub(in crate::syntax) mod sugar;

use crate::core::cold_meta::{Const64Kind};
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{parse_f32_bits_from_lexeme, TokenKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, lower_adt_method_sugar};

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn parse_paren_args(&mut self) -> (Vec<ExprId>, u32) {
        self.parse_paren_args_with_expected(&[])
    }

    pub(in crate::syntax) fn parse_paren_args_with_expected(
        &mut self,
        expected_params: &[TypeId],
    ) -> (Vec<ExprId>, u32) {
        self.advance();
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        let prev_exp_ptr = self.expected_ptr_ty;
        let prev_exp_atomic = self.expected_atomic_ty;
        let prev_exp_transmute = self.expected_transmute_ty;
        let prev_exp_fn = self.expected_fn_sig.take();
        let expr_hook = self.parse_expr_hook;
        self.in_paren_args = self.in_paren_args.saturating_add(1);
        let mut args = Vec::new();
        let mut idx = 0usize;
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            let exp = expected_params.get(idx).copied();
            self.expected_float_ty = if exp == Some(TypeId::F32) {
                Some(TypeId::F32)
            } else {
                None
            };
            self.expected_int_ty = exp.filter(|&t| Self::is_64bit_int_ty(t));
            self.expected_ptr_ty = exp.filter(|t| t.is_raw_ptr());
            self.expected_atomic_ty = exp.filter(|t| t.atomic_info().is_some());
            self.expected_transmute_ty = exp.filter(|&t| t != TypeId::UNKNOWN);
            self.expected_fn_sig = exp
                .and_then(|t| t.fn_ptr_idx())
                .and_then(|fidx| self.table.cold.fn_ptr_sig(fidx))
                .map(|s| (s.param_types.clone(), s.return_ty))
                .or_else(|| {
                    let didx = exp?.strip_ref().dyn_trait_idx()?;
                    let spec = self.table.cold.pools().dyn_traits.get(didx as usize)?;
                    let tname = self.table.symbols.resolve(spec.trait_name);
                    let short = tname.rsplit("::").next().unwrap_or(tname);
                    if !matches!(short, "Fn" | "FnMut" | "FnOnce") {
                        return None;
                    }
                    let ret = spec
                        .assoc_bindings
                        .iter()
                        .find(|ab| self.table.symbols.resolve(ab.name) == "Output")
                        .map(|ab| ab.ty)
                        .unwrap_or(TypeId::UNIT);
                    Some((spec.trait_args.clone(), ret))
                });
            let mut arg_expr = expr_hook(self, 0);
            if let Some(exp_ty) = exp {
                let resolved_arg = match self.table.pod.expr_node(arg_expr).map(|(v, _)| v) {
                    Some(ExprView::Var(s) | ExprView::Borrow { target: s, .. }) => Some(s),
                    _ => None,
                };
                if let Some(s) = resolved_arg.filter(|sym| self.untyped_set_vars.contains(sym)) {
                    if let TypeKind::Struct(sidx) = exp_ty.strip_ref().classify() {
                        let sn = self.table.symbols.resolve(self.table.structs[sidx].name);
                        let short = sn.rsplit("::").next().unwrap_or(sn);
                        if short.starts_with("HashSet__") {
                            self.untyped_set_vars.remove(&s);
                            self.local_structs.insert(s, sidx);
                        }
                    }
                }
                let arg_sp = self.span_of(arg_expr);
                let coerce_hook = self.coerce_expected_hook;
                arg_expr = coerce_hook(self, arg_expr, exp_ty, arg_sp);
            }
            args.push(arg_expr);
            idx += 1;
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.in_paren_args = self.in_paren_args.saturating_sub(1);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expected_ptr_ty = prev_exp_ptr;
        self.expected_atomic_ty = prev_exp_atomic;
        self.expected_transmute_ty = prev_exp_transmute;
        self.expected_fn_sig = prev_exp_fn;
        let rp = self.expect(TokenKind::RParen, "`)`");
        (args, rp.span.end)
    }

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

    fn coerce_char_lit_to_str(&mut self, arg: ExprId, sp: Span) -> ExprId {
        let ch_opt = match self.table.pod.expr_node(arg).map(|(v, _)| v) {
            Some(ExprView::IntLit(ch)) => Some(ch as u32),
            Some(ExprView::Cast { expr: inner, ty: TypeId::CHAR }) => {
                match self.table.pod.expr_node(inner).map(|(v, _)| v) {
                    Some(ExprView::IntLit(ch)) => Some(ch as u32),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(ch) = ch_opt {
            let mut buf = [0u8; 4];
            let s = char::from_u32(ch).unwrap_or('\0').encode_utf8(&mut buf);
            let sym = self.table.symbols.intern(s);
            return self.table.pod.push_expr(ExprView::StrLit(sym), sp);
        }
        arg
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

    pub(in crate::syntax) fn compound_binop_for_token(kind: TokenKind) -> Option<BinaryOp> {
        match kind {
            TokenKind::PlusEq => Some(BinaryOp::Add),
            TokenKind::MinusEq => Some(BinaryOp::Sub),
            TokenKind::StarEq => Some(BinaryOp::Mul),
            TokenKind::SlashEq => Some(BinaryOp::Div),
            TokenKind::PercentEq => Some(BinaryOp::Rem),
            TokenKind::AmpEq => Some(BinaryOp::BitAnd),
            TokenKind::PipeEq => Some(BinaryOp::BitOr),
            TokenKind::CaretEq => Some(BinaryOp::BitXor),
            TokenKind::ShlEq => Some(BinaryOp::Shl),
            TokenKind::ShrEq => Some(BinaryOp::Shr),
            _ => None,
        }
    }

    pub(in crate::syntax) fn is_assign_or_compound_token(kind: TokenKind) -> bool {
        kind == TokenKind::Eq || Self::compound_binop_for_token(kind).is_some()
    }

    pub(in crate::syntax) fn fold_compound_rhs(
        &mut self,
        op_kind: TokenKind,
        lhs_view: ExprView,
        lhs_span: Span,
        rhs: ExprId,
    ) -> ExprId {
        let Some(raw_bop) = Self::compound_binop_for_token(op_kind) else {
            return rhs;
        };
        let lhs_id = self.table.pod.push_expr(lhs_view, lhs_span);
        let lhs_ty = self.resolve_expr_type(lhs_id);
        let eff_rhs = if lhs_ty == Some(TypeId::F32) {
            self.retype_unsuffixed_float_to_f32(rhs)
        } else if let Some(t) = lhs_ty.filter(|&t| Self::is_64bit_int_ty(t)) {
            self.retype_unsuffixed_int_to_64(rhs, t)
        } else {
            rhs
        };
        let bop = self.resolve_unsigned_binop(raw_bop, lhs_id, eff_rhs);
        let sp = Span::new(lhs_span.start, self.span_of(eff_rhs).end);
        self.table.pod.push_expr(
            ExprView::Binary {
                op: bop,
                lhs: lhs_id,
                rhs: eff_rhs,
            },
            sp,
        )
    }

    pub(in crate::syntax) fn retype_unsuffixed_float_to_f32(&mut self, expr: ExprId) -> ExprId {
        if expr == ExprId::NONE {
            return expr;
        }
        if let Some(&lit_sp) = self.unsuffixed_floats.get(&expr) {
            let lexeme = self
                .source
                .get(lit_sp.start as usize..lit_sp.end as usize)
                .unwrap_or("0.0");
            let bits = parse_f32_bits_from_lexeme(lexeme);
            let pool_idx = self.table.cold.intern_const64(Const64Kind::Float, bits);
            return self.table.pod.push_expr(
                ExprView::FloatLit {
                    is_f64: false,
                    pool_idx,
                },
                lit_sp,
            );
        }
        let Some((view, sp)) = self.table.pod.expr_node(expr) else {
            return expr;
        };
        match view {
            ExprView::UnaryNeg(inner) => {
                let new_inner = self.retype_unsuffixed_float_to_f32(inner);
                if new_inner == inner {
                    expr
                } else {
                    self.table.pod.push_expr(ExprView::UnaryNeg(new_inner), sp)
                }
            }
            ExprView::Binary {
                op,
                lhs,
                rhs,
            } if !matches!(
                op,
                BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::ULt
                    | BinaryOp::ULe
                    | BinaryOp::UGt
                    | BinaryOp::UGe
            ) =>
            {
                let new_lhs = self.retype_unsuffixed_float_to_f32(lhs);
                let new_rhs = self.retype_unsuffixed_float_to_f32(rhs);
                if new_lhs == lhs && new_rhs == rhs {
                    expr
                } else {
                    self.table.pod.push_expr(
                        ExprView::Binary {
                            op,
                            lhs: new_lhs,
                            rhs: new_rhs,
                        },
                        sp,
                    )
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let new_then = self.retype_unsuffixed_float_to_f32(then_expr);
                let new_else = if has_else && else_expr != ExprId::NONE {
                    self.retype_unsuffixed_float_to_f32(else_expr)
                } else {
                    else_expr
                };
                if new_then == then_expr && new_else == else_expr {
                    expr
                } else {
                    self.table.pod.push_expr(
                        ExprView::If {
                            cond,
                            then_expr: new_then,
                            else_expr: new_else,
                            has_else,
                        },
                        sp,
                    )
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } if tail != ExprId::NONE => {
                let new_tail = self.retype_unsuffixed_float_to_f32(tail);
                if new_tail == tail {
                    expr
                } else {
                    self.table.pod.push_expr(
                        ExprView::Block {
                            stmt_start,
                            stmt_len,
                            tail: new_tail,
                        },
                        sp,
                    )
                }
            }
            _ => expr,
        }
    }

    pub(in crate::syntax) fn push_int64_expr(
        &mut self,
        bits: u64,
        ty: TypeId,
        span: Span,
    ) -> ExprId {
        let pool_idx = self.table.cold.intern_const64(Const64Kind::Int, bits);
        let lit = self.table.pod.push_expr(
            ExprView::Int64Lit {
                is_unsigned: ty.is_unsigned(),
                pool_idx,
            },
            span,
        );
        if matches!(ty, TypeId::ISIZE | TypeId::USIZE) {
            self.table
                .pod
                .push_expr(ExprView::Cast { expr: lit, ty }, span)
        } else {
            lit
        }
    }

    pub(in crate::syntax) fn retype_unsuffixed_int_to_64(
        &mut self,
        expr: ExprId,
        target_ty: TypeId,
    ) -> ExprId {
        if expr == ExprId::NONE || !Self::is_64bit_int_ty(target_ty) {
            return expr;
        }
        if self.unsuffixed_ints.remove(&expr) {
            match self.table.pod.expr_node(expr) {
                Some((ExprView::IntLit(v), lit_sp)) => {
                    return self.push_int64_expr((v as i64) as u64, target_ty, lit_sp);
                }
                Some((ExprView::Int64Lit { pool_idx, .. }, lit_sp)) => {
                    let bits = self.table.cold.const64_bits(Const64Kind::Int, pool_idx).unwrap_or(0);
                    return self.push_int64_expr(bits, target_ty, lit_sp);
                }
                _ => {}
            }
        }
        let Some((view, sp)) = self.table.pod.expr_node(expr) else {
            return expr;
        };
        match view {
            ExprView::UnaryNeg(inner) => {
                let new_inner = self.retype_unsuffixed_int_to_64(inner, target_ty);
                if new_inner == inner {
                    expr
                } else {
                    self.table.pod.push_expr(ExprView::UnaryNeg(new_inner), sp)
                }
            }
            ExprView::Binary { op, lhs, rhs }
                if !matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::ULt
                        | BinaryOp::ULe
                        | BinaryOp::UGt
                        | BinaryOp::UGe
                ) =>
            {
                let new_lhs = self.retype_unsuffixed_int_to_64(lhs, target_ty);
                let new_rhs = self.retype_unsuffixed_int_to_64(rhs, target_ty);
                if new_lhs == lhs && new_rhs == rhs {
                    expr
                } else {
                    let eff_op = self.resolve_unsigned_binop(op, new_lhs, new_rhs);
                    self.table.pod.push_expr(
                        ExprView::Binary {
                            op: eff_op,
                            lhs: new_lhs,
                            rhs: new_rhs,
                        },
                        sp,
                    )
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let new_then = self.retype_unsuffixed_int_to_64(then_expr, target_ty);
                let new_else = if has_else && else_expr != ExprId::NONE {
                    self.retype_unsuffixed_int_to_64(else_expr, target_ty)
                } else {
                    else_expr
                };
                if new_then == then_expr && new_else == else_expr {
                    expr
                } else {
                    self.table.pod.push_expr(
                        ExprView::If {
                            cond,
                            then_expr: new_then,
                            else_expr: new_else,
                            has_else,
                        },
                        sp,
                    )
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } if tail != ExprId::NONE => {
                let new_tail = self.retype_unsuffixed_int_to_64(tail, target_ty);
                if new_tail == tail {
                    expr
                } else {
                    self.table.pod.push_expr(
                        ExprView::Block {
                            stmt_start,
                            stmt_len,
                            tail: new_tail,
                        },
                        sp,
                    )
                }
            }
            _ => expr,
        }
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
        if let Some(h) = self.d5_method_hook {
            if let Some(d5) = h(self, expr, mname, method_targs, args, sp) {
                return Some(d5);
            }
        }
        if (self.is_string_expr(expr) || self.is_slice_expr(expr))
            && (mname == "trim"
                || mname == "starts_with"
                || mname == "ends_with"
                || mname == "strip_prefix"
                || mname == "strip_suffix"
                || mname == "chars"
                || mname == "parse")
        {
            if mname == "trim" && args.is_empty() {
                return Some(self.push_recv_call("__rux_str_trim", expr, &[], sp));
            }
            if mname == "chars" && args.is_empty() {
                let cal = if self.is_string_expr(expr) { "String::chars" } else { "str::chars" };
                return Some(self.push_recv_call(cal, expr, &[], sp));
            }
            if mname == "starts_with" && args.len() == 1 {
                let arg0 = self.coerce_char_lit_to_str(args[0], sp);
                return Some(self.push_recv_call("__rux_str_starts_with", expr, &[arg0], sp));
            }
            if mname == "ends_with" && args.len() == 1 {
                let arg0 = self.coerce_char_lit_to_str(args[0], sp);
                return Some(self.push_recv_call("__rux_str_ends_with", expr, &[arg0], sp));
            }
            if matches!(mname, "strip_prefix" | "strip_suffix") && args.len() == 1 {
                let _ = self.ensure_option_enum(TypeId::STR);
                let arg0 = self.coerce_char_lit_to_str(args[0], sp);
                let pfx = if self.is_string_expr(expr) { "String" } else { "str" };
                return Some(self.push_recv_call(&format!("{}::{}", pfx, mname), expr, &[arg0], sp));
            }
            if mname == "parse" && args.is_empty() {
                if method_targs.first().is_some_and(|t| t == "TokenStream" || t == "proc_macro::TokenStream") {
                    return Some(self.push_recv_call("proc_macro::parse_token_stream", expr, &[], sp));
                }
                let targ = method_targs.first().map(|s| s.as_str()).unwrap_or("i32");
                if targ == "f64" {
                    let _ = self.ensure_result_enum(TypeId::F64, TypeId::I32);
                    return Some(self.push_recv_call("__rux_str_parse_f64", expr, &[], sp));
                }
                if targ == "f32" {
                    let _ = self.ensure_result_enum(TypeId::F32, TypeId::I32);
                    return Some(self.push_recv_call("__rux_str_parse_f32", expr, &[], sp));
                }
                if matches!(targ, "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i64" | "isize") {
                    let out_ty = self.parse_type_from_str_by_hook(targ);
                    let _ = self.ensure_result_enum(out_ty, TypeId::I32);
                    let r10 = self.table.pod.push_expr(ExprView::IntLit(10), sp);
                    return Some(self.push_recv_call(&format!("{}::from_str_radix", targ), expr, &[r10], sp));
                }
                if matches!(targ, "i32" | "_") {
                    let _ = ensure_builtin_enum(&mut self.table, "Result");
                    return Some(self.push_recv_call("__rux_str_parse_i32", expr, &[], sp));
                }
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
            if self.is_string_expr(expr) {
                return Some(self.push_recv_call("String::as_str", expr, &[], sp));
            }
            if self
                .resolve_expr_type(expr)
                .is_some_and(|t| t.strip_ref() == TypeId::STR)
            {
                return Some(expr);
            }
            return None;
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
                let is_unsuffixed_int = matches!(
                    self.table.pod.expr_node(args[0]).map(|(v, _)| v),
                    Some(ExprView::IntLit(_))
                );
                if !is_unsuffixed_int {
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
        if (self.is_vec_expr(expr)
            || ((self.is_slice_expr(expr) || self.is_array_expr(expr).is_some())
                && !self.is_string_expr(expr)))
            && ((mname == "get" && args.len() == 1)
                || (matches!(mname, "first" | "last") && args.is_empty()))
        {
            let elem_ty = self.resolve_expr_type(expr).and_then(|t| {
                let bare = t.strip_ref();
                bare.slice_elem_ty().or_else(|| match bare.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                    _ => None,
                })
            });
            if let Some(elem) = elem_ty.filter(|&e| e != TypeId::UNKNOWN) {
                let _ = self.ensure_option_enum(TypeId::ref_of_elem(elem, BorrowKind::Shared));
            } else {
                let _ = ensure_builtin_enum(&mut self.table, "Option");
            }
            return Some(self.push_recv_call(&format!("Vec::{}", mname), expr, args, sp));
        }
        if self.is_map_expr(expr)
            && matches!(
                mname,
                "insert" | "get" | "contains_key" | "remove" | "len" | "is_empty" | "clear"
                    | "keys" | "values"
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
        if self.resolve_expr_type(expr).is_some_and(|t| t.is_raw_ptr())
            && matches!(
                mname,
                "add" | "sub" | "offset" | "byte_add" | "byte_sub" | "is_null" | "read" | "write"
            )
        {
            return Some(self.push_recv_call(&format!("ptr::{}", mname), expr, args, sp));
        }
        if let Some((inner_ty, _)) = self
            .resolve_expr_type(expr)
            .and_then(|t| t.strip_ref().atomic_info())
        {
            if matches!(
                mname,
                "load"
                    | "store"
                    | "swap"
                    | "fetch_add"
                    | "fetch_sub"
                    | "fetch_and"
                    | "fetch_or"
                    | "fetch_xor"
                    | "compare_exchange"
                    | "compare_exchange_weak"
                    | "into_inner"
            ) {
                if matches!(mname, "compare_exchange" | "compare_exchange_weak") {
                    let _ = self.ensure_result_enum(inner_ty, inner_ty);
                }
                return Some(self.push_recv_call(&format!("atomic::{}", mname), expr, args, sp));
            }
        }
        if self.resolve_expr_type(expr).is_some_and(|t| t.is_integer()) {
            let bit_op = match (mname, args.len()) {
                ("leading_zeros", 0) => Some("intrinsic::ctlz"),
                ("trailing_zeros", 0) => Some("intrinsic::cttz"),
                ("count_ones", 0) => Some("intrinsic::ctpop"),
                ("swap_bytes", 0) => Some("intrinsic::bswap"),
                ("rotate_left", 1) => Some("intrinsic::rol"),
                ("rotate_right", 1) => Some("intrinsic::ror"),
                _ => None,
            };
            if let Some(callee) = bit_op {
                return Some(self.push_recv_call(callee, expr, args, sp));
            }
        }
        if let Some(ext_lowered) = self.try_lower_adt_method_call_ext(expr, mname, args, sp) {
            return Some(ext_lowered);
        }
        if matches!(mname, "copied" | "cloned" | "as_ref" | "as_mut" | "as_deref") && args.is_empty() {
            return Some(expr);
        }
        if matches!(
            mname,
            "is_some" | "is_none" | "is_ok" | "is_err" | "unwrap" | "unwrap_or" | "expect"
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
        let eff_ty = self.unwrap_resolved_cold_ty(ty);
        if ty.is_impl_trait() && eff_ty != ty {
            ty = eff_ty;
        }
        if eff_ty.is_fn_ptr() {
            self.fn_ptr_vars.insert(name, eff_ty);
        } else if let Some(cidx) = eff_ty.closure_idx() {
            if let Some(meta) = self.table.cold.closure_meta(cidx).cloned() {
                let fn_sym = if meta.call_fn_name != SymbolId::NONE {
                    meta.call_fn_name
                } else if meta.call_mut_fn_name != SymbolId::NONE {
                    meta.call_mut_fn_name
                } else {
                    meta.call_once_fn_name
                };
                let fn_name = self.table.symbols.resolve(fn_sym).to_string();
                let fn_ptr_adapter = (meta.fn_ptr_adapter_name != SymbolId::NONE)
                    .then(|| self.table.symbols.resolve(meta.fn_ptr_adapter_name).to_string());
                self.closure_vars.insert(
                    name,
                    crate::syntax::state::ClosureBinding {
                        fn_name,
                        env_struct_idx: meta.env_struct_idx,
                        closure_idx: cidx,
                        fn_ptr_adapter,
                    },
                );
                if let Some(sidx) = meta.env_struct_idx {
                    self.local_structs.insert(name, sidx);
                }
            }
        }
        if let TypeKind::Struct(sidx) = eff_ty.classify() {
            self.local_structs.insert(name, sidx);
            if let Some(&(cidx, _, ref fn_name)) = self.closure_env_by_struct.get(&sidx) {
                self.closure_vars.insert(
                    name,
                    crate::syntax::state::ClosureBinding {
                        fn_name: fn_name.clone(),
                        env_struct_idx: Some(sidx),
                        closure_idx: cidx,
                        fn_ptr_adapter: None,
                    },
                );
            }
        } else if let TypeKind::Union(uidx) = eff_ty.classify() {
            self.local_unions.insert(name, uidx);
        } else if let TypeKind::Enum(eidx) = eff_ty.classify() {
            self.local_enums.insert(name, eidx);
        } else if let Some((ExprView::UnionInit { union_name, .. }, _)) =
            self.table.pod.expr_node(init)
        {
            if let Some((uidx, _)) = self.lookup_union(union_name) {
                self.local_unions.insert(name, uidx);
                if ty == TypeId::UNKNOWN {
                    ty = TypeId::union_type(uidx as u32);
                }
            }
        } else if !eff_ty.is_future_sm() && !eff_ty.is_pin() {
            if let Some(sidx) = self.infer_expr_struct_idx(init) {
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
        let is_untyped_set_call = !had_explicit_ty
            && matches!(
                self.table.pod.expr_node(init).map(|(v, _)| v),
                Some(ExprView::Call { callee, .. })
                    if self.table.symbols.resolve(callee) == "std::collections::HashSet::new"
            );
        if is_untyped_set_call {
            self.untyped_set_vars.insert(name);
            self.scoped_scalars.remove(&name);
        } else {
            self.untyped_set_vars.remove(&name);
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
            && !self.local_unions.contains_key(&name)
            && !self.vec_vars.contains_key(&name)
            && !self.array_vars.contains_key(&name)
            && !self.map_vars.contains_key(&name)
            && !self.string_vars.contains(&name)
            && !self.slice_vars.contains(&name)
            && !self.fn_ptr_vars.contains_key(&name)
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
}
