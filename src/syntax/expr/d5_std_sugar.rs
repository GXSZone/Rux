//! Wave D5 self-hosting standard-library method and intrinsic sugar helpers for `rux::syntax`.

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;

fn is_sync_guard_name(sn: &str) -> bool {
    sn.starts_with("RwLockReadGuard__")
        || sn.starts_with("RwLockWriteGuard__")
        || sn.starts_with("MutexGuard__")
        || sn.contains("::RwLockReadGuard__")
        || sn.contains("::RwLockWriteGuard__")
        || sn.contains("::MutexGuard__")
}

impl<'a> PodParser<'a> {
    pub(super) fn alloc_unique_arm_span(&mut self, start: u32, end: u32) -> Span {
        let s = start.wrapping_add(self.synth_span_offset);
        let e = end.wrapping_add(self.synth_span_offset);
        if self.used_arm_spans.insert((s, e)) {
            Span::new(s, e)
        } else {
            self.table.cold.alloc_synthetic_arm_spans(Span::new(s, e)).0
        }
    }

    pub(super) fn try_deref_guard_for_method(
        &mut self,
        mut expr: ExprId,
        struct_prefix: &mut String,
        mname: &str,
        sp: Span,
    ) -> ExprId {
        if is_sync_guard_name(struct_prefix) && !self.has_method_or_template(struct_prefix, mname) {
            let ptr_field = self.table.symbols.intern("data_ptr");
            let ptr_e = self.table.pod.push_expr(ExprView::FieldAccess { base: expr, field: ptr_field }, sp);
            let deref_e = self.table.pod.push_expr(ExprView::Deref(ptr_e), sp);
            expr = self.table.pod.push_expr(ExprView::UnsafeBlock(deref_e), sp);
            if let Some(inner_pfx) = self
                .infer_expr_struct_idx(expr)
                .and_then(|sidx| self.table.structs.get(sidx))
                .map(|sd| self.table.symbols.resolve(sd.name).to_string())
            {
                *struct_prefix = inner_pfx;
            }
        }
        expr
    }

    pub(super) fn try_deref_guard_for_field(
        &mut self,
        expr: ExprId,
        field_name: &str,
        sp: Span,
    ) -> ExprId {
        let is_guard = !matches!(field_name, "lock_ptr" | "data_ptr")
            && self
                .infer_expr_struct_idx(expr)
                .and_then(|sidx| self.table.structs.get(sidx))
                .is_some_and(|sd| is_sync_guard_name(self.table.symbols.resolve(sd.name)));
        if !is_guard {
            return expr;
        }
        let ptr_field = self.table.symbols.intern("data_ptr");
        let ptr_e = self.table.pod.push_expr(ExprView::FieldAccess { base: expr, field: ptr_field }, sp);
        let deref_e = self.table.pod.push_expr(ExprView::Deref(ptr_e), sp);
        self.table.pod.push_expr(ExprView::UnsafeBlock(deref_e), sp)
    }

    pub(super) fn try_lower_d5_intrinsic_call(
        &mut self,
        full_name: &str,
        explicit_targs: &[String],
        args: &[ExprId],
        span: Span,
    ) -> Option<ExprId> {
        if let Some(from_e) = self.try_lower_int_from_call(full_name, args, span) {
            return Some(from_e);
        }
        if args.len() == 1 {
            if let Some((dst_ty, max_u64, signed_dst)) = match full_name {
                "u8::try_from" => Some((TypeId::U8, u8::MAX as u64, false)),
                "u16::try_from" => Some((TypeId::U16, u16::MAX as u64, false)),
                "u32::try_from" => Some((TypeId::U32, u32::MAX as u64, false)),
                "u64::try_from" => Some((TypeId::U64, u64::MAX, false)),
                "usize::try_from" => Some((TypeId::USIZE, usize::MAX as u64, false)),
                "i32::try_from" => Some((TypeId::I32, i32::MAX as u64, true)),
                "i64::try_from" => Some((TypeId::I64, i64::MAX as u64, true)),
                _ => None,
            } {
                return Some(self.build_int_try_from_expr(args[0], dst_ty, max_u64, signed_dst, span));
            }
        }
        if args.len() == 2 && matches!(full_name, "std::ptr::eq" | "core::ptr::eq" | "ptr::eq") {
            let cal = self.table.symbols.intern("__rux_ptr_eq");
            let (ls, ac) = self.table.pod.push_expr_list(&[args[0], args[1]]);
            return Some(self.table.pod.push_expr(
                ExprView::Call { callee: cal, list_start: ls, arg_count: ac },
                span,
            ));
        }
        if args.len() == 1
            && matches!(full_name, "std::ptr::read_unaligned" | "core::ptr::read_unaligned" | "ptr::read_unaligned")
        {
            let deref = self.table.pod.push_expr(ExprView::Deref(args[0]), span);
            return Some(self.table.pod.push_expr(ExprView::UnsafeBlock(deref), span));
        }
        if args.len() == 1 && matches!(full_name, "std::cmp::Reverse" | "core::cmp::Reverse" | "Reverse") {
            let targs = if !explicit_targs.is_empty() {
                explicit_targs.to_vec()
            } else {
                vec![self.infer_expr_type_src(args[0])]
            };
            let tmpl = if self.generic_templates.contains_key("std::cmp::Reverse") {
                "std::cmp::Reverse"
            } else {
                "Reverse"
            };
            if let Some(mangled) = self.ensure_monomorphized(tmpl, &targs) {
                let ssym = self.table.symbols.intern(&mangled);
                let (ls, ll) = self.table.pod.push_expr_list(&[args[0]]);
                return Some(self.table.pod.push_expr(
                    ExprView::StructInit { struct_name: ssym, list_start: ls, list_len: ll },
                    span,
                ));
            }
        }
        if args.len() == 1 && matches!(full_name, "std::iter::repeat" | "core::iter::repeat" | "iter::repeat") {
            let cal = self.table.symbols.intern("__rux_iter_repeat");
            let (ls, ac) = self.table.pod.push_expr_list(&[args[0]]);
            return Some(self.table.pod.push_expr(
                ExprView::Call { callee: cal, list_start: ls, arg_count: ac },
                span,
            ));
        }
        if args.is_empty()
            && explicit_targs.is_empty()
            && matches!(full_name, "std::collections::HashSet::new" | "HashSet::new")
        {
            if let Some(exp_ty) = self.expected_transmute_ty {
                if let TypeKind::Struct(sidx) = exp_ty.strip_ref().classify() {
                    let sname = self.table.symbols.resolve(self.table.structs[sidx].name).to_string();
                    if sname.rsplit("::").next().unwrap_or(&sname).starts_with("HashSet__") {
                        let cal = self.table.symbols.intern(&format!("{}::new", sname));
                        return Some(self.table.pod.push_expr(
                            ExprView::Call { callee: cal, list_start: 0, arg_count: 0 },
                            span,
                        ));
                    }
                }
            }
            let cal = self.table.symbols.intern("std::collections::HashSet::new");
            return Some(self.table.pod.push_expr(
                ExprView::Call { callee: cal, list_start: 0, arg_count: 0 },
                span,
            ));
        }
        None
    }

    fn build_int_try_from_expr(
        &mut self,
        arg: ExprId,
        dst_ty: TypeId,
        max_u64: u64,
        signed_dst: bool,
        sp: Span,
    ) -> ExprId {
        let src_ty = self.resolve_expr_type(arg).map(|t| t.strip_ref()).unwrap_or(TypeId::I32);
        let eidx = self.ensure_result_enum(dst_ty, TypeId::UNIT);
        let enum_name = self.table.enums[eidx].name;
        let ok_sym = self.table.symbols.intern("Ok");
        let err_sym = self.table.symbols.intern("Err");
        let val_sym = self.fresh_synth_sym("tf_v");
        let let_st = (StmtView::Let { name: val_sym, mutable: false, ty: src_ty, init: arg }, sp);
        let v_var = self.table.pod.push_expr(ExprView::Var(val_sym), sp);

        let src_signed = matches!(src_ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::ISIZE);
        let zero = self.push_cast_int_lit(0, src_ty, sp);
        let mut cond = if !signed_dst && src_signed {
            self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ge, lhs: v_var, rhs: zero }, sp)
        } else {
            self.table.pod.push_expr(ExprView::BoolLit(true), sp)
        };
        let src_bits = match src_ty {
            TypeId::I8 | TypeId::U8 => 8,
            TypeId::I16 | TypeId::U16 => 16,
            TypeId::I32 | TypeId::U32 => 32,
            _ => 64,
        };
        let dst_bits = match dst_ty {
            TypeId::U8 => 8,
            TypeId::U16 => 16,
            TypeId::I32 | TypeId::U32 => 32,
            _ => 64,
        };
        if src_bits > dst_bits || (!src_signed && signed_dst && src_bits == dst_bits) {
            let max_e = self.push_cast_u64_lit(max_u64, src_ty, sp);
            let le_op = if src_signed { BinaryOp::Le } else { BinaryOp::ULe };
            let upper = self.table.pod.push_expr(ExprView::Binary { op: le_op, lhs: v_var, rhs: max_e }, sp);
            cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: cond, rhs: upper }, sp);
        }

        let cast_e = self.table.pod.push_expr(ExprView::Cast { expr: v_var, ty: dst_ty }, sp);
        let (ok_ls, ok_len) = self.table.pod.push_expr_list(&[cast_e]);
        let ok_e = self.table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: ok_sym, list_start: ok_ls, payload_len: ok_len as u8 },
            sp,
        );
        let unit_e = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        let (err_ls, err_len) = self.table.pod.push_expr_list(&[unit_e]);
        let err_e = self.table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: err_sym, list_start: err_ls, payload_len: err_len as u8 },
            sp,
        );
        let tail = self.table.pod.push_expr(
            ExprView::If { cond, then_expr: ok_e, else_expr: err_e, has_else: true },
            sp,
        );
        let (ss, sl) = self.table.pod.push_stmts(&[let_st]);
        self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp)
    }

    /// Rewrites `fs::write` / `std::fs::write` to runtime `std::fs::write` when arguments are non-literals.
    pub(super) fn rewrite_runtime_fs_write(
        &mut self,
        name: &str,
        args: &mut [ExprId],
        sp: Span,
    ) -> Option<String> {
        if !matches!(name, "fs_write" | "std::fs::write") || args.len() != 2 {
            return None;
        }
        let lit0 = matches!(self.table.pod.expr_node(args[0]), Some((ExprView::StrLit(_), _)));
        let lit1 = matches!(self.table.pod.expr_node(args[1]), Some((ExprView::StrLit(_), _)));
        if lit0 && lit1 {
            return None;
        }
        for a in args.iter_mut() {
            if self.is_string_expr(*a) {
                *a = self.push_recv_call("String::as_str", *a, &[], sp);
            }
        }
        Some("std::fs::write".to_string())
    }

    pub(in crate::syntax) fn try_lower_d5_method_call(
        &mut self,
        expr: ExprId,
        mname: &str,
        _method_targs: &[String],
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if mname == "bytes" && args.is_empty() && (self.is_string_expr(expr) || self.is_slice_expr(expr)) {
            return Some(if self.is_string_expr(expr) {
                self.push_recv_call("String::as_bytes", expr, &[], sp)
            } else {
                expr
            });
        }
        if mname == "take_while" && args.len() == 1 && self.is_slice_expr(expr) {
            return Some(self.push_recv_call("__rux_slice_take_while", expr, args, sp));
        }
        if mname == "all" && args.len() == 1 && self.is_slice_expr(expr) {
            if let Some(lowered) = self.lower_slice_bytes_all(expr, args[0], sp) {
                return Some(lowered);
            }
        }
        if mname == "expect" && args.len() == 1 {
            if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(expr) {
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "fs_write" | "__rux_fs_write" | "std::fs::write" | "fs::write") {
                    let rc_sym = self.fresh_synth_sym("fsw_rc");
                    let st0 = (StmtView::Let { name: rc_sym, mutable: false, ty: TypeId::I32, init: expr }, sp);
                    let rc_v = self.table.pod.push_expr(ExprView::Var(rc_sym), sp);
                    let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                    let fail = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: rc_v, rhs: z }, sp);
                    let ab = self.table.symbols.intern("intrinsic::abort");
                    let ac = self.table.pod.push_expr(ExprView::Call { callee: ab, list_start: 0, arg_count: 0 }, sp);
                    let ab_call = self.table.pod.push_expr(ExprView::UnsafeBlock(ac), sp);
                    let (ts, tl) = self.table.pod.push_stmts(&[(StmtView::Expr(ab_call), sp)]);
                    let if_st = (StmtView::IfStmt { cond: fail, then_start: ts, then_len: tl as u16, else_len: 0 }, sp);
                    let (ss, sl) = self.table.pod.push_stmts(&[st0, if_st]);
                    let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                    return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
                }
            }
        }
        if self.is_vec_expr(expr) {
            if (mname == "shrink_to_fit" && args.is_empty()) || (mname == "reserve" && args.len() == 1) {
                return Some(self.table.pod.push_expr(ExprView::IntLit(0), sp));
            }
            if matches!(mname, "extend_from_slice" | "extend") && args.len() == 1 {
                if let Some(ext) = self.try_lower_vec_extend_from_slice(expr, args[0], sp) {
                    return Some(ext);
                }
            }
            if mname == "count" && args.is_empty() {
                return Some(self.push_recv_call("Vec::len", expr, &[], sp));
            }
            if mname == "swap_remove" && args.len() == 1 {
                return Some(self.push_recv_call("__rux_vec_swap_remove", expr, args, sp));
            }
            if mname == "swap" && args.len() == 2 {
                return Some(self.push_recv_call("__rux_vec_swap", expr, args, sp));
            }
            if mname == "sort_by_key" && args.len() == 1 {
                if let Some(lowered) = self.lower_vec_sort_by_key(expr, args[0], sp) {
                    return Some(lowered);
                }
            }
            if mname == "resize_with" && args.len() == 2 {
                return self.lower_vec_resize_with(expr, args[0], args[1], sp);
            }
            if mname == "resize" && args.len() == 2 {
                return self.try_lower_vec_resize(expr, args[0], args[1], sp);
            }
            if mname == "next" && args.is_empty() {
                let elem_ty = self
                    .resolve_expr_type(expr)
                    .and_then(|t| match t.strip_ref().classify() {
                        TypeKind::Vec(et) => Some(et),
                        _ => None,
                    });
                if elem_ty == Some(TypeId::CHAR) {
                    return Some(self.lower_vec_char_next(expr, sp));
                }
            }
        }

        if let Some((ExprView::Var(set_sym), _)) = self.table.pod.expr_node(expr) {
            if self.untyped_set_vars.contains(&set_sym)
                && matches!(mname, "insert" | "contains" | "remove" | "take" | "extend")
                && args.len() == 1
            {
                if let Some(sidx) = self.resolve_untyped_hashset_call(set_sym, mname, args[0]) {
                    let sname = self.table.symbols.resolve(self.table.structs[sidx].name).to_string();
                    return Some(self.push_recv_call(&format!("{}::{}", sname, mname), expr, args, sp));
                }
            }
        }
        if let Some((ExprView::Call { callee, list_start, arg_count }, _)) = self.table.pod.expr_node(expr) {
            let cname = self.table.symbols.resolve(callee);
            if matches!(cname, "Vec::iter" | "Vec::iter_mut" | "Slice::iter" | "Slice::iter_mut")
                && arg_count == 1
                && args.len() == 1
                && matches!(mname, "position" | "find" | "any" | "all")
            {
                let coll_arg = self.table.pod.expr_list(list_start, arg_count)[0];
                let is_mut = cname.ends_with("iter_mut");
                if let Some(lowered) = self.lower_iter_pred_terminal(coll_arg, is_mut, mname, args[0], sp) {
                    return Some(lowered);
                }
            } else if cname == "__rux_slice_take_while" && mname == "count" && args.is_empty() && arg_count == 2 {
                let tw_args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                if let Some(lowered) = self.lower_slice_bytes_take_while_count(tw_args[0], tw_args[1], sp) {
                    return Some(lowered);
                }
            } else if cname == "__rux_iter_repeat" && mname == "take" && args.len() == 1 && arg_count == 1 {
                let ch = self.table.pod.expr_list(list_start, arg_count)[0];
                let tcal = self.table.symbols.intern("__rux_iter_repeat_take");
                let (ls, ac) = self.table.pod.push_expr_list(&[ch, args[0]]);
                return Some(self.table.pod.push_expr(ExprView::Call { callee: tcal, list_start: ls, arg_count: ac }, sp));
            } else if cname == "__rux_iter_repeat_take" && mname == "collect" && args.is_empty() && arg_count == 2 {
                let rp_args = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let scal = self.table.symbols.intern("__rux_str_repeat_char");
                let (ls, ac) = self.table.pod.push_expr_list(&rp_args);
                return Some(self.table.pod.push_expr(ExprView::Call { callee: scal, list_start: ls, arg_count: ac }, sp));
            } else if matches!(
                cname,
                "str::chars"
                    | "String::chars"
                    | "std::str::chars"
                    | "str::lines"
                    | "String::lines"
                    | "std::str::lines"
                    | "str::split"
                    | "String::split"
                    | "std::str::split"
            ) && mname == "collect"
                && args.is_empty()
            {
                return Some(expr);
            }
        }

        if mname == "into" && args.is_empty() {
            if self.is_string_expr(expr) {
                return Some(expr);
            }
            if self.is_slice_expr(expr) {
                return Some(self.push_recv_call("String::from", expr, &[], sp));
            }
        }
        if mname == "is_char_boundary" && args.len() == 1 && (self.is_string_expr(expr) || self.is_slice_expr(expr)) {
            return Some(self.push_recv_call("__rux_str_is_char_boundary", expr, args, sp));
        }
        if mname == "get" && args.len() == 1 && (self.is_string_expr(expr) || self.is_slice_expr(expr)) {
            if let Some(sub) = self.try_lower_slice_range_get(expr, args[0], sp) {
                return Some(sub);
            }
        }
        if mname == "copy_from_slice" && args.len() == 1 {
            if let Some(copied) = self.try_lower_copy_from_slice(expr, args[0], sp) {
                return Some(copied);
            }
        }
        if mname == "into_iter" && args.is_empty() && (self.is_vec_expr(expr) || self.is_array_expr(expr).is_some()) {
            return Some(expr);
        }
        let recv_bare = self.resolve_expr_type(expr).map(|t| t.strip_ref());
        if let Some(rty) = recv_bare.filter(|t| t.is_integer()) {
            if let Some(lowered) = self.lower_int_d5_method(expr, rty, mname, args, sp) {
                return Some(lowered);
            }
        }
        if recv_bare == Some(TypeId::CHAR) {
            if mname == "len_utf8" && args.is_empty() {
                return Some(self.lower_char_len_utf8(expr, sp));
            }
            if let Some(lowered) = self.lower_ascii_char_or_u8_method(expr, true, mname, args, sp) {
                return Some(lowered);
            }
        }
        if recv_bare == Some(TypeId::F64) && args.is_empty() {
            match mname {
                "fract" => return Some(self.push_recv_call("__rux_f64_fract", expr, &[], sp)),
                "is_finite" => return Some(self.push_recv_call("__rux_f64_is_finite", expr, &[], sp)),
                "to_string" => return Some(self.push_recv_call("__rux_f64_to_string", expr, &[], sp)),
                _ => {}
            }
        }
        if mname == "into_inner"
            && args.is_empty()
            && !recv_bare.is_some_and(|t| t.atomic_info().is_some())
        {
            return Some(expr);
        }
        if mname == "to_string" && args.is_empty() {
            let type_name = self.infer_expr_struct_idx(expr)
                .and_then(|sidx| self.table.structs.get(sidx))
                .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                .or_else(|| match recv_bare?.classify() {
                    TypeKind::Enum(eidx) => self.table.enums.get(eidx)
                        .map(|ed| self.table.symbols.resolve(ed.name).to_string()),
                    _ => None,
                });
            if let Some(sname) = type_name {
                if !self.has_method_or_template(&sname, "to_string") && self.has_method_or_template(&sname, "to_json_string") {
                    let cal = format!("{}::to_json_string", sname);
                    return Some(self.push_recv_call(&cal, expr, &[], sp));
                }
            }
        }
        None
    }

    fn lower_vec_resize_with(&mut self, vec_expr: ExprId, new_len: ExprId, init_fn: ExprId, sp: Span) -> Option<ExprId> {
        let len_e = self.push_recv_call("Vec::len", vec_expr, &[], sp);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: len_e, rhs: new_len }, sp);
        let elem_expr = match self.table.pod.expr_node(init_fn).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) if self.table.symbols.resolve(sym) == "Vec::new" => {
                let cal = self.table.symbols.intern("Vec::new");
                self.table.pod.push_expr(ExprView::Call { callee: cal, list_start: 0, arg_count: 0 }, sp)
            }
            Some(ExprView::Closure { closure_idx, .. }) => {
                let meta = self.table.cold.closure_meta(closure_idx)?.clone();
                let cal = meta.call_fn_name;
                self.table.pod.push_expr(ExprView::Call { callee: cal, list_start: 0, arg_count: 0 }, sp)
            }
            _ => self.table.pod.push_expr(ExprView::FnPtrCall { fn_expr: init_fn, list_start: 0, arg_count: 0 }, sp),
        };
        let push_call = self.push_recv_call("Vec::push", vec_expr, &[elem_expr], sp);
        let (bs, bl) = self.table.pod.push_stmts(&[(StmtView::Expr(push_call), sp)]);
        let w_st = (StmtView::While { cond, body_start: bs, body_len: bl as u32 }, sp);
        let (ss, sl) = self.table.pod.push_stmts(&[w_st]);
        let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    /// Pops element 0 from a `Vec<char>` via `__rux_vec_pop_front_char` when non-empty.
    fn lower_vec_char_next(&mut self, vec_expr: ExprId, sp: Span) -> ExprId {
        let eidx = self.ensure_option_enum(TypeId::CHAR);
        let enum_name = self.table.enums[eidx].name;
        let some_sym = self.table.symbols.intern("Some");
        let none_sym = self.table.symbols.intern("None");
        let len_e = self.push_recv_call("Vec::len", vec_expr, &[], sp);
        let zero = self.push_cast_int_lit(0, TypeId::USIZE, sp);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Gt, lhs: len_e, rhs: zero }, sp);
        let ch0 = self.push_recv_call("__rux_vec_pop_front_char", vec_expr, &[], sp);
        let (sls, sln) = self.table.pod.push_expr_list(&[ch0]);
        let some_e = self.table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: some_sym, list_start: sls, payload_len: sln as u8 },
            sp,
        );
        let none_e = self.table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 },
            sp,
        );
        self.table.pod.push_expr(ExprView::If { cond, then_expr: some_e, else_expr: none_e, has_else: true }, sp)
    }

    /// Lowers `&[u8].take_while(pred).count()` (`is_all = false`) or `&[u8].all(pred)` (`is_all = true`).
    fn lower_slice_bytes_pred_loop(
        &mut self,
        slice_e: ExprId,
        pred: ExprId,
        is_all: bool,
        sp: Span,
    ) -> Option<ExprId> {
        let idx_sym = self.fresh_synth_sym("sb_i");
        let run_sym = self.fresh_synth_sym("sb_run");
        let z = self.push_cast_int_lit(0, TypeId::USIZE, sp);
        let t_lit = self.table.pod.push_expr(ExprView::BoolLit(true), sp);
        let f_lit = self.table.pod.push_expr(ExprView::BoolLit(false), sp);
        let st_i = (StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::USIZE, init: z }, sp);
        let st_run = (StmtView::Let { name: run_sym, mutable: true, ty: TypeId::BOOL, init: t_lit }, sp);
        let i_v = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let run_v = self.table.pod.push_expr(ExprView::Var(run_sym), sp);
        let len_e = self.table.pod.push_expr(ExprView::SliceLen(slice_e), sp);
        let in_b = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: i_v, rhs: len_e }, sp);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: run_v, rhs: in_b }, sp);
        let cur_b = self.table.pod.push_expr(ExprView::SliceIndex { base: slice_e, index: i_v }, sp);
        let b_sym = self.fresh_synth_sym("sb_b");
        let st_b = (StmtView::Let { name: b_sym, mutable: false, ty: TypeId::U8, init: cur_b }, sp);
        let b_ref = self.table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: b_sym }, sp);
        let (pred_call, opt_env_st) = self.invoke_d5_pred(pred, b_ref, sp)?;
        let one = self.push_cast_int_lit(1, TypeId::USIZE, sp);
        let ni = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_v, rhs: one }, sp);
        let inc_st = (StmtView::Assign { target: idx_sym, value: ni }, sp);
        let stop_st = (StmtView::Assign { target: run_sym, value: f_lit }, sp);
        let (ts, _) = self.table.pod.push_stmts(&[inc_st, stop_st]);
        let if_st = (StmtView::IfStmt { cond: pred_call, then_start: ts, then_len: 1, else_len: 1 }, sp);
        let mut init_stmts = vec![st_i, st_run];
        if let Some(est) = opt_env_st {
            init_stmts.push(est);
        }
        let (bs, bl) = self.table.pod.push_stmts(&[st_b, if_st]);
        let w_st = (StmtView::While { cond, body_start: bs, body_len: bl as u32 }, sp);
        init_stmts.push(w_st);
        let (ss, sl) = self.table.pod.push_stmts(&init_stmts);
        let tail = if is_all { run_v } else { i_v };
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    fn lower_slice_bytes_take_while_count(&mut self, slice_e: ExprId, pred: ExprId, sp: Span) -> Option<ExprId> {
        self.lower_slice_bytes_pred_loop(slice_e, pred, false, sp)
    }

    fn lower_slice_bytes_all(&mut self, slice_e: ExprId, pred: ExprId, sp: Span) -> Option<ExprId> {
        self.lower_slice_bytes_pred_loop(slice_e, pred, true, sp)
    }

    fn lower_char_len_utf8(&mut self, ch_expr: ExprId, sp: Span) -> ExprId {
        let u = self.table.pod.push_expr(ExprView::Cast { expr: ch_expr, ty: TypeId::U32 }, sp);
        let l1 = self.push_cast_int_lit(0x80, TypeId::U32, sp);
        let l2 = self.push_cast_int_lit(0x800, TypeId::U32, sp);
        let l3 = self.push_cast_int_lit(0x10000, TypeId::U32, sp);
        let c1 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: u, rhs: l1 }, sp);
        let c2 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: u, rhs: l2 }, sp);
        let c3 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: u, rhs: l3 }, sp);
        let r1 = self.push_cast_int_lit(1, TypeId::USIZE, sp);
        let r2 = self.push_cast_int_lit(2, TypeId::USIZE, sp);
        let r3 = self.push_cast_int_lit(3, TypeId::USIZE, sp);
        let r4 = self.push_cast_int_lit(4, TypeId::USIZE, sp);
        let e3 = self.table.pod.push_expr(ExprView::If { cond: c3, then_expr: r3, else_expr: r4, has_else: true }, sp);
        let e2 = self.table.pod.push_expr(ExprView::If { cond: c2, then_expr: r2, else_expr: e3, has_else: true }, sp);
        self.table.pod.push_expr(ExprView::If { cond: c1, then_expr: r1, else_expr: e2, has_else: true }, sp)
    }

    fn try_lower_slice_range_get(&mut self, recv: ExprId, range_arg: ExprId, sp: Span) -> Option<ExprId> {
        let Some((ExprView::Call { callee, list_start, arg_count }, _)) = self.table.pod.expr_node(range_arg) else {
            return None;
        };
        if self.table.symbols.resolve(callee) != "__rux_range" || arg_count != 2 {
            return None;
        }
        let rng = self.table.pod.expr_list(list_start, arg_count).to_vec();
        let (lo_e, hi_e) = (rng[0], rng[1]);
        let rty = self.resolve_expr_type(recv).map(|t| t.strip_ref()).unwrap_or(TypeId::BYTES);
        let out_ty = if rty == TypeId::STRING || rty == TypeId::STR { TypeId::STR } else { TypeId::BYTES };
        let eidx = self.ensure_option_enum(out_ty);
        let enum_name = self.table.enums[eidx].name;
        let some_sym = self.table.symbols.intern("Some");
        let none_sym = self.table.symbols.intern("None");

        let lo_sym = self.fresh_synth_sym("sg_lo");
        let hi_sym = self.fresh_synth_sym("sg_hi");
        let st0 = (StmtView::Let { name: lo_sym, mutable: false, ty: TypeId::USIZE, init: lo_e }, sp);
        let st1 = (StmtView::Let { name: hi_sym, mutable: false, ty: TypeId::USIZE, init: hi_e }, sp);
        let lo_v = self.table.pod.push_expr(ExprView::Var(lo_sym), sp);
        let hi_v = self.table.pod.push_expr(ExprView::Var(hi_sym), sp);
        let len_e = if self.is_string_expr(recv) {
            self.push_recv_call("String::len", recv, &[], sp)
        } else {
            self.table.pod.push_expr(ExprView::SliceLen(recv), sp)
        };
        let c1 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULe, lhs: lo_v, rhs: hi_v }, sp);
        let c2 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULe, lhs: hi_v, rhs: len_e }, sp);
        let mut cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: c1, rhs: c2 }, sp);
        if out_ty == TypeId::STR {
            let b1 = self.push_recv_call("__rux_str_is_char_boundary", recv, &[lo_v], sp);
            let b2 = self.push_recv_call("__rux_str_is_char_boundary", recv, &[hi_v], sp);
            let b12 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: b1, rhs: b2 }, sp);
            cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: cond, rhs: b12 }, sp);
        }
        let sub_e = self.table.pod.push_expr(ExprView::SubSlice { base: recv, start: lo_v, end: hi_v }, sp);
        let (sls, sln) = self.table.pod.push_expr_list(&[sub_e]);
        let some_e = self.table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: some_sym, list_start: sls, payload_len: sln as u8 },
            sp,
        );
        let none_e = self.table.pod.push_expr(
            ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 },
            sp,
        );
        let tail = self.table.pod.push_expr(ExprView::If { cond, then_expr: some_e, else_expr: none_e, has_else: true }, sp);
        let (ss, sl) = self.table.pod.push_stmts(&[st0, st1]);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    fn try_lower_copy_from_slice(&mut self, dst: ExprId, src: ExprId, sp: Span) -> Option<ExprId> {
        let src_sym = self.fresh_synth_sym("cfs_src");
        let idx_sym = self.fresh_synth_sym("cfs_i");
        let src_ty = self.resolve_expr_type(src).unwrap_or(TypeId::BYTES);
        let st_src = (StmtView::Let { name: src_sym, mutable: false, ty: src_ty, init: src }, sp);
        let zero = self.push_cast_int_lit(0, TypeId::USIZE, sp);
        let st_i = (StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::USIZE, init: zero }, sp);
        let src_v = self.table.pod.push_expr(ExprView::Var(src_sym), sp);
        let i_v = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let src_len = self.table.pod.push_expr(ExprView::SliceLen(src_v), sp);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: i_v, rhs: src_len }, sp);
        let rhs_elem = self.table.pod.push_expr(ExprView::SliceIndex { base: src_v, index: i_v }, sp);

        let assign_st = match self.table.pod.expr_node(dst).map(|(v, _)| v) {
            Some(ExprView::SubSlice { base, start, .. }) => {
                let ExprView::Var(base_sym) = self.table.pod.expr_node(base).map(|(v, _)| v)? else {
                    return None;
                };
                let dst_idx = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: start, rhs: i_v }, sp);
                (StmtView::IndexAssign { base: base_sym, index: dst_idx, value: rhs_elem }, sp)
            }
            _ => {
                let ExprView::Var(arr_sym) = self.table.pod.expr_node(dst).map(|(v, _)| v)? else {
                    return None;
                };
                (StmtView::IndexAssign { base: arr_sym, index: i_v, value: rhs_elem }, sp)
            }
        };
        let one = self.push_cast_int_lit(1, TypeId::USIZE, sp);
        let next_i = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_v, rhs: one }, sp);
        let inc_st = (StmtView::Assign { target: idx_sym, value: next_i }, sp);
        let (bs, bl) = self.table.pod.push_stmts(&[assign_st, inc_st]);
        let w_st = (StmtView::While { cond, body_start: bs, body_len: bl as u32 }, sp);
        let (ss, sl) = self.table.pod.push_stmts(&[st_src, st_i, w_st]);
        let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    fn resolve_untyped_hashset_call(&mut self, set_sym: SymbolId, mname: &str, arg: ExprId) -> Option<usize> {
        let sidx = if mname == "extend" {
            self.infer_expr_struct_idx(arg).filter(|&i| {
                let sn = self.table.symbols.resolve(self.table.structs[i].name);
                sn.rsplit("::").next().unwrap_or(sn).starts_with("HashSet__")
            })?
        } else {
            let raw_ty = self.resolve_elem_expr_type_preserving_borrow(arg).or_else(|| self.resolve_expr_type(arg))?;
            let elem_ty = if mname == "insert" { raw_ty } else { raw_ty.strip_ref() };
            if elem_ty == TypeId::UNKNOWN {
                return None;
            }
            let t_src = self.type_id_to_rust_src(elem_ty);
            let tmpl = if self.generic_templates.contains_key("std::collections::HashSet") {
                "std::collections::HashSet"
            } else {
                "HashSet"
            };
            let mangled = self.ensure_monomorphized(tmpl, &[t_src])?;
            self.lookup_struct_by_name(&mangled).map(|(i, _)| i)?
        };
        self.untyped_set_vars.remove(&set_sym);
        self.local_structs.insert(set_sym, sidx);
        Some(sidx)
    }

    /// Lowers integer `div_ceil`, `saturating_{add,sub}`, `abs_diff`, `to_string`, and ASCII `u8` predicates.
    fn lower_int_d5_method(
        &mut self,
        expr: ExprId,
        rty: TypeId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if rty == TypeId::U8 {
            if let Some(ch_res) = self.lower_ascii_char_or_u8_method(expr, false, mname, args, sp) {
                return Some(ch_res);
            }
        }
        if mname == "into_inner" && args.is_empty() && rty.atomic_info().is_none() {
            return Some(expr);
        }
        if mname == "to_string" && args.is_empty() {
            let signed_f = matches!(rty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::ISIZE);
            let s_arg = self.table.pod.push_expr(ExprView::IntLit(i32::from(signed_f)), sp);
            return Some(self.push_recv_call("__rux_int_to_string", expr, &[s_arg], sp));
        }
        if let Some(bytes_e) = self.lower_int_bytes_method(expr, rty, mname, args, sp) {
            return Some(bytes_e);
        }
        if let Some(cmp_e) = self.lower_int_d5_cmp_or_bit_method(expr, rty, mname, args, sp) {
            return Some(cmp_e);
        }
        if args.len() != 1
            || !matches!(
                mname,
                "div_ceil" | "saturating_sub" | "saturating_add" | "abs_diff"
                    | "checked_add" | "checked_sub" | "checked_mul"
            )
        {
            return None;
        }
        let a_sym = self.fresh_synth_sym("int_a");
        let b_sym = self.fresh_synth_sym("int_b");
        let st0 = (StmtView::Let { name: a_sym, mutable: false, ty: rty, init: expr }, sp);
        let st1 = (StmtView::Let { name: b_sym, mutable: false, ty: rty, init: args[0] }, sp);
        let a_v = self.table.pod.push_expr(ExprView::Var(a_sym), sp);
        let b_v = self.table.pod.push_expr(ExprView::Var(b_sym), sp);
        let is_uns = rty.is_unsigned();
        let ge_op = if is_uns { BinaryOp::UGe } else { BinaryOp::Ge };
        let lt_op = if is_uns { BinaryOp::ULt } else { BinaryOp::Lt };
        if matches!(mname, "checked_add" | "checked_sub" | "checked_mul") {
            let eidx = self.ensure_option_enum(rty);
            let enum_name = self.table.enums[eidx].name;
            let some_sym = self.table.symbols.intern("Some");
            let none_sym = self.table.symbols.intern("None");
            let op = match mname {
                "checked_add" => BinaryOp::Add,
                "checked_sub" => BinaryOp::Sub,
                _ => BinaryOp::Mul,
            };
            let res_sym = self.fresh_synth_sym("chk_r");
            let res_e = self.table.pod.push_expr(ExprView::Binary { op, lhs: a_v, rhs: b_v }, sp);
            let st2 = (StmtView::Let { name: res_sym, mutable: false, ty: rty, init: res_e }, sp);
            let r_v = self.table.pod.push_expr(ExprView::Var(res_sym), sp);
            let zero = self.push_cast_int_lit(0, rty, sp);
            let ok_cond = match mname {
                "checked_add" => {
                    if is_uns {
                        self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::UGe, lhs: r_v, rhs: a_v }, sp)
                    } else {
                        let b_ge0 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ge, lhs: b_v, rhs: zero }, sp);
                        let r_ge_a = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ge, lhs: r_v, rhs: a_v }, sp);
                        self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: b_ge0, rhs: r_ge_a }, sp)
                    }
                }
                "checked_sub" => self.table.pod.push_expr(ExprView::Binary { op: ge_op, lhs: a_v, rhs: b_v }, sp),
                _ => {
                    let b_nz = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs: b_v, rhs: zero }, sp);
                    let div_op = if is_uns { BinaryOp::UDiv } else { BinaryOp::Div };
                    let q = self.table.pod.push_expr(ExprView::Binary { op: div_op, lhs: r_v, rhs: b_v }, sp);
                    let q_eq = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: q, rhs: a_v }, sp);
                    let b_z = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: b_v, rhs: zero }, sp);
                    let nz_ok = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: b_nz, rhs: q_eq }, sp);
                    self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: b_z, rhs: nz_ok }, sp)
                }
            };
            let (sls, sln) = self.table.pod.push_expr_list(&[r_v]);
            let some_e = self.table.pod.push_expr(
                ExprView::EnumInit { enum_name, variant: some_sym, list_start: sls, payload_len: sln as u8 },
                sp,
            );
            let none_e = self.table.pod.push_expr(
                ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 },
                sp,
            );
            let tail = self.table.pod.push_expr(ExprView::If { cond: ok_cond, then_expr: some_e, else_expr: none_e, has_else: true }, sp);
            let (ss, sl) = self.table.pod.push_stmts(&[st0, st1, st2]);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }
        let tail = match mname {
            "div_ceil" => {
                let one = self.push_cast_int_lit(1, rty, sp);
                let bm1 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: b_v, rhs: one }, sp);
                let num = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a_v, rhs: bm1 }, sp);
                let div_op = self.resolve_unsigned_binop(BinaryOp::Div, num, b_v);
                self.table.pod.push_expr(ExprView::Binary { op: div_op, lhs: num, rhs: b_v }, sp)
            }
            "saturating_sub" => {
                let cond = self.table.pod.push_expr(ExprView::Binary { op: ge_op, lhs: a_v, rhs: b_v }, sp);
                let diff = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: a_v, rhs: b_v }, sp);
                let zero = self.push_cast_int_lit(0, rty, sp);
                self.table.pod.push_expr(ExprView::If { cond, then_expr: diff, else_expr: zero, has_else: true }, sp)
            }
            "saturating_add" => {
                let sum_sym = self.fresh_synth_sym("int_s");
                let sum = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: a_v, rhs: b_v }, sp);
                let st2 = (StmtView::Let { name: sum_sym, mutable: false, ty: rty, init: sum }, sp);
                let s_v = self.table.pod.push_expr(ExprView::Var(sum_sym), sp);
                let ovf = self.table.pod.push_expr(ExprView::Binary { op: lt_op, lhs: s_v, rhs: a_v }, sp);
                let max_v = match rty {
                    TypeId::U8 => self.push_cast_u64_lit(u8::MAX as u64, rty, sp),
                    TypeId::U16 => self.push_cast_u64_lit(u16::MAX as u64, rty, sp),
                    TypeId::U32 => self.push_cast_u64_lit(u32::MAX as u64, rty, sp),
                    _ => self.push_cast_u64_lit(u64::MAX, rty, sp),
                };
                let t = self.table.pod.push_expr(ExprView::If { cond: ovf, then_expr: max_v, else_expr: s_v, has_else: true }, sp);
                let (ss, sl) = self.table.pod.push_stmts(&[st0, st1, st2]);
                return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail: t }, sp));
            }
            "abs_diff" => {
                let cond = self.table.pod.push_expr(ExprView::Binary { op: ge_op, lhs: a_v, rhs: b_v }, sp);
                let d1 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: a_v, rhs: b_v }, sp);
                let d2 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: b_v, rhs: a_v }, sp);
                self.table.pod.push_expr(ExprView::If { cond, then_expr: d1, else_expr: d2, has_else: true }, sp)
            }
            _ => return None,
        };
        let (ss, sl) = self.table.pod.push_stmts(&[st0, st1]);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    /// Lowers ASCII predicates and `to_digit` for `char` and `u8` expressions.
    fn lower_ascii_char_or_u8_method(
        &mut self,
        expr: ExprId,
        is_char: bool,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        let handled = matches!(
            mname,
            "is_ascii" | "is_ascii_digit" | "is_ascii_hexdigit" | "is_ascii_alphabetic"
                | "is_ascii_alphanumeric" | "is_ascii_uppercase" | "is_ascii_lowercase"
                | "is_ascii_whitespace" | "to_ascii_lowercase" | "to_ascii_uppercase" | "to_digit"
        );
        if !handled {
            return None;
        }
        let b_sym = self.fresh_synth_sym("asc_b");
        let init_u32 = self.table.pod.push_expr(ExprView::Cast { expr, ty: TypeId::U32 }, sp);
        let st0 = (StmtView::Let { name: b_sym, mutable: false, ty: TypeId::U32, init: init_u32 }, sp);
        let bv = self.table.pod.push_expr(ExprView::Var(b_sym), sp);
        let range = |this: &mut PodParser<'a>, lo: u8, hi: u8| {
            let l = this.push_cast_int_lit(lo as i32, TypeId::U32, sp);
            let h = this.push_cast_int_lit(hi as i32, TypeId::U32, sp);
            let c1 = this.table.pod.push_expr(ExprView::Binary { op: BinaryOp::UGe, lhs: bv, rhs: l }, sp);
            let c2 = this.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULe, lhs: bv, rhs: h }, sp);
            this.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: c1, rhs: c2 }, sp)
        };
        let eq_u8 = |this: &mut PodParser<'a>, ch: u8| {
            let v = this.push_cast_int_lit(ch as i32, TypeId::U32, sp);
            this.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: bv, rhs: v }, sp)
        };
        let out_ty = if is_char { TypeId::CHAR } else { TypeId::U8 };
        let tail = match mname {
            "is_ascii" if args.is_empty() => {
                let lim = self.push_cast_int_lit(0x7F, TypeId::U32, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULe, lhs: bv, rhs: lim }, sp)
            }
            "is_ascii_digit" if args.is_empty() => range(self, b'0', b'9'),
            "is_ascii_uppercase" if args.is_empty() => range(self, b'A', b'Z'),
            "is_ascii_lowercase" if args.is_empty() => range(self, b'a', b'z'),
            "is_ascii_alphabetic" if args.is_empty() => {
                let u = range(self, b'A', b'Z');
                let l = range(self, b'a', b'z');
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: u, rhs: l }, sp)
            }
            "is_ascii_alphanumeric" if args.is_empty() => {
                let u = range(self, b'A', b'Z');
                let l = range(self, b'a', b'z');
                let d = range(self, b'0', b'9');
                let ul = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: u, rhs: l }, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: ul, rhs: d }, sp)
            }
            "is_ascii_hexdigit" if args.is_empty() => {
                let d = range(self, b'0', b'9');
                let u = range(self, b'A', b'F');
                let l = range(self, b'a', b'f');
                let du = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: d, rhs: u }, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: du, rhs: l }, sp)
            }
            "is_ascii_whitespace" if args.is_empty() => {
                let s = eq_u8(self, b' ');
                let t = eq_u8(self, b'\t');
                let n = eq_u8(self, b'\n');
                let r = eq_u8(self, b'\r');
                let f = eq_u8(self, 0x0C);
                let st = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: s, rhs: t }, sp);
                let nr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: n, rhs: r }, sp);
                let stnr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: st, rhs: nr }, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: stnr, rhs: f }, sp)
            }
            "to_ascii_lowercase" if args.is_empty() => {
                let c = range(self, b'A', b'Z');
                let bit = self.push_cast_int_lit(0x20, TypeId::U32, sp);
                let l_v = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: bv, rhs: bit }, sp);
                let sel = self.table.pod.push_expr(ExprView::If { cond: c, then_expr: l_v, else_expr: bv, has_else: true }, sp);
                self.table.pod.push_expr(ExprView::Cast { expr: sel, ty: out_ty }, sp)
            }
            "to_ascii_uppercase" if args.is_empty() => {
                let c = range(self, b'a', b'z');
                let mask = self.push_cast_int_lit(0xDF, TypeId::U32, sp);
                let u_v = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: bv, rhs: mask }, sp);
                let sel = self.table.pod.push_expr(ExprView::If { cond: c, then_expr: u_v, else_expr: bv, has_else: true }, sp);
                self.table.pod.push_expr(ExprView::Cast { expr: sel, ty: out_ty }, sp)
            }
            "to_digit" if is_char && args.len() == 1 => {
                let r_sym = self.fresh_synth_sym("asc_rad");
                let r_cast = self.table.pod.push_expr(ExprView::Cast { expr: args[0], ty: TypeId::U32 }, sp);
                let st1 = (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::U32, init: r_cast }, sp);
                let rv = self.table.pod.push_expr(ExprView::Var(r_sym), sp);
                let is_d = range(self, b'0', b'9');
                let is_u = range(self, b'A', b'Z');
                let is_l = range(self, b'a', b'z');
                let k0 = self.push_cast_int_lit(b'0' as i32, TypeId::U32, sp);
                let ku = self.push_cast_int_lit((b'A' - 10) as i32, TypeId::U32, sp);
                let kl = self.push_cast_int_lit((b'a' - 10) as i32, TypeId::U32, sp);
                let d_sub = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: bv, rhs: k0 }, sp);
                let u_sub = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: bv, rhs: ku }, sp);
                let l_sub = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: bv, rhs: kl }, sp);
                let bad = self.push_cast_int_lit(99, TypeId::U32, sp);
                let ul = self.table.pod.push_expr(ExprView::If { cond: is_l, then_expr: l_sub, else_expr: bad, has_else: true }, sp);
                let du = self.table.pod.push_expr(ExprView::If { cond: is_u, then_expr: u_sub, else_expr: ul, has_else: true }, sp);
                let dig = self.table.pod.push_expr(ExprView::If { cond: is_d, then_expr: d_sub, else_expr: du, has_else: true }, sp);
                let dig_sym = self.fresh_synth_sym("asc_dig");
                let st2 = (StmtView::Let { name: dig_sym, mutable: false, ty: TypeId::U32, init: dig }, sp);
                let dv = self.table.pod.push_expr(ExprView::Var(dig_sym), sp);
                let ok = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: dv, rhs: rv }, sp);
                let eidx = self.ensure_option_enum(TypeId::U32);
                let enum_name = self.table.enums[eidx].name;
                let some_sym = self.table.symbols.intern("Some");
                let none_sym = self.table.symbols.intern("None");
                let (pls, pln) = self.table.pod.push_expr_list(&[dv]);
                let some_e = self.table.pod.push_expr(ExprView::EnumInit { enum_name, variant: some_sym, list_start: pls, payload_len: pln as u8 }, sp);
                let none_e = self.table.pod.push_expr(ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 }, sp);
                let res = self.table.pod.push_expr(ExprView::If { cond: ok, then_expr: some_e, else_expr: none_e, has_else: true }, sp);
                let (ss, sl) = self.table.pod.push_stmts(&[st0, st1, st2]);
                return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail: res }, sp));
            }
            _ => return None,
        };
        let (ss, sl) = self.table.pod.push_stmts(&[st0]);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }
}
