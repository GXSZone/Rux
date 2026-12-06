//! Wave D5 integer byte-order, `From` conversion, and `Vec::extend_from_slice` sugar.

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;

fn int_from_target_type(full_name: &str) -> Option<TypeId> {
    match full_name {
        "u8::from" => Some(TypeId::U8),
        "u16::from" => Some(TypeId::U16),
        "u32::from" => Some(TypeId::U32),
        "u64::from" => Some(TypeId::U64),
        "usize::from" => Some(TypeId::USIZE),
        "i8::from" => Some(TypeId::I8),
        "i16::from" => Some(TypeId::I16),
        "i32::from" => Some(TypeId::I32),
        "i64::from" => Some(TypeId::I64),
        "isize::from" => Some(TypeId::ISIZE),
        _ => None,
    }
}

fn int_type_by_name(name: &str) -> Option<TypeId> {
    match name {
        "u8" => Some(TypeId::U8),
        "u16" => Some(TypeId::U16),
        "u32" => Some(TypeId::U32),
        "u64" => Some(TypeId::U64),
        "usize" => Some(TypeId::USIZE),
        "i8" => Some(TypeId::I8),
        "i16" => Some(TypeId::I16),
        "i32" => Some(TypeId::I32),
        "i64" => Some(TypeId::I64),
        "isize" => Some(TypeId::ISIZE),
        _ => None,
    }
}

fn int_byte_spec(rty: TypeId) -> Option<(usize, TypeId)> {
    match rty {
        TypeId::U8 | TypeId::I8 => Some((1, TypeId::U8)),
        TypeId::U16 | TypeId::I16 => Some((2, TypeId::U16)),
        TypeId::U32 | TypeId::I32 => Some((4, TypeId::U32)),
        TypeId::U64 | TypeId::I64 | TypeId::USIZE | TypeId::ISIZE => Some((8, TypeId::U64)),
        _ => None,
    }
}

impl<'a> PodParser<'a> {
    /// Lowers `<int>::from(x)` calls (including `bool -> int`) and `String::with_capacity`.
    pub(super) fn try_lower_int_from_call(
        &mut self,
        full_name: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if full_name == "String::with_capacity" && args.len() == 1 {
            let cal = self.table.symbols.intern("String::new");
            return Some(self.table.pod.push_expr(ExprView::Call { callee: cal, list_start: 0, arg_count: 0 }, sp));
        }
        if let Some(fb) = self.try_lower_int_from_bytes_call(full_name, args, sp) {
            return Some(fb);
        }
        if args.len() != 1 {
            return None;
        }
        let dst_ty = int_from_target_type(full_name)?;
        let src_ty = self.resolve_expr_type(args[0]).map(|t| t.strip_ref());
        if src_ty == Some(TypeId::BOOL) {
            let one = self.push_cast_int_lit(1, dst_ty, sp);
            let zero = self.push_cast_int_lit(0, dst_ty, sp);
            return Some(self.table.pod.push_expr(
                ExprView::If { cond: args[0], then_expr: one, else_expr: zero, has_else: true },
                sp,
            ));
        }
        Some(self.table.pod.push_expr(ExprView::Cast { expr: args[0], ty: dst_ty }, sp))
    }

    /// Dereferences an integer receiver if `&v.to_le_bytes()` parsed as `(&v).to_le_bytes()`.
    fn unwrap_int_value_expr(&mut self, expr: ExprId, sp: Span) -> ExprId {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Borrow { target, .. }) => {
                if self.ref_params.contains(&target) {
                    let v = self.table.pod.push_expr(ExprView::Var(target), sp);
                    self.table.pod.push_expr(ExprView::Deref(v), sp)
                } else {
                    self.table.pod.push_expr(ExprView::Var(target), sp)
                }
            }
            Some(ExprView::Var(sym)) if self.ref_params.contains(&sym) => {
                self.table.pod.push_expr(ExprView::Deref(expr), sp)
            }
            _ => expr,
        }
    }

    /// Lowers integer `to_{le,be,ne}_bytes()` calls into a `[u8; N]` byte array expression.
    pub(super) fn lower_int_bytes_method(
        &mut self,
        expr: ExprId,
        rty: TypeId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if !args.is_empty() || !matches!(mname, "to_le_bytes" | "to_be_bytes" | "to_ne_bytes") {
            return None;
        }
        let (nb, uns_ty) = int_byte_spec(rty)?;
        let is_be = mname == "to_be_bytes";
        let val_raw = self.unwrap_int_value_expr(expr, sp);
        let val_u = if rty == uns_ty {
            val_raw
        } else {
            self.table.pod.push_expr(ExprView::Cast { expr: val_raw, ty: uns_ty }, sp)
        };
        let vsym = self.fresh_synth_sym("ieb_v");
        let st0 = (StmtView::Let { name: vsym, mutable: false, ty: uns_ty, init: val_u }, sp);
        let vv = self.table.pod.push_expr(ExprView::Var(vsym), sp);
        let mut elems = Vec::with_capacity(nb);
        for idx in 0..nb {
            let bidx = if is_be { nb - 1 - idx } else { idx };
            let shifted = if bidx == 0 {
                vv
            } else {
                let sh = self.push_cast_int_lit((bidx * 8) as i32, uns_ty, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::UShr, lhs: vv, rhs: sh }, sp)
            };
            let masked = if nb == 1 {
                shifted
            } else {
                let mask = self.push_cast_int_lit(0xFF, uns_ty, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: shifted, rhs: mask }, sp)
            };
            elems.push(self.table.pod.push_expr(ExprView::Cast { expr: masked, ty: TypeId::U8 }, sp));
        }
        let (ls, ll) = self.table.pod.push_expr_list(&elems);
        let arr = self.table.pod.push_expr(ExprView::ArrayLit { list_start: ls, list_len: ll as u16 }, sp);
        let (ss, sl) = self.table.pod.push_stmts(&[st0]);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail: arr }, sp))
    }

    /// Lowers `Vec::extend_from_slice` and `Vec::extend` into element-wise `Vec::push` loops.
    fn slice_like_elem_ty(ty: TypeId) -> Option<TypeId> {
        let bare = ty.strip_ref();
        if bare == TypeId::BYTES {
            return Some(TypeId::U8);
        }
        if let Some(e) = bare.slice_elem_ty() {
            return Some(e);
        }
        match bare.classify() {
            TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
            TypeKind::ArrayI32(_) => Some(TypeId::I32),
            _ => None,
        }
    }

    pub(super) fn try_lower_vec_extend_from_slice(
        &mut self,
        vec_expr: ExprId,
        src: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let mut ext_targets = Vec::new();
        self.collect_expr_untyped_vec_roots(vec_expr, &mut ext_targets, 0);
        if !ext_targets.is_empty() {
            let inferred_elem = self
                .resolve_expr_type(src)
                .and_then(Self::slice_like_elem_ty)
                .filter(|&t| t != TypeId::UNKNOWN);
            if let Some(elem_ty) = inferred_elem {
                self.backpatch_untyped_vec_vars(
                    &ext_targets,
                    elem_ty,
                    PodParser::resolve_expr_type,
                    PodParser::resolve_elem_expr_type_preserving_borrow,
                );
            }
        }
        let fast_array = match self.table.pod.expr_node(src).map(|(v, _)| v) {
            Some(ExprView::ArrayLit { list_start, list_len }) => Some((Vec::new(), list_start, list_len)),
            Some(ExprView::Block { stmt_start, stmt_len, tail }) => {
                if let Some((ExprView::ArrayLit { list_start, list_len }, _)) = self.table.pod.expr_node(tail) {
                    let prefix: Vec<(StmtView, Span)> = (0..stmt_len as u32)
                        .filter_map(|k| self.table.pod.stmt_node(StmtId(stmt_start + k)))
                        .collect();
                    Some((prefix, list_start, list_len))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((mut stmts, ls, ll)) = fast_array {
            let elems = self.table.pod.expr_list(ls, ll).to_vec();
            for el in elems {
                let push_call = self.push_recv_call("Vec::push", vec_expr, &[el], sp);
                stmts.push((StmtView::Expr(push_call), sp));
            }
            let (ss, sl) = self.table.pod.push_stmts(&stmts);
            let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }

        let bare_src = match self.table.pod.expr_node(src).map(|(v, _)| v) {
            Some(ExprView::Borrow { kind: BorrowKind::Shared, target }) => {
                self.table.pod.push_expr(ExprView::Var(target), sp)
            }
            _ => src,
        };
        let src_ty = self.resolve_expr_type(bare_src).map(|t| t.strip_ref()).unwrap_or(TypeId::BYTES);
        let mut stmts = Vec::new();
        let src_v = match self.table.pod.expr_node(bare_src).map(|(v, _)| v) {
            Some(ExprView::Var(_)) => bare_src,
            _ => {
                let s_sym = self.fresh_synth_sym("efs_s");
                stmts.push((StmtView::Let { name: s_sym, mutable: false, ty: src_ty, init: bare_src }, sp));
                self.table.pod.push_expr(ExprView::Var(s_sym), sp)
            }
        };
        let idx_sym = self.fresh_synth_sym("efs_i");
        let zero = self.push_cast_int_lit(0, TypeId::USIZE, sp);
        stmts.push((StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::USIZE, init: zero }, sp));
        let i_v = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);

        let (len_e, is_arr) = match src_ty.classify() {
            TypeKind::Array(_, n) | TypeKind::ArrayI32(n) => {
                (self.push_cast_int_lit(n as i32, TypeId::USIZE, sp), true)
            }
            _ => (self.table.pod.push_expr(ExprView::SliceLen(src_v), sp), false),
        };
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: i_v, rhs: len_e }, sp);
        let elem_e = if is_arr {
            if let Some((ExprView::Var(s_sym), _)) = self.table.pod.expr_node(src_v) {
                self.table.pod.push_expr(ExprView::ArrayIndex { base: s_sym, index: i_v }, sp)
            } else {
                self.table.pod.push_expr(ExprView::SliceIndex { base: src_v, index: i_v }, sp)
            }
        } else {
            self.table.pod.push_expr(ExprView::SliceIndex { base: src_v, index: i_v }, sp)
        };
        let push_call = self.push_recv_call("Vec::push", vec_expr, &[elem_e], sp);
        let one = self.push_cast_int_lit(1, TypeId::USIZE, sp);
        let next_i = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_v, rhs: one }, sp);
        let (bs, bl) = self.table.pod.push_stmts(&[
            (StmtView::Expr(push_call), sp),
            (StmtView::Assign { target: idx_sym, value: next_i }, sp),
        ]);
        stmts.push((StmtView::While { cond, body_start: bs, body_len: bl as u32 }, sp));
        let (ss, sl) = self.table.pod.push_stmts(&stmts);
        let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    /// Lowers `<int>::from_{le,be,ne}_bytes(arr)` to bit-shifted byte assembly.
    pub(super) fn try_lower_int_from_bytes_call(
        &mut self,
        full_name: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if args.len() != 1 {
            return None;
        }
        let (ty_name, mname) = full_name.rsplit_once("::")?;
        if !matches!(mname, "from_le_bytes" | "from_be_bytes" | "from_ne_bytes") {
            return None;
        }
        let dst_ty = int_type_by_name(ty_name)?;
        let (nb, uns_ty) = int_byte_spec(dst_ty)?;
        let is_be = mname == "from_be_bytes";

        let lit_elems = match self.table.pod.expr_node(args[0]).map(|(v, _)| v) {
            Some(ExprView::ArrayLit { list_start, list_len }) if list_len as usize == nb => {
                Some(self.table.pod.expr_list(list_start, list_len).to_vec())
            }
            _ => None,
        };
        let mut stmts = Vec::new();
        let arr_sym = if lit_elems.is_none() {
            match self.table.pod.expr_node(args[0]).map(|(v, _)| v) {
                Some(ExprView::Var(s)) => Some(s),
                _ => {
                    let s = self.fresh_synth_sym("fb_a");
                    stmts.push((StmtView::Let { name: s, mutable: false, ty: TypeId::array_of(TypeId::U8, nb as u32), init: args[0] }, sp));
                    Some(s)
                }
            }
        } else {
            None
        };

        let mut acc: Option<ExprId> = None;
        for idx in 0..nb {
            let b_raw = if let Some(ref els) = lit_elems {
                els[idx]
            } else {
                let s = arr_sym?;
                let ie = self.push_cast_int_lit(idx as i32, TypeId::USIZE, sp);
                self.table.pod.push_expr(ExprView::ArrayIndex { base: s, index: ie }, sp)
            };
            let b_u = self.table.pod.push_expr(ExprView::Cast { expr: b_raw, ty: uns_ty }, sp);
            let bidx = if is_be { nb - 1 - idx } else { idx };
            let part = if bidx == 0 {
                b_u
            } else {
                let sh = self.push_cast_int_lit((bidx * 8) as i32, uns_ty, sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Shl, lhs: b_u, rhs: sh }, sp)
            };
            acc = Some(match acc {
                None => part,
                Some(prev) => self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitOr, lhs: prev, rhs: part }, sp),
            });
        }
        let val = acc?;
        let out = if dst_ty == uns_ty {
            val
        } else {
            self.table.pod.push_expr(ExprView::Cast { expr: val, ty: dst_ty }, sp)
        };
        if stmts.is_empty() {
            Some(out)
        } else {
            let (ss, sl) = self.table.pod.push_stmts(&stmts);
            Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail: out }, sp))
        }
    }

    /// Lowers `Vec::resize(new_len, val)` into a push/pop adjustment loop.
    pub(super) fn try_lower_vec_resize(
        &mut self,
        vec_expr: ExprId,
        new_len: ExprId,
        val: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let len_sym = self.fresh_synth_sym("vr_n");
        let val_sym = self.fresh_synth_sym("vr_v");
        let elem_ty = self.resolve_expr_type(vec_expr)
            .and_then(|t| match t.strip_ref().classify() { TypeKind::Vec(e) => Some(e), _ => None })
            .or_else(|| self.resolve_expr_type(val))
            .unwrap_or(TypeId::I32);
        let st_n = (StmtView::Let { name: len_sym, mutable: false, ty: TypeId::USIZE, init: new_len }, sp);
        let st_v = (StmtView::Let { name: val_sym, mutable: false, ty: elem_ty, init: val }, sp);
        let n_v = self.table.pod.push_expr(ExprView::Var(len_sym), sp);
        let v_v = self.table.pod.push_expr(ExprView::Var(val_sym), sp);

        let cur_len1 = self.push_recv_call("Vec::len", vec_expr, &[], sp);
        let cond_grow = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: cur_len1, rhs: n_v }, sp);
        let push_call = self.push_recv_call("Vec::push", vec_expr, &[v_v], sp);
        let (gs, gl) = self.table.pod.push_stmts(&[(StmtView::Expr(push_call), sp)]);
        let w_grow = (StmtView::While { cond: cond_grow, body_start: gs, body_len: gl as u32 }, sp);

        let cur_len2 = self.push_recv_call("Vec::len", vec_expr, &[], sp);
        let cond_shrink = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::UGt, lhs: cur_len2, rhs: n_v }, sp);
        let pop_call = self.push_recv_call("Vec::pop", vec_expr, &[], sp);
        let (ps, pl) = self.table.pod.push_stmts(&[(StmtView::Expr(pop_call), sp)]);
        let w_shrink = (StmtView::While { cond: cond_shrink, body_start: ps, body_len: pl as u32 }, sp);

        let (ss, sl) = self.table.pod.push_stmts(&[st_n, st_v, w_grow, w_shrink]);
        let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    /// Lowers integer `min`, `max`, `clamp`, `abs`, and `is_power_of_two` methods.
    pub(super) fn lower_int_d5_cmp_or_bit_method(
        &mut self,
        expr: ExprId,
        rty: TypeId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        let is_uns = rty.is_unsigned();
        let lt_op = if is_uns { BinaryOp::ULt } else { BinaryOp::Lt };
        let gt_op = if is_uns { BinaryOp::UGt } else { BinaryOp::Gt };
        if mname == "is_power_of_two" && args.is_empty() {
            let v_sym = self.fresh_synth_sym("ipt_v");
            let st0 = (StmtView::Let { name: v_sym, mutable: false, ty: rty, init: expr }, sp);
            let vv = self.table.pod.push_expr(ExprView::Var(v_sym), sp);
            let zero = self.push_cast_int_lit(0, rty, sp);
            let one = self.push_cast_int_lit(1, rty, sp);
            let pos = self.table.pod.push_expr(
                ExprView::Binary { op: if is_uns { BinaryOp::Ne } else { BinaryOp::Gt }, lhs: vv, rhs: zero },
                sp,
            );
            let vm1 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: vv, rhs: one }, sp);
            let mask = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: vv, rhs: vm1 }, sp);
            let eq0 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: mask, rhs: zero }, sp);
            let tail = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: pos, rhs: eq0 }, sp);
            let (ss, sl) = self.table.pod.push_stmts(&[st0]);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }
        if mname == "is_multiple_of" && args.len() == 1 {
            let l_sym = self.fresh_synth_sym("imo_l");
            let r_sym = self.fresh_synth_sym("imo_r");
            let r_cast = self.table.pod.push_expr(ExprView::Cast { expr: args[0], ty: rty }, sp);
            let st0 = (StmtView::Let { name: l_sym, mutable: false, ty: rty, init: expr }, sp);
            let st1 = (StmtView::Let { name: r_sym, mutable: false, ty: rty, init: r_cast }, sp);
            let lv = self.table.pod.push_expr(ExprView::Var(l_sym), sp);
            let rv = self.table.pod.push_expr(ExprView::Var(r_sym), sp);
            let z = self.push_cast_int_lit(0, rty, sp);
            let rem = self.table.pod.push_expr(
                ExprView::Binary { op: if is_uns { BinaryOp::URem } else { BinaryOp::Rem }, lhs: lv, rhs: rv },
                sp,
            );
            let eq0 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: rem, rhs: z }, sp);
            let r_nz = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs: rv, rhs: z }, sp);
            let l_z = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: lv, rhs: z }, sp);
            let tail = self.table.pod.push_expr(
                ExprView::If { cond: r_nz, then_expr: eq0, else_expr: l_z, has_else: true },
                sp,
            );
            let (ss, sl) = self.table.pod.push_stmts(&[st0, st1]);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }
        if mname == "abs" && args.is_empty() {
            if is_uns {
                return Some(expr);
            }
            let v_sym = self.fresh_synth_sym("iabs_v");
            let st0 = (StmtView::Let { name: v_sym, mutable: false, ty: rty, init: expr }, sp);
            let vv = self.table.pod.push_expr(ExprView::Var(v_sym), sp);
            let zero = self.push_cast_int_lit(0, rty, sp);
            let neg_cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: vv, rhs: zero }, sp);
            let neg_v = self.table.pod.push_expr(ExprView::UnaryNeg(vv), sp);
            let tail = self.table.pod.push_expr(ExprView::If { cond: neg_cond, then_expr: neg_v, else_expr: vv, has_else: true }, sp);
            let (ss, sl) = self.table.pod.push_stmts(&[st0]);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }
        if matches!(mname, "min" | "max") && args.len() == 1 {
            let a_sym = self.fresh_synth_sym("mm_a");
            let b_sym = self.fresh_synth_sym("mm_b");
            let st0 = (StmtView::Let { name: a_sym, mutable: false, ty: rty, init: expr }, sp);
            let st1 = (StmtView::Let { name: b_sym, mutable: false, ty: rty, init: args[0] }, sp);
            let av = self.table.pod.push_expr(ExprView::Var(a_sym), sp);
            let bv = self.table.pod.push_expr(ExprView::Var(b_sym), sp);
            let cond = self.table.pod.push_expr(
                ExprView::Binary { op: if mname == "min" { lt_op } else { gt_op }, lhs: av, rhs: bv },
                sp,
            );
            let tail = self.table.pod.push_expr(ExprView::If { cond, then_expr: av, else_expr: bv, has_else: true }, sp);
            let (ss, sl) = self.table.pod.push_stmts(&[st0, st1]);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }
        if mname == "clamp" && args.len() == 2 {
            let a_sym = self.fresh_synth_sym("cl_a");
            let lo_sym = self.fresh_synth_sym("cl_lo");
            let hi_sym = self.fresh_synth_sym("cl_hi");
            let st0 = (StmtView::Let { name: a_sym, mutable: false, ty: rty, init: expr }, sp);
            let st1 = (StmtView::Let { name: lo_sym, mutable: false, ty: rty, init: args[0] }, sp);
            let st2 = (StmtView::Let { name: hi_sym, mutable: false, ty: rty, init: args[1] }, sp);
            let av = self.table.pod.push_expr(ExprView::Var(a_sym), sp);
            let lov = self.table.pod.push_expr(ExprView::Var(lo_sym), sp);
            let hiv = self.table.pod.push_expr(ExprView::Var(hi_sym), sp);
            let c_hi = self.table.pod.push_expr(ExprView::Binary { op: gt_op, lhs: av, rhs: hiv }, sp);
            let clamped_hi = self.table.pod.push_expr(ExprView::If { cond: c_hi, then_expr: hiv, else_expr: av, has_else: true }, sp);
            let c_lo = self.table.pod.push_expr(ExprView::Binary { op: lt_op, lhs: av, rhs: lov }, sp);
            let tail = self.table.pod.push_expr(ExprView::If { cond: c_lo, then_expr: lov, else_expr: clamped_hi, has_else: true }, sp);
            let (ss, sl) = self.table.pod.push_stmts(&[st0, st1, st2]);
            return Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp));
        }
        None
    }

    /// Materializes an arbitrary collection receiver expression into a local variable symbol.
    fn materialize_iter_coll_sym(
        &mut self,
        expr: ExprId,
        bk: BorrowKind,
        stmts: &mut Vec<(StmtView, Span)>,
        sp: Span,
    ) -> Option<crate::core::SymbolId> {
        match self.table.pod.expr_node(expr).map(|(v, _)| v)? {
            ExprView::Var(s) | ExprView::Borrow { target: s, .. } => Some(s),
            ExprView::FieldAccess { base, field } => {
                let base_sym = self.materialize_iter_coll_sym(base, bk, stmts, sp)?;
                let ety = self
                    .resolve_elem_expr_type_preserving_borrow(expr)
                    .or_else(|| self.resolve_expr_type(expr))?;
                let r_ty = if ety.strip_ref() != ety { ety } else { TypeId::ref_of_elem(ety, bk) };
                let bf = self.table.pod.push_expr(ExprView::BorrowField { kind: bk, base: base_sym, field }, sp);
                let cs = self.fresh_synth_sym("it_coll");
                stmts.push((StmtView::Let { name: cs, mutable: false, ty: r_ty, init: bf }, sp));
                Some(cs)
            }
            _ => {
                let ety = self
                    .resolve_elem_expr_type_preserving_borrow(expr)
                    .or_else(|| self.resolve_expr_type(expr))?;
                let cs = self.fresh_synth_sym("it_coll");
                stmts.push((StmtView::Let { name: cs, mutable: false, ty: ety, init: expr }, sp));
                Some(cs)
            }
        }
    }

    /// Lowers `iter().{find, position, any, all}` predicate terminals on slices, arrays, and `Vec`s.
    pub(super) fn lower_iter_pred_terminal(
        &mut self,
        coll: ExprId,
        is_mut: bool,
        mname: &str,
        pred: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let is_bool = matches!(mname, "any" | "all");
        let is_all = mname == "all";
        let is_find = mname == "find";
        let rty = self.resolve_elem_expr_type_preserving_borrow(coll).or_else(|| self.resolve_expr_type(coll))?;
        let (is_slice, elem_ty) = match rty.strip_ref().classify() {
            TypeKind::Vec(et) | TypeKind::Array(et, _) => (false, et),
            TypeKind::ArrayI32(_) => (false, TypeId::I32),
            _ => (true, rty.strip_ref().slice_elem_ty()?),
        };
        let bk = if is_mut { BorrowKind::Mutable } else { BorrowKind::Shared };
        let mut stmts: Vec<(StmtView, Span)> = Vec::new();
        let coll_sym = self.materialize_iter_coll_sym(coll, bk, &mut stmts, sp)?;

        let res_sym = self.fresh_synth_sym("it_res");
        let mut enum_name = crate::core::SymbolId::NONE;
        let mut some_sym = crate::core::SymbolId::NONE;
        let mut sentinel = ExprId::NONE;
        let found_sym = self.fresh_synth_sym("it_fnd");
        if is_bool {
            let init_b = self.table.pod.push_expr(ExprView::BoolLit(is_all), sp);
            stmts.push((StmtView::Let { name: res_sym, mutable: true, ty: TypeId::BOOL, init: init_b }, sp));
        } else {
            let out_payload_ty = if is_find { TypeId::ref_of_elem(elem_ty, bk) } else { TypeId::USIZE };
            let eidx = self.ensure_option_enum(out_payload_ty);
            enum_name = self.table.enums[eidx].name;
            some_sym = self.table.symbols.intern("Some");
            let none_sym = self.table.symbols.intern("None");
            let none_e = self.table.pod.push_expr(
                ExprView::EnumInit { enum_name, variant: none_sym, list_start: 0, payload_len: 0 },
                sp,
            );
            stmts.push((StmtView::Let { name: res_sym, mutable: true, ty: TypeId::enum_type(eidx as u32), init: none_e }, sp));
            if is_find {
                sentinel = self.push_cast_u64_lit(u64::MAX, TypeId::USIZE, sp);
                stmts.push((StmtView::Let { name: found_sym, mutable: true, ty: TypeId::USIZE, init: sentinel }, sp));
            }
        }
        let idx_sym = self.fresh_synth_sym("it_i");
        let zero = self.push_cast_int_lit(0, TypeId::USIZE, sp);
        stmts.push((StmtView::Let { name: idx_sym, mutable: true, ty: TypeId::USIZE, init: zero }, sp));

        let coll_var = self.table.pod.push_expr(ExprView::Var(coll_sym), sp);
        let len_e = if is_slice {
            self.table.pod.push_expr(ExprView::SliceLen(coll_var), sp)
        } else if let TypeKind::Array(_, n) = rty.strip_ref().classify() {
            self.push_cast_int_lit(n as i32, TypeId::USIZE, sp)
        } else if let TypeKind::ArrayI32(n) = rty.strip_ref().classify() {
            self.push_cast_int_lit(n as i32, TypeId::USIZE, sp)
        } else {
            self.push_recv_call("Vec::len", coll_var, &[], sp)
        };
        let i_v = self.table.pod.push_expr(ExprView::Var(idx_sym), sp);
        let cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: i_v, rhs: len_e }, sp);

        let mut loop_body = Vec::new();
        let pred_arg = if is_slice {
            let cv = self.table.pod.push_expr(ExprView::Var(coll_sym), sp);
            let idx_e = self.table.pod.push_expr(ExprView::SliceIndex { base: cv, index: i_v }, sp);
            let se_sym = self.fresh_synth_sym("it_sv");
            loop_body.push((StmtView::Let { name: se_sym, mutable: false, ty: elem_ty, init: idx_e }, sp));
            self.table.pod.push_expr(ExprView::Borrow { kind: bk, target: se_sym }, sp)
        } else {
            crate::syntax::sugar::build_elem_borrow_expr(&mut self.table, bk, coll_sym, i_v, sp)
        };
        let (pred_call, opt_env_st) = self.invoke_d5_pred(pred, pred_arg, sp)?;
        if let Some(st) = opt_env_st {
            stmts.push(st);
        }

        let (eff_cond, ts, tl) = if is_bool {
            let hit_val = self.table.pod.push_expr(ExprView::BoolLit(!is_all), sp);
            let c_hit = if is_all {
                let fe = self.table.pod.push_expr(ExprView::BoolLit(false), sp);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: pred_call, rhs: fe }, sp)
            } else {
                pred_call
            };
            let (s, l) = self.table.pod.push_stmts(&[
                (StmtView::Assign { target: res_sym, value: hit_val }, sp),
                (StmtView::Break, sp),
            ]);
            (c_hit, s, l)
        } else if is_find {
            let (s, l) = self.table.pod.push_stmts(&[
                (StmtView::Assign { target: found_sym, value: i_v }, sp),
                (StmtView::Break, sp),
            ]);
            (pred_call, s, l)
        } else {
            let (pls, pln) = self.table.pod.push_expr_list(&[i_v]);
            let some_val = self.table.pod.push_expr(
                ExprView::EnumInit { enum_name, variant: some_sym, list_start: pls, payload_len: pln as u8 },
                sp,
            );
            let (s, l) = self.table.pod.push_stmts(&[
                (StmtView::Assign { target: res_sym, value: some_val }, sp),
                (StmtView::Break, sp),
            ]);
            (pred_call, s, l)
        };
        loop_body.push((StmtView::IfStmt { cond: eff_cond, then_start: ts, then_len: tl as u16, else_len: 0 }, sp));
        let one = self.push_cast_int_lit(1, TypeId::USIZE, sp);
        let next_i = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: i_v, rhs: one }, sp);
        loop_body.push((StmtView::Assign { target: idx_sym, value: next_i }, sp));

        let (bs, bl) = self.table.pod.push_stmts(&loop_body);
        stmts.push((StmtView::While { cond, body_start: bs, body_len: bl }, sp));
        if is_find {
            let f_v = self.table.pod.push_expr(ExprView::Var(found_sym), sp);
            let f_ok = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs: f_v, rhs: sentinel }, sp);
            let payload_e = if is_slice {
                let cv = self.table.pod.push_expr(ExprView::Var(coll_sym), sp);
                self.table.pod.push_expr(ExprView::SliceIndex { base: cv, index: f_v }, sp)
            } else {
                crate::syntax::sugar::build_elem_borrow_expr(&mut self.table, bk, coll_sym, f_v, sp)
            };
            let (pls, pln) = self.table.pod.push_expr_list(&[payload_e]);
            let some_val = self.table.pod.push_expr(
                ExprView::EnumInit { enum_name, variant: some_sym, list_start: pls, payload_len: pln as u8 },
                sp,
            );
            let (fs, fl) = self.table.pod.push_stmts(&[(StmtView::Assign { target: res_sym, value: some_val }, sp)]);
            stmts.push((StmtView::IfStmt { cond: f_ok, then_start: fs, then_len: fl as u16, else_len: 0 }, sp));
        }
        let (ss, sl) = self.table.pod.push_stmts(&stmts);
        let tail = self.table.pod.push_expr(ExprView::Var(res_sym), sp);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    /// Recursively builds a lexicographic `<` (`is_eq = false`) or `==` (`is_eq = true`) expression for `sort_by_key` keys.
    fn build_sort_key_cmp_expr(
        &mut self,
        a: ExprId,
        b: ExprId,
        key_ty: TypeId,
        is_eq: bool,
        sp: Span,
    ) -> Option<ExprId> {
        let kt = key_ty.strip_ref();
        if let Some(tid) = kt.tuple_idx() {
            let fields = self.table.cold.tuple_meta(tid)?.elem_types.clone();
            if fields.is_empty() {
                return Some(self.table.pod.push_expr(ExprView::BoolLit(is_eq), sp));
            }
            let mut acc: Option<ExprId> = None;
            for i in (0..fields.len()).rev() {
                let fsym = self.table.symbols.intern(&format!("_{}", i));
                let af = self.table.pod.push_expr(ExprView::FieldAccess { base: a, field: fsym }, sp);
                let bf = self.table.pod.push_expr(ExprView::FieldAccess { base: b, field: fsym }, sp);
                let fty = fields[i];
                if is_eq {
                    let eq_i = self.build_sort_key_cmp_expr(af, bf, fty, true, sp)?;
                    acc = Some(match acc {
                        None => eq_i,
                        Some(rest) => {
                            let fl = self.table.pod.push_expr(ExprView::BoolLit(false), sp);
                            self.table.pod.push_expr(ExprView::If { cond: eq_i, then_expr: rest, else_expr: fl, has_else: true }, sp)
                        }
                    });
                } else {
                    let lt_i = self.build_sort_key_cmp_expr(af, bf, fty, false, sp)?;
                    acc = Some(match acc {
                        None => lt_i,
                        Some(rest) => {
                            let eq_i = self.build_sort_key_cmp_expr(af, bf, fty, true, sp)?;
                            let tr = self.table.pod.push_expr(ExprView::BoolLit(true), sp);
                            let fl = self.table.pod.push_expr(ExprView::BoolLit(false), sp);
                            let else_e = self.table.pod.push_expr(
                                ExprView::If { cond: eq_i, then_expr: rest, else_expr: fl, has_else: true },
                                sp,
                            );
                            self.table.pod.push_expr(
                                ExprView::If { cond: lt_i, then_expr: tr, else_expr: else_e, has_else: true },
                                sp,
                            )
                        }
                    });
                }
            }
            return acc;
        }
        match kt.classify() {
            TypeKind::Struct(sidx) => {
                let sdef = &self.table.structs[sidx as usize];
                let sname = self.table.symbols.resolve(sdef.name);
                let short_sname = sname.rsplit("::").next().unwrap_or(sname);
                let base_sname = short_sname.split("__").next().unwrap_or(short_sname);
                let is_rev = base_sname == "Reverse" && sdef.fields.len() == 1;
                if is_rev {
                    let fname = sdef.fields[0].name;
                    let fty = sdef.fields[0].ty;
                    let af = self.table.pod.push_expr(ExprView::FieldAccess { base: a, field: fname }, sp);
                    let bf = self.table.pod.push_expr(ExprView::FieldAccess { base: b, field: fname }, sp);
                    if is_eq {
                        return self.build_sort_key_cmp_expr(af, bf, fty, true, sp);
                    }
                    return self.build_sort_key_cmp_expr(bf, af, fty, false, sp);
                }
                let op = if is_eq { BinaryOp::Eq } else { BinaryOp::Lt };
                self.try_lower_lang_binop(op, a, b, sp)
            }
            _ => {
                let op = if is_eq {
                    BinaryOp::Eq
                } else if matches!(
                    kt,
                    TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::U64 | TypeId::USIZE | TypeId::CHAR | TypeId::BOOL
                ) {
                    BinaryOp::ULt
                } else {
                    BinaryOp::Lt
                };
                Some(self.table.pod.push_expr(ExprView::Binary { op, lhs: a, rhs: b }, sp))
            }
        }
    }

    /// Lowers `Vec::sort_by_key` to a stable in-place insertion sort using `__rux_vec_swap`.
    pub(super) fn lower_vec_sort_by_key(
        &mut self,
        vec_expr: ExprId,
        key_fn: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let mut stmts: Vec<(StmtView, Span)> = Vec::new();
        let coll_sym = self.materialize_iter_coll_sym(vec_expr, BorrowKind::Mutable, &mut stmts, sp)?;
        let (callee_opt, env_info, fn_var_opt, key_ty) = match self.table.pod.expr_node(key_fn).map(|(v, _)| v) {
            Some(ExprView::Closure { closure_idx, .. }) => {
                let meta = self.table.cold.closure_meta(closure_idx)?.clone();
                let (callee, env_bk) = if meta.call_fn_name != crate::core::SymbolId::NONE {
                    (meta.call_fn_name, Some(BorrowKind::Shared))
                } else if meta.call_mut_fn_name != crate::core::SymbolId::NONE {
                    (meta.call_mut_fn_name, Some(BorrowKind::Mutable))
                } else {
                    (meta.call_once_fn_name, None)
                };
                let env = if let Some(sidx) = meta.env_struct_idx {
                    let esym = self.fresh_synth_sym("sk_env");
                    stmts.push((
                        StmtView::Let {
                            name: esym,
                            mutable: env_bk == Some(BorrowKind::Mutable),
                            ty: TypeId::struct_type(sidx as u32),
                            init: key_fn,
                        },
                        sp,
                    ));
                    Some((esym, env_bk))
                } else {
                    None
                };
                (Some(callee), env, None, meta.return_ty)
            }
            _ => {
                let fty = self.resolve_expr_type(key_fn)?;
                let sig = fty.strip_ref().fn_ptr_idx()?;
                let ret_ty = self.table.cold.fn_ptr_sig(sig)?.return_ty;
                let fsym = self.fresh_synth_sym("sk_fn");
                stmts.push((StmtView::Let { name: fsym, mutable: false, ty: fty, init: key_fn }, sp));
                (None, None, Some(fsym), ret_ty)
            }
        };

        let n_sym = self.fresh_synth_sym("sk_n");
        let i_sym = self.fresh_synth_sym("sk_i");
        let j_sym = self.fresh_synth_sym("sk_j");
        let coll_v = self.table.pod.push_expr(ExprView::Var(coll_sym), sp);
        let len_e = self.push_recv_call("Vec::len", coll_v, &[], sp);
        stmts.push((StmtView::Let { name: n_sym, mutable: false, ty: TypeId::USIZE, init: len_e }, sp));
        let one = self.push_cast_int_lit(1, TypeId::USIZE, sp);
        stmts.push((StmtView::Let { name: i_sym, mutable: true, ty: TypeId::USIZE, init: one }, sp));

        let iv = self.table.pod.push_expr(ExprView::Var(i_sym), sp);
        let nv = self.table.pod.push_expr(ExprView::Var(n_sym), sp);
        let outer_cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::ULt, lhs: iv, rhs: nv }, sp);

        let jv = self.table.pod.push_expr(ExprView::Var(j_sym), sp);
        let zero = self.push_cast_int_lit(0, TypeId::USIZE, sp);
        let inner_cond = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::UGt, lhs: jv, rhs: zero }, sp);
        let j_prev = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: jv, rhs: one }, sp);

        let prev_ref = crate::syntax::sugar::build_elem_borrow_expr(&mut self.table, BorrowKind::Shared, coll_sym, j_prev, sp);
        let cur_ref = crate::syntax::sugar::build_elem_borrow_expr(&mut self.table, BorrowKind::Shared, coll_sym, jv, sp);
        let emit_invoke = |parser: &mut PodParser, arg: ExprId| -> ExprId {
            if let Some(callee) = callee_opt {
                let mut cargs = Vec::new();
                if let Some((esym, env_bk)) = env_info {
                    cargs.push(match env_bk {
                        Some(k) => parser.table.pod.push_expr(ExprView::Borrow { kind: k, target: esym }, sp),
                        None => parser.table.pod.push_expr(ExprView::Var(esym), sp),
                    });
                }
                cargs.push(arg);
                let (ls, lc) = parser.table.pod.push_expr_list(&cargs);
                parser.table.pod.push_expr(ExprView::Call { callee, list_start: ls, arg_count: lc }, sp)
            } else {
                let fv = parser.table.pod.push_expr(ExprView::Var(fn_var_opt.unwrap()), sp);
                let (ls, lc) = parser.table.pod.push_expr_list(&[arg]);
                parser.table.pod.push_expr(ExprView::FnPtrCall { fn_expr: fv, list_start: ls, arg_count: lc }, sp)
            }
        };
        let call_prev = emit_invoke(self, prev_ref);
        let call_cur = emit_invoke(self, cur_ref);
        let eff_kty = if key_ty != TypeId::UNKNOWN {
            key_ty
        } else {
            self.resolve_expr_type(call_prev).unwrap_or(TypeId::UNKNOWN)
        };
        if eff_kty == TypeId::UNKNOWN {
            return None;
        }
        let kp_sym = self.fresh_synth_sym("sk_kp");
        let kc_sym = self.fresh_synth_sym("sk_kc");
        let kp_v = self.table.pod.push_expr(ExprView::Var(kp_sym), sp);
        let kc_v = self.table.pod.push_expr(ExprView::Var(kc_sym), sp);
        let should_swap = self.build_sort_key_cmp_expr(kc_v, kp_v, eff_kty, false, sp)?;

        let swap_recv = self.table.pod.push_expr(ExprView::Var(coll_sym), sp);
        let swap_call = self.push_recv_call("__rux_vec_swap", swap_recv, &[j_prev, jv], sp);
        let (bs, _) = self.table.pod.push_stmts(&[
            (StmtView::Expr(swap_call), sp),
            (StmtView::Assign { target: j_sym, value: j_prev }, sp),
            (StmtView::Break, sp),
        ]);
        let inner_if = (
            StmtView::IfStmt {
                cond: should_swap,
                then_start: bs,
                then_len: 2,
                else_len: 1,
            },
            sp,
        );
        let (ibs, ibl) = self.table.pod.push_stmts(&[
            (StmtView::Let { name: kp_sym, mutable: false, ty: eff_kty, init: call_prev }, sp),
            (StmtView::Let { name: kc_sym, mutable: false, ty: eff_kty, init: call_cur }, sp),
            inner_if,
        ]);
        let inner_while = (StmtView::While { cond: inner_cond, body_start: ibs, body_len: ibl }, sp);
        let next_i = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: iv, rhs: one }, sp);
        let (obs, obl) = self.table.pod.push_stmts(&[
            (StmtView::Let { name: j_sym, mutable: true, ty: TypeId::USIZE, init: iv }, sp),
            inner_while,
            (StmtView::Assign { target: i_sym, value: next_i }, sp),
        ]);
        stmts.push((StmtView::While { cond: outer_cond, body_start: obs, body_len: obl }, sp));
        let (ss, sl) = self.table.pod.push_stmts(&stmts);
        let tail = self.table.pod.push_expr(ExprView::IntLit(0), sp);
        Some(self.table.pod.push_expr(ExprView::Block { stmt_start: ss, stmt_len: sl as u16, tail }, sp))
    }

    pub(super) fn push_cast_u64_lit(&mut self, v: u64, ty: TypeId, sp: Span) -> ExprId {
        if v <= i32::MAX as u64 {
            self.push_cast_int_lit(v as i32, ty, sp)
        } else {
            let e = self.push_int64_expr(v, TypeId::U64, sp);
            if ty == TypeId::U64 { e } else { self.table.pod.push_expr(ExprView::Cast { expr: e, ty }, sp) }
        }
    }

    /// Builds a `StmtView::Let` + shared borrow + closure/fn-ptr invocation for a predicate.
    pub(super) fn invoke_d5_pred(
        &mut self,
        pred: ExprId,
        pred_arg: ExprId,
        sp: Span,
    ) -> Option<(ExprId, Option<(StmtView, Span)>)> {
        let (pred_call, opt_env_st) = match self.table.pod.expr_node(pred).map(|(v, _)| v) {
            Some(ExprView::Closure { closure_idx, .. }) => {
                let meta = self.table.cold.closure_meta(closure_idx)?.clone();
                let (callee, env_bk) = if meta.call_fn_name != SymbolId::NONE {
                    (meta.call_fn_name, Some(BorrowKind::Shared))
                } else if meta.call_mut_fn_name != SymbolId::NONE {
                    (meta.call_mut_fn_name, Some(BorrowKind::Mutable))
                } else {
                    (meta.call_once_fn_name, None)
                };
                let mut cargs = Vec::new();
                let mut env_st = None;
                if let Some(sidx) = meta.env_struct_idx {
                    let esym = self.fresh_synth_sym("it_env");
                    env_st = Some((
                        StmtView::Let {
                            name: esym,
                            mutable: env_bk == Some(BorrowKind::Mutable),
                            ty: TypeId::struct_type(sidx as u32),
                            init: pred,
                        },
                        sp,
                    ));
                    cargs.push(match env_bk {
                        Some(k) => self.table.pod.push_expr(ExprView::Borrow { kind: k, target: esym }, sp),
                        None => self.table.pod.push_expr(ExprView::Var(esym), sp),
                    });
                }
                cargs.push(pred_arg);
                let (ls, lc) = self.table.pod.push_expr_list(&cargs);
                (self.table.pod.push_expr(ExprView::Call { callee, list_start: ls, arg_count: lc }, sp), env_st)
            }
            _ => {
                let (ls, lc) = self.table.pod.push_expr_list(&[pred_arg]);
                (self.table.pod.push_expr(ExprView::FnPtrCall { fn_expr: pred, list_start: ls, arg_count: lc }, sp), None)
            }
        };
        Some((pred_call, opt_env_st))
    }
}
