//! Aggregate type, ownership, and slice-handle inference helpers for [super::FnLowerer].

use super::*;

fn strip_num_prefix(cname: &str) -> &str {
    cname
        .strip_prefix("core::num::")
        .or_else(|| cname.strip_prefix("std::num::"))
        .unwrap_or(cname)
}

pub(in crate::mir) fn parse_from_str_radix_spec(cname: &str) -> Option<(u8, bool)> {
    let bare = strip_num_prefix(cname);
    match bare {
        "u8::from_str_radix" => Some((8, false)),
        "i8::from_str_radix" => Some((8, true)),
        "u16::from_str_radix" => Some((16, false)),
        "i16::from_str_radix" => Some((16, true)),
        "u32::from_str_radix" => Some((32, false)),
        "i32::from_str_radix" => Some((32, true)),
        "u64::from_str_radix" => Some((64, false)),
        "i64::from_str_radix" => Some((64, true)),
        "usize::from_str_radix" => Some((64, false)),
        "isize::from_str_radix" => Some((64, true)),
        _ => None,
    }
}

pub(in crate::mir) fn radix_result_enum_name(cname: &str) -> Option<&'static str> {
    match strip_num_prefix(cname) {
        "u8::from_str_radix" => Some("__Result_u8_i32"),
        "i8::from_str_radix" => Some("__Result_i8_i32"),
        "u16::from_str_radix" => Some("__Result_u16_i32"),
        "i16::from_str_radix" => Some("__Result_i16_i32"),
        "u32::from_str_radix" => Some("__Result_u32_i32"),
        "i32::from_str_radix" => Some("__Result_i32_i32"),
        "u64::from_str_radix" => Some("__Result_u64_i32"),
        "i64::from_str_radix" => Some("__Result_i64_i32"),
        "usize::from_str_radix" => Some("__Result_usize_i32"),
        "isize::from_str_radix" => Some("__Result_isize_i32"),
        _ => None,
    }
}

pub(in crate::mir) fn is_char_from_u32_name(cname: &str) -> bool {
    matches!(
        cname,
        "char::from_u32" | "core::char::from_u32" | "std::char::from_u32"
    )
}

pub(in crate::mir) fn is_char_replacement_name(name: &str) -> bool {
    matches!(
        name,
        "char::REPLACEMENT_CHARACTER"
            | "core::char::REPLACEMENT_CHARACTER"
            | "std::char::REPLACEMENT_CHARACTER"
    )
}

pub(in crate::mir) fn is_reverse_new_name(cname: &str) -> bool {
    matches!(
        cname,
        "Reverse::new" | "std::cmp::Reverse::new" | "core::cmp::Reverse::new" | "Reverse"
    )
}


impl<'a> FnLowerer<'a> {
    pub(in crate::mir) fn expr_owns_temp_agg(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::StructInit { .. }
            | ExprView::UnionInit { .. }
            | ExprView::EnumInit { .. }
            | ExprView::ArrayLit { .. }
            | ExprView::TupleLit { .. }
            | ExprView::Closure { .. }
            | ExprView::AsyncBlock { .. }
            | ExprView::FnPtrCall { .. }
            | ExprView::DynCall { .. }
            | ExprView::Try(_) => true,
            ExprView::Var(s) if self.dyn_slice_vars.contains(&s) => true,
            ExprView::SubSlice { .. } => self.is_dyn_subslice_expr(expr_id),
            ExprView::Call { callee, .. } => !matches!(
                self.table.symbols.resolve(callee),
                "HashMap::index"
                    | "HashMap::get"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
                    | "__elem_borrow"
                    | "String::as_str"
                    | "String::as_bytes"
            ),
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => {
                self.expr_owns_temp_agg(base)
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.expr_owns_temp_agg(then_expr)
                    || (has_else && else_expr != ExprId::NONE && self.expr_owns_temp_agg(else_expr))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym) {
                        return !self.infer_expr_is_borrowed_agg(linit)
                            && !crate::mir::agg_help::expr_has_borrow_root(self.table, linit);
                    }
                }
                self.expr_owns_temp_agg(tail)
            }
            ExprView::UnsafeBlock(inner) => self.expr_owns_temp_agg(inner),
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let scrut_owns = self.expr_owns_temp_agg(scrutinee)
                    || matches!(
                        self.table.pod.expr_node(scrutinee).map(|(v, _)| v),
                        Some(ExprView::Var(s)) if !self.ref_agg_vars.contains(&s)
                    );
                arms.iter().any(|arm| {
                    if self.expr_owns_temp_agg(arm.body) {
                        return true;
                    }
                    if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                        let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                        if arm.bindings[..cnt].iter().any(|&b| b != SymbolId::NONE && b == bs) {
                            return scrut_owns;
                        }
                    }
                    false
                })
            }
            _ => false,
        }
    }

    pub(in crate::mir) fn expr_has_mixed_agg_ownership(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } if has_else && else_expr != ExprId::NONE => {
                self.expr_owns_temp_agg(then_expr) != self.expr_owns_temp_agg(else_expr)
                    || self.expr_has_mixed_agg_ownership(then_expr)
                    || self.expr_has_mixed_agg_ownership(else_expr)
            }
            ExprView::Block { tail, .. } => {
                tail != ExprId::NONE && self.expr_has_mixed_agg_ownership(tail)
            }
            ExprView::UnsafeBlock(inner) => self.expr_has_mixed_agg_ownership(inner),
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let scrut_owns = self.expr_owns_temp_agg(scrutinee)
                    || matches!(
                        self.table.pod.expr_node(scrutinee).map(|(v, _)| v),
                        Some(ExprView::Var(s)) if !self.ref_agg_vars.contains(&s)
                    );
                let mut saw_own = false;
                let mut saw_borrow = false;
                for arm in arms {
                    let owns = if self.expr_owns_temp_agg(arm.body) {
                        true
                    } else if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                        let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                        arm.bindings[..cnt].iter().any(|&b| b != SymbolId::NONE && b == bs)
                            && scrut_owns
                    } else {
                        false
                    };
                    if owns {
                        saw_own = true;
                    } else {
                        saw_borrow = true;
                    }
                }
                saw_own && saw_borrow
            }
            _ => false,
        }
    }

    pub(in crate::mir) fn root_var_sym(&self, mut expr_id: ExprId) -> Option<SymbolId> {
        for _ in 0..16 {
            match self.table.pod.expr_node(expr_id).map(|(v, _)| v)? {
                ExprView::Var(sym) => return Some(sym),
                ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => expr_id = base,
                _ => return None,
            }
        }
        None
    }

    pub(in crate::mir) fn root_var_sym_with_borrow(&self, mut expr_id: ExprId) -> Option<SymbolId> {
        for _ in 0..16 {
            match self.table.pod.expr_node(expr_id).map(|(v, _)| v)? {
                ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => return Some(sym),
                ExprView::BorrowField { base, .. } => return Some(base),
                ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => expr_id = base,
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                } if self.table.symbols.resolve(callee) == "__elem_borrow" && arg_count >= 1 => {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    expr_id = *exprs.last()?;
                }
                _ => return None,
            }
        }
        None
    }

    pub(in crate::mir) fn copy_agg_slots(&mut self, src_base: u16, dst_base: u16, count: u16) -> u16 {
        self.emit_rt(RtEmitOp::CopySlots {
            src_base,
            dst_base,
            count,
        })
    }

    pub(in crate::mir) fn lower_dyn_pop(&mut self, vslot: u16, dst_opt_slot: u16, stride: u16) {
        self.emit_rt(RtEmitOp::DynPop {
            vslot,
            dst_opt_slot,
            stride,
        });
    }

    pub(in crate::mir) fn extract_str_arg(&mut self, expr_id: ExprId) -> Option<u16> {
        match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                Some(self.intern_str(self.table.symbols.resolve(sym)))
            }
            _ => None,
        }
    }

    /// Infers the resolved `TypeId` (aggregate or scalar) of an expression when known.
    #[allow(dead_code)]
    pub(in crate::mir) fn infer_expr_type(&self, expr_id: ExprId) -> Option<TypeId> {
        if let Some((agg_ty, _)) = self.infer_expr_agg_info(expr_id) {
            return Some(self.resolve_mir_ty(agg_ty));
        }
        if let Some(sc_ty) = self.infer_expr_scalar_ty(expr_id, 0) {
            return Some(self.resolve_mir_ty(sc_ty));
        }
        match self.table.pod.expr_node(expr_id)?.0 {
            ExprView::IntLit(_) => Some(TypeId::I32),
            ExprView::StrLit(_) => Some(TypeId::STR),
            ExprView::ByteStrLit(_) => Some(TypeId::BYTES),
            _ => None,
        }
    }

    /// Infers the aggregate payload `TypeId` carried by `Some(x)` / `Ok(x)` from a `match` scrutinee.
    pub(in crate::mir) fn infer_scrutinee_payload_agg_ty(&self, scrutinee: ExprId) -> Option<TypeId> {
        let val_ty = match self.table.pod.expr_node(scrutinee)?.0 {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.enum_payload_tys.get(&sym).copied()?
            }
            ExprView::Deref(inner) => return self.infer_scrutinee_payload_agg_ty(inner),
            ExprView::FieldAccess { base, field } => {
                let (base_ty, _) = self.infer_expr_agg_info(base)?;
                let (_, fty) =
                    resolve_struct_field_layout(self.table, self.all_modules, base_ty, field);
                let TypeKind::Enum(eidx) = fty.classify() else {
                    return None;
                };
                let edef = self.table.enums.get(eidx)?;
                edef.variants
                    .iter()
                    .find(|v| {
                        matches!(self.table.symbols.resolve(v.name), "Some" | "Ok")
                            || v.discriminant == 1
                    })
                    .and_then(|v| v.payload_types.first().copied())?
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                let exprs = self.table.pod.expr_list(list_start, arg_count);
                let first = *exprs.first()?;
                if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
                    self.resolve_map_layout(first).map(|l| l.val_ty)?
                } else if cname == "Vec::pop" {
                    self.resolve_vec_slot_and_elem(first).1
                } else if matches!(cname, "Vec::get" | "Vec::first" | "Vec::last") {
                    TypeId::ref_of_elem(
                        self.resolve_vec_slot_and_elem(first).1,
                        BorrowKind::Shared,
                    )
                } else {
                    return None;
                }
            }
            ExprView::UnsafeBlock(inner) => return self.infer_scrutinee_payload_agg_ty(inner),
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym) {
                        return self.infer_scrutinee_payload_agg_ty(linit);
                    }
                }
                return self.infer_scrutinee_payload_agg_ty(tail);
            }
            _ => return None,
        };
        let val_ty = self.resolve_mir_ty(val_ty);
        let bare_ty = val_ty.strip_ref();
        if matches!(
            bare_ty.classify(),
            TypeKind::Struct(_)
                | TypeKind::Enum(_)
                | TypeKind::Vec(_)
                | TypeKind::Map(_, _)
                | TypeKind::Array(_, _)
        ) || is_str_like_ty(bare_ty)
            || bare_ty.is_tuple()
            || bare_ty.is_fn_ptr()
            || bare_ty.is_closure_ty()
            || bare_ty.is_future_sm()
        {
            Some(val_ty)
        } else {
            None
        }
    }

    pub(in crate::mir) fn is_type_copy_mir(&self, ty: TypeId) -> bool {
        self.is_type_copy_mir_depth(ty, 0)
    }

    pub(super) fn is_type_copy_mir_depth(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        let ty = self.resolve_mir_ty(ty);
        if ty.is_dyn_fat_ptr() {
            return ty.borrow_kind() != Some(BorrowKind::Mutable)
                && ty.strip_one_raw_ptr().is_none_or(|(_, m)| !m);
        }
        match ty.borrow_kind() {
            Some(BorrowKind::Shared) => return true,
            Some(BorrowKind::Mutable) => return false,
            None => {}
        }
        if matches!(ty, TypeId::STR | TypeId::BYTES) {
            return true;
        }
        if ty.is_atomic() || ty == TypeId::STRING || ty == TypeId::MUT_REF_I32 {
            return false;
        }
        if let Some(c) = self.is_b2_type_copy_mir(ty, depth) {
            return c;
        }
        match ty.classify() {
            TypeKind::Primitive(_) | TypeKind::ArrayI32(_) | TypeKind::RawPtr { .. } => true,
            TypeKind::Array(elem, _) => self.is_type_copy_mir_depth(elem, depth + 1),
            TypeKind::Vec(_) | TypeKind::Map(_, _) => false,
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|u| {
                    u.fields
                        .iter()
                        .all(|f| self.is_type_copy_mir_depth(f.ty, depth + 1))
                })
                .unwrap_or(true),
            TypeKind::Struct(sidx) => {
                if self.struct_has_direct_drop(sidx) {
                    return false;
                }
                self.table
                    .structs
                    .get(sidx)
                    .map(|s| {
                        s.is_copy
                            && s.fields.iter().enumerate().all(|(fi, f)| {
                                self.table.struct_field_borrow(sidx, fi)
                                    != Some(BorrowKind::Mutable)
                                    && self.is_type_copy_mir_depth(f.ty, depth + 1)
                            })
                    })
                    .unwrap_or(false)
            }
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|edef| {
                    edef.variants.iter().all(|v| {
                        v.payload_types
                            .iter()
                            .all(|&pty| self.is_type_copy_mir_depth(pty, depth + 1))
                    })
                })
                .unwrap_or(true),
        }
    }

    fn is_b2_type_copy_mir(&self, ty: TypeId, depth: usize) -> Option<bool> {
        let bare = ty.strip_ref();
        if bare.is_fn_ptr() {
            return Some(true);
        }
        if let Some(tidx) = bare.tuple_idx() {
            let Some(layout) =
                crate::mir::agg_help::resolve_tuple_layout(self.table, self.all_modules, tidx, depth)
            else {
                return Some(false);
            };
            return Some(
                layout
                    .elems
                    .iter()
                    .all(|e| self.is_type_copy_mir_depth(e.ty, depth + 1)),
            );
        }
        if let Some(cidx) = bare.closure_idx() {
            let Some((_, meta)) =
                crate::mir::b2_meta::find_closure_meta(self.table, self.all_modules, cidx)
            else {
                return Some(false);
            };
            if !meta.is_copy {
                return Some(false);
            }
            return Some(meta.captures.iter().all(|c| match c.mode {
                crate::core::cold_meta::CaptureMode::ByRef => true,
                crate::core::cold_meta::CaptureMode::ByMutRef => false,
                crate::core::cold_meta::CaptureMode::ByMove => {
                    self.is_type_copy_mir_depth(c.ty, depth + 1)
                }
            }));
        }
        if bare.is_future_sm() {
            return Some(false);
        }
        None
    }

    fn b2_agg_contains_str_like(&self, ty: TypeId, depth: usize) -> Option<bool> {
        if ty.is_fn_ptr() {
            return Some(false);
        }
        if let Some(tidx) = ty.tuple_idx() {
            let has_str =
                crate::mir::agg_help::resolve_tuple_layout(self.table, self.all_modules, tidx, depth)
                    .is_some_and(|l| {
                        l.elems
                            .iter()
                            .any(|e| self.agg_contains_str_like(e.ty, depth + 1))
                    });
            return Some(has_str);
        }
        if let Some(cidx) = ty.closure_idx() {
            let has_str =
                crate::mir::b2_meta::find_closure_meta(self.table, self.all_modules, cidx)
                    .is_some_and(|(_, meta)| {
                        meta.captures
                            .iter()
                            .any(|c| self.agg_contains_str_like(c.ty, depth + 1))
                    });
            return Some(has_str);
        }
        if let Some(midx) = ty.future_sm_idx() {
            let has_str = self.async_state_struct_for_ty(midx).is_some_and(|(_, _, sdef)| {
                sdef.fields
                    .iter()
                    .any(|f| self.agg_contains_str_like(f.ty, depth + 1))
            });
            return Some(has_str);
        }
        None
    }

    pub(in crate::mir) fn agg_contains_str_like(&self, ty: TypeId, depth: usize) -> bool {
        let ty = self.resolve_mir_ty(ty);
        if depth > 16 || ty.is_explicit_ref() {
            return false;
        }
        if matches!(ty, TypeId::STR | TypeId::BYTES) {
            return true;
        }
        if let Some(has_str) = self.b2_agg_contains_str_like(ty, depth) {
            return has_str;
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| {
                    s.fields.iter().enumerate().any(|(fi, f)| {
                        self.table.struct_field_borrow(sidx, fi).is_none()
                            && self.agg_contains_str_like(f.ty, depth + 1)
                    })
                })
                .unwrap_or(false),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| {
                    e.variants.iter().any(|v| {
                        v.payload_types
                            .iter()
                            .any(|&pty| self.agg_contains_str_like(pty, depth + 1))
                    })
                })
                .unwrap_or(false),
            TypeKind::Array(elem, _) => self.agg_contains_str_like(elem, depth + 1),
            _ => false,
        }
    }

    pub(in crate::mir) fn unwrap_pin_expr(&self, mut eid: ExprId) -> ExprId {
        for _ in 0..16 {
            let syn = crate::mir::b2_meta::unwrap_pin_syntax_expr(self.table, eid);
            if syn != eid {
                eid = syn;
                continue;
            }
            if let Some((ExprView::FieldAccess { base, field }, _)) = self.table.pod.expr_node(eid)
            {
                if self.table.symbols.resolve(field) == "pointer" {
                    let bty = self
                        .infer_expr_agg_info(base)
                        .map(|(t, _)| t)
                        .or_else(|| self.infer_expr_scalar_ty(base, 0));
                    if bty.is_some_and(|t| self.is_pin_pointer_field_access(t, field)) {
                        eid = base;
                        continue;
                    }
                }
            }
            break;
        }
        eid
    }

    /// Promotes signed `Div/Rem/Lt/Le/Gt/Ge/Shr` to unsigned variants when either operand is unsigned.
    pub(in crate::mir) fn resolve_binop_unsigned(
        &self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> BinaryOp {
        let needs_check = matches!(
            op,
            BinaryOp::Div
                | BinaryOp::Rem
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Shr
        );
        if !needs_check {
            return op;
        }
        let lhs_unsigned = self
            .infer_expr_scalar_ty(lhs, 0)
            .is_some_and(|t| t.strip_ref().is_unsigned());
        let rhs_unsigned = self
            .infer_expr_scalar_ty(rhs, 0)
            .is_some_and(|t| t.strip_ref().is_unsigned());
        if !lhs_unsigned && !rhs_unsigned {
            return op;
        }
        match op {
            BinaryOp::Div => BinaryOp::UDiv,
            BinaryOp::Rem => BinaryOp::URem,
            BinaryOp::Lt => BinaryOp::ULt,
            BinaryOp::Le => BinaryOp::ULe,
            BinaryOp::Gt => BinaryOp::UGt,
            BinaryOp::Ge => BinaryOp::UGe,
            BinaryOp::Shr => BinaryOp::UShr,
            other => other,
        }
    }

    pub(in crate::mir) fn is_sym_locally_bound(&self, sym: SymbolId) -> bool {
        self.var_regs.contains_key(&sym)
            || self.agg_vars.contains_key(&sym)
            || self.scalar_addr_slots.contains_key(&sym)
            || self.mut_ptr_vars.contains_key(&sym)
            || self.slice_vars.contains(&sym)
            || self.ptr_origins.contains_key(&sym)
    }


    pub(in crate::mir) fn find_local_static_ty(&self, sym: SymbolId) -> Option<TypeId> {
        if sym == SymbolId::NONE || self.is_sym_locally_bound(sym) {
            return None;
        }
        let sname = self.table.symbols.resolve(sym);
        for d in self.table.cold.pools().ext.view().extern_statics {
            if let Some(qual) = d.link_name.strip_prefix("__rux_local_static::") {
                if d.local_name == sym || self.table.symbols.resolve(d.local_name) == sname || qual == sname {
                    return Some(self.resolve_mir_ty(d.ty));
                }
            }
        }
        for (mprefix, mtable) in self.all_modules {
            for d in mtable.cold.pools().ext.view().extern_statics {
                if let Some(qual) = d.link_name.strip_prefix("__rux_local_static::") {
                    let decl_local = mtable.symbols.resolve(d.local_name);
                    let qualified_local = if mprefix.is_empty() { decl_local.to_string() } else { format!("{mprefix}::{decl_local}") };
                    if qual == sname || qualified_local == sname {
                        return Some(resolve_mir_type(mtable, d.ty));
                    }
                }
            }
        }
        None
    }

    pub(in crate::mir) fn resolve_enum_variant_call(
        &self,
        cname: &str,
    ) -> Option<(usize, i32, Vec<TypeId>)> {
        let (enum_part, var_part) = cname.rsplit_once("::")?;
        let enum_short = enum_part.rsplit("::").next().unwrap_or(enum_part);
        for (eidx, edef) in self.table.enums.iter().enumerate() {
            let ename = self.table.symbols.resolve(edef.name);
            let eshort = ename.rsplit("::").next().unwrap_or(ename);
            if ename == enum_part || eshort == enum_short {
                if let Some(v) = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == var_part)
                {
                    return Some((eidx, v.discriminant, v.payload_types.clone()));
                }
            }
        }
        None
    }

    pub(in crate::mir) fn find_option_enum_meta(&self) -> (u32, i32, i32) {
        for (i, edef) in self.table.enums.iter().enumerate() {
            let nm = self.table.symbols.resolve(edef.name);
            let short = nm.rsplit("::").next().unwrap_or(nm);
            if short == "Option" || short.starts_with("__Option_") || short.starts_with("Option__") {
                let some_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Some")
                    .map(|v| v.discriminant);
                let none_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "None")
                    .map(|v| v.discriminant);
                if let (Some(sd), Some(nd)) = (some_d, none_d) {
                    return (i as u32, sd, nd);
                }
            }
        }
        (0, 1, 0)
    }


    pub(in crate::mir) fn find_named_option_meta(&self, target: &str) -> (u32, i32, i32) {
        for (i, edef) in self.table.enums.iter().enumerate() {
            let nm = self.table.symbols.resolve(edef.name);
            let short = nm.rsplit("::").next().unwrap_or(nm);
            if short == target {
                let some_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Some")
                    .map(|v| v.discriminant);
                let none_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "None")
                    .map(|v| v.discriminant);
                if let (Some(sd), Some(nd)) = (some_d, none_d) {
                    return (i as u32, sd, nd);
                }
            }
        }
        self.find_option_enum_meta()
    }

    pub(in crate::mir) fn find_result_enum_meta(&self) -> (u32, i32, i32) {
        for (i, edef) in self.table.enums.iter().enumerate() {
            let nm = self.table.symbols.resolve(edef.name);
            let short = nm.rsplit("::").next().unwrap_or(nm);
            if short == "Result" || short.starts_with("__Result_") || short.starts_with("Result__") {
                let ok_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                    .map(|v| v.discriminant);
                let err_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Err")
                    .map(|v| v.discriminant);
                if let (Some(od), Some(ed)) = (ok_d, err_d) {
                    return (i as u32, od, ed);
                }
            }
        }
        (0, 1, 0)
    }


    pub(in crate::mir) fn find_named_result_meta(&self, target: &str) -> (u32, i32, i32) {
        for (i, edef) in self.table.enums.iter().enumerate() {
            let nm = self.table.symbols.resolve(edef.name);
            let short = nm.rsplit("::").next().unwrap_or(nm);
            if short == target {
                let ok_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                    .map(|v| v.discriminant);
                let err_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Err")
                    .map(|v| v.discriminant);
                if let (Some(od), Some(ed)) = (ok_d, err_d) {
                    return (i as u32, od, ed);
                }
            }
        }
        self.find_result_enum_meta()
    }

    /// Lowers `__rux_vec_pop_front_char(&mut Vec<char>)`: returns element 0 and shifts `[1..len]` left.

    pub(in crate::mir) fn infer_d5_or_base_enum_payload_ty(
        &self,
        eid: ExprId,
    ) -> Option<TypeId> {
        if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(eid) {
            let cname = self.table.symbols.resolve(callee);
            if is_char_from_u32_name(cname) {
                return Some(TypeId::CHAR);
            }
            if let Some((bits, signed)) = parse_from_str_radix_spec(cname) {
                let ty = match (bits, signed) {
                    (8, false) => TypeId::U8,
                    (8, true) => TypeId::I8,
                    (16, false) => TypeId::U16,
                    (16, true) => TypeId::I16,
                    (32, false) => TypeId::U32,
                    (32, true) => TypeId::I32,
                    (64, false) => TypeId::U64,
                    (_, true) => TypeId::I64,
                    _ => TypeId::U64,
                };
                return Some(ty);
            }
        }
        self.infer_scrutinee_payload_agg_ty(eid)
            .or_else(|| self.infer_init_enum_payload_ty(eid))
    }

    /// Supplements `infer_expr_agg_info` for D5 built-ins, unit/tuple structs,
    /// and local static variables without touching frozen `src/mir/fn_ctx/`.
    pub(in crate::mir) fn infer_d5_or_base_agg_info(
        &self,
        expr_id: ExprId,
    ) -> Option<(TypeId, u16)> {
        if let Some(base) = self.infer_expr_agg_info(expr_id) {
            return Some(base);
        }
        let view = self.table.pod.expr_node(expr_id).map(|(v, _)| v)?;
        match view {
            ExprView::Call { callee, list_start, arg_count } => {
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "__rux_str_repeat_char" | "__rux_f64_to_string" | "__rux_int_to_string") {
                    return Some((TypeId::STRING, 4));
                }
                if cname == "__rux_vec_swap_remove" {
                    if let Some(&varg) = self.table.pod.expr_list(list_start, arg_count).first() {
                        let ety = self.resolve_vec_slot_and_elem(varg).1;
                        let stride = self.vec_elem_stride(ety);
                        if self.is_agg_ty(ety) || stride > 1 {
                            return Some((ety, stride));
                        }
                    }
                    return None;
                }
                if matches!(cname, "__rux_str_parse_f64" | "__rux_str_parse_f32") {
                    let is_f64 = cname == "__rux_str_parse_f64";
                    let (eidx, _, _) = self.find_named_result_meta(if is_f64 { "__Result_f64_i32" } else { "__Result_f32_i32" });
                    let slots = if is_f64 { 3 } else { 2 };
                    return Some((TypeId::enum_type(eidx), slots));
                }
                if is_char_from_u32_name(cname) {
                    let (eidx, _, _) = self.find_named_option_meta("__Option_char");
                    return Some((TypeId::enum_type(eidx), 2));
                }
                if let Some((bits, _)) = parse_from_str_radix_spec(cname) {
                    let (eidx, _, _) = radix_result_enum_name(cname)
                        .map_or_else(|| self.find_result_enum_meta(), |rn| self.find_named_result_meta(rn));
                    let slots = if bits == 64 { 3 } else { 2 };
                    return Some((TypeId::enum_type(eidx), slots));
                }
                if matches!(
                    cname,
                    "__rux_write_fmt" | "String::write_str" | "String::write_char"
                ) {
                    let (eidx, _, _) = self.find_result_enum_meta();
                    return Some((TypeId::enum_type(eidx), 2));
                }
                if self.resolve_ast_callee(callee).is_none() {
                    if let Some((sidx, _)) = self.find_struct_by_name(callee) {
                        let sty = TypeId::struct_type(sidx as u32);
                        return Some((sty, self.agg_type_slots(sty).max(1)));
                    }
                    if let Some((eidx, _, _)) = self.resolve_enum_variant_call(cname) {
                        let ety = TypeId::enum_type(eidx as u32);
                        return Some((ety, self.agg_type_slots(ety).max(2)));
                    }
                }
                None
            }
            ExprView::Var(sym) => {
                if let Some(ty) = self.find_local_static_ty(sym) {
                    if self.is_agg_ty(ty) {
                        return Some((ty, self.agg_type_slots(ty).max(1)));
                    }
                }
                if !self.var_regs.contains_key(&sym)
                    && !self.agg_vars.contains_key(&sym)
                    && !self.scalar_addr_slots.contains_key(&sym)
                    && !self.mut_ptr_vars.contains_key(&sym)
                {
                    if let Some((sidx, sdef)) = self.find_struct_by_name(sym) {
                        if sdef.fields.is_empty() {
                            let sty = TypeId::struct_type(sidx as u32);
                            return Some((sty, self.agg_type_slots(sty).max(1)));
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }
}
