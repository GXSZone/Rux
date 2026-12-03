//! Aggregate type, ownership, and slice-handle inference helpers for [super::FnLowerer].

use super::*;

impl<'a> FnLowerer<'a> {
    pub(super) fn find_block_let_init(
        &self,
        stmt_start: u32,
        stmt_len: u16,
        sym: SymbolId,
    ) -> Option<(TypeId, ExprId)> {
        let start = stmt_start as usize;
        let end = start.saturating_add(stmt_len as usize);
        for idx in (start..end).rev() {
            if let Some((StmtView::Let { name, ty, init, .. }, _)) =
                self.table.pod.stmt_node(StmtId(idx as u32))
            {
                if name == sym {
                    return Some((ty, init));
                }
            }
        }
        None
    }

    fn unwrap_block_tail_var(&self, expr_id: ExprId) -> Option<SymbolId> {
        let cur = expr_id;
        for _ in 0..8 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v)? {
                ExprView::Var(sym) => return Some(sym),
                ExprView::Block {
                    stmt_start,
                    stmt_len,
                    tail,
                } if tail != ExprId::NONE => {
                    if let Some(sym) = self.unwrap_block_tail_var(tail) {
                        if self.find_block_let_init(stmt_start, stmt_len, sym).is_none() {
                            return Some(sym);
                        }
                    }
                    return None;
                }
                ExprView::UnsafeBlock(inner) => return self.unwrap_block_tail_var(inner),
                _ => return None,
            }
        }
        None
    }

    pub(in crate::mir) fn infer_expr_is_borrowed_agg(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Var(sym) => self.ref_agg_vars.contains(&sym),
            ExprView::Borrow { .. } | ExprView::BorrowField { .. } => true,
            ExprView::Deref(inner) => self.infer_expr_is_borrowed_agg(inner),
            ExprView::FieldAccess { base, .. } => {
                if let Some((rsym, roff)) = crate::mir::agg_help::resolve_agg_root_and_rel_offset(
                    self.table,
                    self.all_modules,
                    &self.agg_vars,
                    expr_id,
                ) {
                    if let Some((_, rty)) =
                        resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
                    {
                        if self.borrowed_struct_fields.contains(&(rsym, roff, rty)) {
                            return true;
                        }
                    }
                }
                if crate::mir::agg_help::resolve_field_path_struct_borrow(
                    self.table,
                    self.all_modules,
                    &self.agg_vars,
                    expr_id,
                ) {
                    return true;
                }
                self.infer_expr_is_borrowed_agg(base)
            }
            ExprView::SliceIndex { base, .. } => {
                self.infer_expr_agg_info(base).is_some_and(|(t, _)| match t.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e.is_explicit_ref(),
                    _ => false,
                }) || self.infer_expr_is_borrowed_agg(base)
            }
            ExprView::ArrayIndex { base, .. } => {
                self.ref_agg_vars.contains(&base)
                    || self.agg_vars.get(&base).is_some_and(|&(_, t)| match t.classify() {
                        TypeKind::Vec(e) | TypeKind::Array(e, _) => e.is_explicit_ref(),
                        _ => false,
                    })
            }
            ExprView::Call { callee, .. } => matches!(
                self.table.symbols.resolve(callee),
                "HashMap::get"
                    | "HashMap::index"
                    | "__rux_hashmap_slot_key"
                    | "__rux_hashmap_slot_val"
                    | "__elem_borrow"
                    | "String::as_str"
                    | "String::as_bytes"
            ),
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_borrowed = self.infer_expr_is_borrowed_agg(scrutinee);
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter().any(|arm| {
                    if self.infer_expr_is_borrowed_agg(arm.body) {
                        return true;
                    }
                    if scrut_borrowed {
                        if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                            let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                            return arm.bindings[..cnt].iter().any(|&b| b != SymbolId::NONE && b == bs);
                        }
                    }
                    false
                })
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.infer_expr_is_borrowed_agg(then_expr)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.infer_expr_is_borrowed_agg(else_expr))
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
                        return self.infer_expr_is_borrowed_agg(linit);
                    }
                }
                self.infer_expr_is_borrowed_agg(tail)
            }
            ExprView::UnsafeBlock(inner) => self.infer_expr_is_borrowed_agg(inner),
            _ => false,
        }
    }

    pub(in crate::mir) fn expr_owns_temp_agg(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::StructInit { .. }
            | ExprView::UnionInit { .. }
            | ExprView::EnumInit { .. }
            | ExprView::ArrayLit { .. }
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

    pub(in crate::mir) fn infer_init_enum_payload_ty(&self, expr_id: ExprId) -> Option<TypeId> {
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.enum_payload_tys.get(&sym).copied()
            }
            ExprView::Deref(inner) => self.infer_init_enum_payload_ty(inner),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                let exprs = self.table.pod.expr_list(list_start, arg_count);
                let first = *exprs.first()?;
                if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
                    self.resolve_map_layout(first).map(|l| l.val_ty)
                } else if cname == "Vec::pop" {
                    Some(self.resolve_vec_slot_and_elem(first).1)
                } else {
                    None
                }
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
                ..
            } => {
                let ename = self.table.symbols.resolve(enum_name);
                let vname = self.table.symbols.resolve(variant);
                if (is_option_enum_name(ename) || is_result_enum_name(ename))
                    && matches!(vname, "Some" | "Ok")
                    && payload_len >= 1
                {
                    let items = self.table.pod.expr_list(list_start, payload_len as u16);
                    items.first().and_then(|&e| {
                        let (pty, _) = self.infer_expr_agg_info(e)?;
                        if !pty.is_explicit_ref() && self.infer_expr_is_borrowed_agg(e) {
                            let bk = match self.table.pod.expr_node(e).map(|(v, _)| v) {
                                Some(ExprView::Borrow { kind, .. })
                                | Some(ExprView::BorrowField { kind, .. }) => kind,
                                _ => BorrowKind::Shared,
                            };
                            Some(TypeId::ref_of_elem(pty, bk))
                        } else {
                            Some(pty)
                        }
                    })
                } else {
                    None
                }
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self.infer_init_enum_payload_ty(then_expr).or_else(|| {
                if has_else && else_expr != ExprId::NONE {
                    self.infer_init_enum_payload_ty(else_expr)
                } else {
                    None
                }
            }),
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter()
                    .find_map(|arm| self.infer_init_enum_payload_ty(arm.body))
            }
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
                        return self.infer_init_enum_payload_ty(linit);
                    }
                }
                self.infer_init_enum_payload_ty(tail)
            }
            ExprView::UnsafeBlock(inner) => self.infer_init_enum_payload_ty(inner),
            _ => None,
        }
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

    fn find_builtin_enum_idx(&self, primary: &str, mono_prefix: &str) -> u32 {
        self.table
            .enums
            .iter()
            .position(|e| self.table.symbols.resolve(e.name) == primary)
            .or_else(|| {
                self.table
                    .enums
                    .iter()
                    .position(|e| self.table.symbols.resolve(e.name).starts_with(mono_prefix))
            })
            .unwrap_or(0) as u32
    }

    pub(in crate::mir) fn infer_expr_agg_info(&self, expr_id: ExprId) -> Option<(TypeId, u16)> {
        self.infer_expr_agg_info_masked(expr_id, &HashSet::new(), 0)
    }

    pub(super) fn infer_expr_agg_info_masked(
        &self,
        expr_id: ExprId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> Option<(TypeId, u16)> {
        if expr_id == ExprId::NONE || depth >= 32 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                if masked.contains(&sym) {
                    return None;
                }
                let &(_, ty) = self.agg_vars.get(&sym)?;
                let slots = self
                    .agg_var_slots
                    .get(&sym)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(ty));
                Some((ty, slots))
            }
            ExprView::BorrowField { base, field, .. } => {
                if masked.contains(&base) {
                    return None;
                }
                let &(_, base_ty) = self.agg_vars.get(&base)?;
                let layout =
                    resolve_composite_field_layout(self.table, self.all_modules, base_ty, field);
                if self.is_agg_ty(layout.ty) {
                    Some((layout.ty, self.agg_type_slots(layout.ty)))
                } else {
                    None
                }
            }
            ExprView::Deref(inner) => {
                let (inner_ty, inner_slots) =
                    self.infer_expr_agg_info_masked(inner, masked, depth + 1)?;
                if inner_ty.is_raw_ptr() {
                    let elem = inner_ty
                        .strip_one_raw_ptr()
                        .map(|(t, _)| t)
                        .unwrap_or(TypeId::I32);
                    if self.is_agg_ty(elem) {
                        Some((elem, self.agg_type_slots(elem)))
                    } else {
                        None
                    }
                } else {
                    Some((inner_ty, inner_slots))
                }
            }
            ExprView::FieldAccess { base, field } => {
                let (base_ty, _) = self.infer_expr_agg_info_masked(base, masked, depth + 1)?;
                let deref_base = if base_ty.is_raw_ptr() {
                    base_ty
                        .strip_one_raw_ptr()
                        .map(|(t, _)| t)
                        .unwrap_or(base_ty)
                } else {
                    base_ty
                };
                let layout =
                    resolve_composite_field_layout(self.table, self.all_modules, deref_base, field);
                if self.is_agg_ty(layout.ty) {
                    Some((layout.ty, self.agg_type_slots(layout.ty)))
                } else {
                    None
                }
            }
            ExprView::StructInit { struct_name, .. } => {
                let (sidx, _) = self.find_struct_by_name(struct_name)?;
                let sty = TypeId::struct_type(sidx as u32);
                Some((sty, self.agg_type_slots(sty)))
            }
            ExprView::UnionInit { union_name, .. } => {
                let (uidx, _) = self.find_union_by_name(union_name)?;
                let uty = TypeId::union_type(uidx as u32);
                Some((uty, self.agg_type_slots(uty)))
            }
            ExprView::RawAddrOf { target, is_mut } => {
                let inner_ty = self
                    .infer_expr_agg_info_masked(target, masked, depth + 1)
                    .map(|(t, _)| t)
                    .or_else(|| self.infer_expr_scalar_ty(target, 0))
                    .unwrap_or(TypeId::I32)
                    .strip_ref();
                Some((TypeId::raw_ptr_of(inner_ty, is_mut), 2))
            }
            ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => {
                if self.is_agg_ty(ty) {
                    Some((ty, self.agg_type_slots(ty)))
                } else {
                    None
                }
            }
            ExprView::EnumInit {
                enum_name,
                list_start,
                payload_len,
                ..
            } => {
                if let Some((eidx, edef)) = self.find_enum_by_name(enum_name) {
                    if edef.max_payload_slots == 0 {
                        return None;
                    }
                    let mut total = edef.total_slots as u16;
                    if payload_len > 0 {
                        let items = self.table.pod.expr_list(list_start, payload_len as u16);
                        let mut payload_slots = 0u16;
                        for &eid in items {
                            payload_slots = payload_slots.saturating_add(
                                self.infer_expr_agg_info(eid).map(|(_, s)| s).unwrap_or(1),
                            );
                        }
                        total = total.max(1u16.saturating_add(payload_slots));
                    }
                    return Some((TypeId::enum_type(eidx as u32), total));
                }
                let ename = self.table.symbols.resolve(enum_name);
                if is_option_enum_name(ename) || is_result_enum_name(ename) {
                    return Some((TypeId::enum_type(0), 2));
                }
                None
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let items = self.table.pod.expr_list(list_start, list_len);
                let mut chosen: Option<TypeId> = None;
                for &eid in items {
                    let cand = if let Some((t, _)) = self.infer_expr_agg_info(eid) {
                        Some(t)
                    } else if self.is_slice_handle_expr(eid) {
                        Some(TypeId::STR)
                    } else {
                        self.infer_expr_scalar_ty(eid, 0)
                            .filter(|t| t.strip_ref().is_float())
                    };
                    if let Some(t) = cand {
                        let is_ph = matches!(t.classify(), TypeKind::Enum(ei) if self.table.enums.get(ei).is_some_and(|e| matches!(self.table.symbols.resolve(e.name), "Option" | "Result")));
                        if chosen.is_none() || !is_ph {
                            chosen = Some(t);
                            if !is_ph {
                                break;
                            }
                        }
                    }
                }
                let elem_ty = chosen.unwrap_or(TypeId::I32);
                let arr_ty = TypeId::array_of(elem_ty, list_len as u32);
                if self.is_agg_ty(arr_ty) {
                    Some((arr_ty, self.agg_type_slots(arr_ty)))
                } else {
                    None
                }
            }
            ExprView::ArrayIndex { base, .. } => {
                if masked.contains(&base) {
                    return None;
                }
                let &(_, ty) = self.agg_vars.get(&base)?;
                let elem = match ty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                    _ => return None,
                };
                if self.is_agg_ty(elem) {
                    Some((elem, self.agg_type_slots(elem)))
                } else {
                    None
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let ty = if masked.is_empty() {
                    resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        base,
                    )
                    .map(|(_, t)| t)
                } else {
                    None
                }
                .or_else(|| self.infer_expr_agg_info_masked(base, masked, depth + 1).map(|(t, _)| t))?;
                let elem = match ty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                    _ => return None,
                };
                if self.is_agg_ty(elem) {
                    Some((elem, self.agg_type_slots(elem)))
                } else {
                    None
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if let Some(pm) = strip_ptr_callee_prefix(cname) {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    match pm {
                        "null" => return Some((TypeId::raw_ptr_of(TypeId::I32, false), 2)),
                        "null_mut" => return Some((TypeId::raw_ptr_of(TypeId::I32, true), 2)),
                        "add" | "sub" | "offset" | "byte_add" | "byte_sub" | "cast" => {
                            if let Some(&arg0) = exprs.first() {
                                if let Some((pty, _)) =
                                    self.infer_expr_agg_info_masked(arg0, masked, depth + 1)
                                {
                                    if pty.is_raw_ptr() {
                                        return Some((pty, 2));
                                    }
                                }
                            }
                            return Some((TypeId::raw_ptr_of(TypeId::I32, false), 2));
                        }
                        "read" => {
                            if let Some(&arg0) = exprs.first() {
                                if let Some((pty, _)) =
                                    self.infer_expr_agg_info_masked(arg0, masked, depth + 1)
                                {
                                    if let Some((elem, _)) = pty.strip_one_raw_ptr() {
                                        if self.is_agg_ty(elem) {
                                            return Some((elem, self.agg_type_slots(elem)));
                                        }
                                    }
                                }
                            }
                            return None;
                        }
                        "write" | "is_null" => return None,
                        _ => {}
                    }
                }
                if cname == "__elem_borrow" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .last()
                        .and_then(|&e| self.infer_expr_agg_info_masked(e, masked, depth + 1));
                }
                if matches!(cname, "Vec::new" | "Vec::with_capacity") {
                    return Some((TypeId::VEC_I32, 4));
                }
                if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
                    return Some((TypeId::map_of(TypeId::I32, TypeId::I32), 6));
                }
                if matches!(cname, "String::new" | "String::from" | "to_string" | "__rux_cli_arg") {
                    return Some((TypeId::STRING, 4));
                }
                if cname == "__rux_fs_read_to_string" {
                    let eidx = self.find_builtin_enum_idx("__Result_String_i32", "Result");
                    return Some((TypeId::enum_type(eidx), 5));
                }
                if cname == "__rux_fs_read" {
                    let eidx = self.find_builtin_enum_idx("__Result_Vec_u8_i32", "Result");
                    return Some((TypeId::enum_type(eidx), 5));
                }
                if cname == "String::as_str" {
                    return Some((TypeId::STR, 4));
                }
                if cname == "String::as_bytes" {
                    return Some((TypeId::BYTES, 4));
                }
                if cname == "__rux_str_parse_i32" {
                    let eidx = self.find_builtin_enum_idx("Result", "__Result_");
                    return Some((TypeId::enum_type(eidx), 2));
                }
                if cname == "__rux_str_trim" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(&arg0) = exprs.first() {
                        if let Some((t, _)) =
                            self.infer_expr_agg_info_masked(arg0, masked, depth + 1)
                        {
                            if is_str_like_ty(t) {
                                return Some((TypeId::STR, 4));
                            }
                        }
                    }
                    return None;
                }
                if cname == "__rux_hashmap_slot_key" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.key_is_string {
                            return Some((layout.key_ty, 4));
                        }
                    }
                    return None;
                }
                if cname == "__rux_hashmap_slot_val" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.val_stride > 1 || self.is_agg_ty(layout.val_ty) {
                            return Some((layout.val_ty, layout.val_stride));
                        }
                    }
                    return None;
                }
                if cname == "Vec::pop" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .map(|&e| self.vec_elem_stride_for_expr(e))
                        .unwrap_or(1);
                    let eidx = self.find_builtin_enum_idx("Option", "__Option_");
                    return Some((TypeId::enum_type(eidx), 1 + stride));
                }
                if matches!(cname, "HashMap::insert" | "HashMap::get" | "HashMap::remove") {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .and_then(|&e| self.resolve_map_layout(e))
                        .map(|l| l.val_stride)
                        .unwrap_or(1);
                    let eidx = self.find_builtin_enum_idx("Option", "__Option_");
                    return Some((TypeId::enum_type(eidx), 1 + stride));
                }
                if cname == "HashMap::index" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    if let Some(layout) = exprs.first().and_then(|&e| self.resolve_map_layout(e)) {
                        if layout.val_stride > 1 || self.is_agg_ty(layout.val_ty) {
                            return Some((layout.val_ty, layout.val_stride));
                        }
                    }
                    return None;
                }
                if cname == "intrinsic::black_box" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .and_then(|&a| self.infer_expr_agg_info_masked(a, masked, depth + 1));
                }
                if let Some(res) = super::a3_meta::infer_atomic_agg_info(
                    self.table,
                    cname,
                    list_start,
                    arg_count,
                    &mut |a| self.infer_expr_agg_info_masked(a, masked, depth + 1),
                    &mut |a| self.infer_expr_scalar_ty(a, depth + 1),
                ) {
                    return Some(res);
                }
                let (ctable, _, func) = self.resolve_ast_callee(callee)?;
                let eff_ret = fn_effective_return_ty(ctable, func);
                self.map_callee_agg_type(ctable, eff_ret).or_else(|| {
                    if fn_uses_str_sret(ctable, self.all_modules, func) {
                        Some((TypeId::STR, 4))
                    } else {
                        None
                    }
                })
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self
                .infer_expr_agg_info_masked(then_expr, masked, depth + 1)
                .or_else(|| {
                    if has_else && else_expr != ExprId::NONE {
                        self.infer_expr_agg_info_masked(else_expr, masked, depth + 1)
                    } else {
                        None
                    }
                }),
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let scrut_info = self.infer_expr_agg_info_masked(scrutinee, masked, depth + 1);
                for arm in arms {
                    let cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    let mut arm_masked = masked.clone();
                    for &b in &arm.bindings[..cnt] {
                        if b != SymbolId::NONE {
                            arm_masked.insert(b);
                        }
                    }
                    if let Some(found) =
                        self.infer_expr_agg_info_masked(arm.body, &arm_masked, depth + 1)
                    {
                        return Some(found);
                    }
                    if let Some((scrut_ty, _)) = scrut_info {
                        if let TypeKind::Enum(eidx) = scrut_ty.classify() {
                            if let Some(edef) = self.table.enums.get(eidx) {
                                if let Some(bs) = self.unwrap_block_tail_var(arm.body) {
                                    if let Some(bi) =
                                        arm.bindings[..cnt].iter().position(|&b| b == bs)
                                    {
                                        if let Some(vdef) = edef
                                            .variants
                                            .iter()
                                            .find(|v| v.name == arm.variant_name)
                                        {
                                            if let Some(&pty) = vdef.payload_types.get(bi) {
                                                if self.is_agg_ty(pty) {
                                                    return Some((pty, self.agg_type_slots(pty)));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                None
            }
            ExprView::SubSlice { .. } if self.is_dyn_subslice_expr(expr_id) => {
                Some((TypeId::STR, 4))
            }
            ExprView::UnsafeBlock(inner) => {
                self.infer_expr_agg_info_masked(inner, masked, depth + 1)
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((lty, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        if lty != TypeId::UNKNOWN {
                            return if self.is_agg_ty(lty) {
                                Some((lty, self.agg_type_slots(lty)))
                            } else {
                                None
                            };
                        }
                        return self.infer_expr_agg_info_masked(linit, masked, depth + 1);
                    }
                }
                if let Some((ExprView::FieldAccess { base, field }, _)) =
                    self.table.pod.expr_node(tail)
                {
                    if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(base) {
                        if let Some((lty, linit)) =
                            self.find_block_let_init(stmt_start, stmt_len, sym)
                        {
                            let base_ty = if lty != TypeId::UNKNOWN {
                                if self.is_agg_ty(lty) {
                                    Some(lty)
                                } else {
                                    None
                                }
                            } else {
                                self.infer_expr_agg_info_masked(linit, masked, depth + 1)
                                    .map(|(t, _)| t)
                            };
                            if let Some(bty) = base_ty {
                                let (_, fty) = resolve_struct_field_layout(
                                    self.table,
                                    self.all_modules,
                                    bty,
                                    field,
                                );
                                if self.is_agg_ty(fty) {
                                    return Some((fty, self.agg_type_slots(fty)));
                                }
                            }
                            return None;
                        }
                    }
                }
                let mut sub_masked = masked.clone();
                for off in 0..stmt_len as usize {
                    if let Some((StmtView::Let { name, .. }, _)) =
                        self.table.pod.stmt_node(StmtId(stmt_start + off as u32))
                    {
                        sub_masked.insert(name);
                    }
                }
                self.infer_expr_agg_info_masked(tail, &sub_masked, depth + 1)
            }
            ExprView::Try(inner) => {
                let inner_ty = if masked.is_empty() {
                    resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        inner,
                    )
                    .map(|(_, t)| t)
                } else {
                    None
                }
                .or_else(|| {
                    self.infer_expr_agg_info_masked(inner, masked, depth + 1)
                        .map(|(t, _)| t)
                })?;
                if let TypeKind::Enum(eidx) = inner_ty.classify() {
                    if let Some(edef) = self.table.enums.get(eidx) {
                        let ok_ty = edef
                            .variants
                            .iter()
                            .find(|v| {
                                matches!(self.table.symbols.resolve(v.name), "Ok" | "Some")
                                    || v.discriminant == 1
                            })
                            .and_then(|v| v.payload_types.first().copied())
                            .unwrap_or(TypeId::I32);
                        if self.is_agg_ty(ok_ty) {
                            return Some((ok_ty, self.agg_type_slots(ok_ty)));
                        }
                        if ok_ty != TypeId::I32 {
                            return None;
                        }
                    }
                }
                if let Some(pty) = self.infer_init_enum_payload_ty(inner) {
                    if self.is_agg_ty(pty) {
                        return Some((pty, self.agg_type_slots(pty)));
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(in crate::mir) fn is_slice_handle_expr(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::StrLit(_) | ExprView::ByteStrLit(_) => true,
            ExprView::SubSlice { .. } => !self.is_dyn_subslice_expr(expr_id),
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                !self.agg_vars.contains_key(&sym) && self.slice_vars.contains(&sym)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "String::as_str" | "String::as_bytes" | "HashMap::index") {
                    return false;
                }
                if cname == "__rux_str_trim" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .map(|&a| {
                            !matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                        })
                        .unwrap_or(false);
                }
                if let Some((ctable, _, func)) = self.resolve_ast_callee(callee) {
                    if fn_uses_str_sret(ctable, self.all_modules, func) {
                        return false;
                    }
                    return func.return_ty == TypeId::STR || func.return_ty == TypeId::BYTES;
                }
                false
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.is_slice_handle_expr(then_expr)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.is_slice_handle_expr(else_expr))
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter().any(|arm| self.is_slice_handle_expr(arm.body))
            }
            ExprView::UnsafeBlock(inner) => self.is_slice_handle_expr(inner),
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((lty, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        if self.is_dyn_slice_source_expr(linit)
                            || matches!(self.infer_expr_agg_info(linit), Some((t, _)) if is_str_like_ty(t))
                        {
                            return false;
                        }
                        return lty == TypeId::STR
                            || lty == TypeId::BYTES
                            || self.is_slice_handle_expr(linit);
                    }
                }
                self.is_slice_handle_expr(tail)
            }
            _ => false,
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
        if matches!(
            val_ty.classify(),
            TypeKind::Struct(_)
                | TypeKind::Enum(_)
                | TypeKind::Vec(_)
                | TypeKind::Map(_, _)
                | TypeKind::Array(_, _)
        ) || is_str_like_ty(val_ty)
        {
            Some(val_ty)
        } else {
            None
        }
    }

    pub(in crate::mir) fn is_type_copy_mir(&self, ty: TypeId) -> bool {
        self.is_type_copy_mir_depth(ty, 0)
    }

    fn is_type_copy_mir_depth(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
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

    pub(in crate::mir) fn agg_contains_str_like(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 || ty.is_explicit_ref() {
            return false;
        }
        if matches!(ty, TypeId::STR | TypeId::BYTES) {
            return true;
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

    pub(in crate::mir) fn infer_expr_scalar_ty(&self, eid: ExprId, depth: usize) -> Option<TypeId> {
        if eid == ExprId::NONE || depth >= 16 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(eid)?;
        match view {
            ExprView::Int64Lit { is_unsigned, .. } => {
                Some(if is_unsigned { TypeId::U64 } else { TypeId::I64 })
            }
            ExprView::InlineAsm(_) => Some(TypeId::UNIT),
            ExprView::FloatLit { is_f64, .. } => {
                Some(if is_f64 { TypeId::F64 } else { TypeId::F32 })
            }
            ExprView::BoolLit(_) => Some(TypeId::BOOL),
            ExprView::UnaryNeg(inner) => self.infer_expr_scalar_ty(inner, depth + 1),
            ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => Some(ty),
            ExprView::Var(sym) => self
                .var_tys
                .get(&sym)
                .copied()
                .or_else(|| self.agg_vars.get(&sym).map(|&(_, t)| t))
                .or_else(|| self.mut_ptr_vars.get(&sym).map(|&(_, t)| t))
                .or_else(|| self.enum_payload_tys.get(&sym).copied()),
            ExprView::Deref(inner) => {
                if let Some((pty, _)) = self.infer_expr_agg_info(inner) {
                    if let Some((elem, _)) = pty.strip_one_raw_ptr() {
                        return Some(elem);
                    }
                }
                self.infer_expr_scalar_ty(inner, depth + 1)
                    .map(|t| t.strip_ref())
            }
            ExprView::FieldAccess { base, field } => {
                let raw_bty = self
                    .infer_expr_scalar_ty(base, depth + 1)
                    .or_else(|| self.infer_expr_agg_info(base).map(|(t, _)| t))?;
                let bty = if raw_bty.is_raw_ptr() {
                    raw_bty
                        .strip_one_raw_ptr()
                        .map(|(t, _)| t)
                        .unwrap_or(raw_bty)
                } else {
                    raw_bty.strip_ref()
                };
                Some(resolve_composite_field_layout(self.table, self.all_modules, bty, field).ty)
            }
            ExprView::BorrowField { base, field, .. } => {
                let bty = self
                    .var_tys
                    .get(&base)
                    .copied()
                    .or_else(|| self.agg_vars.get(&base).map(|&(_, t)| t))?
                    .strip_ref();
                Some(resolve_composite_field_layout(self.table, self.all_modules, bty, field).ty)
            }
            ExprView::SizeOf(_) | ExprView::AlignOf(_) => Some(TypeId::USIZE),
            ExprView::ArrayIndex { base, .. } => {
                let bty = self
                    .var_tys
                    .get(&base)
                    .copied()
                    .or_else(|| self.agg_vars.get(&base).map(|&(_, t)| t))
                    .or_else(|| self.mut_ptr_vars.get(&base).map(|&(_, t)| t))?
                    .strip_ref();
                match bty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                    TypeKind::ArrayI32(_) => Some(TypeId::I32),
                    _ => None,
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let bty = self
                    .infer_expr_scalar_ty(base, depth + 1)
                    .or_else(|| self.infer_expr_agg_info(base).map(|(t, _)| t))?
                    .strip_ref();
                match bty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                    TypeKind::ArrayI32(_) => Some(TypeId::I32),
                    _ => None,
                }
            }
            ExprView::Call {
                callee,
                list_start,
                ..
            } => {
                let cname = self.table.symbols.resolve(callee);
                match cname {
                    "f32::abs" | "f32::sqrt" | "f32::from_bits" => Some(TypeId::F32),
                    "f64::abs" | "f64::sqrt" | "f64::from_bits" => Some(TypeId::F64),
                    "f32::to_bits" => Some(TypeId::U32),
                    "f64::to_bits" => Some(TypeId::U64),
                    "intrinsic::ctlz" | "intrinsic::cttz" | "intrinsic::ctpop" => Some(TypeId::U32),
                    "intrinsic::needs_drop" | "intrinsic::likely" | "intrinsic::unlikely" => Some(TypeId::BOOL),
                    "intrinsic::abort" => Some(TypeId::NEVER),
                    "intrinsic::copy_nonoverlapping" | "intrinsic::copy" | "intrinsic::write_bytes" => Some(TypeId::UNIT),
                    "intrinsic::bswap" | "intrinsic::rol" | "intrinsic::ror" | "intrinsic::black_box" => {
                        let exprs = self.table.pod.expr_list(list_start, 1);
                        exprs.first().and_then(|&a| self.infer_expr_scalar_ty(a, depth + 1))
                    }
                    "size_of" | "core::mem::size_of" | "std::mem::size_of" | "align_of"
                    | "core::mem::align_of" | "std::mem::align_of" => Some(TypeId::USIZE),
                    _ => {
                        let empty_mask = HashSet::new();
                        if let Some(aty) = super::a3_meta::infer_atomic_scalar_ty(
                            self.table,
                            cname,
                            list_start,
                            &mut |a| self.infer_expr_agg_info_masked(a, &empty_mask, depth + 1),
                            &mut |a| self.infer_expr_scalar_ty(a, depth + 1),
                        ) {
                            return Some(aty);
                        }
                        if let Some(pm) = strip_ptr_callee_prefix(cname) {
                            match pm {
                                "is_null" => return Some(TypeId::BOOL),
                                "read" => {
                                    let exprs = self.table.pod.expr_list(list_start, 1);
                                    if let Some(&arg0) = exprs.first() {
                                        if let Some((pty, _)) = self.infer_expr_agg_info(arg0) {
                                            return pty.strip_one_raw_ptr().map(|(t, _)| t);
                                        }
                                    }
                                    return Some(TypeId::I32);
                                }
                                _ => {}
                            }
                        }
                        self.resolve_ast_callee(callee)
                            .map(|(ctable, _, f)| fn_effective_return_ty(ctable, f))
                    }
                }
            }
            ExprView::Binary { op, lhs, rhs } => {
                if matches!(
                    op,
                    crate::core::BinaryOp::Eq
                        | crate::core::BinaryOp::Ne
                        | crate::core::BinaryOp::Lt
                        | crate::core::BinaryOp::Le
                        | crate::core::BinaryOp::Gt
                        | crate::core::BinaryOp::Ge
                        | crate::core::BinaryOp::ULt
                        | crate::core::BinaryOp::ULe
                        | crate::core::BinaryOp::UGt
                        | crate::core::BinaryOp::UGe
                ) {
                    Some(TypeId::BOOL)
                } else {
                    self.infer_expr_scalar_ty(lhs, depth + 1)
                        .or_else(|| self.infer_expr_scalar_ty(rhs, depth + 1))
                }
            }
            ExprView::Block { tail, .. } => self.infer_expr_scalar_ty(tail, depth + 1),
            ExprView::UnsafeBlock(inner) => self.infer_expr_scalar_ty(inner, depth + 1),
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let tty = self.infer_expr_scalar_ty(then_expr, depth + 1);
                if has_else {
                    let ety = self.infer_expr_scalar_ty(else_expr, depth + 1);
                    match (tty, ety) {
                        (Some(TypeId::NEVER), Some(e)) => Some(e),
                        (Some(t), _) if t != TypeId::NEVER => Some(t),
                        (_, Some(e)) => Some(e),
                        _ => tty,
                    }
                } else {
                    tty
                }
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let mut never_fb = None;
                for arm in arms {
                    if let Some(t) = self.infer_expr_scalar_ty(arm.body, depth + 1) {
                        if t == TypeId::NEVER {
                            never_fb = Some(t);
                        } else if t != TypeId::UNKNOWN {
                            return Some(t);
                        }
                    }
                }
                never_fb
            }
            _ => None,
        }
    }
}
