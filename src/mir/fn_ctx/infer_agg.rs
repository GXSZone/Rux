//! Aggregate, field, enum payload, and block-tail inference helpers for [super::FnLowerer].

use super::*;

impl<'a> FnLowerer<'a> {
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
                if masked.contains(&sym) { return None; }
                let &(_, ty) = self.agg_vars.get(&sym)?;
                let slots = self
                    .agg_var_slots
                    .get(&sym)
                    .copied()
                    .unwrap_or_else(|| self.agg_type_slots(ty));
                Some((ty, slots))
            }
            ExprView::BorrowField { base, field, .. } => {
                if masked.contains(&base) { return None; }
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
                if let Some((ExprView::ByteStrLit(sym), _)) = self.table.pod.expr_node(inner) {
                    let ty = TypeId::array_of(TypeId::U8, self.table.symbols.resolve(sym).len() as u32);
                    return Some((ty, self.agg_type_slots(ty)));
                }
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
                let (base_ty, base_slots) = self.infer_expr_agg_info_masked(base, masked, depth + 1)?;
                if self.is_pin_pointer_field_access(base_ty, field) {
                    return Some((base_ty, base_slots));
                }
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
                let ty = self.resolve_mir_ty(ty);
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
                if masked.contains(&base) { return None; }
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
                let ptr_recv_ty = self.table.pod.expr_list(list_start, arg_count).first().and_then(|&r| {
                    self.infer_expr_agg_info_masked(r, masked, depth + 1).map(|(t, _)| t)
                        .or_else(|| { let t = self.infer_any_expr_ty(r, depth + 1); (t != TypeId::UNKNOWN).then_some(t) })
                });
                if let Some(res) = self.infer_slice_vec_as_ptr_agg_info(cname, ptr_recv_ty).or_else(|| self.infer_fixed_builtin_agg_ty(cname)) { return Some(res); }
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
                if matches!(cname, "Vec::get" | "Vec::first" | "Vec::last") {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let elem_ty = exprs
                        .first()
                        .map(|&e| self.resolve_vec_slot_and_elem(e).1)
                        .unwrap_or(TypeId::I32);
                    let ref_ty = TypeId::ref_of_elem(elem_ty, crate::core::BorrowKind::Shared);
                    let eidx = self
                        .table
                        .enums
                        .iter()
                        .position(|ed| {
                            crate::mir::agg_help::is_option_enum_name(
                                self.table.symbols.resolve(ed.name),
                            ) && ed.variants.iter().any(|v| {
                                self.table.symbols.resolve(v.name) == "Some"
                                    && v.payload_types.first().copied() == Some(ref_ty)
                            })
                        })
                        .map(|i| i as u32)
                        .unwrap_or_else(|| self.find_builtin_enum_idx("Option", "__Option_"));
                    return Some((TypeId::enum_type(eidx), 1 + self.vec_elem_stride(ref_ty)));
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
                self.infer_callee_or_pin_agg(callee, cname, list_start, arg_count, &mut |a| {
                    self.infer_expr_agg_info_masked(a, masked, depth + 1)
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
                                                let pty = self.resolve_mir_ty(pty);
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
                            let lty = self.resolve_mir_ty(lty);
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
                                let lty = self.resolve_mir_ty(lty);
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
                            .map(|t| self.resolve_mir_ty(t))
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
            ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                let items = self.table.pod.expr_list(list_start, list_len);
                let elem_tys: Vec<TypeId> =
                    items.iter().map(|&eid| self.infer_any_expr_ty(eid, 0)).collect();
                self.infer_tuple_lit_agg_info_with(&elem_tys)
            }
            ExprView::Closure { closure_idx, .. } => self.infer_closure_agg_info(closure_idx),
            ExprView::AsyncBlock { machine_idx, .. } => self.infer_async_block_agg_info(machine_idx),
            ExprView::Await { future_expr, .. } => {
                self.infer_await_agg_info_for_future(self.infer_any_expr_ty(future_expr, 0))
            }
            ExprView::FnPtrCall { fn_expr, .. } => {
                let cands = self.fn_ptr_callee_cands(fn_expr);
                self.infer_fn_ptr_call_agg_info_from_cands(fn_expr, &cands)
            }
            ExprView::DynCoerce { expr, vtable_spec_idx, is_mut } => {
                let is_raw_agg = self
                    .infer_expr_agg_info(expr)
                    .is_some_and(|(t, _)| t.is_raw_ptr() && !t.is_dyn_fat_ptr());
                self.infer_dyn_coerce_agg_info(expr, vtable_spec_idx, is_mut, is_raw_agg)
            }
            ExprView::DynCall { dyn_call_idx, .. } => self.infer_dyn_call_agg_info(dyn_call_idx),
            _ => None,
        }
    }

    /// Infers the payload type carried by an `Option`/`Result` initializer expression.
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
                } else if matches!(cname, "Vec::get" | "Vec::first" | "Vec::last") {
                    Some(TypeId::ref_of_elem(
                        self.resolve_vec_slot_and_elem(first).1,
                        crate::core::BorrowKind::Shared,
                    ))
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
            ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => {
                Some(self.resolve_mir_ty(ty))
            }
            ExprView::Var(sym) => self
                .var_tys
                .get(&sym)
                .copied()
                .or_else(|| self.agg_vars.get(&sym).map(|&(_, t)| t))
                .or_else(|| self.mut_ptr_vars.get(&sym).map(|&(_, t)| t))
                .or_else(|| self.enum_payload_tys.get(&sym).copied())
                .map(|t| self.resolve_mir_ty(t))
                .or_else(|| self.infer_extern_static_ty(sym)),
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
                if self.is_pin_pointer_field_access(raw_bty, field) {
                    return Some(raw_bty);
                }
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
                        self.infer_callee_or_pin_scalar(callee, cname, list_start, &mut |a| {
                            self.infer_expr_scalar_ty(a, depth + 1)
                        })
                    }
                }
            }
            ExprView::Binary { op, lhs, rhs } => {
                use crate::core::BinaryOp as BO;
                if matches!(
                    op,
                    BO::Eq | BO::Ne | BO::Lt | BO::Le | BO::Gt | BO::Ge
                        | BO::ULt | BO::ULe | BO::UGt | BO::UGe
                ) {
                    Some(TypeId::BOOL)
                } else {
                    self.infer_expr_scalar_ty(lhs, depth + 1)
                        .or_else(|| self.infer_expr_scalar_ty(rhs, depth + 1))
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((lty, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        if lty != TypeId::UNKNOWN {
                            return Some(self.resolve_mir_ty(lty));
                        }
                        return self.infer_expr_scalar_ty(linit, depth + 1);
                    }
                }
                self.infer_expr_scalar_ty(tail, depth + 1)
            }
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
            ExprView::FnPtrCall { fn_expr, .. } => {
                let cands = self.fn_ptr_callee_cands(fn_expr);
                self.infer_fn_ptr_call_scalar_ty_from_cands(fn_expr, &cands)
            }
            ExprView::DynCall { dyn_call_idx, .. } => self.infer_dyn_call_scalar_ty(dyn_call_idx),
            ExprView::Await { future_expr, .. } => {
                self.infer_await_output_ty_for_future(self.infer_any_expr_ty(future_expr, 0))
            }
            _ => None,
        }
    }

    fn fn_ptr_callee_cands(&self, fn_expr: ExprId) -> [TypeId; 2] {
        [self.infer_expr_agg_info(fn_expr).map(|(t, _)| t).unwrap_or(TypeId::UNKNOWN), self.infer_expr_scalar_ty(fn_expr, 0).unwrap_or(TypeId::UNKNOWN)]
    }

    pub(in crate::mir) fn infer_any_expr_ty(&self, eid: ExprId, depth: usize) -> TypeId {
        if eid == ExprId::NONE || depth >= 16 {
            return TypeId::UNKNOWN;
        }
        if let Some((agg_ty, _)) = self.infer_expr_agg_info(eid) {
            return self.resolve_mir_ty(agg_ty);
        }
        if self.is_slice_handle_expr(eid) {
            return TypeId::STR;
        }
        if let Some(sc_ty) = self.infer_expr_scalar_ty(eid, depth + 1) {
            return self.resolve_mir_ty(sc_ty);
        }
        match self.table.pod.expr_node(eid).map(|(v, _)| v) {
            Some(ExprView::BoolLit(_)) => TypeId::BOOL,
            Some(ExprView::StrLit(_)) => TypeId::STR,
            Some(ExprView::ByteStrLit(_)) => TypeId::BYTES,
            _ => TypeId::I32,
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
                    return self
                        .table
                        .pod
                        .expr_list(list_start, arg_count)
                        .first()
                        .is_some_and(|&a| {
                            !matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                        });
                }
                self.resolve_ast_callee(callee)
                    .is_some_and(|(ctable, _, func)| {
                        !fn_uses_str_sret(ctable, self.all_modules, func)
                            && (func.return_ty == TypeId::STR || func.return_ty == TypeId::BYTES)
                    })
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
            } => self
                .table
                .pod
                .match_arms(arm_start, arm_count)
                .iter()
                .any(|arm| self.is_slice_handle_expr(arm.body)),
            ExprView::UnsafeBlock(inner) => self.is_slice_handle_expr(inner),
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } if tail != ExprId::NONE => {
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
}
