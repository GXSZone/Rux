//! Shared expression type-hint queries, builtin method lowering, `let` binding
//! type inference, and builder utilities for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `sugar`, and `state`
//! (never referencing `expr`, `stmt`, or `items` upward).

use crate::core::pod_ast::{EnumDef, EnumVariantDef, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, lower_adt_method_sugar};
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    pub(super) fn format_type_mangle(&self, ty: TypeId) -> String {
        let stripped = ty.strip_ref();
        if stripped != ty {
            let pfx = match ty.borrow_kind() {
                Some(BorrowKind::Mutable) => "MutRef_",
                _ => "Ref_",
            };
            return format!("{}{}", pfx, self.format_type_mangle(stripped));
        }
        match ty.classify() {
            TypeKind::Primitive(_) => {
                if ty == TypeId::STRING {
                    "String".to_string()
                } else if ty == TypeId::BYTES {
                    "Bytes".to_string()
                } else if ty == TypeId::STR {
                    "Str".to_string()
                } else if ty == TypeId::BOOL {
                    "bool".to_string()
                } else if ty == TypeId::UNIT {
                    "unit".to_string()
                } else if ty == TypeId::I64 {
                    "i64".to_string()
                } else if ty == TypeId::U8 {
                    "u8".to_string()
                } else if ty == TypeId::U16 {
                    "u16".to_string()
                } else if ty == TypeId::U32 {
                    "u32".to_string()
                } else if ty == TypeId::U64 {
                    "u64".to_string()
                } else if ty == TypeId::USIZE {
                    "usize".to_string()
                } else if ty == TypeId::ISIZE {
                    "isize".to_string()
                } else if ty == TypeId::REF_I32 {
                    "Ref_i32".to_string()
                } else if ty == TypeId::MUT_REF_I32 {
                    "MutRef_i32".to_string()
                } else {
                    "i32".to_string()
                }
            }
            TypeKind::Vec(elem) => format!("Vec_{}", self.format_type_mangle(elem)),
            TypeKind::Map(k, v) => {
                format!("Map_{}_{}", self.format_type_mangle(k), self.format_type_mangle(v))
            }
            TypeKind::ArrayI32(n) => format!("Arr_{}", n),
            TypeKind::Array(elem, n) => format!("Arr_{}_{}", self.format_type_mangle(elem), n),
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|sd| {
                    self.table
                        .symbols
                        .resolve(sd.name)
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                        .collect()
                })
                .unwrap_or_else(|| format!("S{}", sidx)),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|ed| {
                    self.table
                        .symbols
                        .resolve(ed.name)
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                        .collect()
                })
                .unwrap_or_else(|| format!("E{}", eidx)),
        }
    }

    pub(super) fn is_copy_type_syntax(&self, ty: TypeId) -> bool {
        self.is_copy_type_syntax_depth(ty, 0)
    }

    fn is_copy_type_syntax_depth(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(bk) = ty.borrow_kind() {
            return bk == BorrowKind::Shared;
        }
        if ty.is_integer()
            || matches!(
                ty,
                TypeId::BOOL
                    | TypeId::UNIT
                    | TypeId::STR
                    | TypeId::BYTES
                    | TypeId::REF_I32
                    | TypeId::UNKNOWN
                    | TypeId::GENERIC_T
            )
        {
            return true;
        }
        match ty.classify() {
            TypeKind::ArrayI32(_) => true,
            TypeKind::Array(elem, _) => self.is_copy_type_syntax_depth(elem, depth + 1),
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| s.is_copy && !self.table.struct_has_drop(sidx))
                .unwrap_or(false),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| {
                    e.variants.iter().all(|v| {
                        v.payload_types
                            .iter()
                            .all(|&pty| self.is_copy_type_syntax_depth(pty, depth + 1))
                    })
                })
                .unwrap_or(true),
            TypeKind::Primitive(_) => ty != TypeId::STRING && ty != TypeId::MUT_REF_I32,
            TypeKind::Vec(_) | TypeKind::Map(_, _) => false,
        }
    }

    pub(super) fn type_slots(&self, ty: TypeId) -> u32 {
        if ty.borrow_kind() == Some(BorrowKind::Mutable) {
            return 2;
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::ArrayI32(alen) => (alen as u32).max(1),
            TypeKind::Array(elem, alen) => (alen as u32).max(1).saturating_mul(self.type_slots(elem)),
            TypeKind::Vec(_) => 4,
            TypeKind::Map(_, _) => 6,
            TypeKind::Primitive(_)
                if matches!(ty.strip_ref(), TypeId::STRING | TypeId::STR | TypeId::BYTES) =>
            {
                4
            }
            TypeKind::Primitive(_) => 1,
        }
    }

    pub(super) fn ensure_option_enum(&mut self, inner_ty: TypeId) -> usize {
        if inner_ty == TypeId::I32 || inner_ty == TypeId::UNKNOWN {
            return ensure_builtin_enum(&mut self.table, "Option");
        }
        let name_str = format!("__Option_{}", self.format_type_mangle(inner_ty));
        let sym = self.table.symbols.intern(&name_str);
        if let Some(idx) = self.table.enums.iter().position(|e| e.name == sym) {
            return idx;
        }
        let zsp = Span::new(0, 0);
        let none_s = self.table.symbols.intern("None");
        let some_s = self.table.symbols.intern("Some");
        let p_slots = self.type_slots(inner_ty).max(1);
        let idx = self.table.enums.len();
        self.table.enums.push(EnumDef {
            name: sym,
            name_span: zsp,
            variants: vec![
                EnumVariantDef {
                    name: none_s,
                    name_span: zsp,
                    discriminant: 0,
                    payload_types: Vec::new(),
                    span: zsp,
                },
                EnumVariantDef {
                    name: some_s,
                    name_span: zsp,
                    discriminant: 1,
                    payload_types: vec![inner_ty],
                    span: zsp,
                },
            ],
            max_payload_slots: p_slots,
            total_slots: 1 + p_slots,
            span: zsp,
        });
        idx
    }

    pub(super) fn resolve_expr_type(&self, expr: ExprId) -> Option<TypeId> {
        let overrides = HashMap::new();
        self.resolve_expr_type_inner(expr, &overrides, 0)
    }

    pub(super) fn resolve_sym_type_with_overrides(
        &self,
        sym: SymbolId,
        overrides: &HashMap<SymbolId, TypeId>,
    ) -> Option<TypeId> {
        if let Some(&ov) = overrides.get(&sym) {
            return if ov != TypeId::UNKNOWN { Some(ov) } else { None };
        }
        if let Some(&sidx) = self.local_structs.get(&sym) {
            Some(TypeId::struct_type(sidx as u32))
        } else if let Some(&eidx) = self.local_enums.get(&sym) {
            Some(TypeId::enum_type(eidx as u32))
        } else if let Some(&elem) = self.vec_vars.get(&sym) {
            Some(TypeId::vec_of(elem))
        } else if let Some(&arr_len) = self.array_vars.get(&sym) {
            Some(TypeId::array_i32(arr_len))
        } else if let Some(&(k, v)) = self.map_vars.get(&sym) {
            Some(TypeId::map_of(k, v))
        } else if self.string_vars.contains(&sym) {
            Some(TypeId::STRING)
        } else if self.str_vars.contains(&sym) {
            Some(TypeId::STR)
        } else if self.slice_vars.contains(&sym) {
            Some(TypeId::BYTES)
        } else if self.result_vars.contains(&sym) {
            self.lookup_enum_by_name("Result")
                .map(|(i, _)| TypeId::enum_type(i as u32))
        } else if let Some(&sty) = self.scalar_var_types.get(&sym) {
            Some(sty)
        } else if self.scoped_scalars.contains(&sym) {
            Some(TypeId::I32)
        } else {
            None
        }
    }

    fn resolve_expr_type_inner(
        &self,
        expr: ExprId,
        overrides: &HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> Option<TypeId> {
        if expr == ExprId::NONE || depth >= 32 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(expr)?;
        match view {
            ExprView::StructInit { struct_name, .. } => {
                self.lookup_struct(struct_name).map(|(i, _)| TypeId::struct_type(i as u32))
            }
            ExprView::EnumInit { enum_name, .. } => {
                self.lookup_enum(enum_name).map(|(i, _)| TypeId::enum_type(i as u32))
            }
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.resolve_sym_type_with_overrides(sym, overrides)
            }
            ExprView::FieldAccess { base, field } => {
                let base_ty = self.resolve_expr_type_inner(base, overrides, depth + 1)?;
                let TypeKind::Struct(sidx) = base_ty.classify() else {
                    return None;
                };
                self.table
                    .structs
                    .get(sidx)?
                    .fields
                    .iter()
                    .find(|f| f.name == field)
                    .map(|f| f.ty)
            }
            ExprView::BorrowField { base, field, .. } => {
                let bty = if let Some(&ov) = overrides.get(&base) {
                    if ov != TypeId::UNKNOWN {
                        ov
                    } else {
                        return None;
                    }
                } else {
                    self.local_structs
                        .get(&base)
                        .map(|&s| TypeId::struct_type(s as u32))?
                };
                let TypeKind::Struct(sidx) = bty.classify() else {
                    return None;
                };
                self.table
                    .structs
                    .get(sidx)?
                    .fields
                    .iter()
                    .find(|f| f.name == field)
                    .map(|f| f.ty)
            }
            ExprView::Deref(inner) => self
                .resolve_expr_type_inner(inner, overrides, depth + 1)
                .map(|t| t.strip_ref()),
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let elems = self.table.pod.expr_list(list_start, list_len);
                let mut chosen: Option<TypeId> = None;
                for &e in elems {
                    if let Some(t) = self
                        .resolve_elem_expr_type_with_overrides(e, overrides, depth + 1)
                        .filter(|&t| t != TypeId::UNKNOWN)
                    {
                        let is_placeholder = match t.classify() {
                            TypeKind::Enum(eidx) => self.table.enums.get(eidx).is_some_and(|ed| {
                                matches!(self.table.symbols.resolve(ed.name), "Option" | "Result")
                            }),
                            _ => false,
                        };
                        if chosen.is_none() || !is_placeholder {
                            chosen = Some(t);
                            if !is_placeholder {
                                break;
                            }
                        }
                    }
                }
                let elem_ty = chosen.unwrap_or(TypeId::I32);
                Some(TypeId::array_of(elem_ty, list_len as u32))
            }
            ExprView::ArrayIndex { base, .. } => {
                if let Some(bty) = self.resolve_sym_type_with_overrides(base, overrides) {
                    match bty.classify() {
                        TypeKind::Vec(elem) | TypeKind::Array(elem, _) => return Some(elem),
                        TypeKind::ArrayI32(_) => return Some(TypeId::I32),
                        _ => {}
                    }
                }
                self.vec_vars.get(&base).copied().or(Some(TypeId::I32))
            }
            ExprView::SliceIndex { base, .. } => match self
                .resolve_expr_type_inner(base, overrides, depth + 1)
                .map(|t| t.classify())
            {
                Some(TypeKind::Vec(elem)) | Some(TypeKind::Array(elem, _)) => Some(elem),
                Some(TypeKind::ArrayI32(_)) => Some(TypeId::I32),
                _ => Some(TypeId::I32),
            },
            ExprView::BoolLit(_) => Some(TypeId::BOOL),
            ExprView::Binary {
                op: BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::ULt
                    | BinaryOp::ULe
                    | BinaryOp::UGt
                    | BinaryOp::UGe,
                ..
            } => Some(TypeId::BOOL),
            ExprView::Binary { lhs, rhs, .. } => self
                .resolve_expr_type_inner(lhs, overrides, depth + 1)
                .or_else(|| self.resolve_expr_type_inner(rhs, overrides, depth + 1)),
            ExprView::Cast { ty, .. } => Some(ty),
            ExprView::IntLit(_) | ExprView::SliceLen(_) => Some(TypeId::I32),
            ExprView::StrLit(_) => Some(TypeId::STR),
            ExprView::ByteStrLit(_) => Some(TypeId::BYTES),
            ExprView::SubSlice { base, .. } => match self
                .resolve_expr_type_inner(base, overrides, depth + 1)
                .map(|t| t.strip_ref())
            {
                Some(TypeId::STR | TypeId::STRING) => Some(TypeId::STR),
                _ => Some(TypeId::BYTES),
            },
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                match cname {
                    "Vec::new" | "Vec::with_capacity" => Some(TypeId::VEC_I32),
                    "HashMap::new" | "HashMap::with_capacity" => {
                        Some(TypeId::map_of(TypeId::I32, TypeId::I32))
                    }
                    "String::new" | "String::from" | "to_string" | "__rux_cli_arg" => {
                        Some(TypeId::STRING)
                    }
                    "String::as_str" => Some(TypeId::STR),
                    "String::as_bytes" => Some(TypeId::BYTES),
                    "__rux_str_starts_with" => Some(TypeId::BOOL),
                    "__rux_str_trim" => {
                        if arg_count >= 1 {
                            let arg0 = self.table.pod.expr_list(list_start, arg_count)[0];
                            match self
                                .resolve_expr_type_inner(arg0, overrides, depth + 1)
                                .map(|t| t.strip_ref())
                            {
                                Some(TypeId::STRING) => return Some(TypeId::STRING),
                                Some(TypeId::STR) => return Some(TypeId::STR),
                                _ => {}
                            }
                        }
                        Some(TypeId::BYTES)
                    }
                    "__rux_str_parse_i32" => self
                        .lookup_enum_by_name("Result")
                        .map(|(i, _)| TypeId::enum_type(i as u32)),
                    "__rux_fs_read_to_string" => self
                        .lookup_enum_by_name("__Result_String_i32")
                        .or_else(|| self.lookup_enum_by_name("Result"))
                        .map(|(i, _)| TypeId::enum_type(i as u32)),
                    "__rux_fs_read" => self
                        .lookup_enum_by_name("__Result_Vec_u8_i32")
                        .or_else(|| self.lookup_enum_by_name("Result"))
                        .map(|(i, _)| TypeId::enum_type(i as u32)),
                    "__elem_borrow" if arg_count >= 1 => {
                        let args = self.table.pod.expr_list(list_start, arg_count);
                        args.last()
                            .and_then(|&e| self.resolve_expr_type_inner(e, overrides, depth + 1))
                    }
                    "__rux_hashmap_slot_key" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        match self.resolve_expr_type_inner(recv, overrides, depth + 1)?.classify() {
                            TypeKind::Map(kty, _) => Some(kty),
                            _ => None,
                        }
                    }
                    "__rux_hashmap_slot_val" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        match self.resolve_expr_type_inner(recv, overrides, depth + 1)?.classify() {
                            TypeKind::Map(_, vty) => Some(vty),
                            _ => None,
                        }
                    }
                    "Vec::pop" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some(TypeKind::Vec(elem_ty)) = self
                            .resolve_expr_type_inner(recv, overrides, depth + 1)
                            .map(|t| t.classify())
                        {
                            if elem_ty != TypeId::I32 && elem_ty != TypeId::UNKNOWN {
                                let name_str = format!("__Option_{}", self.format_type_mangle(elem_ty));
                                if let Some((i, _)) = self.lookup_enum_by_name(&name_str) {
                                    return Some(TypeId::enum_type(i as u32));
                                }
                            }
                        }
                        self.lookup_enum_by_name("Option")
                            .map(|(i, _)| TypeId::enum_type(i as u32))
                    }
                    "HashMap::remove" | "HashMap::insert" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some(TypeKind::Map(_, val_ty)) = self
                            .resolve_expr_type_inner(recv, overrides, depth + 1)
                            .map(|t| t.classify())
                        {
                            if val_ty != TypeId::I32 && val_ty != TypeId::UNKNOWN {
                                let name_str = format!("__Option_{}", self.format_type_mangle(val_ty));
                                if let Some((i, _)) = self.lookup_enum_by_name(&name_str) {
                                    return Some(TypeId::enum_type(i as u32));
                                }
                            }
                        }
                        self.lookup_enum_by_name("Option")
                            .map(|(i, _)| TypeId::enum_type(i as u32))
                    }
                    "HashMap::get" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some(TypeKind::Map(_, val_ty)) = self
                            .resolve_expr_type_inner(recv, overrides, depth + 1)
                            .map(|t| t.classify())
                        {
                            if val_ty != TypeId::I32
                                && val_ty != TypeId::UNKNOWN
                                && self.is_copy_type_syntax(val_ty)
                            {
                                let name_str = format!("__Option_{}", self.format_type_mangle(val_ty));
                                if let Some((i, _)) = self.lookup_enum_by_name(&name_str) {
                                    return Some(TypeId::enum_type(i as u32));
                                }
                            }
                        }
                        self.lookup_enum_by_name("Option")
                            .map(|(i, _)| TypeId::enum_type(i as u32))
                    }
                    "Vec::pop" | "HashMap::get" | "HashMap::remove" | "HashMap::insert" => self
                        .lookup_enum_by_name("Option")
                        .map(|(i, _)| TypeId::enum_type(i as u32)),
                    "HashMap::index" | "HashMap::unwrap" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some(rty) = self.resolve_expr_type_inner(recv, overrides, depth + 1) {
                            if let TypeKind::Map(_, vty) = rty.classify() {
                                return Some(vty);
                            }
                        }
                        None
                    }
                    _ => {
                        if self.current_fn_name == Some(callee)
                            && self.current_return_ty != TypeId::UNKNOWN
                            && self.current_return_ty != TypeId::UNIT
                        {
                            Some(self.current_return_ty)
                        } else {
                            self.table
                                .functions
                                .iter()
                                .find(|f| f.name == callee)
                                .map(|f| f.return_ty)
                                .filter(|&ty| ty != TypeId::UNKNOWN && ty != TypeId::UNIT)
                        }
                    }
                }
            }
            ExprView::Try(inner) => {
                if let Some(ty) = self.resolve_expr_type_inner(inner, overrides, depth + 1) {
                    if let TypeKind::Enum(eidx) = ty.classify() {
                        if let Some(edef) = self.table.enums.get(eidx) {
                            if let Some(v) = edef.variants.iter().find(|v| {
                                matches!(self.table.symbols.resolve(v.name), "Ok" | "Some")
                                    || v.discriminant == 1
                            }) {
                                if let Some(&pty) = v.payload_types.first() {
                                    if pty != TypeId::UNKNOWN {
                                        return Some(pty);
                                    }
                                }
                            }
                        }
                    }
                }
                self.infer_pattern_payload_info(inner).map(|(t, _)| t)
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return Some(TypeId::UNIT);
                }
                let mut sub = overrides.clone();
                for off in 0..stmt_len as usize {
                    if let Some((stmt, _)) = self.table.pod.stmt_node(StmtId(stmt_start + off as u32)) {
                        match stmt {
                            StmtView::Let { name, ty, init, .. } => {
                                let resolved = if ty != TypeId::UNKNOWN {
                                    Some(ty)
                                } else {
                                    self.resolve_expr_type_inner(init, &sub, depth + 1)
                                };
                                sub.insert(name, resolved.unwrap_or(TypeId::UNKNOWN));
                            }
                            StmtView::Move { source, dest } => {
                                if let Some(t) = self.resolve_sym_type_with_overrides(source, &sub) {
                                    sub.insert(dest, t);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                self.resolve_expr_type_inner(tail, &sub, depth + 1)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                if overrides.is_empty() {
                    if let Some(&hint) = self.match_type_hints.get(&expr) {
                        return Some(hint);
                    }
                }
                let scrut_ty = self.resolve_expr_type_inner(scrutinee, overrides, depth + 1);
                let mut fallback: Option<TypeId> = None;
                for arm in self.table.pod.match_arms(arm_start, arm_count) {
                    if arm.body == ExprId::NONE {
                        continue;
                    }
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    let mut arm_overrides_storage = None;
                    if bind_cnt > 0 {
                        let mut ov = overrides.clone();
                        for bi in 0..bind_cnt {
                            let bsym = arm.bindings[bi];
                            if bsym != SymbolId::NONE {
                                let bty = self
                                    .resolve_match_arm_binding_ty(scrutinee, scrut_ty, arm, bi)
                                    .unwrap_or(TypeId::UNKNOWN);
                                ov.insert(bsym, bty);
                            }
                        }
                        arm_overrides_storage = Some(ov);
                    }
                    let arm_ov = arm_overrides_storage.as_ref().unwrap_or(overrides);
                    let resolved = self
                        .resolve_expr_type_inner(arm.body, arm_ov, depth + 1)
                        .or_else(|| {
                            let body_leaf = match self.table.pod.expr_node(arm.body).map(|(v, _)| v) {
                                Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                                _ => arm.body,
                            };
                            let Some((ExprView::Var(bsym), _)) = self.table.pod.expr_node(body_leaf) else {
                                return None;
                            };
                            let bi = (0..bind_cnt).find(|&i| arm.bindings[i] == bsym)?;
                            self.resolve_match_arm_binding_ty(scrutinee, scrut_ty, arm, bi)
                        });
                    if let Some(ty) = resolved {
                        if ty != TypeId::UNKNOWN && ty != TypeId::UNIT {
                            let is_dummy_zero = matches!(
                                self.table.pod.expr_node(arm.body).map(|(v, _)| v),
                                Some(ExprView::IntLit(0))
                            );
                            if !is_dummy_zero || ty != TypeId::I32 {
                                return Some(ty);
                            }
                            if fallback.is_none() {
                                fallback = Some(ty);
                            }
                        }
                    }
                }
                fallback
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self
                .resolve_expr_type_inner(then_expr, overrides, depth + 1)
                .or_else(|| {
                    if has_else && else_expr != ExprId::NONE {
                        self.resolve_expr_type_inner(else_expr, overrides, depth + 1)
                    } else {
                        None
                    }
                }),
            _ => None,
        }
    }

    pub(super) fn resolve_match_arm_binding_ty(
        &self,
        scrutinee: ExprId,
        scrut_ty: Option<TypeId>,
        arm: &MatchArm,
        bi: usize,
    ) -> Option<TypeId> {
        let edef_opt = scrut_ty
            .and_then(|t| match t.classify() {
                TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                _ => None,
            })
            .or_else(|| {
                if arm.enum_name != SymbolId::NONE {
                    self.lookup_enum(arm.enum_name).map(|(_, d)| d)
                } else {
                    None
                }
            });
        if let Some(edef) = edef_opt {
            let ename = self.table.symbols.resolve(edef.name);
            if (ename == "Option" || ename == "Result") && bi == 0 {
                if let Some((pty, _)) = self.infer_pattern_payload_info(scrutinee) {
                    if pty != TypeId::UNKNOWN {
                        return Some(pty);
                    }
                }
            }
            if let Some(vdef) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                return vdef
                    .payload_types
                    .get(bi)
                    .copied()
                    .filter(|&t| t != TypeId::UNKNOWN);
            }
        } else if bi == 0 {
            return self
                .infer_pattern_payload_info(scrutinee)
                .map(|(t, _)| t)
                .filter(|&t| t != TypeId::UNKNOWN);
        }
        None
    }

    pub(super) fn record_match_hint_from_arm_types(
        &mut self,
        match_expr: ExprId,
        arm_hints: &[(ExprId, Option<TypeId>)],
    ) {
        let mut fallback: Option<TypeId> = None;
        for &(body, ty_opt) in arm_hints {
            if let Some(ty) = ty_opt {
                if ty != TypeId::UNKNOWN && ty != TypeId::UNIT {
                    let is_dummy_zero = matches!(
                        self.table.pod.expr_node(body).map(|(v, _)| v),
                        Some(ExprView::IntLit(0))
                    );
                    if !is_dummy_zero || ty != TypeId::I32 {
                        self.match_type_hints.insert(match_expr, ty);
                        return;
                    }
                    if fallback.is_none() {
                        fallback = Some(ty);
                    }
                }
            }
        }
        if let Some(fb) = fallback {
            self.match_type_hints.insert(match_expr, fb);
        }
    }

    pub(super) fn infer_expr_struct_idx(&self, expr: ExprId) -> Option<usize> {
        match self.resolve_expr_type(expr)?.classify() {
            TypeKind::Struct(sidx) => Some(sidx),
            _ => None,
        }
    }

    pub(super) fn infer_expr_type_hint(&self, expr: ExprId) -> TypeId {
        self.resolve_expr_type(expr).unwrap_or(TypeId::I32)
    }

    pub(super) fn resolve_elem_expr_type_with_overrides(
        &self,
        expr: ExprId,
        overrides: &HashMap<SymbolId, TypeId>,
        depth: usize,
    ) -> Option<TypeId> {
        let base_ty = self.resolve_expr_type_inner(expr, overrides, depth)?;
        if base_ty == TypeId::UNKNOWN {
            return Some(base_ty);
        }
        let is_explicit_borrow_expr = matches!(
            self.table.pod.expr_node(expr).map(|(v, _)| v),
            Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. })
        );
        if base_ty.is_explicit_ref() && !is_explicit_borrow_expr {
            return Some(base_ty);
        }
        if let Some(bk) = self.infer_expr_borrow_hint(expr) {
            Some(TypeId::ref_of_elem(base_ty, bk))
        } else {
            Some(base_ty)
        }
    }

    pub(super) fn resolve_elem_expr_type_preserving_borrow(&self, expr: ExprId) -> Option<TypeId> {
        let overrides = HashMap::new();
        self.resolve_elem_expr_type_with_overrides(expr, &overrides, 0)
    }

    pub(super) fn infer_expr_borrow_hint(&self, expr: ExprId) -> Option<BorrowKind> {
        self.infer_expr_borrow_hint_depth(expr, 0)
    }

    fn infer_expr_borrow_hint_depth(&self, expr: ExprId, depth: usize) -> Option<BorrowKind> {
        if expr == ExprId::NONE || depth >= 16 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(expr)?;
        match view {
            ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => Some(kind),
            ExprView::Var(sym) => self.ref_param_kinds.get(&sym).copied(),
            ExprView::FieldAccess { base, field } => {
                let bty = self.resolve_expr_type(base)?;
                let TypeKind::Struct(sidx) = bty.classify() else {
                    return None;
                };
                let sdef = self.table.structs.get(sidx)?;
                let fi = sdef.fields.iter().position(|f| f.name == field)?;
                self.table.struct_field_borrow(sidx, fi).or_else(|| {
                    sdef.fields[fi].ty.borrow_kind()
                })
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" && arg_count >= 1 {
                    let args = self.table.pod.expr_list(list_start, arg_count);
                    return self.infer_expr_borrow_hint_depth(args[0], depth + 1);
                }
                if matches!(
                    cname,
                    "HashMap::get"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "String::as_str"
                        | "String::as_bytes"
                ) {
                    return Some(BorrowKind::Shared);
                }
                self.table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| self.table.fn_ret_borrows.get(idx).copied().flatten())
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let k1 = self.infer_expr_borrow_hint_depth(then_expr, depth + 1);
                let k2 = if has_else {
                    self.infer_expr_borrow_hint_depth(else_expr, depth + 1)
                } else {
                    None
                };
                match (k1, k2) {
                    (Some(BorrowKind::Shared), _) | (_, Some(BorrowKind::Shared)) => {
                        Some(BorrowKind::Shared)
                    }
                    (Some(k), _) | (_, Some(k)) => Some(k),
                    (None, None) => None,
                }
            }
            ExprView::Block { tail, .. } if tail != ExprId::NONE => {
                self.infer_expr_borrow_hint_depth(tail, depth + 1)
            }
            _ => None,
        }
    }

    pub(super) fn is_string_expr(&self, expr: ExprId) -> bool {
        self.resolve_expr_type(expr).map(|t| t.strip_ref()) == Some(TypeId::STRING)
    }

    pub(super) fn infer_pattern_payload_info(&self, expr: ExprId) -> Option<(TypeId, bool)> {
        let (view, _) = self.table.pod.expr_node(expr)?;
        match view {
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } if payload_len >= 1 => {
                let first = self.table.pod.expr_list(list_start, payload_len as u16)[0];
                self.resolve_expr_type(first).map(|t| (t, false))
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__elem_borrow" && arg_count >= 1 {
                    let args = self.table.pod.expr_list(list_start, arg_count);
                    return args
                        .last()
                        .and_then(|&e| self.infer_pattern_payload_info(e))
                        .map(|(t, _)| (t, true));
                }
                match cname {
                    "__rux_str_parse_i32" => Some((TypeId::I32, false)),
                    "__rux_fs_read_to_string" => Some((TypeId::STRING, false)),
                    "__rux_fs_read" => Some((TypeId::vec_of(TypeId::U8), false)),
                    _ if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        let rty = self.resolve_expr_type(recv)?;
                        match cname {
                            "Vec::pop" => {
                                if let TypeKind::Vec(elem) = rty.classify() {
                                    Some((elem, false))
                                } else {
                                    None
                                }
                            }
                            "HashMap::get" => {
                                if let TypeKind::Map(_, vty) = rty.classify() {
                                    Some((vty, true))
                                } else {
                                    None
                                }
                            }
                            "HashMap::remove" | "HashMap::insert" => {
                                if let TypeKind::Map(_, vty) = rty.classify() {
                                    Some((vty, false))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => {
                let is_bor = matches!(
                    view,
                    ExprView::Borrow { .. } | ExprView::BorrowField { .. }
                ) || matches!(view, ExprView::Var(s) if self.ref_params.contains(&s));
                if let Some(ty) = self.resolve_expr_type(expr) {
                    if let TypeKind::Enum(eidx) = ty.classify() {
                        if let Some(edef) = self.table.enums.get(eidx) {
                            for v in &edef.variants {
                                if let Some(&pty) = v.payload_types.first() {
                                    if pty != TypeId::UNKNOWN && pty != TypeId::UNIT {
                                        return Some((pty, is_bor));
                                    }
                                }
                            }
                        }
                    }
                }
                None
            }
        }
    }

    fn expr_is_borrowed_scrutinee(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Borrow { .. } | ExprView::BorrowField { .. }) => true,
            Some(ExprView::Var(s)) => self.ref_params.contains(&s),
            Some(ExprView::Call { callee, .. }) => {
                matches!(
                    self.table.symbols.resolve(callee),
                    "__elem_borrow" | "HashMap::get"
                )
            }
            _ => false,
        }
    }

    pub(super) fn resolve_scrutinee_concrete_enum(
        &self,
        scrutinee: ExprId,
        parsed_enum: SymbolId,
    ) -> SymbolId {
        let Some(ty) = self.resolve_expr_type(scrutinee) else {
            return parsed_enum;
        };
        let TypeKind::Enum(eidx) = ty.classify() else {
            return parsed_enum;
        };
        let Some(edef) = self.table.enums.get(eidx) else {
            return parsed_enum;
        };
        let scrut_sym = edef.name;
        if parsed_enum == SymbolId::NONE {
            return scrut_sym;
        }
        let parsed_name = self.table.symbols.resolve(parsed_enum);
        let scrut_name = self.table.symbols.resolve(scrut_sym);
        if (parsed_name == "Option"
            && (scrut_name == "Option" || scrut_name.starts_with("__Option_")))
            || (parsed_name == "Result"
                && (scrut_name == "Result" || scrut_name.starts_with("__Result_")))
        {
            return scrut_sym;
        }
        parsed_enum
    }

    pub(super) fn infer_arm_binding_types(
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

    pub(super) fn is_map_expr(&self, expr: ExprId) -> bool {
        matches!(
            self.resolve_expr_type(expr).map(|t| t.classify()),
            Some(TypeKind::Map(_, _))
        )
    }

    pub(super) fn is_vec_expr(&self, expr: ExprId) -> bool {
        matches!(
            self.resolve_expr_type(expr).map(|t| t.classify()),
            Some(TypeKind::Vec(_))
        )
    }

    pub(super) fn is_array_expr(&self, expr: ExprId) -> Option<(TypeId, u32)> {
        match self.resolve_expr_type(expr).map(|t| t.classify()) {
            Some(TypeKind::ArrayI32(n)) => Some((TypeId::I32, n as u32)),
            Some(TypeKind::Array(elem, n)) => Some((elem, n as u32)),
            _ => None,
        }
    }

    pub(super) fn is_result_expr(&self, expr: ExprId) -> bool {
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

    pub(super) fn is_slice_expr(&self, expr: ExprId) -> bool {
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

    pub(super) fn push_recv_call(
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

    pub(super) fn fold_compound_rhs(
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

    pub(super) fn resolve_unqualified_call_name(&self, raw: &str) -> String {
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

    pub(super) fn try_lower_builtin_method_call(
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

    pub(super) fn register_let_binding_types(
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

    pub(super) fn lower_index_postfix(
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

#[cfg(test)]
mod tests {
    use crate::core::BorrowKind;
    use crate::syntax::PodParser;

    #[test]
    fn test_parse_bom_attrs_inline_mod_use_drop_assert_and_param_borrows() {
        let src = "\u{feff}\
use crate::a::b::item;\n\
use crate::a::b::other as aliased;\n\
\n\
#[derive(Copy, Clone)]\n\
struct Guard {\n\
    fd: i32,\n\
}\n\
\n\
impl Drop for Guard {\n\
    fn drop(&mut self) {}\n\
}\n\
\n\
fn borrow_g(g: &Guard, v: &mut Vec<i32>, owned: Vec<i32>) -> i32 {\n\
    g.fd\n\
}\n\
\n\
fn top_add(x: i32) -> i32 {\n\
    x + 1\n\
}\n\
\n\
#[cfg(not(test))]\n\
fn prod_only() -> i32 {\n\
    1\n\
}\n\
\n\
#[cfg(test)]\n\
mod tests {\n\
    use super::top_add;\n\
    const BASE: i32 = 10;\n\
    struct LocalBox { v: i32 }\n\
    fn helper(x: i32) -> i32 {\n\
        let b = LocalBox { v: x + BASE };\n\
        b.v\n\
    }\n\
    #[test]\n\
    fn test_assertions() {\n\
        let a = helper(top_add(4));\n\
        assert!(a == 15);\n\
        assert_eq!(a, 15, \"must match\");\n\
        assert_ne!(a, 0);\n\
    }\n\
}\n";

        let table = PodParser::parse_module(src).expect("parse module with BOM and inline mod");
        assert!(table.struct_has_drop(0), "impl Drop must set struct_has_drop");
        assert!(!table.structs[0].is_copy, "impl Drop must force is_copy = false");

        let borrow_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "borrow_g")
            .unwrap();
        assert_eq!(table.param_borrow(borrow_idx, 0), Some(BorrowKind::Shared));
        assert_eq!(table.param_borrow(borrow_idx, 1), Some(BorrowKind::Mutable));
        assert_eq!(table.param_borrow(borrow_idx, 2), None);

        let prod_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "prod_only")
            .unwrap();
        assert!(!table.is_cfg_test_fn(prod_idx));

        let helper_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "tests::helper")
            .unwrap();
        assert!(!table.is_test_fn(helper_idx));
        assert!(table.is_cfg_test_fn(helper_idx));

        let test_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "tests::test_assertions")
            .unwrap();
        assert!(table.is_test_fn(test_idx));
        assert!(table.is_cfg_test_fn(test_idx));

        assert!(table.constants.iter().any(|c| table.symbols.resolve(c.name) == "tests::BASE" && c.value == 10));
        assert!(table.imports.iter().any(|imp| {
            table.symbols.resolve(imp.module_name) == "a::b"
                && imp.item_name.map(|s| table.symbols.resolve(s)) == Some("item")
        }));
        assert!(table.imports.iter().any(|imp| {
            table.symbols.resolve(imp.module_name) == "a::b"
                && imp.item_name.map(|s| table.symbols.resolve(s)) == Some("aliased")
        }));
    }

    #[test]
    fn test_parse_m1_b2b_features_and_fused_iterators() {
        use crate::core::pod_ast::{ExprView, StmtView};
        use crate::core::{StmtId, TypeId, TypeKind};

        let src = r#"
use std::collections::HashMap;
use std::env::args;

struct Inner { val: i32 }
impl Inner {
    fn get_val(&self) -> i32 { self.val }
}
struct Outer {
    inner: Inner,
    buf: Vec<i32>,
}

fn id<T>(x: T) -> T { x }

fn make_pair(x: i32) -> (i32, i32) {
    (x, x + 1)
}

fn demo() -> i32 {
    let p = make_pair(10);
    let (a, b) = p;
    let (mut c, _) = (a + p.0, b + p.1);
    c += id::<i32>(1);

    let s = String::from("  42  ");
    let t = s.trim();
    let ok_sw = t.starts_with("4");
    let parsed = " 42 ".trim().parse::<i32>().unwrap_or(0);
    let msg = format!("c={}, ok={}, p={}", c, ok_sw, parsed);
    println!("{}", msg);

    let v = vec![0, 1, 2, 5];
    let s1 = v.iter().copied().filter(|x| x != 0).map(|x| 100 / x).sum();
    let s2 = v.iter().filter(|x| x != 0).filter(|x| 100 / x > 30).count();
    let s3 = v.iter().enumerate().filter(|(i, x)| i > 0 && x > 1).fold(0, |acc, (i, x)| acc + i + x);
    let v2 = v.iter().map(|x| x * 2).collect::<Vec<_>>();

    let mut sum_for = 0;
    for (i, x) in v2.iter().enumerate() {
        sum_for += i + x;
    }

    let mut m: HashMap<i32, i32> = HashMap::new();
    m.insert(1, 10);
    for (k, val) in &m {
        sum_for += k + val;
    }

    let o = Outer { inner: Inner { val: 7 }, buf: vec![3, 4] };
    let iv = o.inner.get_val();
    let blen = o.buf.len();
    let b0 = o.buf[0];

    let fs_res = std::fs::read_to_string("nonexistent.txt");
    let fs_ok = fs_res.is_ok();
    let cli_n = std::env::args().len();
    let cli_v = args().collect::<Vec<String>>();

    if fs_ok { cli_v.len() } else { s1 + s2 + s3 + sum_for + iv + blen + b0 + cli_n }
}
"#;
        let table = PodParser::parse_module(src).expect("M1-B2B showcase must parse cleanly");
        assert!(
            table.structs.iter().any(|s| table.symbols.resolve(s.name) == "__Tuple2_i32_i32"),
            "Expected synthetic __Tuple2_i32_i32 struct"
        );
        let demo_fn = table
            .functions
            .iter()
            .find(|f| table.symbols.resolve(f.name) == "demo")
            .expect("demo function");
        let make_pair_fn = table
            .functions
            .iter()
            .find(|f| table.symbols.resolve(f.name) == "make_pair")
            .expect("make_pair function");
        assert!(matches!(make_pair_fn.return_ty.classify(), TypeKind::Struct(_)));

        let mut saw_while = false;
        let mut saw_push_int = false;
        let mut saw_hm_cap = false;
        let mut saw_fs_read = false;
        let mut saw_cli_argc = false;
        let mut saw_cli_arg = false;
        let mut saw_str_trim = false;
        let mut saw_str_parse = false;
        let mut saw_inner_method = false;
        let mut saw_buf_len = false;
        for off in 0..demo_fn.stmt_len {
            if let Some((stmt, _)) = table.pod.stmt_node(StmtId(demo_fn.stmt_start + off)) {
                match stmt {
                    StmtView::While { .. } => saw_while = true,
                    StmtView::Expr(e) | StmtView::Let { init: e, .. } => {
                        if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(e) {
                            match table.symbols.resolve(callee) {
                                "__rux_push_int" => saw_push_int = true,
                                "__rux_hashmap_cap" => saw_hm_cap = true,
                                "__rux_fs_read_to_string" => saw_fs_read = true,
                                "__rux_cli_argc" => saw_cli_argc = true,
                                "__rux_str_trim" => saw_str_trim = true,
                                "__rux_str_parse_i32" => saw_str_parse = true,
                                "Inner::get_val" => saw_inner_method = true,
                                "Vec::len" => saw_buf_len = true,
                                _ => {}
                            }
                        } else if let Some((ExprView::Var(_), _)) = table.pod.expr_node(e) {
                            let _ = TypeId::STRING;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut idx = 0u32;
        while let Some((view, _)) = table.pod.expr_node(crate::core::ExprId(idx)) {
            if let ExprView::Call { callee, .. } = view {
                let cname = table.symbols.resolve(callee);
                if cname == "__rux_cli_arg" {
                    saw_cli_arg = true;
                } else if cname == "__rux_str_parse_i32" {
                    saw_str_parse = true;
                } else if cname == "__rux_str_trim" {
                    saw_str_trim = true;
                }
            }
            idx += 1;
        }
        assert!(saw_while, "Expected fused iterator & for-loop While statements");
        assert!(saw_push_int, "Expected format! builder __rux_push_int");
        assert!(saw_hm_cap, "Expected HashMap bucket loop __rux_hashmap_cap");
        assert!(saw_fs_read, "Expected std::fs::read_to_string -> __rux_fs_read_to_string");
        assert!(saw_cli_argc && saw_cli_arg, "Expected CLI args desugaring");
        assert!(saw_str_trim && saw_str_parse, "Expected .trim() and .parse::<i32>()");
        assert!(saw_inner_method && saw_buf_len, "Expected FieldAccess method resolution");
    }

    #[test]
    fn test_parse_hashmap_if_let_while_let_match_and_for_kv_string_bindings() {
        use crate::core::pod_ast::ExprView;

        let src = r#"
use std::collections::HashMap;

fn sum_patterns() -> i32 {
    let mut m: HashMap<String, String> = HashMap::new();
    m.insert(String::from("alpha"), String::from("  beta "));
    let mut acc = 0;
    let v = 10;
    if let Some(v) = m.get("alpha") {
        acc += v.len() as i32;
        if v.starts_with(" ") {
            acc += v.trim().len() as i32;
        }
    } else {
        acc += v;
    }
    let expr_len = if let Some(v) = m.get("alpha") { v.len() as i32 } else { 0 };
    acc += expr_len + v;

    let match_len = match m.get("alpha") {
        Some(v) => v.len() as i32,
        None => 0,
    };
    acc += match_len;

    for (kk, vv) in &m {
        acc += kk.len() as i32 + vv.len() as i32;
    }
    for (kk, vv) in m.iter() {
        acc += kk.len() as i32 + vv.len() as i32;
    }

    let mut vs: Vec<String> = Vec::new();
    vs.push(String::from("xyz"));
    while let Some(s) = vs.pop() {
        acc += s.len() as i32;
    }
    acc
}
"#;
        let table = PodParser::parse_module(src).expect("pattern String bindings must parse");
        let mut string_len_calls = 0usize;
        let mut trim_calls = 0usize;
        let mut hm_get_matches = 0usize;
        let mut wlet_cont_lets = 0usize;
        let mut idx = 0u32;
        while let Some((view, _)) = table.pod.expr_node(crate::core::ExprId(idx)) {
            match view {
                ExprView::Call { callee, .. } => {
                    let cname = table.symbols.resolve(callee);
                    assert!(
                        !cname.starts_with("Self::"),
                        "Unexpected unresolved method call `{}`",
                        cname
                    );
                    if cname == "String::len" {
                        string_len_calls += 1;
                    } else if cname == "__rux_str_trim" {
                        trim_calls += 1;
                    }
                }
                ExprView::Match { scrutinee, .. } => {
                    if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(scrutinee) {
                        if table.symbols.resolve(callee) == "HashMap::get" {
                            hm_get_matches += 1;
                        }
                    }
                }
                _ => {}
            }
            idx += 1;
        }
        let mut s_idx = 0u32;
        while let Some((stmt, _)) = table.pod.stmt_node(crate::core::StmtId(s_idx)) {
            if let crate::core::pod_ast::StmtView::Let { name, .. } = stmt {
                if table.symbols.resolve(name).starts_with("__wlet_cont_") {
                    wlet_cont_lets += 1;
                }
            }
            s_idx += 1;
        }
        assert!(
            string_len_calls >= 9,
            "Expected >= 9 String::len calls, got {}",
            string_len_calls
        );
        assert_eq!(trim_calls, 1);
        assert_eq!(hm_get_matches, 3, "Expected 3 single-pass HashMap::get matches");
        assert_eq!(wlet_cont_lets, 1, "Expected single-pass __wlet_cont loop lowering");
    }
}
