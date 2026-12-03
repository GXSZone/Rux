//! Pure expression type inference, type mangling, and pattern payload queries
//! for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `sugar`, and `state`.

use crate::core::pod_ast::{EnumDef, EnumVariantDef, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::ensure_builtin_enum;
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn format_type_mangle(&self, ty: TypeId) -> String {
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
                } else if ty == TypeId::I8 {
                    "i8".to_string()
                } else if ty == TypeId::I16 {
                    "i16".to_string()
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
                } else if ty == TypeId::F32 {
                    "f32".to_string()
                } else if ty == TypeId::F64 {
                    "f64".to_string()
                } else if ty == TypeId::ATOMIC_BOOL {
                    "AtomicBool".to_string()
                } else if ty == TypeId::ATOMIC_I32 {
                    "AtomicI32".to_string()
                } else if ty == TypeId::ATOMIC_U32 {
                    "AtomicU32".to_string()
                } else if ty == TypeId::ATOMIC_I64 {
                    "AtomicI64".to_string()
                } else if ty == TypeId::ATOMIC_U64 {
                    "AtomicU64".to_string()
                } else if ty == TypeId::ATOMIC_ISIZE {
                    "AtomicIsize".to_string()
                } else if ty == TypeId::ATOMIC_USIZE {
                    "AtomicUsize".to_string()
                } else if ty == TypeId::ORDERING {
                    "Ordering".to_string()
                } else if let Some((ptr_ty, _)) = ty.atomic_info() {
                    let inner = ptr_ty
                        .strip_one_raw_ptr()
                        .map(|(t, _)| t)
                        .unwrap_or(TypeId::UNIT);
                    format!("AtomicPtr_{}", self.format_type_mangle(inner))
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
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|ud| {
                    self.table
                        .symbols
                        .resolve(ud.name)
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                        .collect()
                })
                .unwrap_or_else(|| format!("U{}", uidx)),
            TypeKind::RawPtr { inner, mutable } => format!(
                "{}_{}",
                if mutable { "MutPtr" } else { "Ptr" },
                self.format_type_mangle(inner)
            ),
        }
    }

    pub(in crate::syntax) fn is_copy_type_syntax(&self, ty: TypeId) -> bool {
        self.is_copy_type_syntax_depth(ty, 0)
    }

    fn is_copy_type_syntax_depth(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(bk) = ty.borrow_kind() {
            return bk == BorrowKind::Shared;
        }
        if ty.atomic_info().is_some() {
            return false;
        }
        if ty.is_integer()
            || ty.is_float()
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
            TypeKind::RawPtr { .. } => true,
            TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Union(_) => false,
        }
    }

    pub(in crate::syntax) fn type_slots(&self, ty: TypeId) -> u32 {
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
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1),
            TypeKind::RawPtr { .. } => 2,
            TypeKind::ArrayI32(alen) => (alen as u32).max(1),
            TypeKind::Array(elem, alen) => (alen as u32).max(1).saturating_mul(self.type_slots(elem)),
            TypeKind::Vec(_) => 4,
            TypeKind::Map(_, _) => 6,
            TypeKind::Primitive(_)
                if matches!(ty.strip_ref(), TypeId::STRING | TypeId::STR | TypeId::BYTES) =>
            {
                4
            }
            TypeKind::Primitive(_) if ty == TypeId::F64 || Self::is_64bit_int_ty(ty) => 2,
            TypeKind::Primitive(_) if ty.atomic_info().is_some() => {
                if ty.atomic_info().is_some_and(|(_, w)| w >= 8) {
                    2
                } else {
                    1
                }
            }
            TypeKind::Primitive(_) => 1,
        }
    }

    pub(in crate::syntax) fn ensure_option_enum(&mut self, inner_ty: TypeId) -> usize {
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

    pub(in crate::syntax) fn ensure_result_enum(&mut self, ok_ty: TypeId, err_ty: TypeId) -> usize {
        let eff_ok = if ok_ty == TypeId::UNKNOWN {
            TypeId::I32
        } else {
            ok_ty
        };
        let eff_err = if err_ty == TypeId::UNKNOWN {
            TypeId::I32
        } else {
            err_ty
        };
        if eff_ok == TypeId::I32 && eff_err == TypeId::I32 {
            return ensure_builtin_enum(&mut self.table, "Result");
        }
        let name_str = format!(
            "__Result_{}_{}",
            self.format_type_mangle(eff_ok),
            self.format_type_mangle(eff_err)
        );
        let sym = self.table.symbols.intern(&name_str);
        if let Some(idx) = self.table.enums.iter().position(|e| e.name == sym) {
            return idx;
        }
        let zsp = Span::new(0, 0);
        let err_s = self.table.symbols.intern("Err");
        let ok_s = self.table.symbols.intern("Ok");
        let err_slots = self.type_slots(eff_err);
        let ok_slots = self.type_slots(eff_ok);
        let max_payload_slots = err_slots.max(ok_slots).max(1);
        let idx = self.table.enums.len();
        self.table.enums.push(EnumDef {
            name: sym,
            name_span: zsp,
            variants: vec![
                EnumVariantDef {
                    name: err_s,
                    name_span: zsp,
                    discriminant: 0,
                    payload_types: vec![eff_err],
                    span: zsp,
                },
                EnumVariantDef {
                    name: ok_s,
                    name_span: zsp,
                    discriminant: 1,
                    payload_types: vec![eff_ok],
                    span: zsp,
                },
            ],
            max_payload_slots,
            total_slots: 1 + max_payload_slots,
            span: zsp,
        });
        idx
    }

    pub(in crate::syntax) fn resolve_expr_type(&self, expr: ExprId) -> Option<TypeId> {
        let overrides = HashMap::new();
        self.resolve_expr_type_inner(expr, &overrides, 0)
    }

    pub(in crate::syntax) fn resolve_sym_type_with_overrides(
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
        } else if let Some(&uidx) = self.local_unions.get(&sym) {
            Some(TypeId::union_type(uidx as u32))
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
            ExprView::UnionInit { union_name, .. } => {
                self.lookup_union(union_name).map(|(i, _)| TypeId::union_type(i as u32))
            }
            ExprView::EnumInit { enum_name, .. } => {
                self.lookup_enum(enum_name).map(|(i, _)| TypeId::enum_type(i as u32))
            }
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.resolve_sym_type_with_overrides(sym, overrides)
            }
            ExprView::RawAddrOf { is_mut, target } => self
                .resolve_expr_type_inner(target, overrides, depth + 1)
                .map(|t| TypeId::raw_ptr_of(t, is_mut)),
            ExprView::SizeOf(_) | ExprView::AlignOf(_) => Some(TypeId::USIZE),
            ExprView::Transmute { target_ty, .. } => {
                (target_ty != TypeId::UNKNOWN).then_some(target_ty)
            }
            ExprView::InlineAsm(_) => Some(TypeId::UNIT),
            ExprView::UnsafeBlock(inner) => self.resolve_expr_type_inner(inner, overrides, depth + 1),
            ExprView::FieldAccess { base, field } => {
                let base_ty = self.resolve_expr_type_inner(base, overrides, depth + 1)?;
                match base_ty.classify() {
                    TypeKind::Struct(sidx) => self
                        .table
                        .structs
                        .get(sidx)?
                        .fields
                        .iter()
                        .find(|f| f.name == field)
                        .map(|f| f.ty),
                    TypeKind::Union(uidx) => self
                        .table
                        .cold
                        .union_def(uidx)?
                        .fields
                        .iter()
                        .find(|f| f.name == field)
                        .map(|f| f.ty),
                    _ => None,
                }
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
                .map(|t| {
                    if let Some((elem, _)) = t.strip_one_raw_ptr() {
                        elem
                    } else {
                        t.strip_ref()
                    }
                }),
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
            ExprView::FloatLit { is_f64, .. } => {
                Some(if is_f64 { TypeId::F64 } else { TypeId::F32 })
            }
            ExprView::UnaryNeg(inner) => self.resolve_expr_type_inner(inner, overrides, depth + 1),
            ExprView::IntLit(_) | ExprView::SliceLen(_) => Some(TypeId::I32),
            ExprView::Int64Lit { is_unsigned, .. } => {
                Some(if is_unsigned { TypeId::U64 } else { TypeId::I64 })
            }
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
                    "f32::abs" | "f32::sqrt" | "f32::min" | "f32::max" | "f32::from_bits" => {
                        Some(TypeId::F32)
                    }
                    "f64::abs" | "f64::sqrt" | "f64::min" | "f64::max" | "f64::from_bits" => {
                        Some(TypeId::F64)
                    }
                    "f32::to_bits" => Some(TypeId::U32),
                    "f64::to_bits" => Some(TypeId::U64),
                    "ptr::add" | "ptr::sub" | "ptr::offset" | "ptr::byte_add"
                    | "ptr::byte_sub"
                        if arg_count >= 1 =>
                    {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        self.resolve_expr_type_inner(recv, overrides, depth + 1)
                    }
                    "ptr::is_null" => Some(TypeId::BOOL),
                    "ptr::read" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        self.resolve_expr_type_inner(recv, overrides, depth + 1)
                            .and_then(|t| t.strip_one_raw_ptr().map(|(inner, _)| inner))
                    }
                    "ptr::write"
                    | "intrinsic::copy_nonoverlapping"
                    | "intrinsic::copy"
                    | "intrinsic::write_bytes" => Some(TypeId::UNIT),
                    "intrinsic::needs_drop"
                    | "intrinsic::likely"
                    | "intrinsic::unlikely" => Some(TypeId::BOOL),
                    "intrinsic::ctlz" | "intrinsic::cttz" | "intrinsic::ctpop" => {
                        Some(TypeId::U32)
                    }
                    "intrinsic::bswap"
                    | "intrinsic::rol"
                    | "intrinsic::ror"
                    | "intrinsic::black_box"
                        if arg_count >= 1 =>
                    {
                        let arg0 = self.table.pod.expr_list(list_start, arg_count)[0];
                        self.resolve_expr_type_inner(arg0, overrides, depth + 1)
                    }
                    "intrinsic::abort" => Some(TypeId::NEVER),
                    "atomic::new::AtomicBool" => Some(TypeId::ATOMIC_BOOL),
                    "atomic::new::AtomicI32" => Some(TypeId::ATOMIC_I32),
                    "atomic::new::AtomicU32" => Some(TypeId::ATOMIC_U32),
                    "atomic::new::AtomicI64" => Some(TypeId::ATOMIC_I64),
                    "atomic::new::AtomicU64" => Some(TypeId::ATOMIC_U64),
                    "atomic::new::AtomicIsize" => Some(TypeId::ATOMIC_ISIZE),
                    "atomic::new::AtomicUsize" => Some(TypeId::ATOMIC_USIZE),
                    "atomic::new::AtomicPtr" => {
                        let inner = if arg_count >= 1 {
                            let arg0 = self.table.pod.expr_list(list_start, arg_count)[0];
                            self.resolve_expr_type_inner(arg0, overrides, depth + 1)
                                .and_then(|t| t.strip_one_raw_ptr().map(|(e, _)| e))
                                .unwrap_or(TypeId::UNIT)
                        } else {
                            TypeId::UNIT
                        };
                        Some(TypeId::atomic_ptr_of(inner))
                    }
                    "atomic::load"
                    | "atomic::swap"
                    | "atomic::fetch_add"
                    | "atomic::fetch_sub"
                    | "atomic::fetch_and"
                    | "atomic::fetch_or"
                    | "atomic::fetch_xor"
                    | "atomic::into_inner"
                        if arg_count >= 1 =>
                    {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        self.resolve_expr_type_inner(recv, overrides, depth + 1)
                            .and_then(|t| t.strip_ref().atomic_info().map(|(inner, _)| inner))
                    }
                    "atomic::compare_exchange" | "atomic::compare_exchange_weak"
                        if arg_count >= 1 =>
                    {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        let inner = self
                            .resolve_expr_type_inner(recv, overrides, depth + 1)
                            .and_then(|t| t.strip_ref().atomic_info().map(|(i, _)| i))?;
                        let res_name = if inner == TypeId::I32 {
                            "Result".to_string()
                        } else {
                            let m = self.format_type_mangle(inner);
                            format!("__Result_{}_{}", m, m)
                        };
                        self.lookup_enum_by_name(&res_name)
                            .map(|(i, _)| TypeId::enum_type(i as u32))
                    }
                    "atomic::store" | "atomic::fence" | "atomic::compiler_fence" => {
                        Some(TypeId::UNIT)
                    }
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

    pub(in crate::syntax) fn resolve_match_arm_binding_ty(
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

    pub(in crate::syntax) fn record_match_hint_from_arm_types(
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

    pub(in crate::syntax) fn infer_expr_struct_idx(&self, expr: ExprId) -> Option<usize> {
        match self.resolve_expr_type(expr)?.classify() {
            TypeKind::Struct(sidx) => Some(sidx),
            _ => None,
        }
    }

    pub(in crate::syntax) fn infer_expr_type_hint(&self, expr: ExprId) -> TypeId {
        self.resolve_expr_type(expr).unwrap_or(TypeId::I32)
    }

    pub(in crate::syntax) fn resolve_elem_expr_type_with_overrides(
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

    pub(in crate::syntax) fn resolve_elem_expr_type_preserving_borrow(&self, expr: ExprId) -> Option<TypeId> {
        let overrides = HashMap::new();
        self.resolve_elem_expr_type_with_overrides(expr, &overrides, 0)
    }

    pub(in crate::syntax) fn infer_expr_borrow_hint(&self, expr: ExprId) -> Option<BorrowKind> {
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

    pub(in crate::syntax) fn is_string_expr(&self, expr: ExprId) -> bool {
        self.resolve_expr_type(expr).map(|t| t.strip_ref()) == Some(TypeId::STRING)
    }

    pub(in crate::syntax) fn infer_pattern_payload_info(&self, expr: ExprId) -> Option<(TypeId, bool)> {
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
                            "atomic::compare_exchange" | "atomic::compare_exchange_weak" => {
                                rty.strip_ref().atomic_info().map(|(inner, _)| (inner, false))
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

    pub(super) fn expr_is_borrowed_scrutinee(&self, expr: ExprId) -> bool {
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

    pub(in crate::syntax) fn resolve_scrutinee_concrete_enum(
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

    pub(in crate::syntax) fn resolve_unsigned_binop(
        &self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> BinaryOp {
        let lhs_u = self.resolve_expr_type(lhs).is_some_and(|t| t.is_unsigned());
        if op == BinaryOp::Shr {
            return if lhs_u { BinaryOp::UShr } else { BinaryOp::Shr };
        }
        let rhs_u = self.resolve_expr_type(rhs).is_some_and(|t| t.is_unsigned());
        if !(lhs_u || rhs_u) {
            return op;
        }
        match op {
            BinaryOp::Div => BinaryOp::UDiv,
            BinaryOp::Rem => BinaryOp::URem,
            BinaryOp::Lt => BinaryOp::ULt,
            BinaryOp::Le => BinaryOp::ULe,
            BinaryOp::Gt => BinaryOp::UGt,
            BinaryOp::Ge => BinaryOp::UGe,
            _ => op,
        }
    }
}
