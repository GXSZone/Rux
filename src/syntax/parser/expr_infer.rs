//! Pure expression type resolution, type inference, and pattern payload queries
//! for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `layout`, `sugar`, and `state`.

use crate::core::pod_ast::{ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use crate::syntax::state::PodParser;
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn unwrap_resolved_cold_ty(&self, mut ty: TypeId) -> TypeId {
        for _ in 0..8 {
            if let Some(m) = self.table.cold.find_impl_trait_by_type(ty) {
                if let Some(r) = m.resolved_ty {
                    if r != ty && r != TypeId::UNKNOWN {
                        ty = r;
                        continue;
                    }
                }
            }
            if let Some(m) = self.table.cold.find_assoc_proj_by_type(ty) {
                if let Some(r) = m.resolved_ty {
                    if r != ty && r != TypeId::UNKNOWN {
                        ty = r;
                        continue;
                    }
                }
            }
            break;
        }
        ty
    }

    pub(in crate::syntax) fn resolve_expr_type(&self, expr: ExprId) -> Option<TypeId> {
        let overrides = HashMap::new();
        self.resolve_expr_type_inner(expr, &overrides, 0)
            .map(|t| self.unwrap_resolved_cold_ty(t))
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
        } else if let Some(&fpty) = self.fn_ptr_vars.get(&sym) {
            Some(fpty)
        } else if let Some(&sty) = self.scalar_var_types.get(&sym) {
            Some(sty)
        } else if self.scoped_scalars.contains(&sym) {
            Some(TypeId::I32)
        } else if let Some(&fity) = self.fn_item_ptr_types.get(&sym) {
            Some(fity)
        } else {
            self.table
                .cold
                .pools()
                .ext
                .view()
                .extern_statics
                .iter()
                .find(|st| st.local_name == sym)
                .map(|st| st.ty)
        }
    }

    fn resolve_tuple_field_ty(&self, ty: TypeId, field: SymbolId) -> Option<TypeId> {
        let tidx = ty.strip_ref().tuple_idx()?;
        let fname = self.table.symbols.resolve(field);
        let idx = fname.strip_prefix('_').and_then(|s| s.parse::<usize>().ok())?;
        self.table
            .cold
            .tuple_meta(tidx)
            .and_then(|m| m.elem_types.get(idx).copied())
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
                if let Some(elem_ty) = self.resolve_tuple_field_ty(base_ty, field) {
                    return Some(elem_ty);
                }
                if let Some(sidx) = base_ty
                    .strip_ref()
                    .closure_idx()
                    .and_then(|cidx| self.table.cold.closure_meta(cidx)?.env_struct_idx)
                {
                    return self
                        .table
                        .structs
                        .get(sidx)?
                        .fields
                        .iter()
                        .find(|f| f.name == field)
                        .map(|f| f.ty);
                }
                match base_ty.strip_ref().classify() {
                    TypeKind::Struct(sidx) => self
                        .table
                        .structs
                        .get(sidx)?
                        .fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == field)
                        .map(|(fi, f)| {
                            if f.ty.is_dyn_trait() {
                                if let Some(bk) = self.table.struct_field_borrow(sidx, fi) {
                                    return TypeId::ref_of_elem(f.ty, bk);
                                }
                            }
                            f.ty
                        }),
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
                    self.resolve_sym_type_with_overrides(base, overrides)?
                };
                if let Some(elem_ty) = self.resolve_tuple_field_ty(bty, field) {
                    return Some(elem_ty);
                }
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
                    "String::new" | "String::from" | "to_string" | "str::to_string" | "String::to_string" | "__rux_cli_arg" => {
                        Some(TypeId::STRING)
                    }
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
                    "String::as_ptr" | "str::as_ptr" => Some(TypeId::raw_ptr_of(TypeId::U8, false)),
                    "str::as_mut_ptr" => Some(TypeId::raw_ptr_of(TypeId::U8, true)),
                    "Vec::as_ptr" | "Vec::as_mut_ptr" | "Array::as_ptr" | "Array::as_mut_ptr"
                        if arg_count >= 1 =>
                    {
                        let is_mut = cname.ends_with("as_mut_ptr");
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        let elem = self
                            .resolve_expr_type_inner(recv, overrides, depth + 1)
                            .map(|t| match t.strip_ref().classify() {
                                TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                                TypeKind::ArrayI32(_) => TypeId::I32,
                                _ => TypeId::U8,
                            })
                            .unwrap_or(TypeId::U8);
                        Some(TypeId::raw_ptr_of(elem, is_mut))
                    }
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
                    "__rux_str_starts_with" | "__rux_str_ends_with" => Some(TypeId::BOOL),
                    "String::clone" => Some(TypeId::STRING),
                    "String::chars" | "str::chars" | "std::str::chars" => {
                        Some(TypeId::vec_of(TypeId::CHAR))
                    }
                    "String::lines" | "str::lines" | "std::str::lines" => {
                        Some(TypeId::vec_of(TypeId::STRING))
                    }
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
                            .map(|t| t.strip_ref().classify())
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
                    "Vec::get" | "Vec::first" | "Vec::last" if arg_count >= 1 => {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some(rty) = self.resolve_expr_type_inner(recv, overrides, depth + 1) {
                            let bare = rty.strip_ref();
                            let elem_opt = bare.slice_elem_ty().or_else(|| match bare.classify() {
                                TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                                _ => None,
                            });
                            if let Some(elem_ty) = elem_opt.filter(|&e| e != TypeId::UNKNOWN) {
                                let ref_ty = TypeId::ref_of_elem(elem_ty, BorrowKind::Shared);
                                let name_str =
                                    format!("__Option_{}", self.format_type_mangle(ref_ty));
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
                    "std::thread::spawn" | "thread::spawn" if arg_count == 1 => {
                        self.infer_thread_spawn_join_handle_ty(list_start, arg_count)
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
                                .or_else(|| {
                                    self.table
                                        .cold
                                        .pools()
                                        .ext
                                        .view()
                                        .extern_fns
                                        .iter()
                                        .find(|ef| ef.local_name == callee)
                                        .map(|ef| ef.return_ty)
                                })
                                .or_else(|| self.precollected_fn_sigs.get(&callee).copied())
                                .or_else(|| {
                                    let short = cname.rsplit("::").next()?;
                                    let pfx = cname.rsplit_once("::")?.0;
                                    if pfx.starts_with("__Option_") || pfx.starts_with("__Result_") {
                                        let vname = if pfx.starts_with("__Option_") { "Some" } else { "Ok" };
                                        if matches!(short, "unwrap" | "expect" | "unwrap_or" | "unwrap_or_else") {
                                            return self.lookup_enum_by_name(pfx)
                                                .and_then(|(_, ed)| ed.variants.iter().find(|v| self.table.symbols.resolve(v.name) == vname))
                                                .and_then(|v| v.payload_types.first().copied());
                                        }
                                        if matches!(short, "is_some" | "is_none" | "is_ok" | "is_err") { return Some(TypeId::BOOL); }
                                    }
                                    None
                                })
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
            ExprView::Closure { closure_idx, .. } => Some(TypeId::closure_ty(closure_idx)),
            ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                if list_len == 0 {
                    return Some(TypeId::UNIT);
                }
                if overrides.is_empty() {
                    if let Some(&tty) = self.tuple_lit_types.get(&expr) {
                        return Some(tty);
                    }
                }
                let elems = self.table.pod.expr_list(list_start, list_len);
                let mut elem_tys = Vec::with_capacity(elems.len());
                for &e in elems {
                    elem_tys.push(
                        self.resolve_elem_expr_type_with_overrides(e, overrides, depth + 1)
                            .unwrap_or(TypeId::I32),
                    );
                }
                self.tuple_types_by_elems.get(&elem_tys).copied()
            }
            ExprView::FnPtrCall { fn_expr, .. } => {
                let fn_ty = self.resolve_expr_type_inner(fn_expr, overrides, depth + 1)?;
                fn_ty
                    .fn_ptr_idx()
                    .and_then(|idx| self.table.cold.fn_ptr_sig(idx))
                    .map(|sig| sig.return_ty)
            }
            ExprView::DynCoerce {
                expr: inner,
                vtable_spec_idx,
                is_mut,
            } => {
                let dyn_ty = self
                    .table
                    .cold
                    .pools()
                    .vtable_specs
                    .get(vtable_spec_idx as usize)
                    .map(|v| v.dyn_ty)?;
                let is_raw = self
                    .resolve_expr_type_inner(inner, overrides, depth + 1)
                    .is_some_and(|t| t.is_raw_ptr());
                if is_raw {
                    Some(TypeId::raw_ptr_of(dyn_ty, is_mut))
                } else {
                    let bk = if is_mut {
                        BorrowKind::Mutable
                    } else {
                        BorrowKind::Shared
                    };
                    Some(TypeId::ref_of_elem(dyn_ty, bk))
                }
            }
            ExprView::DynCall { dyn_call_idx, .. } => self
                .table
                .cold
                .pools()
                .dyn_calls
                .get(dyn_call_idx as usize)
                .map(|m| m.return_ty)
                .filter(|&ty| ty != TypeId::UNKNOWN),
            ExprView::AsyncBlock { machine_idx, .. } => Some(TypeId::future_sm(machine_idx)),
            ExprView::Await { future_expr, .. } => self
                .resolve_expr_type_inner(future_expr, overrides, depth + 1)
                .map(|t| self.unwrap_resolved_cold_ty(t))
                .and_then(|ft| self.resolve_future_output_ty(ft)),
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
                if let Some(elem_ty) = self.resolve_tuple_field_ty(bty, field) {
                    return elem_ty.borrow_kind();
                }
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
            ExprView::DynCoerce {
                expr: inner,
                is_mut,
                ..
            } => {
                let is_raw = self
                    .resolve_expr_type(inner)
                    .is_some_and(|t| t.is_raw_ptr());
                if is_raw {
                    None
                } else if is_mut {
                    Some(BorrowKind::Mutable)
                } else {
                    Some(BorrowKind::Shared)
                }
            }
            ExprView::DynCall { dyn_call_idx, .. } => self
                .table
                .cold
                .pools()
                .dyn_calls
                .get(dyn_call_idx as usize)
                .and_then(|m| m.return_ty.borrow_kind()),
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
                                if let TypeKind::Vec(elem) = rty.strip_ref().classify() {
                                    Some((elem, false))
                                } else {
                                    None
                                }
                            }
                            "Vec::get" | "Vec::first" | "Vec::last" => {
                                let bare = rty.strip_ref();
                                let elem_opt = bare.slice_elem_ty().or_else(|| match bare.classify() {
                                    TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                                    _ => None,
                                });
                                elem_opt.map(|elem| (TypeId::ref_of_elem(elem, BorrowKind::Shared), true))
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

    pub(in crate::syntax) fn expr_is_borrowed_scrutinee(&self, expr: ExprId) -> bool {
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
}
