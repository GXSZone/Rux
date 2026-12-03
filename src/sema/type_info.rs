//! Type classification, Copy/Drop queries, dynamic bitsets, and expression type
//! inference helpers for `rux::sema`.
//!
//! Boundary invariant: depends solely on `crate::core` (strictly downward-only).

use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct DynBitSet {
    pub(super) words: Vec<u64>,
}

impl DynBitSet {
    #[inline]
    pub(super) fn new() -> Self {
        Self { words: Vec::new() }
    }

    #[inline]
    pub(super) fn insert(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i >= self.words.len() {
            self.words.resize(i + 1, 0);
        }
        self.words[i] |= 1u64 << (bit & 63);
    }

    #[inline]
    pub(super) fn remove(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i < self.words.len() {
            self.words[i] &= !(1u64 << (bit & 63));
        }
    }

    #[inline]
    pub(super) fn contains(&self, bit: u32) -> bool {
        let i = (bit as usize) >> 6;
        i < self.words.len() && (self.words[i] & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    pub(super) fn first_intersecting_bit(&self, other: &Self) -> Option<u32> {
        let n = self.words.len().min(other.words.len());
        for w in 0..n {
            let common = self.words[w] & other.words[w];
            if common != 0 {
                return Some((w as u32) * 64 + common.trailing_zeros());
            }
        }
        None
    }

    pub(super) fn union_with(&mut self, other: &Self) {
        if other.words.len() > self.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    pub(super) fn has_any_outside(&self, baseline: &Self) -> bool {
        for (idx, &w) in self.words.iter().enumerate() {
            let base_w = baseline.words.get(idx).copied().unwrap_or(0);
            if (w & !base_w) != 0 {
                return true;
            }
        }
        false
    }
}

pub(super) fn describe_type(table: &AstTable, ty: TypeId) -> String {
    let stripped = ty.strip_ref();
    if stripped != ty {
        let pfx = match ty.borrow_kind() {
            Some(BorrowKind::Mutable) => "&mut ",
            _ => "&",
        };
        return format!("{}{}", pfx, describe_type(table, stripped));
    }
    match ty.classify() {
        TypeKind::Primitive(lbl) => lbl.to_string(),
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)
            .map(|s| table.symbols.resolve(s.name).to_string())
            .unwrap_or_else(|| format!("struct#{}", sidx)),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|e| table.symbols.resolve(e.name).to_string())
            .unwrap_or_else(|| format!("enum#{}", eidx)),
        TypeKind::Union(uidx) => table
            .cold
            .union_def(uidx)
            .map(|u| table.symbols.resolve(u.name).to_string())
            .unwrap_or_else(|| format!("union#{}", uidx)),
        TypeKind::ArrayI32(n) => format!("[i32; {}]", n),
        TypeKind::Array(elem, n) => format!("[{}; {}]", describe_type(table, elem), n),
        TypeKind::Vec(elem) => format!("Vec<{}>", describe_type(table, elem)),
        TypeKind::Map(k, v) => format!(
            "HashMap<{}, {}>",
            describe_type(table, k),
            describe_type(table, v)
        ),
        TypeKind::RawPtr { inner, mutable } => format!(
            "{}{}",
            if mutable { "*mut " } else { "*const " },
            describe_type(table, inner)
        ),
    }
}

/// Returns `true` when struct `struct_idx` explicitly implements `Drop`.
pub(super) fn struct_has_drop_impl(table: &AstTable, struct_idx: usize) -> bool {
    if table.struct_has_drop.get(struct_idx).copied().unwrap_or(false) {
        return true;
    }
    if let Some(sdef) = table.structs.get(struct_idx) {
        return table.trait_impls.iter().any(|imp| {
            imp.struct_name == sdef.name && table.symbols.resolve(imp.trait_name) == "Drop"
        });
    }
    false
}

/// Returns `true` when struct `struct_idx` must be treated as non-Copy (explicitly non-Copy or `has_drop`).
pub(super) fn is_struct_non_copy(table: &AstTable, struct_idx: usize) -> bool {
    if struct_has_drop_impl(table, struct_idx) {
        return true;
    }
    if let Some(sdef) = table.structs.get(struct_idx) {
        return !sdef.is_copy;
    }
    false
}

/// Returns `true` when `ty` exhibits Copy semantics (scalars, Copy structs, and enums with Copy payloads).
pub(super) fn is_type_copy(table: &AstTable, ty: TypeId) -> bool {
    is_type_copy_depth(table, ty, 0)
}

fn is_type_copy_depth(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    if let Some(bk) = ty.borrow_kind() {
        return bk == BorrowKind::Shared;
    }
    if ty.is_atomic() {
        return false;
    }
    if ty.is_integer()
        || ty.is_float()
        || matches!(
            ty,
            TypeId::BOOL
                | TypeId::CHAR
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
        TypeKind::Array(elem, _) => is_type_copy_depth(table, elem, depth + 1),
        TypeKind::Enum(eidx) => table
            .enums
            .get(eidx)
            .map(|edef| {
                edef.variants.iter().all(|v| {
                    v.payload_types
                        .iter()
                        .all(|&pty| is_type_copy_depth(table, pty, depth + 1))
                })
            })
            .unwrap_or(true),
        TypeKind::Struct(sidx) => !is_struct_non_copy(table, sidx),
        TypeKind::Primitive(_) => ty != TypeId::STRING && ty != TypeId::MUT_REF_I32,
        TypeKind::RawPtr { .. } => true,
        TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Union(_) => false,
    }
}

pub(super) fn lookup_var_type_maps(
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    sym: SymbolId,
) -> Option<TypeId> {
    if let Some(&ty) = var_types.get(&sym) {
        if ty != TypeId::UNKNOWN {
            return Some(ty);
        }
    }
    if let Some(&sidx) = var_structs.get(&sym) {
        return Some(TypeId::struct_type(sidx as u32));
    }
    if let Some(&eidx) = var_enums.get(&sym) {
        return Some(TypeId::enum_type(eidx as u32));
    }
    var_types.get(&sym).copied()
}

pub(super) fn infer_expr_type_with(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    expr_id: ExprId,
) -> Option<TypeId> {
    infer_expr_type_depth(table, var_types, var_structs, var_enums, expr_id, 0)
}

fn infer_expr_type_depth(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    expr_id: ExprId,
    depth: usize,
) -> Option<TypeId> {
    if expr_id == ExprId::NONE || depth >= 32 {
        return None;
    }
    let (view, _) = table.pod.expr_node(expr_id)?;
    match view {
        ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
            lookup_var_type_maps(var_types, var_structs, var_enums, sym)
        }
        ExprView::BorrowField { base, field, .. } => {
            let bty = lookup_var_type_maps(var_types, var_structs, var_enums, base)?;
            lookup_composite_field_ty(table, bty, field)
        }
        ExprView::Deref(inner) => {
            infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
                .map(|t| {
                    t.strip_one_raw_ptr()
                        .map(|(pointee, _)| pointee)
                        .unwrap_or_else(|| t.strip_ref())
                })
        }
        ExprView::UnsafeBlock(inner) => {
            infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
        }
        ExprView::RawAddrOf { is_mut, target } => {
            let t = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                target,
                depth + 1,
            )?;
            Some(TypeId::raw_ptr_of(t, is_mut))
        }
        ExprView::SizeOf(_) | ExprView::AlignOf(_) => Some(TypeId::USIZE),
        ExprView::UnionInit { union_name, .. } => table
            .cold
            .find_union_index(union_name)
            .map(|uidx| TypeId::union_type(uidx as u32)),
        ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => Some(ty),
        ExprView::IntLit(_) | ExprView::SliceLen(_) => Some(TypeId::I32),
        ExprView::Int64Lit { is_unsigned, .. } => {
            Some(if is_unsigned { TypeId::U64 } else { TypeId::I64 })
        }
        ExprView::InlineAsm(_) => Some(TypeId::UNIT),
        ExprView::FloatLit { is_f64, .. } => {
            Some(if is_f64 { TypeId::F64 } else { TypeId::F32 })
        }
        ExprView::UnaryNeg(inner) => {
            infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
        }
        ExprView::BoolLit(_) => Some(TypeId::BOOL),
        ExprView::StrLit(_) => Some(TypeId::STR),
        ExprView::ByteStrLit(_) => Some(TypeId::BYTES),
        ExprView::SubSlice { base, .. } => match infer_expr_type_depth(
            table,
            var_types,
            var_structs,
            var_enums,
            base,
            depth + 1,
        )
        .map(|t| t.strip_ref())
        {
            Some(TypeId::STR | TypeId::STRING) => Some(TypeId::STR),
            _ => Some(TypeId::BYTES),
        },
        ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            let elems = table.pod.expr_list(list_start, list_len);
            let mut chosen: Option<TypeId> = None;
            for &e in elems {
                if let Some(t) =
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, e, depth + 1)
                {
                    if t == TypeId::UNKNOWN {
                        continue;
                    }
                    let is_placeholder = match t.classify() {
                        TypeKind::Enum(eidx) => table
                            .enums
                            .get(eidx)
                            .is_some_and(|ed| {
                                matches!(table.symbols.resolve(ed.name), "Option" | "Result")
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
        ExprView::StructInit { struct_name, .. } => table
            .structs
            .iter()
            .position(|s| s.name == struct_name)
            .map(|i| TypeId::struct_type(i as u32)),
        ExprView::EnumInit { enum_name, .. } => table
            .enums
            .iter()
            .position(|e| e.name == enum_name)
            .map(|i| TypeId::enum_type(i as u32)),
        ExprView::Binary { op, lhs, rhs } => {
            if matches!(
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
            ) {
                Some(TypeId::BOOL)
            } else {
                let lty =
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, lhs, depth + 1)
                        .filter(|&t| t != TypeId::UNKNOWN);
                let rty =
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, rhs, depth + 1)
                        .filter(|&t| t != TypeId::UNKNOWN);
                let l_is_unsuffixed = matches!(
                    table.pod.expr_node(lhs).map(|(v, _)| v),
                    Some(ExprView::IntLit(_))
                );
                if l_is_unsuffixed && rty.is_some_and(|t| t.is_integer() && t != TypeId::I32) {
                    rty
                } else {
                    lty.or(rty).or(Some(TypeId::I32))
                }
            }
        }
        ExprView::ArrayIndex { base, .. } => {
            let bty = lookup_var_type_maps(var_types, var_structs, var_enums, base)?;
            match bty.classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ if matches!(bty.strip_ref(), TypeId::BYTES | TypeId::STR | TypeId::STRING) => {
                    Some(TypeId::I32)
                }
                _ => None,
            }
        }
        ExprView::SliceIndex { base, .. } => {
            let bty =
                infer_expr_type_depth(table, var_types, var_structs, var_enums, base, depth + 1)?;
            match bty.classify() {
                TypeKind::Vec(elem) | TypeKind::Array(elem, _) => Some(elem),
                TypeKind::ArrayI32(_) => Some(TypeId::I32),
                _ if matches!(bty.strip_ref(), TypeId::BYTES | TypeId::STR | TypeId::STRING) => {
                    Some(TypeId::I32)
                }
                _ => None,
            }
        }
        ExprView::FieldAccess { base, field } => {
            let bty =
                infer_expr_type_depth(table, var_types, var_structs, var_enums, base, depth + 1)?;
            lookup_composite_field_ty(table, bty, field)
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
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
                "f32::abs" | "f32::sqrt" | "f32::from_bits" => Some(TypeId::F32),
                "f64::abs" | "f64::sqrt" | "f64::from_bits" => Some(TypeId::F64),
                "f32::to_bits" => Some(TypeId::U32),
                "f64::to_bits" => Some(TypeId::U64),
                "ptr::null" | "core::ptr::null" | "std::ptr::null" => {
                    Some(TypeId::raw_ptr_of(TypeId::UNKNOWN, false))
                }
                "ptr::null_mut" | "core::ptr::null_mut" | "std::ptr::null_mut" => {
                    Some(TypeId::raw_ptr_of(TypeId::UNKNOWN, true))
                }
                "ptr::is_null" | "core::ptr::is_null" | "std::ptr::is_null" => {
                    Some(TypeId::BOOL)
                }
                "ptr::write" | "core::ptr::write" | "std::ptr::write" => Some(TypeId::UNIT),
                "ptr::read" | "core::ptr::read" | "std::ptr::read" => {
                    let arg0 = *table.pod.expr_list(list_start, arg_count).first()?;
                    let pty = infer_expr_type_depth(table, var_types, var_structs, var_enums, arg0, depth + 1)?;
                    pty.strip_one_raw_ptr().map(|(inner, _)| inner)
                }
                "ptr::add" | "ptr::sub" | "ptr::offset" | "ptr::byte_add" | "ptr::byte_sub"
                | "core::ptr::add" | "core::ptr::sub" | "core::ptr::offset" | "core::ptr::byte_add" | "core::ptr::byte_sub"
                | "std::ptr::add" | "std::ptr::sub" | "std::ptr::offset" | "std::ptr::byte_add" | "std::ptr::byte_sub" => {
                    let arg0 = *table.pod.expr_list(list_start, arg_count).first()?;
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, arg0, depth + 1)
                }
                "intrinsic::copy_nonoverlapping" | "intrinsic::copy" | "intrinsic::write_bytes" => Some(TypeId::UNIT),
                "intrinsic::abort" => Some(TypeId::NEVER),
                "intrinsic::needs_drop" | "intrinsic::likely" | "intrinsic::unlikely" => Some(TypeId::BOOL),
                "intrinsic::ctlz" | "intrinsic::cttz" | "intrinsic::ctpop" => Some(TypeId::U32),
                "intrinsic::bswap" | "intrinsic::rol" | "intrinsic::ror" | "intrinsic::black_box" => {
                    let arg0 = *table.pod.expr_list(list_start, arg_count).first()?;
                    infer_expr_type_depth(table, var_types, var_structs, var_enums, arg0, depth + 1)
                }
                "size_of" | "mem::size_of" | "core::mem::size_of" | "std::mem::size_of"
                | "align_of" | "mem::align_of" | "core::mem::align_of" | "std::mem::align_of" => Some(TypeId::USIZE),
                "__rux_str_trim" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    if let Some(&arg0) = args.first() {
                        if infer_expr_type_depth(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            arg0,
                            depth + 1,
                        )
                        .map(|t| t.strip_ref())
                            == Some(TypeId::STRING)
                        {
                            return Some(TypeId::STRING);
                        }
                    }
                    Some(TypeId::BYTES)
                }
                "__rux_str_starts_with" => Some(TypeId::BOOL),
                "__rux_str_parse_i32" => table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "Result")
                    .map(|i| TypeId::enum_type(i as u32)),
                "__rux_fs_read_to_string" => table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "__Result_String_i32")
                    .or_else(|| {
                        table
                            .enums
                            .iter()
                            .position(|e| table.symbols.resolve(e.name) == "Result")
                    })
                    .map(|i| TypeId::enum_type(i as u32)),
                "__rux_fs_read" => table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "__Result_Vec_u8_i32")
                    .or_else(|| {
                        table
                            .enums
                            .iter()
                            .position(|e| table.symbols.resolve(e.name) == "Result")
                    })
                    .map(|i| TypeId::enum_type(i as u32)),
                "__rux_assert_fail" => Some(TypeId::UNIT),
                "Vec::len"
                | "String::len"
                | "HashMap::len"
                | "String::byte_at"
                | "__rux_cli_argc"
                | "__rux_hashmap_cap"
                | "__rux_hashmap_slot_occupied" => Some(TypeId::I32),
                "__elem_borrow" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    args.last().and_then(|&e| {
                        infer_expr_type_depth(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            e,
                            depth + 1,
                        )
                    })
                }
                "Vec::pop" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    if let Some(&recv) = args.first() {
                        if let Some(rty) = infer_expr_type_depth(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            recv,
                            depth + 1,
                        ) {
                            if let TypeKind::Vec(elem_ty) = rty.classify() {
                                if elem_ty != TypeId::I32 && elem_ty != TypeId::UNKNOWN {
                                    if let Some(idx) = table.enums.iter().position(|e| {
                                        table.symbols.resolve(e.name).starts_with("__Option_")
                                            && e.variants.iter().any(|v| {
                                                v.discriminant == 1
                                                    && v.payload_types.first() == Some(&elem_ty)
                                            })
                                    }) {
                                        return Some(TypeId::enum_type(idx as u32));
                                    }
                                }
                            }
                        }
                    }
                    table
                        .enums
                        .iter()
                        .position(|e| table.symbols.resolve(e.name) == "Option")
                        .map(|i| TypeId::enum_type(i as u32))
                }
                "HashMap::remove" | "HashMap::insert" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    if let Some(&recv) = args.first() {
                        if let Some(rty) = infer_expr_type_depth(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            recv,
                            depth + 1,
                        ) {
                            if let TypeKind::Map(_, val_ty) = rty.classify() {
                                if val_ty != TypeId::I32 && val_ty != TypeId::UNKNOWN {
                                    if let Some(idx) = table.enums.iter().position(|e| {
                                        table.symbols.resolve(e.name).starts_with("__Option_")
                                            && e.variants.iter().any(|v| {
                                                v.discriminant == 1
                                                    && v.payload_types.first() == Some(&val_ty)
                                            })
                                    }) {
                                        return Some(TypeId::enum_type(idx as u32));
                                    }
                                }
                            }
                        }
                    }
                    table
                        .enums
                        .iter()
                        .position(|e| table.symbols.resolve(e.name) == "Option")
                        .map(|i| TypeId::enum_type(i as u32))
                }
                "HashMap::get" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    if let Some(&recv) = args.first() {
                        if let Some(rty) = infer_expr_type_depth(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            recv,
                            depth + 1,
                        ) {
                            if let TypeKind::Map(_, val_ty) = rty.classify() {
                                if val_ty != TypeId::I32
                                    && val_ty != TypeId::UNKNOWN
                                    && is_type_copy(table, val_ty)
                                {
                                    if let Some(idx) = table.enums.iter().position(|e| {
                                        table.symbols.resolve(e.name).starts_with("__Option_")
                                            && e.variants.iter().any(|v| {
                                                v.discriminant == 1
                                                    && v.payload_types.first() == Some(&val_ty)
                                            })
                                    }) {
                                        return Some(TypeId::enum_type(idx as u32));
                                    }
                                }
                            }
                        }
                    }
                    table
                        .enums
                        .iter()
                        .position(|e| table.symbols.resolve(e.name) == "Option")
                        .map(|i| TypeId::enum_type(i as u32))
                }
                "HashMap::index" | "__rux_hashmap_slot_val" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    let recv = *args.first()?;
                    let rty = infer_expr_type_depth(
                        table,
                        var_types,
                        var_structs,
                        var_enums,
                        recv,
                        depth + 1,
                    )?;
                    match rty.classify() {
                        TypeKind::Map(_, vty) => Some(vty),
                        _ => None,
                    }
                }
                "__rux_hashmap_slot_key" => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    let recv = *args.first()?;
                    let rty = infer_expr_type_depth(
                        table,
                        var_types,
                        var_structs,
                        var_enums,
                        recv,
                        depth + 1,
                    )?;
                    match rty.classify() {
                        TypeKind::Map(kty, _) => Some(kty),
                        _ => None,
                    }
                }
                _ => {
                    let args = table.pod.expr_list(list_start, arg_count);
                    if let Some(aty) = infer_atomic_call_ty(table, cname, args, &mut |eid| {
                        infer_expr_type_depth(table, var_types, var_structs, var_enums, eid, depth + 1)
                    }) {
                        return Some(aty);
                    }
                    table
                        .functions
                        .iter()
                        .find(|f| f.name == callee)
                        .map(|f| f.return_ty)
                        .filter(|&ty| ty != TypeId::UNKNOWN && ty != TypeId::UNIT)
                }
            }
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            let tty = infer_expr_type_depth(table, var_types, var_structs, var_enums, then_expr, depth + 1);
            if has_else && else_expr != ExprId::NONE {
                let ety = infer_expr_type_depth(table, var_types, var_structs, var_enums, else_expr, depth + 1);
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
        ExprView::Try(inner) => {
            if let Some(ty) =
                infer_expr_type_depth(table, var_types, var_structs, var_enums, inner, depth + 1)
            {
                if let TypeKind::Enum(eidx) = ty.classify() {
                    if let Some(edef) = table.enums.get(eidx) {
                        if let Some(v) = edef.variants.iter().find(|v| {
                            matches!(table.symbols.resolve(v.name), "Ok" | "Some")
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
            infer_match_payload_info_with(
                table,
                var_types,
                var_structs,
                var_enums,
                &HashMap::new(),
                inner,
            )
            .map(|(t, _)| t)
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            if tail == ExprId::NONE {
                return Some(TypeId::UNIT);
            }
            let mut sub_types = var_types.clone();
            let mut sub_structs = var_structs.clone();
            let mut sub_enums = var_enums.clone();
            for off in 0..stmt_len as usize {
                if let Some((stmt, _)) = table.pod.stmt_node(StmtId(stmt_start + off as u32)) {
                    match stmt {
                        StmtView::Let { name, ty, init, .. } => {
                            let resolved = if ty != TypeId::UNKNOWN {
                                Some(ty)
                            } else {
                                infer_expr_type_depth(
                                    table,
                                    &sub_types,
                                    &sub_structs,
                                    &sub_enums,
                                    init,
                                    depth + 1,
                                )
                            };
                            sub_types.remove(&name);
                            sub_structs.remove(&name);
                            sub_enums.remove(&name);
                            if let Some(t) = resolved {
                                sub_types.insert(name, t);
                                match t.classify() {
                                    TypeKind::Struct(si) => {
                                        sub_structs.insert(name, si);
                                    }
                                    TypeKind::Enum(ei) => {
                                        sub_enums.insert(name, ei);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        StmtView::Move { source, dest } => {
                            if let Some(t) = lookup_var_type_maps(
                                &sub_types,
                                &sub_structs,
                                &sub_enums,
                                source,
                            ) {
                                sub_types.insert(dest, t);
                                match t.classify() {
                                    TypeKind::Struct(si) => {
                                        sub_structs.insert(dest, si);
                                    }
                                    TypeKind::Enum(ei) => {
                                        sub_enums.insert(dest, ei);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            infer_expr_type_depth(
                table,
                &sub_types,
                &sub_structs,
                &sub_enums,
                tail,
                depth + 1,
            )
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            let scrut_ty = infer_expr_type_depth(
                table,
                var_types,
                var_structs,
                var_enums,
                scrutinee,
                depth + 1,
            );
            let mut fallback: Option<TypeId> = None;
            for arm in table.pod.match_arms(arm_start, arm_count) {
                let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                let resolved = if bind_cnt > 0 {
                    let mut arm_types = var_types.clone();
                    let mut arm_structs = var_structs.clone();
                    let mut arm_enums = var_enums.clone();
                    let edef_opt = scrut_ty
                        .and_then(|t| match t.classify() {
                            TypeKind::Enum(eidx) => table.enums.get(eidx),
                            _ => None,
                        })
                        .or_else(|| {
                            if arm.enum_name != SymbolId::NONE {
                                table.enums.iter().find(|e| e.name == arm.enum_name)
                            } else {
                                None
                            }
                        });
                    for bi in 0..bind_cnt {
                        let bsym = arm.bindings[bi];
                        if bsym == SymbolId::NONE {
                            continue;
                        }
                        arm_types.remove(&bsym);
                        arm_structs.remove(&bsym);
                        arm_enums.remove(&bsym);
                        let mut bty = None;
                        if let Some(edef) = edef_opt {
                            let ename = table.symbols.resolve(edef.name);
                            if (ename == "Option" || ename == "Result") && bi == 0 {
                                if let Some((pty, _)) = infer_match_payload_info_with(
                                    table,
                                    var_types,
                                    var_structs,
                                    var_enums,
                                    &HashMap::new(),
                                    scrutinee,
                                ) {
                                    if pty != TypeId::UNKNOWN {
                                        bty = Some(pty);
                                    }
                                }
                            }
                            if bty.is_none() {
                                if let Some(vdef) =
                                    edef.variants.iter().find(|v| v.name == arm.variant_name)
                                {
                                    bty = vdef
                                        .payload_types
                                        .get(bi)
                                        .copied()
                                        .filter(|&t| t != TypeId::UNKNOWN);
                                }
                            }
                        } else if bi == 0 {
                            bty = infer_match_payload_info_with(
                                table,
                                var_types,
                                var_structs,
                                var_enums,
                                &HashMap::new(),
                                scrutinee,
                            )
                            .map(|(t, _)| t)
                            .filter(|&t| t != TypeId::UNKNOWN);
                        }
                        if let Some(t) = bty {
                            arm_types.insert(bsym, t);
                            match t.classify() {
                                TypeKind::Struct(si) => {
                                    arm_structs.insert(bsym, si);
                                }
                                TypeKind::Enum(ei) => {
                                    arm_enums.insert(bsym, ei);
                                }
                                _ => {}
                            }
                        }
                    }
                    infer_expr_type_depth(
                        table,
                        &arm_types,
                        &arm_structs,
                        &arm_enums,
                        arm.body,
                        depth + 1,
                    )
                } else {
                    infer_expr_type_depth(
                        table,
                        var_types,
                        var_structs,
                        var_enums,
                        arm.body,
                        depth + 1,
                    )
                }
                .or_else(|| {
                    let body_leaf = match table.pod.expr_node(arm.body).map(|(v, _)| v) {
                        Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                        _ => arm.body,
                    };
                    if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(body_leaf) {
                        if let Some(bi) = (0..(arm.binding_count as usize).min(arm.bindings.len()))
                            .find(|&i| arm.bindings[i] == bsym)
                        {
                            let edef_opt = scrut_ty
                                .and_then(|t| match t.classify() {
                                    TypeKind::Enum(eidx) => table.enums.get(eidx),
                                    _ => None,
                                })
                                .or_else(|| {
                                    if arm.enum_name != SymbolId::NONE {
                                        table.enums.iter().find(|e| e.name == arm.enum_name)
                                    } else {
                                        None
                                    }
                                });
                            if let Some(edef) = edef_opt {
                                let ename = table.symbols.resolve(edef.name);
                                if (ename == "Option" || ename == "Result") && bi == 0 {
                                    if let Some((pty, _)) = infer_match_payload_info_with(
                                        table,
                                        var_types,
                                        var_structs,
                                        var_enums,
                                        &HashMap::new(),
                                        scrutinee,
                                    ) {
                                        if pty != TypeId::UNKNOWN {
                                            return Some(pty);
                                        }
                                    }
                                }
                                if let Some(vdef) =
                                    edef.variants.iter().find(|v| v.name == arm.variant_name)
                                {
                                    return vdef
                                        .payload_types
                                        .get(bi)
                                        .copied()
                                        .filter(|&t| t != TypeId::UNKNOWN);
                                }
                            }
                        }
                    }
                    None
                });
                if let Some(ty) = resolved {
                    let is_dummy_zero = matches!(
                        table.pod.expr_node(arm.body).map(|(v, _)| v),
                        Some(ExprView::IntLit(0))
                    );
                    if ty != TypeId::NEVER && (!is_dummy_zero || ty != TypeId::I32) {
                        return Some(ty);
                    }
                    if fallback.is_none() || fallback == Some(TypeId::NEVER) {
                        fallback = Some(ty);
                    }
                }
            }
            fallback
        }
        _ => None,
    }
}

fn lookup_composite_field_ty(table: &AstTable, bty: TypeId, field: SymbolId) -> Option<TypeId> {
    match bty.classify() {
        TypeKind::Struct(sidx) => table
            .structs
            .get(sidx)?
            .fields
            .iter()
            .find(|f| f.name == field)
            .map(|f| f.ty),
        TypeKind::Union(uidx) => table
            .cold
            .union_def(uidx)?
            .fields
            .iter()
            .find(|f| f.name == field)
            .map(|f| f.ty),
        _ => None,
    }
}

pub(super) fn extract_field_path_shared(
    table: &AstTable,
    expr_id: ExprId,
) -> Option<(SymbolId, Vec<SymbolId>)> {
    let mut chain = Vec::new();
    let mut cur = expr_id;
    for _ in 0..16 {
        let (view, _) = table.pod.expr_node(cur)?;
        match view {
            ExprView::FieldAccess { base, field } => {
                chain.push(field);
                cur = base;
            }
            ExprView::Var(sym) => {
                if chain.is_empty() {
                    return None;
                }
                chain.reverse();
                return Some((sym, chain));
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn extract_field_access_chain(
    table: &AstTable,
    expr_id: ExprId,
) -> Option<(ExprId, Vec<SymbolId>)> {
    let mut fields = Vec::new();
    let mut cur = expr_id;
    for _ in 0..32 {
        let (view, _) = table.pod.expr_node(cur)?;
        match view {
            ExprView::FieldAccess { base, field } => {
                fields.push(field);
                cur = base;
            }
            ExprView::Deref(inner) => {
                cur = inner;
            }
            _ => break,
        }
    }
    if fields.is_empty() {
        return None;
    }
    fields.reverse();
    Some((cur, fields))
}

pub(super) fn struct_field_borrow_from_type(
    table: &AstTable,
    mut cur_ty: TypeId,
    fields: &[SymbolId],
) -> Option<BorrowKind> {
    let mut acc: Option<BorrowKind> = None;
    for &fld in fields {
        let TypeKind::Struct(sidx) = cur_ty.classify() else {
            break;
        };
        let sdef = table.structs.get(sidx)?;
        let fi = sdef.fields.iter().position(|f| f.name == fld)?;
        let fdef = &sdef.fields[fi];
        let fbk = table
            .struct_field_borrows
            .get(sidx)
            .and_then(|v| v.get(fi))
            .copied()
            .flatten()
            .or_else(|| fdef.ty.borrow_kind());
        if fbk == Some(BorrowKind::Shared) {
            return Some(BorrowKind::Shared);
        }
        if let Some(k) = fbk {
            acc = Some(k);
        }
        cur_ty = fdef.ty;
    }
    acc
}

pub(super) fn struct_field_borrow_is_leaf_ref(
    table: &AstTable,
    root_ty: Option<TypeId>,
    fields: &[SymbolId],
) -> bool {
    let Some(mut cur_ty) = root_ty else {
        return false;
    };
    for (i, &fld) in fields.iter().enumerate() {
        let TypeKind::Struct(sidx) = cur_ty.classify() else {
            return false;
        };
        let Some(sdef) = table.structs.get(sidx) else {
            return false;
        };
        let Some(fi) = sdef.fields.iter().position(|f| f.name == fld) else {
            return false;
        };
        let fdef = &sdef.fields[fi];
        if i + 1 == fields.len() {
            return table
                .struct_field_borrows
                .get(sidx)
                .and_then(|v| v.get(fi))
                .copied()
                .flatten()
                .is_some()
                || fdef.ty.borrow_kind().is_some();
        }
        cur_ty = fdef.ty;
    }
    false
}

pub(super) fn step_struct_init_chain(
    table: &AstTable,
    mut cur: ExprId,
    fields: &[SymbolId],
) -> Option<ExprId> {
    for &fld in fields {
        let (ExprView::StructInit {
            struct_name,
            list_start,
            list_len,
        }, _) = table.pod.expr_node(cur)?
        else {
            return None;
        };
        let sdef = table.structs.iter().find(|s| s.name == struct_name)?;
        let fi = sdef.fields.iter().position(|f| f.name == fld)?;
        cur = *table.pod.expr_list(list_start, list_len).get(fi)?;
    }
    Some(cur)
}

pub(super) fn infer_match_payload_info_with(
    table: &AstTable,
    var_types: &HashMap<SymbolId, TypeId>,
    var_structs: &HashMap<SymbolId, usize>,
    var_enums: &HashMap<SymbolId, usize>,
    var_match_payloads: &HashMap<SymbolId, (TypeId, bool)>,
    scrutinee: ExprId,
) -> Option<(TypeId, bool)> {
    let (view, _) = table.pod.expr_node(scrutinee)?;
    match view {
        ExprView::Var(sym) => {
            if let Some(&mp) = var_match_payloads.get(&sym) {
                return Some(mp);
            }
            if let Some(&eidx) = var_enums.get(&sym) {
                if let Some(edef) = table.enums.get(eidx) {
                    for v in &edef.variants {
                        if let Some(&pty) = v.payload_types.first() {
                            if pty != TypeId::UNKNOWN && pty != TypeId::UNIT {
                                return Some((pty, false));
                            }
                        }
                    }
                }
            }
            None
        }
        ExprView::Borrow { target: sym, .. } => {
            if let Some(&(pty, _)) = var_match_payloads.get(&sym) {
                return Some((pty, true));
            }
            if let Some(&eidx) = var_enums.get(&sym) {
                if let Some(edef) = table.enums.get(eidx) {
                    for v in &edef.variants {
                        if let Some(&pty) = v.payload_types.first() {
                            if pty != TypeId::UNKNOWN && pty != TypeId::UNIT {
                                return Some((pty, true));
                            }
                        }
                    }
                }
            }
            None
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } if payload_len >= 1 => {
            let first = table.pod.expr_list(list_start, payload_len as u16)[0];
            infer_expr_type_with(table, var_types, var_structs, var_enums, first)
                .map(|t| (t, false))
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = table.symbols.resolve(callee);
            if cname == "__elem_borrow" && arg_count >= 1 {
                let args = table.pod.expr_list(list_start, arg_count);
                return args
                    .last()
                    .and_then(|&e| {
                        infer_match_payload_info_with(
                            table,
                            var_types,
                            var_structs,
                            var_enums,
                            var_match_payloads,
                            e,
                        )
                    })
                    .map(|(t, _)| (t, true));
            }
            let first = *table.pod.expr_list(list_start, arg_count).first()?;
            if let Some(rty) =
                infer_expr_type_with(table, var_types, var_structs, var_enums, first)
            {
                if cname == "Vec::pop" {
                    if let TypeKind::Vec(elem) = rty.classify() {
                        return Some((elem, false));
                    }
                } else if cname == "HashMap::get" {
                    if let TypeKind::Map(_, vty) = rty.classify() {
                        return Some((vty, true));
                    }
                } else if matches!(cname, "HashMap::remove" | "HashMap::insert") {
                    if let TypeKind::Map(_, vty) = rty.classify() {
                        return Some((vty, false));
                    }
                }
            }
            if let Some(ty) =
                infer_expr_type_with(table, var_types, var_structs, var_enums, scrutinee)
            {
                if let TypeKind::Enum(eidx) = ty.classify() {
                    if let Some(edef) = table.enums.get(eidx) {
                        for v in &edef.variants {
                            if let Some(&pty) = v.payload_types.first() {
                                if pty != TypeId::UNKNOWN && pty != TypeId::UNIT {
                                    return Some((pty, false));
                                }
                            }
                        }
                    }
                }
            }
            None
        }
        ExprView::Match {
            scrutinee: inner, ..
        } => infer_match_payload_info_with(
            table,
            var_types,
            var_structs,
            var_enums,
            var_match_payloads,
            inner,
        ),
        _ => {
            if let Some(ty) =
                infer_expr_type_with(table, var_types, var_structs, var_enums, scrutinee)
            {
                if let TypeKind::Enum(eidx) = ty.classify() {
                    if let Some(edef) = table.enums.get(eidx) {
                        for v in &edef.variants {
                            if let Some(&pty) = v.payload_types.first() {
                                if pty != TypeId::UNKNOWN && pty != TypeId::UNIT {
                                    return Some((pty, false));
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

pub(super) fn parse_atomic_callee(cname: &str) -> Option<(Option<TypeId>, &str)> {
    let mut had_atomic_ns = false;
    let rest = if let Some(r) = cname
        .strip_prefix("core::sync::atomic::")
        .or_else(|| cname.strip_prefix("std::sync::atomic::"))
        .or_else(|| cname.strip_prefix("sync::atomic::"))
        .or_else(|| cname.strip_prefix("atomic::"))
    {
        had_atomic_ns = true;
        r
    } else {
        cname
    };
    for (pfx, ty) in [
        ("AtomicBool::", TypeId::ATOMIC_BOOL),
        ("AtomicI32::", TypeId::ATOMIC_I32),
        ("AtomicU32::", TypeId::ATOMIC_U32),
        ("AtomicI64::", TypeId::ATOMIC_I64),
        ("AtomicU64::", TypeId::ATOMIC_U64),
        ("AtomicIsize::", TypeId::ATOMIC_ISIZE),
        ("AtomicUsize::", TypeId::ATOMIC_USIZE),
        ("AtomicPtr::", TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
    ] {
        if let Some(m) = rest.strip_prefix(pfx) {
            return Some((Some(ty), m));
        }
    }
    if had_atomic_ns {
        if let Some(ty_name) = rest.strip_prefix("new::") {
            let explicit = match ty_name {
                "AtomicBool" => Some(TypeId::ATOMIC_BOOL),
                "AtomicI32" => Some(TypeId::ATOMIC_I32),
                "AtomicU32" => Some(TypeId::ATOMIC_U32),
                "AtomicI64" => Some(TypeId::ATOMIC_I64),
                "AtomicU64" => Some(TypeId::ATOMIC_U64),
                "AtomicIsize" => Some(TypeId::ATOMIC_ISIZE),
                "AtomicUsize" => Some(TypeId::ATOMIC_USIZE),
                "AtomicPtr" => Some(TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
                _ => None,
            };
            if explicit.is_some() {
                return Some((explicit, "new"));
            }
        }
        let implied = match rest {
            "new_bool" => Some(TypeId::ATOMIC_BOOL),
            "new_i32" => Some(TypeId::ATOMIC_I32),
            "new_u32" => Some(TypeId::ATOMIC_U32),
            "new_i64" => Some(TypeId::ATOMIC_I64),
            "new_u64" => Some(TypeId::ATOMIC_U64),
            "new_isize" => Some(TypeId::ATOMIC_ISIZE),
            "new_usize" => Some(TypeId::ATOMIC_USIZE),
            "new_ptr" => Some(TypeId::atomic_ptr_of(TypeId::UNKNOWN)),
            _ => None,
        };
        if implied.is_some()
            || matches!(
                rest,
                "new" | "load" | "store" | "swap" | "fetch_add" | "fetch_sub" | "fetch_and"
                    | "fetch_or" | "fetch_xor" | "compare_exchange" | "compare_exchange_weak"
                    | "fence" | "compiler_fence"
            )
        {
            return Some((implied, rest));
        }
    }
    None
}

#[inline]
pub(super) fn is_atomic_builtin_callee(cname: &str) -> bool {
    parse_atomic_callee(cname).is_some()
}

pub(super) fn find_cas_result_enum_ty(table: &AstTable, inner_ty: TypeId) -> Option<TypeId> {
    let inner_name = describe_type(table, inner_ty).replace('*', "ptr_");
    let specific = format!("__Result_{}_{}", inner_name, inner_name);
    table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == specific)
        .or_else(|| {
            table.enums.iter().position(|e| {
                table.symbols.resolve(e.name).starts_with("__Result_")
                    && e.variants.iter().any(|v| {
                        table.symbols.resolve(v.name) == "Ok"
                            && v.payload_types.first() == Some(&inner_ty)
                    })
                    && e.variants.iter().any(|v| {
                        table.symbols.resolve(v.name) == "Err"
                            && v.payload_types.first() == Some(&inner_ty)
                    })
            })
        })
        .or_else(|| table.enums.iter().position(|e| table.symbols.resolve(e.name) == "Result"))
        .map(|idx| TypeId::enum_type(idx as u32))
}

fn infer_atomic_call_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<TypeId> {
    let (explicit_ty, method) = parse_atomic_callee(cname)?;
    match method {
        "fence" | "compiler_fence" | "store" => Some(TypeId::UNIT),
        "new" | "new_bool" | "new_i32" | "new_u32" | "new_i64" | "new_u64" | "new_isize"
        | "new_usize" | "new_ptr" => {
            if let Some(ty) = explicit_ty {
                if ty == TypeId::atomic_ptr_of(TypeId::UNKNOWN) {
                    if let Some((inner, _)) = args.first().and_then(|&a| infer_arg(a)).and_then(|t| t.strip_one_raw_ptr()) {
                        return Some(TypeId::atomic_ptr_of(inner));
                    }
                }
                return Some(ty);
            }
            match infer_arg(*args.first()?)?.strip_ref() {
                TypeId::BOOL => Some(TypeId::ATOMIC_BOOL),
                TypeId::I32 => Some(TypeId::ATOMIC_I32),
                TypeId::U32 => Some(TypeId::ATOMIC_U32),
                TypeId::I64 => Some(TypeId::ATOMIC_I64),
                TypeId::U64 => Some(TypeId::ATOMIC_U64),
                TypeId::ISIZE => Some(TypeId::ATOMIC_ISIZE),
                TypeId::USIZE => Some(TypeId::ATOMIC_USIZE),
                t if t.is_raw_ptr() => t.strip_one_raw_ptr().map(|(inner, _)| TypeId::atomic_ptr_of(inner)),
                _ => None,
            }
        }
        "load" | "swap" | "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_or" | "fetch_xor" => {
            let rty = args.first().and_then(|&a| infer_arg(a)).map(|t| t.strip_ref()).filter(|t| t.is_atomic()).or(explicit_ty)?;
            rty.atomic_info().map(|(inner, _)| inner)
        }
        "compare_exchange" | "compare_exchange_weak" => {
            let rty = args.first().and_then(|&a| infer_arg(a)).map(|t| t.strip_ref()).filter(|t| t.is_atomic()).or(explicit_ty)?;
            let (inner, _) = rty.atomic_info()?;
            find_cas_result_enum_ty(table, inner)
        }
        _ => None,
    }
}
