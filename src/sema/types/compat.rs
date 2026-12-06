//! Type compatibility, Copy/Drop queries, dynamic bitsets, builtin call type
//! inference, and borrow-query trait abstraction for `rux::sema::types`.
//!
//! Boundary invariant: depends solely on `super::super::{diagnostic, trait_sys}` and `crate::core`
//! (never imports `super::super::borrow`).

use super::super::diagnostic::SemaReport;
use super::super::trait_sys::projection::normalize_type;
use super::super::trait_sys::{strip_trait_path, struct_has_cold_drop_impl, ParamEnv};
use crate::core::cold_meta::{CaptureMode, ClosureFnKind};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

/// Parses a tuple field identifier (`"_0"`, `"_1"`, or `"0"`, `"1"`) into a zero-based element index.
#[inline]
pub(in crate::sema) fn parse_tuple_field_index(field_name: &str) -> Option<usize> {
    let digits = field_name.strip_prefix('_').unwrap_or(field_name);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

/// Read/check bridge implemented by `BorrowChecker` so `sema::types` stays
/// strictly downward-only and acyclic relative to `sema::borrow`.
pub(in crate::sema) trait SemaBorrowEnv {
    fn infer_expr_ty(&self, table: &AstTable, expr_id: ExprId) -> Option<TypeId>;
    fn expr_borrowed_kind(&self, table: &AstTable, expr_id: ExprId) -> Option<BorrowKind>;
    fn lookup_var_ty(&self, sym: SymbolId) -> Option<TypeId>;
    fn is_in_unsafe(&self) -> bool;
    fn is_ref_var(&self, sym: SymbolId) -> bool;
    fn is_var_mutable(&self, sym: SymbolId) -> bool {
        let _ = sym;
        true
    }
    fn ref_kind(&self, sym: SymbolId) -> Option<BorrowKind>;
    fn is_declared_var(&self, sym: SymbolId) -> bool;
    fn env_check_var_read(&mut self, table: &AstTable, sym: SymbolId, span: Span, report: &mut SemaReport);
    fn env_verify_type_has_field(
        &mut self,
        table: &AstTable,
        ty: TypeId,
        field: SymbolId,
        span: Span,
        report: &mut SemaReport,
    );
    fn env_check_var_assign_writable(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        span: Span,
        report: &mut SemaReport,
    );
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(in crate::sema) struct DynBitSet {
    pub(in crate::sema) words: Vec<u64>,
}

impl DynBitSet {
    #[inline]
    pub(in crate::sema) fn new() -> Self {
        Self { words: Vec::new() }
    }

    #[inline]
    pub(in crate::sema) fn insert(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i >= self.words.len() {
            self.words.resize(i + 1, 0);
        }
        self.words[i] |= 1u64 << (bit & 63);
    }

    #[inline]
    pub(in crate::sema) fn remove(&mut self, bit: u32) {
        let i = (bit as usize) >> 6;
        if i < self.words.len() {
            self.words[i] &= !(1u64 << (bit & 63));
        }
    }

    #[inline]
    pub(in crate::sema) fn contains(&self, bit: u32) -> bool {
        let i = (bit as usize) >> 6;
        i < self.words.len() && (self.words[i] & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    pub(in crate::sema) fn first_intersecting_bit(&self, other: &Self) -> Option<u32> {
        let n = self.words.len().min(other.words.len());
        for w in 0..n {
            let common = self.words[w] & other.words[w];
            if common != 0 {
                return Some((w as u32) * 64 + common.trailing_zeros());
            }
        }
        None
    }

    pub(in crate::sema) fn union_with(&mut self, other: &Self) {
        if other.words.len() > self.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    pub(in crate::sema) fn has_any_outside(&self, baseline: &Self) -> bool {
        for (idx, &w) in self.words.iter().enumerate() {
            let base_w = baseline.words.get(idx).copied().unwrap_or(0);
            if (w & !base_w) != 0 {
                return true;
            }
        }
        false
    }
}

#[inline]
pub(super) fn infer_concrete_ty(
    table: &AstTable,
    env: &dyn SemaBorrowEnv,
    expr_id: ExprId,
) -> Option<TypeId> {
    if expr_id == ExprId::NONE {
        return None;
    }
    let ty = env.infer_expr_ty(table, expr_id)?;
    if matches!(ty, TypeId::UNKNOWN | TypeId::GENERIC_T) {
        None
    } else {
        Some(ty)
    }
}

pub(in crate::sema) fn describe_type(table: &AstTable, ty: TypeId) -> String {
    if let Some(ap) = table.cold.find_assoc_proj_by_type(ty) {
        if let Some(resolved) = ap.resolved_ty {
            return describe_type(table, resolved);
        }
        let base = describe_type(table, ap.self_ty);
        let assoc = table.symbols.resolve(ap.assoc_name);
        return if let Some(tr) = ap.trait_name {
            format!("<{} as {}>::{}", base, table.symbols.resolve(tr), assoc)
        } else {
            format!("{}::{}", base, assoc)
        };
    }
    if let Some(it) = table.cold.find_impl_trait_by_type(ty) {
        if let Some(resolved) = it.resolved_ty {
            return describe_type(table, resolved);
        }
    }
    if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        let elems: Vec<String> = tmeta
            .elem_types
            .iter()
            .map(|&e| describe_type(table, e))
            .collect();
        return format!("({})", elems.join(", "));
    }
    if let Some(sig_idx) = ty.fn_ptr_idx() {
        if let Some(sig) = table.cold.fn_ptr_sig(sig_idx) {
            let mut params: Vec<String> = sig
                .param_types
                .iter()
                .map(|&p| describe_type(table, p))
                .collect();
            let (abi, is_var) = table.cold.fn_ptr_abi(sig_idx);
            if is_var {
                params.push("...".to_string());
            }
            let unsafe_pfx = if sig.is_unsafe { "unsafe " } else { "" };
            let abi_pfx = if abi.is_c_abi() {
                format!("extern \"{}\" ", abi.as_str())
            } else {
                String::new()
            };
            return if sig.return_ty == TypeId::UNIT {
                format!("{}{}fn({})", unsafe_pfx, abi_pfx, params.join(", "))
            } else {
                format!(
                    "{}{}fn({}) -> {}",
                    unsafe_pfx,
                    abi_pfx,
                    params.join(", "),
                    describe_type(table, sig.return_ty)
                )
            };
        }
    }
    if let Some(cidx) = ty.closure_idx() {
        return format!("[closure@{}]", cidx);
    }
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return format!("Pin<{}>", describe_type(table, pin_inner));
    }
    if let Some(m_idx) = ty.future_sm_idx() {
        if let Some(meta) = table.cold.pools().async_machines.get(m_idx as usize) {
            return format!("impl Future<Output = {}>", describe_type(table, meta.output_ty));
        }
        return format!("[async_future@{}]", m_idx);
    }
    if let Some(didx) = ty.dyn_trait_idx() {
        if let Some(spec) = table.cold.pools().dyn_traits.get(didx as usize) {
            return super::super::trait_sys::format_dyn_trait_spec(table, spec);
        }
    }
    if ty.is_explicit_ref() {
        let pfx = match ty.borrow_kind() {
            Some(BorrowKind::Mutable) => "&mut ",
            _ => "&",
        };
        return format!("{}{}", pfx, describe_type(table, ty.strip_one_ref()));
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
pub(in crate::sema) fn struct_has_drop_impl(table: &AstTable, struct_idx: usize) -> bool {
    if table.struct_has_drop.get(struct_idx).copied().unwrap_or(false) {
        return true;
    }
    if let Some(sdef) = table.structs.get(struct_idx) {
        if table.trait_impls.iter().any(|imp| {
            imp.struct_name == sdef.name
                && strip_trait_path(table.symbols.resolve(imp.trait_name)) == "Drop"
        }) {
            return true;
        }
        return struct_has_cold_drop_impl(table, struct_idx);
    }
    false
}

/// Returns `true` when struct `struct_idx` must be treated as non-Copy (explicitly non-Copy or `has_drop`).
pub(in crate::sema) fn is_struct_non_copy(table: &AstTable, struct_idx: usize) -> bool {
    if struct_has_drop_impl(table, struct_idx) {
        return true;
    }
    if let Some(sdef) = table.structs.get(struct_idx) {
        return !sdef.is_copy;
    }
    false
}

/// Returns `true` when `ty` exhibits Copy semantics (scalars, Copy structs, and enums with Copy payloads).
pub(in crate::sema) fn is_type_copy(table: &AstTable, ty: TypeId) -> bool {
    is_type_copy_depth(table, ty, 0)
}

fn is_type_copy_depth(table: &AstTable, ty: TypeId, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    if ty.is_assoc_proj() {
        let norm = normalize_type(table, &ParamEnv::empty(), ty);
        if norm != ty {
            return is_type_copy_depth(table, norm, depth + 1);
        }
        return false;
    }
    if ty.is_impl_trait() {
        if let Some(resolved) = table
            .cold
            .find_impl_trait_by_type(ty)
            .and_then(|m| m.resolved_ty)
        {
            if resolved != ty {
                return is_type_copy_depth(table, resolved, depth + 1);
            }
        }
        return false;
    }
    if ty.is_self_type() || ty.is_dyn_trait() || ty.is_future_sm() {
        return false;
    }
    if let Some(pin_inner) = ty.pin_inner_ty() {
        return is_type_copy_depth(table, pin_inner, depth + 1);
    }
    if ty.is_fn_ptr() {
        return true;
    }
    if let Some(tmeta) = ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        return tmeta
            .elem_types
            .iter()
            .all(|&e| is_type_copy_depth(table, e, depth + 1));
    }
    if let Some(cmeta) = ty.closure_idx().and_then(|i| table.cold.closure_meta(i)) {
        if !cmeta.is_copy || cmeta.fn_kind != ClosureFnKind::Fn {
            return false;
        }
        return cmeta.captures.iter().all(|c| {
            c.mode == CaptureMode::ByRef
                || (c.mode == CaptureMode::ByMove && is_type_copy_depth(table, c.ty, depth + 1))
        });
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

pub(in crate::sema) fn lookup_var_type_maps(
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

pub(super) fn lookup_composite_field_ty(
    table: &AstTable,
    bty: TypeId,
    field: SymbolId,
) -> Option<TypeId> {
    let base = bty.strip_ref();
    if let Some(pin_inner) = base.pin_inner_ty() {
        if table.symbols.resolve(field) == "pointer" {
            return Some(pin_inner);
        }
        return lookup_composite_field_ty(table, pin_inner, field);
    }
    if let Some(m_idx) = base.future_sm_idx() {
        if let Some(sidx) = table
            .cold
            .pools()
            .async_machines
            .get(m_idx as usize)
            .and_then(|m| m.state_struct_idx)
        {
            return table
                .structs
                .get(sidx)?
                .fields
                .iter()
                .find(|f| f.name == field)
                .map(|f| f.ty);
        }
    }
    if let Some(tmeta) = base.strip_ref().tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
        if let Some(idx) = parse_tuple_field_index(table.symbols.resolve(field)) {
            if let Some(&elem_ty) = tmeta.elem_types.get(idx) {
                return Some(elem_ty);
            }
        }
    }
    if let Some(cmeta) = base.closure_idx().and_then(|i| table.cold.closure_meta(i)) {
        if let Some(sidx) = cmeta.env_struct_idx {
            return table
                .structs
                .get(sidx)?
                .fields
                .iter()
                .find(|f| f.name == field)
                .map(|f| f.ty);
        }
        return cmeta
            .captures
            .iter()
            .find(|c| c.name == field)
            .map(|c| c.ty);
    }
    if base == TypeId::STRING {
        if let Some(sdef) = table.structs.iter().find(|sd| {
            matches!(
                table.symbols.resolve(sd.name),
                "std::string::String" | "alloc::string::String"
            )
        }) {
            return sdef.fields.iter().find(|f| f.name == field).map(|f| f.ty);
        }
    }
    match base.classify() {
        TypeKind::Struct(sidx) => {
            let sdef = table.structs.get(sidx)?;
            if let Some(f) = sdef.fields.iter().find(|f| f.name == field) {
                return Some(f.ty);
            }
            let sname = table.symbols.resolve(sdef.name);
            let inner_name = sname
                .strip_prefix("RwLockWriteGuard__")
                .or_else(|| sname.strip_prefix("RwLockReadGuard__"))
                .or_else(|| sname.strip_prefix("MutexGuard__"))
                .map(|s| s.trim_end_matches('_'));
            inner_name.and_then(|iname| {
                table
                    .structs
                    .iter()
                    .find(|sd| {
                        let sn = table.symbols.resolve(sd.name);
                        sn == iname || sn.ends_with(&format!("::{}", iname))
                    })
                    .and_then(|sd| sd.fields.iter().find(|f| f.name == field))
                    .map(|f| f.ty)
            })
        }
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

pub(in crate::sema) fn extract_field_path_shared(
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

pub(in crate::sema) fn extract_field_access_chain(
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

pub(in crate::sema) fn struct_field_borrow_from_type(
    table: &AstTable,
    mut cur_ty: TypeId,
    fields: &[SymbolId],
) -> Option<BorrowKind> {
    let mut acc: Option<BorrowKind> = None;
    for &fld in fields {
        if let Some(tmeta) = cur_ty.tuple_idx().and_then(|i| table.cold.tuple_meta(i)) {
            let idx = parse_tuple_field_index(table.symbols.resolve(fld))?;
            let &elem_ty = tmeta.elem_types.get(idx)?;
            if let Some(bk) = elem_ty.borrow_kind() {
                if bk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                acc = Some(bk);
            }
            cur_ty = elem_ty;
            continue;
        }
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

pub(in crate::sema) fn struct_field_borrow_is_leaf_ref(
    table: &AstTable,
    root_ty: Option<TypeId>,
    fields: &[SymbolId],
) -> bool {
    let Some(mut cur_ty) = root_ty else {
        return false;
    };
    for (i, &fld) in fields.iter().enumerate() {
        if let Some(tmeta) = cur_ty.tuple_idx().and_then(|idx| table.cold.tuple_meta(idx)) {
            let Some(eidx) = parse_tuple_field_index(table.symbols.resolve(fld)) else {
                return false;
            };
            let Some(&elem_ty) = tmeta.elem_types.get(eidx) else {
                return false;
            };
            if i + 1 == fields.len() {
                return elem_ty.borrow_kind().is_some();
            }
            cur_ty = elem_ty;
            continue;
        }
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

pub(in crate::sema) fn step_struct_init_chain(
    table: &AstTable,
    mut cur: ExprId,
    fields: &[SymbolId],
) -> Option<ExprId> {
    for &fld in fields {
        match table.pod.expr_node(cur)?.0 {
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let sdef = table.structs.iter().find(|s| s.name == struct_name)?;
                let fi = sdef.fields.iter().position(|f| f.name == fld)?;
                cur = *table.pod.expr_list(list_start, list_len).get(fi)?;
            }
            ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                let fi = parse_tuple_field_index(table.symbols.resolve(fld))?;
                cur = *table.pod.expr_list(list_start, list_len).get(fi)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

fn find_option_enum_for(table: &AstTable, payload_ty: TypeId) -> Option<TypeId> {
    if payload_ty != TypeId::I32 && payload_ty != TypeId::UNKNOWN {
        if let Some(idx) = table.enums.iter().position(|e| {
            table.symbols.resolve(e.name).starts_with("__Option_")
                && e.variants.iter().any(|v| {
                    v.discriminant == 1 && v.payload_types.first() == Some(&payload_ty)
                })
        }) {
            return Some(TypeId::enum_type(idx as u32));
        }
    }
    table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == "Option")
        .map(|i| TypeId::enum_type(i as u32))
}

pub(super) fn infer_builtin_call_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<Option<TypeId>> {
    let res = match cname {
        "Vec::new" | "Vec::with_capacity" => Some(TypeId::VEC_I32),
        "HashMap::new" | "HashMap::with_capacity" => Some(TypeId::map_of(TypeId::I32, TypeId::I32)),
        "String::new" | "String::from" | "to_string" | "__rux_cli_arg" => Some(TypeId::STRING),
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
        "ptr::is_null" | "core::ptr::is_null" | "std::ptr::is_null" => Some(TypeId::BOOL),
        "ptr::write" | "core::ptr::write" | "std::ptr::write" => Some(TypeId::UNIT),
        "ptr::read" | "core::ptr::read" | "std::ptr::read" => {
            let pty = args.first().and_then(|&a| infer_arg(a));
            pty.and_then(|t| t.strip_one_raw_ptr().map(|(inner, _)| inner))
        }
        "ptr::add"
        | "ptr::sub"
        | "ptr::offset"
        | "ptr::byte_add"
        | "ptr::byte_sub"
        | "core::ptr::add"
        | "core::ptr::sub"
        | "core::ptr::offset"
        | "core::ptr::byte_add"
        | "core::ptr::byte_sub"
        | "std::ptr::add"
        | "std::ptr::sub"
        | "std::ptr::offset"
        | "std::ptr::byte_add"
        | "std::ptr::byte_sub" => args.first().and_then(|&a| infer_arg(a)),
        "intrinsic::copy_nonoverlapping" | "intrinsic::copy" | "intrinsic::write_bytes" => {
            Some(TypeId::UNIT)
        }
        "intrinsic::abort" => Some(TypeId::NEVER),
        "intrinsic::needs_drop" | "intrinsic::likely" | "intrinsic::unlikely" => Some(TypeId::BOOL),
        "intrinsic::ctlz" | "intrinsic::cttz" | "intrinsic::ctpop" => Some(TypeId::U32),
        "intrinsic::bswap" | "intrinsic::rol" | "intrinsic::ror" | "intrinsic::black_box" => {
            args.first().and_then(|&a| infer_arg(a))
        }
        "size_of"
        | "mem::size_of"
        | "core::mem::size_of"
        | "std::mem::size_of"
        | "align_of"
        | "mem::align_of"
        | "core::mem::align_of"
        | "std::mem::align_of" => Some(TypeId::USIZE),
        "__rux_str_trim" => {
            if args
                .first()
                .and_then(|&a| infer_arg(a))
                .map(|t| t.strip_ref())
                == Some(TypeId::STRING)
            {
                Some(TypeId::STRING)
            } else {
                Some(TypeId::BYTES)
            }
        }
        "__rux_str_starts_with" | "__rux_str_ends_with" => Some(TypeId::BOOL),
        "char::from_u32" | "core::char::from_u32" | "std::char::from_u32" => {
            find_option_enum_for(table, TypeId::I32)
        }
        "u8::from_str_radix"
        | "u16::from_str_radix"
        | "u32::from_str_radix"
        | "u64::from_str_radix"
        | "usize::from_str_radix"
        | "i8::from_str_radix"
        | "i16::from_str_radix"
        | "i32::from_str_radix"
        | "i64::from_str_radix"
        | "isize::from_str_radix" => table
            .enums
            .iter()
            .position(|e| table.symbols.resolve(e.name) == "Result")
            .map(|i| TypeId::enum_type(i as u32)),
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
        "str::to_string" | "ImplTrait::into" => Some(TypeId::STRING),
        "Self::min" | "Self::max" => args.first().and_then(|&a| infer_arg(a)),
        "__rux_range" | "__rux_range_inclusive" => Some(TypeId::I32),
        "Range::contains" => Some(TypeId::BOOL),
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
        "Vec::len"
        | "String::len"
        | "HashMap::len"
        | "String::byte_at"
        | "__rux_cli_argc"
        | "__rux_hashmap_cap"
        | "__rux_hashmap_slot_occupied" => Some(TypeId::I32),
        "__rux_ptr_eq" | "__rux_f64_is_finite" | "__rux_str_is_char_boundary" => Some(TypeId::BOOL),
        "__rux_f64_fract" => Some(TypeId::F64),
        "__rux_str_repeat_char" | "__rux_f64_to_string" | "__rux_int_to_string" => Some(TypeId::STRING),
        "__elem_borrow" => args.last().and_then(|&e| infer_arg(e)),
        "Vec::pop" => {
            let elem = args
                .first()
                .and_then(|&recv| infer_arg(recv))
                .and_then(|rty| match rty.classify() {
                    TypeKind::Vec(e) => Some(e),
                    _ => None,
                })
                .unwrap_or(TypeId::UNKNOWN);
            find_option_enum_for(table, elem)
        }
        "HashMap::remove" | "HashMap::insert" => {
            let val_ty = args
                .first()
                .and_then(|&recv| infer_arg(recv))
                .and_then(|rty| match rty.classify() {
                    TypeKind::Map(_, v) => Some(v),
                    _ => None,
                })
                .unwrap_or(TypeId::UNKNOWN);
            find_option_enum_for(table, val_ty)
        }
        "HashMap::get" => {
            let val_ty = args
                .first()
                .and_then(|&recv| infer_arg(recv))
                .and_then(|rty| match rty.classify() {
                    TypeKind::Map(_, v) if is_type_copy(table, v) => Some(v),
                    _ => None,
                })
                .unwrap_or(TypeId::UNKNOWN);
            find_option_enum_for(table, val_ty)
        }
        "HashMap::index" | "__rux_hashmap_slot_val" => {
            let rty = args.first().and_then(|&recv| infer_arg(recv));
            rty.and_then(|t| match t.classify() {
                TypeKind::Map(_, vty) => Some(vty),
                _ => None,
            })
        }
        "__rux_hashmap_slot_key" => {
            let rty = args.first().and_then(|&recv| infer_arg(recv));
            rty.and_then(|t| match t.classify() {
                TypeKind::Map(kty, _) => Some(kty),
                _ => None,
            })
        }
        _ => {
            if let Some((prefix, method)) = cname.split_once("::") {
                if matches!(prefix, "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize") {
                    if matches!(method, "is_multiple_of" | "is_power_of_two") {
                        return Some(Some(TypeId::BOOL));
                    }
                    if matches!(method, "min" | "max" | "clamp" | "saturating_add" | "saturating_sub" | "saturating_mul" | "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "rotate_left" | "rotate_right" | "next_power_of_two") {
                        return Some(args.first().and_then(|&a| infer_arg(a)));
                    }
                }
                if prefix.starts_with("__Option_") || prefix.starts_with("__Result_") {
                    let vname = if prefix.starts_with("__Option_") { "Some" } else { "Ok" };
                    if matches!(method, "unwrap" | "expect" | "unwrap_or" | "unwrap_or_else") {
                        return Some(table.enums.iter().find(|e| table.symbols.resolve(e.name) == prefix)
                            .and_then(|ed| ed.variants.iter().find(|v| table.symbols.resolve(v.name) == vname))
                            .and_then(|v| v.payload_types.first().copied()));
                    }
                    if matches!(method, "is_some" | "is_none" | "is_ok" | "is_err") {
                        return Some(Some(TypeId::BOOL));
                    }
                }
                if let Some(inner) = prefix.strip_prefix("OnceLock__").map(|s| s.trim_end_matches('_')) {
                    if method == "get_or_init" {
                        if let Some(sidx) = table.structs.iter().position(|s| {
                            let sn = table.symbols.resolve(s.name);
                            sn == inner || sn.ends_with(&format!("::{}", inner))
                        }) {
                            return Some(Some(TypeId::struct_type(sidx as u32)));
                        }
                    }
                }
            }
            if let Some(async_res) = infer_async_builtin_call_ty(table, cname, args, infer_arg) {
                return Some(async_res);
            }
            return None;
        }
    };
    Some(res)
}

#[inline]
pub(super) fn strip_async_path(cname: &str) -> &str {
    cname
        .strip_prefix("core::pin::")
        .or_else(|| cname.strip_prefix("std::pin::"))
        .or_else(|| cname.strip_prefix("core::future::"))
        .or_else(|| cname.strip_prefix("std::future::"))
        .or_else(|| cname.strip_prefix("core::task::"))
        .or_else(|| cname.strip_prefix("std::task::"))
        .unwrap_or(cname)
}

/// Returns `true` when `cname` is a compiler-recognized `Pin`, `Future`, `Waker`, `Context`,
/// or `block_on` built-in helper.
#[inline]
pub(in crate::sema) fn is_async_builtin_callee(cname: &str) -> bool {
    matches!(
        strip_async_path(cname),
        "Pin::new"
            | "Pin::new_unchecked"
            | "Pin::as_ref"
            | "Pin::as_mut"
            | "Pin::get_ref"
            | "Pin::get_mut"
            | "Pin::get_unchecked_mut"
            | "Pin::into_inner"
            | "Pin::into_inner_unchecked"
            | "Future::poll"
            | "Context::from_waker"
            | "Context::waker"
            | "Waker::noop"
            | "Waker::from_raw"
            | "Waker::wake"
            | "Waker::wake_by_ref"
            | "Waker::clone"
            | "RawWaker::new"
            | "RawWakerVTable::new"
            | "block_on"
    )
}

/// Returns `true` when `cname` is a single-arg `Pin` wrapper that preserves its operand's NLL loan.
#[inline]
pub(in crate::sema) fn is_pin_loan_wrapper_callee(cname: &str) -> bool {
    matches!(
        strip_async_path(cname),
        "Pin::new" | "Pin::new_unchecked" | "Pin::as_mut" | "Pin::as_ref"
    )
}

fn effective_arg_ptr_ty(
    table: &AstTable,
    arg_eid: ExprId,
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<TypeId> {
    let base = infer_arg(arg_eid)?;
    if base.is_pin() || base.is_explicit_ref() || base.is_raw_ptr() {
        return Some(base);
    }
    match table.pod.expr_node(arg_eid).map(|(v, _)| v) {
        Some(ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. }) => {
            Some(TypeId::ref_of_elem(base, kind))
        }
        _ => Some(base),
    }
}

fn infer_async_builtin_call_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<Option<TypeId>> {
    let short = strip_async_path(cname);
    let res = match short {
        "Pin::new" | "Pin::new_unchecked" => args
            .first()
            .and_then(|&a| effective_arg_ptr_ty(table, a, infer_arg))
            .map(TypeId::pin_ty),
        "Pin::as_mut" => args
            .first()
            .and_then(|&a| infer_arg(a))
            .and_then(|t| t.strip_ref().pin_inner_ty())
            .map(|p| TypeId::pin_ty(TypeId::ref_of_elem(p.strip_one_ref(), BorrowKind::Mutable))),
        "Pin::as_ref" => args
            .first()
            .and_then(|&a| infer_arg(a))
            .and_then(|t| t.strip_ref().pin_inner_ty())
            .map(|p| TypeId::pin_ty(TypeId::ref_of_elem(p.strip_one_ref(), BorrowKind::Shared))),
        "Pin::get_mut" | "Pin::get_unchecked_mut" => args
            .first()
            .and_then(|&a| infer_arg(a))
            .and_then(|t| t.strip_ref().pin_inner_ty())
            .map(|p| TypeId::ref_of_elem(p.strip_one_ref(), BorrowKind::Mutable)),
        "Pin::get_ref" => args
            .first()
            .and_then(|&a| infer_arg(a))
            .and_then(|t| t.strip_ref().pin_inner_ty())
            .map(|p| TypeId::ref_of_elem(p.strip_one_ref(), BorrowKind::Shared)),
        "Pin::into_inner" | "Pin::into_inner_unchecked" => args
            .first()
            .and_then(|&a| infer_arg(a))
            .and_then(|t| t.strip_ref().pin_inner_ty()),
        "Waker::noop" => Some(TypeId::WAKER),
        "Waker::wake" | "Waker::wake_by_ref" => Some(TypeId::UNIT),
        "Waker::clone" | "Context::waker" => Some(TypeId::WAKER),
        "block_on" => args
            .first()
            .and_then(|&a| infer_arg(a))
            .and_then(|fty| super::super::trait_sys::resolve_future_output_ty(table, fty)),
        "Future::poll" => {
            let fut_out = args
                .first()
                .and_then(|&a| infer_arg(a))
                .map(|t| t.strip_ref().pin_inner_ty().unwrap_or(t).strip_ref())
                .and_then(|ft| super::super::trait_sys::resolve_future_output_ty(table, ft));
            if let Some(out_ty) = fut_out {
                table
                    .enums
                    .iter()
                    .position(|e| {
                        let en = table.symbols.resolve(e.name);
                        (en == "Poll" || en.starts_with("__Poll_"))
                            && e.variants.iter().any(|v| v.payload_types.first() == Some(&out_ty))
                    })
                    .or_else(|| {
                        table
                            .enums
                            .iter()
                            .position(|e| table.symbols.resolve(e.name) == "Poll")
                    })
                    .map(|i| TypeId::enum_type(i as u32))
            } else {
                table
                    .enums
                    .iter()
                    .position(|e| table.symbols.resolve(e.name) == "Poll")
                    .map(|i| TypeId::enum_type(i as u32))
            }
        }
        _ => return None,
    };
    Some(res)
}
