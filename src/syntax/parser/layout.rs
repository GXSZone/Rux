//! Byte-exact composite layout helpers (`#[repr(...)]`, `struct`, `union`, `enum`)
//! backed by `crate::core::layout::LayoutEngine`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, and `state`.

use crate::core::cold_meta::{ColdReprTarget};
use crate::core::cold_meta::{FnPtrSig, TupleMeta, UnionDef};
use crate::core::layout::{
    resolve_type_size_align, ComputedLayout, FieldLayoutInput, LayoutEngine, LayoutOptions,
    ReprKind, ReprSpec,
};
use crate::core::pod_ast::{EnumDef, EnumVariantDef, ExprView, StructDef, StructFieldDef};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::Token;
use crate::syntax::state::{ParseError, PodParser};
use crate::syntax::sugar::ensure_builtin_enum;

pub(in crate::syntax) struct ParsedStructField {
    pub(in crate::syntax) tok: Token,
    pub(in crate::syntax) name: SymbolId,
    pub(in crate::syntax) ty: TypeId,
    pub(in crate::syntax) borrow: Option<BorrowKind>,
    pub(in crate::syntax) raw_ty: TypeId,
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn resolve_composite_layout(&self, ty: TypeId) -> Option<(u32, u32)> {
        if let Some(tidx) = ty.tuple_idx() {
            return self
                .table
                .cold
                .tuple_meta(tidx)
                .map(|m| (m.size_bytes, m.align_bytes.max(1)));
        }
        if let Some(cidx) = ty.closure_idx() {
            return self
                .table
                .cold
                .closure_meta(cidx)
                .and_then(|c| c.env_struct_idx)
                .and_then(|sidx| self.table.structs.get(sidx))
                .map(|s| (s.size_bytes, s.align_bytes.max(1)));
        }
        if let Some(midx) = ty.future_sm_idx() {
            return self
                .table
                .cold
                .async_machine_meta(midx)
                .and_then(|m| m.state_struct_idx)
                .and_then(|sidx| self.table.structs.get(sidx))
                .map(|s| (s.size_bytes, s.align_bytes.max(1)));
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| (s.size_bytes, s.align_bytes.max(1))),
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|u| (u.size_bytes, u.align_bytes.max(1))),
            TypeKind::Enum(eidx) => {
                let ed = self.table.enums.get(eidx)?;
                let repr = self.table.cold.repr(ColdReprTarget::Enum(eidx));
                if repr == ReprSpec::of(ReprKind::Rust) {
                    return Some((ed.total_slots * 4, 4));
                }
                let variant_inputs: Vec<Vec<FieldLayoutInput>> = ed
                    .variants
                    .iter()
                    .map(|v| {
                        v.payload_types
                            .iter()
                            .map(|&pty| {
                                let (sz, al) = self.resolve_field_size_align(pty, None);
                                FieldLayoutInput::new(pty, sz, al)
                            })
                            .collect()
                    })
                    .collect();
                let refs: Vec<&[FieldLayoutInput]> =
                    variant_inputs.iter().map(|v| v.as_slice()).collect();
                LayoutEngine::compute_enum_layout(repr, &refs)
                    .ok()
                    .map(|l| (l.size_bytes, l.align_bytes.max(1)))
            }
            _ => None,
        }
    }

    pub(in crate::syntax) fn resolve_field_size_align(
        &self,
        ty: TypeId,
        borrow: Option<BorrowKind>,
    ) -> (u32, u32) {
        if borrow.is_some() {
            return if matches!(ty.strip_ref(), TypeId::STR | TypeId::BYTES)
                || ty.strip_ref().is_dyn_trait()
            {
                (16, 8)
            } else {
                (8, 8)
            };
        }
        if let Some((_, width)) = ty.atomic_info() {
            return (width as u32, width as u32);
        }
        if ty == TypeId::ORDERING {
            return (1, 1);
        }
        resolve_type_size_align(ty, &|t| self.resolve_composite_layout(t))
            .unwrap_or_else(|| (self.type_slots(ty) * 4, 4))
    }

    fn contains_sub_word_type(&self, ty: TypeId, depth: usize) -> bool {
        if depth > 16 || ty.is_explicit_ref() {
            return false;
        }
        if let Some(tidx) = ty.tuple_idx() {
            return self.table.cold.tuple_meta(tidx).is_some_and(|m| {
                m.elem_types
                    .iter()
                    .any(|&et| self.contains_sub_word_type(et, depth + 1))
            });
        }
        if matches!(
            ty,
            TypeId::U8 | TypeId::I8 | TypeId::U16 | TypeId::I16 | TypeId::BOOL | TypeId::ATOMIC_BOOL
        ) {
            return true;
        }
        match ty.classify() {
            TypeKind::Array(elem, _) => self.contains_sub_word_type(elem, depth + 1),
            TypeKind::Struct(sidx) => {
                self.table.cold.repr(ColdReprTarget::Struct(sidx)) != ReprSpec::of(ReprKind::Rust)
                    || self.table.structs.get(sidx).is_some_and(|s| {
                        s.size_bytes % 4 != 0
                            || s.fields
                                .iter()
                                .any(|f| self.contains_sub_word_type(f.ty, depth + 1))
                    })
            }
            TypeKind::Union(_) => true,
            TypeKind::Enum(eidx) => {
                self.table.cold.repr(ColdReprTarget::Enum(eidx)) != ReprSpec::of(ReprKind::Rust)
            }
            _ => false,
        }
    }

    pub(in crate::syntax) fn finalize_struct_def(
        &mut self,
        sidx: usize,
        name: SymbolId,
        name_span: Span,
        full_span: Span,
        is_copy: bool,
        repr: ReprSpec,
        parsed_fields: &[ParsedStructField],
        field_borrows: Vec<Option<BorrowKind>>,
    ) {
        let use_exact = repr != ReprSpec::of(ReprKind::Rust)
            || parsed_fields.iter().any(|f| {
                f.borrow.is_none()
                    && (self.contains_sub_word_type(f.ty, 0)
                        || self.contains_sub_word_type(f.raw_ty, 0))
            });
        let (fields, size_bytes, align_bytes, total_slots) = if use_exact {
            let inputs: Vec<FieldLayoutInput> = parsed_fields
                .iter()
                .map(|f| {
                    let (sz, al) = self.resolve_field_size_align(f.ty, f.borrow);
                    FieldLayoutInput::new(f.ty, sz, al)
                })
                .collect();
            let preserve_order = self
                .table
                .symbols
                .resolve(name)
                .starts_with("__AsyncState_");
            let layout = match LayoutEngine::compute_struct_layout(
                repr,
                &inputs,
                LayoutOptions {
                    preserve_decl_order: preserve_order,
                },
            ) {
                Ok(l) => l,
                Err(msg) => {
                    self.errors.push(ParseError {
                        message: msg,
                        span: full_span,
                    });
                    LayoutEngine::compute_struct_layout(
                        ReprSpec::of(ReprKind::C),
                        &inputs,
                        LayoutOptions {
                            preserve_decl_order: true,
                        },
                    )
                    .unwrap_or(ComputedLayout {
                        size_bytes: 0,
                        align_bytes: 1,
                        total_slots: 0,
                        field_offsets: vec![0; inputs.len()],
                        field_slots: vec![0; inputs.len()],
                        is_zst: true,
                    })
                }
            };
            let fields = parsed_fields
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let off = layout.field_offsets.get(i).copied().unwrap_or(0);
                    StructFieldDef {
                        name: f.name,
                        ty: f.ty,
                        offset_bytes: off,
                        slot_index: off / 4,
                        span: f.tok.span,
                    }
                })
                .collect();
            (
                fields,
                layout.size_bytes,
                layout.align_bytes,
                layout.total_slots,
            )
        } else if parsed_fields.is_empty() {
            (Vec::new(), 4, 4, 1)
        } else {
            let inputs: Vec<FieldLayoutInput> = parsed_fields
                .iter()
                .map(|f| self.struct_field_layout_input(f.ty, f.borrow.or_else(|| f.ty.borrow_kind())))
                .collect();
            let layout = LayoutEngine::compute_struct_layout(
                ReprSpec::of(ReprKind::Rust),
                &inputs,
                LayoutOptions {
                    preserve_decl_order: true,
                },
            )
            .unwrap();
            let fields = parsed_fields
                .iter()
                .enumerate()
                .map(|(i, f)| StructFieldDef {
                    name: f.name,
                    ty: f.ty,
                    offset_bytes: layout.field_offsets[i],
                    slot_index: layout.field_slots[i],
                    span: f.tok.span,
                })
                .collect();
            (
                fields,
                layout.size_bytes.max(4),
                4,
                layout.total_slots.max(1),
            )
        };
        let eff_is_copy =
            is_copy && !field_borrows.iter().any(|b| *b == Some(BorrowKind::Mutable));
        let def = StructDef {
            name,
            name_span,
            fields,
            size_bytes,
            align_bytes,
            total_slots,
            is_copy: eff_is_copy,
            span: full_span,
        };
        if sidx < self.table.structs.len() {
            self.table.structs[sidx] = def;
        } else {
            self.table.structs.push(def);
        }
        if repr != ReprSpec::of(ReprKind::Rust) {
            self.table.cold.set_repr(ColdReprTarget::Struct(sidx), repr);
        }
        if field_borrows.iter().any(|b| b.is_some()) {
            self.table.set_struct_field_borrows(sidx, field_borrows);
        }
    }

    pub(in crate::syntax) fn finalize_union_def(
        &mut self,
        raw_name: String,
        name: SymbolId,
        name_span: Span,
        full_span: Span,
        repr: ReprSpec,
        fields: Vec<StructFieldDef>,
        inputs: &[FieldLayoutInput],
    ) {
        let layout = LayoutEngine::compute_union_layout(repr, inputs).unwrap_or_else(|msg| {
            self.errors.push(ParseError {
                message: msg,
                span: full_span,
            });
            ComputedLayout {
                size_bytes: 0,
                align_bytes: 1,
                total_slots: 0,
                field_offsets: vec![0; fields.len()],
                field_slots: vec![0; fields.len()],
                is_zst: true,
            }
        });
        let uidx = self.table.cold.push_union(UnionDef {
            name,
            name_span,
            fields,
            size_bytes: layout.size_bytes,
            align_bytes: layout.align_bytes,
            total_slots: layout.total_slots,
            repr,
            span: full_span,
        });
        if !self.mod_stack.is_empty() {
            self.mod_local_unions.insert(raw_name, uidx);
        }
    }

    pub(in crate::syntax) fn compute_enum_total_slots(
        &self,
        repr: ReprSpec,
        variants: &[crate::core::pod_ast::EnumVariantDef],
        fallback_slots: u32,
    ) -> u32 {
        let v_inputs: Vec<Vec<FieldLayoutInput>> = variants
            .iter()
            .map(|v| {
                v.payload_types
                    .iter()
                    .map(|&pty| {
                        let (sz, al) = self.resolve_field_size_align(pty, None);
                        FieldLayoutInput::new(pty, sz, al)
                    })
                    .collect()
            })
            .collect();
        let v_refs: Vec<&[FieldLayoutInput]> = v_inputs.iter().map(|v| v.as_slice()).collect();
        LayoutEngine::compute_enum_layout(repr, &v_refs)
            .map(|l| l.total_slots.max(1))
            .unwrap_or(fallback_slots)
    }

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
                } else if let Some(tidx) = ty.tuple_idx() {
                    format!("Tup_{}", tidx)
                } else if let Some(fidx) = ty.fn_ptr_idx() {
                    format!("FnPtr_{}", fidx)
                } else if let Some(cidx) = ty.closure_idx() {
                    format!("Clos_{}", cidx)
                } else if let Some(pidx) = ty.assoc_proj_idx() {
                    format!("AssocProj_{}", pidx)
                } else if let Some(bidx) = ty.impl_trait_idx() {
                    format!("ImplTrait_{}", bidx)
                } else if let Some(didx) = ty.dyn_trait_idx() {
                    format!("Dyn_{}", didx)
                } else if let Some(inner) = ty.pin_inner_ty() {
                    format!("Pin_{}", self.format_type_mangle(inner))
                } else if let Some(midx) = ty.future_sm_idx() {
                    format!("AsyncSM_{}", midx)
                } else if ty == TypeId::WAKER {
                    "Waker".to_string()
                } else if ty.is_self_type() {
                    "Self".to_string()
                } else if ty == TypeId::GENERIC_T {
                    "T".to_string()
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
        if ty.is_fn_ptr() {
            return true;
        }
        if ty.is_dyn_trait() {
            return false;
        }
        if let Some(tidx) = ty.tuple_idx() {
            return self
                .table
                .cold
                .tuple_meta(tidx)
                .is_some_and(|m| m.is_copy);
        }
        if let Some(cidx) = ty.closure_idx() {
            return self
                .table
                .cold
                .closure_meta(cidx)
                .is_some_and(|m| m.is_copy);
        }
        if let Some(inner) = ty.pin_inner_ty() {
            return self.is_copy_type_syntax_depth(inner, depth + 1);
        }
        if ty.future_sm_idx().is_some() {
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
        if let Some(inner) = ty.pin_inner_ty() {
            return self.type_slots(inner);
        }
        if let Some(midx) = ty.future_sm_idx() {
            return self
                .table
                .cold
                .async_machine_meta(midx)
                .and_then(|m| m.state_struct_idx)
                .and_then(|sidx| self.table.structs.get(sidx))
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1);
        }
        if ty.is_dyn_fat_ptr() || ty.is_dyn_trait() {
            return 4;
        }
        if ty.is_fn_ptr() {
            return 2;
        }
        if let Some(tidx) = ty.tuple_idx() {
            return self
                .table
                .cold
                .tuple_meta(tidx)
                .map(|m| m.size_bytes.div_ceil(4).max(1))
                .unwrap_or(1);
        }
        if let Some(cidx) = ty.closure_idx() {
            return self
                .table
                .cold
                .closure_meta(cidx)
                .and_then(|c| c.env_struct_idx)
                .and_then(|sidx| self.table.structs.get(sidx))
                .map(|d| d.total_slots.max(1))
                .unwrap_or(1);
        }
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

    pub(in crate::syntax) fn intern_tuple_type(
        &mut self,
        elem_types: Vec<TypeId>,
        span: Span,
    ) -> TypeId {
        if elem_types.is_empty() {
            return TypeId::UNIT;
        }
        if let Some(&cached) = self.tuple_types_by_elems.get(&elem_types) {
            return cached;
        }
        let inputs: Vec<FieldLayoutInput> = elem_types
            .iter()
            .map(|&et| {
                let (mut sz, mut al) = self.resolve_field_size_align(et, None);
                if et.borrow_kind() == Some(BorrowKind::Shared) {
                    let inner = et.strip_ref();
                    if inner != et {
                        let (isz, ial) = self.resolve_field_size_align(inner, None);
                        if isz > sz {
                            sz = isz;
                            al = al.max(ial);
                        }
                    }
                }
                FieldLayoutInput::new(et, sz, al)
            })
            .collect();
        let layout = LayoutEngine::compute_struct_layout(
            ReprSpec::of(ReprKind::Rust),
            &inputs,
            LayoutOptions {
                preserve_decl_order: true,
            },
        )
        .unwrap_or(ComputedLayout {
            size_bytes: 0,
            align_bytes: 1,
            total_slots: 0,
            field_offsets: vec![0; inputs.len()],
            field_slots: vec![0; inputs.len()],
            is_zst: true,
        });
        let is_copy = elem_types.iter().all(|&t| self.is_copy_type_syntax(t));
        let tuple_ty = self.table.cold.intern_tuple(TupleMeta {
            elem_types: elem_types.clone(),
            elem_offsets: layout.field_offsets,
            size_bytes: layout.size_bytes,
            align_bytes: layout.align_bytes.max(1),
            is_copy,
            span,
        });
        self.tuple_types_by_elems.insert(elem_types, tuple_ty);
        tuple_ty
    }

    pub(in crate::syntax) fn ensure_fn_item_ptr_type(
        &mut self,
        fn_sym: SymbolId,
    ) -> Option<TypeId> {
        if let Some(&cached) = self.fn_item_ptr_types.get(&fn_sym) {
            return Some(cached);
        }
        if let Some(ef) = self
            .table
            .cold
            .pools()
            .ext
            .view()
            .extern_fns
            .iter()
            .find(|ef| ef.local_name == fn_sym)
            .cloned()
        {
            let fp_ty = self.table.cold.intern_fn_ptr_with_abi(
                FnPtrSig {
                    param_types: ef.params,
                    return_ty: ef.return_ty,
                    is_unsafe: ef.is_unsafe,
                    hrtb_lifetimes: Vec::new(),
                    span: ef.span,
                },
                ef.abi,
                ef.is_variadic,
            );
            self.fn_item_ptr_types.insert(fn_sym, fp_ty);
            return Some(fp_ty);
        }
        let fn_idx = self.table.functions.iter().position(|f| f.name == fn_sym)?;
        let fdef = &self.table.functions[fn_idx];
        let param_borrows = self.table.fn_param_borrows.get(fn_idx).cloned().unwrap_or_default();
        let param_types: Vec<TypeId> = fdef
            .params
            .iter()
            .enumerate()
            .map(|(i, &(_, ty))| {
                if ty.is_explicit_ref() {
                    ty
                } else if let Some(Some(bk)) = param_borrows.get(i).copied() {
                    TypeId::ref_of_elem(ty, bk)
                } else {
                    ty
                }
            })
            .collect();
        let ret_bor = self.table.fn_ret_borrows.get(fn_idx).copied().flatten();
        let return_ty = if fdef.return_ty.is_explicit_ref() {
            fdef.return_ty
        } else if let Some(bk) = ret_bor {
            TypeId::ref_of_elem(fdef.return_ty, bk)
        } else {
            fdef.return_ty
        };
        let is_unsafe = self.table.cold.fn_attrs(fn_idx).is_unsafe;
        let abi = self
            .table
            .cold
            .pools()
            .ext
            .view()
            .fn_exports
            .iter()
            .find(|e| e.fn_idx == fn_idx as u32)
            .map(|e| e.abi)
            .unwrap_or_default();
        let span = fdef.span;
        let fp_ty = self.table.cold.intern_fn_ptr_with_abi(
            FnPtrSig {
                param_types,
                return_ty,
                is_unsafe,
                hrtb_lifetimes: Vec::new(),
                span,
            },
            abi,
            false,
        );
        self.fn_item_ptr_types.insert(fn_sym, fp_ty);
        Some(fp_ty)
    }

    pub(in crate::syntax) fn ensure_option_enum(&mut self, inner_ty: TypeId) -> usize {
        if inner_ty == TypeId::I32 || inner_ty == TypeId::UNKNOWN {
            return ensure_builtin_enum(&mut self.table, "Option");
        }
        let name_str = format!("__Option_{}", self.format_type_mangle(inner_ty));
        let sym = self.table.symbols.intern(&name_str);
        let p_slots = self.type_slots(inner_ty).max(1);
        if let Some(idx) = self.table.enums.iter().position(|e| e.name == sym) {
            if let Some(ed) = self.table.enums.get_mut(idx) {
                ed.max_payload_slots = ed.max_payload_slots.max(p_slots);
                ed.total_slots = ed.total_slots.max(1 + ed.max_payload_slots);
            }
            return idx;
        }
        let zsp = Span::new(0, 0);
        let none_s = self.table.symbols.intern("None");
        let some_s = self.table.symbols.intern("Some");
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
        let err_slots = self.type_slots(eff_err);
        let ok_slots = self.type_slots(eff_ok);
        let max_payload_slots = err_slots.max(ok_slots).max(1);
        if let Some(idx) = self.table.enums.iter().position(|e| e.name == sym) {
            if let Some(ed) = self.table.enums.get_mut(idx) {
                ed.max_payload_slots = ed.max_payload_slots.max(max_payload_slots);
                ed.total_slots = ed.total_slots.max(1 + ed.max_payload_slots);
            }
            return idx;
        }
        let zsp = Span::new(0, 0);
        let err_s = self.table.symbols.intern("Err");
        let ok_s = self.table.symbols.intern("Ok");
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

    fn struct_field_layout_input(
        &self,
        ty: TypeId,
        borrow: Option<BorrowKind>,
    ) -> FieldLayoutInput {
        let slots = if borrow == Some(BorrowKind::Mutable)
            && !ty.is_dyn_fat_ptr()
            && !ty.is_dyn_trait()
        {
            2
        } else {
            self.type_slots(ty)
        };
        FieldLayoutInput::new(ty, slots * 4, 4)
    }

    /// Recomputes struct and enum slot/byte layouts after all declarations resolve,
    /// fixing forward-referenced generic structs (e.g. `RwLock<Arena>`) and `Option`/`Result`.
    pub(in crate::syntax) fn refresh_composite_slot_layouts(&mut self) {
        let scount = self.table.structs.len();
        for _pass in 0..2 {
            let mut changed = false;
            for sidx in 0..scount {
                if self.table.structs[sidx].fields.is_empty() {
                    continue;
                }
                let repr = self.table.cold.repr(ColdReprTarget::Struct(sidx));
                if repr != ReprSpec::of(ReprKind::Rust) {
                    continue;
                }
                let fields_snap = self.table.structs[sidx].fields.clone();
                let has_subword = fields_snap.iter().enumerate().any(|(fi, f)| {
                    self.table.struct_field_borrow(sidx, fi).is_none()
                        && f.ty.borrow_kind().is_none()
                        && self.contains_sub_word_type(f.ty, 0)
                });
                if has_subword {
                    continue;
                }
                let inputs: Vec<FieldLayoutInput> = fields_snap
                    .iter()
                    .enumerate()
                    .map(|(fi, f)| {
                        let bor = self
                            .table
                            .struct_field_borrow(sidx, fi)
                            .or_else(|| f.ty.borrow_kind());
                        self.struct_field_layout_input(f.ty, bor)
                    })
                    .collect();
                let Ok(layout) = LayoutEngine::compute_struct_layout(
                    ReprSpec::of(ReprKind::Rust),
                    &inputs,
                    LayoutOptions {
                        preserve_decl_order: true,
                    },
                ) else {
                    continue;
                };
                let new_sz = layout.size_bytes.max(4);
                let new_slots = layout.total_slots.max(1);
                let sd = &mut self.table.structs[sidx];
                if new_slots > sd.total_slots || new_sz > sd.size_bytes {
                    sd.size_bytes = new_sz;
                    sd.total_slots = new_slots;
                    for (i, f) in sd.fields.iter_mut().enumerate() {
                        if let Some(&off) = layout.field_offsets.get(i) {
                            f.offset_bytes = off;
                            f.slot_index = layout.field_slots.get(i).copied().unwrap_or(off / 4);
                        }
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let count = self.table.enums.len();
        for _pass in 0..2 {
            let mut changed = false;
            for eidx in 0..count {
                let variants = self.table.enums[eidx].variants.clone();
                let mut max_p = 0u32;
                for v in &variants {
                    let p: u32 = v.payload_types.iter().map(|&t| self.type_slots(t)).sum();
                    if p > max_p {
                        max_p = p;
                    }
                }
                let repr = self.table.cold.repr(ColdReprTarget::Enum(eidx));
                let mut new_total = 1 + max_p;
                if repr != ReprSpec::of(ReprKind::Rust) {
                    new_total = self.compute_enum_total_slots(repr, &variants, new_total);
                }
                let ed = &mut self.table.enums[eidx];
                if max_p > ed.max_payload_slots || new_total > ed.total_slots {
                    ed.max_payload_slots = ed.max_payload_slots.max(max_p);
                    ed.total_slots = ed.total_slots.max(new_total);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    pub(in crate::syntax) fn resolve_future_output_ty(&self, future_ty: TypeId) -> Option<TypeId> {
        let base_ty = future_ty.strip_ref();
        if let Some(midx) = base_ty.future_sm_idx() {
            return self
                .table
                .cold
                .async_machine_meta(midx)
                .map(|m| m.output_ty);
        }
        if let Some(didx) = base_ty.dyn_trait_idx() {
            if let Some(spec) = self.table.cold.pools().dyn_traits.get(didx as usize) {
                if let Some(ab) = spec
                    .assoc_bindings
                    .iter()
                    .find(|b| self.table.symbols.resolve(b.name) == "Output")
                {
                    return Some(ab.ty);
                }
            }
        }
        for imp in self.table.cold.pools().trait_impl_exts {
            if imp.target_ty == base_ty {
                let tn = self.table.symbols.resolve(imp.trait_name);
                let short = tn.rsplit_once("::").map(|(_, s)| s).unwrap_or(tn);
                if short == "Future" {
                    if let Some(at) = imp
                        .assoc_types
                        .iter()
                        .find(|a| self.table.symbols.resolve(a.name) == "Output")
                    {
                        if let Some(ty) = at.assigned_ty.or(at.default_ty) {
                            return Some(ty);
                        }
                    }
                }
            }
        }
        None
    }

    pub(in crate::syntax) fn resolve_thread_spawn_ret_ty(&self, arg0: ExprId) -> TypeId {
        match self.table.pod.expr_node(arg0).map(|(v, _)| v) {
            Some(ExprView::Closure { closure_idx, .. }) => self
                .table
                .cold
                .closure_meta(closure_idx)
                .map(|m| m.return_ty)
                .filter(|&t| t != TypeId::UNKNOWN)
                .unwrap_or(TypeId::UNIT),
            Some(ExprView::Var(sym)) => self
                .table
                .functions
                .iter()
                .find(|f| f.name == sym)
                .map(|f| f.return_ty)
                .filter(|&t| t != TypeId::UNKNOWN)
                .unwrap_or(TypeId::UNIT),
            _ => TypeId::UNIT,
        }
    }

    pub(in crate::syntax) fn infer_thread_spawn_join_handle_ty(
        &self,
        list_start: u32,
        arg_count: u16,
    ) -> Option<TypeId> {
        let &arg0 = self.table.pod.expr_list(list_start, arg_count).first()?;
        let ret_ty = self.resolve_thread_spawn_ret_ty(arg0);
        self.table.structs.iter().enumerate().find_map(|(i, sd)| {
            let sname = self.table.symbols.resolve(sd.name);
            let is_jh = sname.starts_with("JoinHandle__")
                || sname.starts_with("std::thread::JoinHandle__");
            let matches_ret = sd
                .fields
                .get(1)
                .and_then(|f| f.ty.strip_one_raw_ptr())
                .is_some_and(|(elem, _)| elem == ret_ty);
            (is_jh && matches_ret).then(|| TypeId::struct_type(i as u32))
        })
    }
}
