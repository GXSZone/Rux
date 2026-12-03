//! Byte-exact composite layout helpers (`#[repr(...)]`, `struct`, `union`, `enum`)
//! backed by `crate::core::layout::LayoutEngine`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, and `state`.

use crate::core::cold_meta::UnionDef;
use crate::core::layout::{
    resolve_type_size_align, ComputedLayout, FieldLayoutInput, LayoutEngine, LayoutOptions,
    ReprKind, ReprSpec,
};
use crate::core::pod_ast::{StructDef, StructFieldDef};
use crate::core::{BorrowKind, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::Token;
use crate::syntax::state::{ParseError, PodParser};

pub(in crate::syntax) struct ParsedStructField {
    pub(in crate::syntax) tok: Token,
    pub(in crate::syntax) name: SymbolId,
    pub(in crate::syntax) ty: TypeId,
    pub(in crate::syntax) borrow: Option<BorrowKind>,
    pub(in crate::syntax) raw_ty: TypeId,
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn resolve_composite_layout(&self, ty: TypeId) -> Option<(u32, u32)> {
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
                let repr = self.table.cold.enum_repr(eidx);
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
            return if matches!(ty.strip_ref(), TypeId::STR | TypeId::BYTES) {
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
        if matches!(
            ty,
            TypeId::U8 | TypeId::I8 | TypeId::U16 | TypeId::I16 | TypeId::BOOL | TypeId::ATOMIC_BOOL
        ) {
            return true;
        }
        match ty.classify() {
            TypeKind::Array(elem, _) => self.contains_sub_word_type(elem, depth + 1),
            TypeKind::Struct(sidx) => {
                self.table.cold.struct_repr(sidx) != ReprSpec::of(ReprKind::Rust)
                    || self.table.structs.get(sidx).is_some_and(|s| {
                        s.size_bytes % 4 != 0
                            || s.fields
                                .iter()
                                .any(|f| self.contains_sub_word_type(f.ty, depth + 1))
                    })
            }
            TypeKind::Union(_) => true,
            TypeKind::Enum(eidx) => {
                self.table.cold.enum_repr(eidx) != ReprSpec::of(ReprKind::Rust)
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
            let layout = match LayoutEngine::compute_struct_layout(
                repr,
                &inputs,
                LayoutOptions {
                    preserve_decl_order: false,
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
                .map(|f| {
                    let slots = if f.borrow == Some(BorrowKind::Mutable) {
                        2
                    } else {
                        self.type_slots(f.ty)
                    };
                    FieldLayoutInput::new(f.ty, slots * 4, 4)
                })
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
        self.table.structs.push(StructDef {
            name,
            name_span,
            fields,
            size_bytes,
            align_bytes,
            total_slots,
            is_copy: eff_is_copy,
            span: full_span,
        });
        if repr != ReprSpec::of(ReprKind::Rust) {
            self.table.cold.set_struct_repr(sidx, repr);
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
}
