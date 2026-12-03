//! # DP1 `core::layout` — Byte-Exact 64-Bit ABI Layout Engine (SSOT)
//!
//! Single source of truth for deterministic 64-bit target memory layout across
//! `#[repr(Rust)]`, `#[repr(C)]`, `#[repr(transparent)]`, `#[repr(packed(N))]`,
//! `#[repr(align(M))]`, integer enum discriminants, and overlapping `union` types.
//!
//! Strictly downward-only leaf module: depends only on `core` primitives (`TypeId`,
//! `SymbolId`, `Span`) and never imports upper compiler layers.

use std::cmp::Reverse;

use crate::core::{Span, SymbolId, TypeId, TypeKind};

/// Maximum alignment supported by Rust layout attributes (`2^29` bytes).
pub const MAX_REPR_ALIGN: u32 = 1 << 29;

/// Primary representation strategy for a composite type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReprKind {
    #[default]
    Rust,
    C,
    Transparent,
}

/// Explicit integer representation for enum discriminants (`#[repr(u8)]`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReprInt {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    Usize,
    Isize,
}

impl ReprInt {
    /// Returns `(size_bytes, align_bytes)` on Rux's 64-bit targets.
    #[inline]
    pub const fn size_align(self) -> (u32, u32) {
        match self {
            Self::U8 | Self::I8 => (1, 1),
            Self::U16 | Self::I16 => (2, 2),
            Self::U32 | Self::I32 => (4, 4),
            Self::U64 | Self::I64 | Self::Usize | Self::Isize => (8, 8),
        }
    }

    /// Returns whether this discriminant integer representation is signed.
    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::Isize
        )
    }

    /// Maps the integer representation to its corresponding primitive `TypeId`.
    #[inline]
    pub const fn to_type_id(self) -> TypeId {
        match self {
            Self::U8 => TypeId::U8,
            Self::I8 => TypeId::I8,
            Self::U16 => TypeId::U16,
            Self::I16 => TypeId::I16,
            Self::U32 => TypeId::U32,
            Self::I32 => TypeId::I32,
            Self::U64 => TypeId::U64,
            Self::I64 => TypeId::I64,
            Self::Usize => TypeId::USIZE,
            Self::Isize => TypeId::ISIZE,
        }
    }

    /// Parses an integer repr keyword such as `"u8"` or `"isize"`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "u8" => Some(Self::U8),
            "i8" => Some(Self::I8),
            "u16" => Some(Self::U16),
            "i16" => Some(Self::I16),
            "u32" => Some(Self::U32),
            "i32" => Some(Self::I32),
            "u64" => Some(Self::U64),
            "i64" => Some(Self::I64),
            "usize" => Some(Self::Usize),
            "isize" => Some(Self::Isize),
            _ => None,
        }
    }
}

/// Canonical representation specification attached to structs, unions, and enums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReprTarget {
    Generic,
    Struct,
    Union,
    Enum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReprSpec {
    pub kind: ReprKind,
    pub packed: Option<u32>,
    pub align: Option<u32>,
    pub int_repr: Option<ReprInt>,
}

impl ReprSpec {
    /// Creates a `#[repr(...)]` specification with the given representation kind.
    #[inline]
    pub const fn of(kind: ReprKind) -> Self {
        Self {
            kind,
            packed: None,
            align: None,
            int_repr: None,
        }
    }

    #[cfg(test)]
    #[inline]
    const fn rust() -> Self {
        Self::of(ReprKind::Rust)
    }

    #[cfg(test)]
    #[inline]
    const fn c() -> Self {
        Self::of(ReprKind::C)
    }

    #[cfg(test)]
    #[inline]
    const fn transparent() -> Self {
        Self::of(ReprKind::Transparent)
    }

    /// Validates attribute combinations for the specified composite target.
    pub fn validate_for(&self, target: ReprTarget) -> Result<(), String> {
        if self.packed.is_some() && self.align.is_some() {
            return Err(
                "conflicting repr attributes: `packed` and `align` cannot be combined".to_string(),
            );
        }
        if let Some(p) = self.packed {
            validate_repr_pow2("packed", p)?;
        }
        if let Some(a) = self.align {
            validate_repr_pow2("align", a)?;
        }
        if self.kind == ReprKind::Transparent {
            if self.packed.is_some() {
                return Err(
                    "conflicting repr attributes: `transparent` cannot be combined with `packed`"
                        .to_string(),
                );
            }
            if self.align.is_some() {
                return Err(
                    "conflicting repr attributes: `transparent` cannot be combined with `align`"
                        .to_string(),
                );
            }
            if self.int_repr.is_some() {
                return Err(
                    "conflicting repr attributes: `transparent` cannot be combined with integer repr"
                        .to_string(),
                );
            }
        }
        match target {
            ReprTarget::Generic => Ok(()),
            ReprTarget::Struct => {
                if self.int_repr.is_some() {
                    return Err("integer repr attribute is only valid on enums".to_string());
                }
                Ok(())
            }
            ReprTarget::Union => {
                if self.kind == ReprKind::Transparent {
                    return Err("`#[repr(transparent)]` is not supported on unions".to_string());
                }
                if self.int_repr.is_some() {
                    return Err("integer repr attribute is not supported on unions".to_string());
                }
                Ok(())
            }
            ReprTarget::Enum => {
                if self.packed.is_some() {
                    return Err("`#[repr(packed)]` is not supported on enums".to_string());
                }
                Ok(())
            }
        }
    }

    /// Merges another parsed `ReprSpec` into `self`, rejecting conflicting repr modes.
    pub fn merge(&mut self, other: Self) -> Result<(), String> {
        if other.kind != ReprKind::Rust {
            if self.kind != ReprKind::Rust && self.kind != other.kind {
                return Err(
                    "conflicting repr attributes: `C` and `transparent` are mutually exclusive"
                        .to_string(),
                );
            }
            self.kind = other.kind;
        }
        if let Some(p) = other.packed {
            if let Some(existing) = self.packed {
                if existing != p {
                    return Err(format!(
                        "conflicting `repr(packed({}))` and `repr(packed({}))`",
                        existing, p
                    ));
                }
            }
            self.packed = Some(p);
        }
        if let Some(a) = other.align {
            self.align = Some(self.align.map_or(a, |existing| existing.max(a)));
        }
        if let Some(ir) = other.int_repr {
            if let Some(existing) = self.int_repr {
                if existing != ir {
                    return Err("conflicting integer repr attributes on enum".to_string());
                }
            }
            self.int_repr = Some(ir);
        }
        self.validate_for(ReprTarget::Generic)
    }
}

fn validate_repr_pow2(attr_name: &str, value: u32) -> Result<(), String> {
    if !value.is_power_of_two() || value > MAX_REPR_ALIGN {
        return Err(format!(
            "invalid `repr({}({}))`: alignment must be a power of two between 1 and {}",
            attr_name, value, MAX_REPR_ALIGN
        ));
    }
    Ok(())
}

/// Pure value descriptor for a single field passed to `LayoutEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldLayoutInput {
    pub ty: TypeId,
    pub size: u32,
    pub align: u32,
}

impl FieldLayoutInput {
    /// Constructs a field layout input with explicit byte size and alignment.
    #[inline]
    pub const fn new(ty: TypeId, size: u32, align: u32) -> Self {
        Self { ty, size, align }
    }

    /// Resolves a primitive or built-in type directly into a `FieldLayoutInput`.
    #[inline]
    #[cfg(test)]
    pub fn from_primitive(ty: TypeId) -> Option<Self> {
        let (size, align) = primitive_size_align(ty)?;
        Some(Self { ty, size, align })
    }
}

/// Abstraction for resolving composite or array type sizes without coupling `core` to `AstTable`.
pub trait TypeLayoutQuery {
    fn resolve_type_layout(&self, ty: TypeId) -> Option<(u32, u32)>;
}

impl<F> TypeLayoutQuery for F
where
    F: Fn(TypeId) -> Option<(u32, u32)>,
{
    fn resolve_type_layout(&self, ty: TypeId) -> Option<(u32, u32)> {
        self(ty)
    }
}

/// Returns `(size_bytes, align_bytes)` for built-in scalars, references, fat pointers,
/// and Rux 16-byte heap descriptors on 64-bit targets.
///
/// Target ABI conventions:
/// - `UNIT` / `NEVER`: `(0, 1)`
/// - `BOOL` / `U8` / `I8`: `(1, 1)`
/// - `U16` / `I16`: `(2, 2)`
/// - `I32` / `U32` / `F32` / `CHAR`: `(4, 4)`
/// - `I64` / `U64` / `F64` / `ISIZE` / `USIZE`: `(8, 8)`
/// - Thin references (`&T` / `&mut T`): `(8, 8)`
/// - Fat pointers (`STR` / `BYTES`): `(16, 8)`
/// - Rux heap descriptors (`STRING` / `VEC` / `MAP`): `(16, 8)` (4-slot descriptor)
pub fn primitive_size_align(ty: TypeId) -> Option<(u32, u32)> {
    // Check explicit thin references and raw pointers before `classify()`, because `classify()` strips refs.
    if ty.is_explicit_ref() || ty.is_raw_ptr() {
        return Some((8, 8));
    }
    match ty {
        TypeId::UNIT | TypeId::NEVER => return Some((0, 1)),
        TypeId::BOOL | TypeId::U8 | TypeId::I8 => return Some((1, 1)),
        TypeId::U16 | TypeId::I16 => return Some((2, 2)),
        TypeId::I32 | TypeId::U32 | TypeId::F32 | TypeId::CHAR => return Some((4, 4)),
        TypeId::I64 | TypeId::U64 | TypeId::F64 | TypeId::ISIZE | TypeId::USIZE => {
            return Some((8, 8))
        }
        TypeId::STR | TypeId::BYTES | TypeId::STRING => return Some((16, 8)),
        _ => {}
    }
    match ty.classify() {
        TypeKind::RawPtr { .. } => Some((8, 8)),
        TypeKind::Vec(_) | TypeKind::Map(_, _) => Some((16, 8)),
        TypeKind::ArrayI32(len) => u32::try_from(len)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .map(|size| (size, 4)),
        _ => None,
    }
}

/// Resolves any `TypeId` (including nested arrays and user composites) via `query`.
pub fn resolve_type_size_align(ty: TypeId, query: &dyn TypeLayoutQuery) -> Option<(u32, u32)> {
    if let Some(pair) = primitive_size_align(ty) {
        return Some(pair);
    }
    if let TypeKind::Array(elem, len) = ty.classify() {
        let (elem_size, elem_align) = resolve_type_size_align(elem, query)?;
        let count = u32::try_from(len).ok()?;
        let total_size = elem_size.checked_mul(count)?;
        return Some((total_size, elem_align));
    }
    query.resolve_type_layout(ty)
}

/// Self-contained composite layout input descriptor for AST/type-table integration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompositeLayoutDef {
    Struct {
        repr: ReprSpec,
        fields: Vec<FieldLayoutInput>,
        preserve_decl_order: bool,
    },
    Union {
        repr: ReprSpec,
        fields: Vec<FieldLayoutInput>,
    },
    Enum {
        repr: ReprSpec,
        variants: Vec<Vec<FieldLayoutInput>>,
    },
}

/// AST-level union field descriptor mirroring `StructFieldDef`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnionFieldDef {
    pub name: SymbolId,
    pub ty: TypeId,
    pub span: Span,
}

/// AST-level union descriptor mirroring `StructDef` for zero-offset overlapping fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnionDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub repr: ReprSpec,
    pub fields: Vec<UnionFieldDef>,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u32,
    pub is_copy: bool,
    pub span: Span,
}

impl UnionDef {
    /// Computes byte-exact layout for this union using `query` to size each field.
    #[cfg(test)]
    fn compute_layout(&self, query: &dyn TypeLayoutQuery) -> Result<ComputedLayout, String> {
        let mut inputs = Vec::with_capacity(self.fields.len());
        for f in &self.fields {
            let (size, align) = resolve_type_size_align(f.ty, query).ok_or_else(|| {
                format!(
                    "cannot determine layout for union field type {:?}",
                    f.ty
                )
            })?;
            inputs.push(FieldLayoutInput::new(f.ty, size, align));
        }
        LayoutEngine::compute_union_layout(self.repr, &inputs)
    }
}

/// Output of `LayoutEngine` for `struct` and `union` composites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputedLayout {
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u32,
    pub field_offsets: Vec<u32>,
    pub field_slots: Vec<u32>,
    pub is_zst: bool,
}

/// Output of `LayoutEngine` for `enum` composites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumComputedLayout {
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u32,
    pub tag_size_bytes: u32,
    pub tag_align_bytes: u32,
    pub tag_offset_bytes: u32,
    pub payload_offset_bytes: u32,
    pub max_payload_size_bytes: u32,
    pub max_payload_align_bytes: u32,
    pub max_payload_slots: u32,
    pub variant_layouts: Vec<ComputedLayout>,
    pub is_zst: bool,
}

/// Optional controls for `LayoutEngine` struct layout computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayoutOptions {
    /// Preserves source declaration order under `#[repr(Rust)]` for legacy slot-indexed paths.
    pub preserve_decl_order: bool,
}

/// Stateless 64-bit byte-exact layout calculator.
pub struct LayoutEngine;

impl LayoutEngine {
    /// Aligns `value` upward to the next multiple of `align` (which must be a power of two).
    #[inline]
    fn align_up(value: u32, align: u32) -> Result<u32, String> {
        if !align.is_power_of_two() {
            return Err(format!(
                "invalid alignment `{}`: must be a non-zero power of two",
                align
            ));
        }
        let mask = align - 1;
        value
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| format!("layout size overflow while aligning {} to {}", value, align))
    }

    /// Computes byte-exact layout for a `struct` using the supplied `LayoutOptions`.
    pub fn compute_struct_layout(
        repr: ReprSpec,
        fields: &[FieldLayoutInput],
        options: LayoutOptions,
    ) -> Result<ComputedLayout, String> {
        repr.validate_for(ReprTarget::Struct)?;
        match repr.kind {
            ReprKind::Transparent => Self::layout_transparent_struct(fields),
            ReprKind::C => Self::layout_sequential_struct(repr, fields),
            ReprKind::Rust if options.preserve_decl_order => {
                Self::layout_sequential_struct(repr, fields)
            }
            ReprKind::Rust => Self::layout_reordered_rust_struct(repr, fields),
        }
    }

    /// Computes byte-exact overlapping layout for a `union`.
    pub fn compute_union_layout(
        repr: ReprSpec,
        fields: &[FieldLayoutInput],
    ) -> Result<ComputedLayout, String> {
        repr.validate_for(ReprTarget::Union)?;
        let mut max_size = 0u32;
        let mut max_align = 1u32;
        for f in fields {
            let eff = effective_field_align(f.align, repr.packed)?;
            max_size = max_size.max(f.size);
            max_align = max_align.max(eff);
        }
        let align_bytes = max_align.max(repr.align.unwrap_or(1)).max(1);
        let size_bytes = Self::align_up(max_size, align_bytes)?;
        Ok(ComputedLayout {
            size_bytes,
            align_bytes,
            total_slots: size_bytes.div_ceil(4),
            field_offsets: vec![0; fields.len()],
            field_slots: vec![0; fields.len()],
            is_zst: size_bytes == 0,
        })
    }

    /// Computes byte-exact discriminant and payload layout for an `enum`.
    pub fn compute_enum_layout(
        repr: ReprSpec,
        variants: &[&[FieldLayoutInput]],
    ) -> Result<EnumComputedLayout, String> {
        repr.validate_for(ReprTarget::Enum)?;
        if variants.is_empty() {
            if repr.kind != ReprKind::Rust || repr.int_repr.is_some() {
                return Err("unsupported representation for zero-variant enum".to_string());
            }
            let align_bytes = repr.align.unwrap_or(1).max(1);
            return Ok(EnumComputedLayout {
                size_bytes: 0,
                align_bytes,
                total_slots: 0,
                tag_size_bytes: 0,
                tag_align_bytes: 1,
                tag_offset_bytes: 0,
                payload_offset_bytes: 0,
                max_payload_size_bytes: 0,
                max_payload_align_bytes: 1,
                max_payload_slots: 0,
                variant_layouts: Vec::new(),
                is_zst: true,
            });
        }

        if repr.kind == ReprKind::Transparent {
            return Self::layout_transparent_enum(variants);
        }

        let variant_repr = match repr.kind {
            ReprKind::C => ReprSpec::of(ReprKind::C),
            ReprKind::Rust | ReprKind::Transparent => ReprSpec::of(ReprKind::Rust),
        };
        let mut variant_layouts = Vec::with_capacity(variants.len());
        let mut max_payload_size = 0u32;
        let mut max_payload_align = 1u32;
        for fields in variants {
            let vl = Self::compute_struct_layout(variant_repr, fields, LayoutOptions::default())?;
            max_payload_size = max_payload_size.max(vl.size_bytes);
            max_payload_align = max_payload_align.max(vl.align_bytes);
            variant_layouts.push(vl);
        }

        let (tag_size, tag_align) = enum_tag_size_align(repr, variants.len());
        let has_any_fields = variants.iter().any(|v| !v.is_empty());
        let (payload_offset_bytes, raw_end, raw_align) = if !has_any_fields {
            (tag_size, tag_size, tag_align)
        } else {
            let p_off = Self::align_up(tag_size, max_payload_align)?;
            let end = p_off
                .checked_add(max_payload_size)
                .ok_or_else(|| "enum layout size overflow".to_string())?;
            (p_off, end, tag_align.max(max_payload_align))
        };

        let align_bytes = raw_align.max(repr.align.unwrap_or(1)).max(1);
        let size_bytes = Self::align_up(raw_end, align_bytes)?;
        Ok(EnumComputedLayout {
            size_bytes,
            align_bytes,
            total_slots: size_bytes.div_ceil(4),
            tag_size_bytes: tag_size,
            tag_align_bytes: tag_align,
            tag_offset_bytes: 0,
            payload_offset_bytes,
            max_payload_size_bytes: max_payload_size,
            max_payload_align_bytes: max_payload_align,
            max_payload_slots: max_payload_size.div_ceil(4),
            variant_layouts,
            is_zst: size_bytes == 0,
        })
    }

    fn layout_transparent_struct(fields: &[FieldLayoutInput]) -> Result<ComputedLayout, String> {
        let mut non_zst_idx: Option<usize> = None;
        let mut max_zst_align = 1u32;
        for (idx, f) in fields.iter().enumerate() {
            validate_field_align(f.align)?;
            if f.size > 0 {
                if non_zst_idx.is_some() {
                    return Err(
                        "transparent struct cannot have more than one non-zero-sized field"
                            .to_string(),
                    );
                }
                non_zst_idx = Some(idx);
            } else {
                max_zst_align = max_zst_align.max(f.align);
            }
        }
        let (size_bytes, align_bytes) = match non_zst_idx {
            Some(idx) => (fields[idx].size, fields[idx].align),
            None => (0, max_zst_align),
        };
        Ok(ComputedLayout {
            size_bytes,
            align_bytes,
            total_slots: size_bytes.div_ceil(4),
            field_offsets: vec![0; fields.len()],
            field_slots: vec![0; fields.len()],
            is_zst: size_bytes == 0,
        })
    }

    fn layout_sequential_struct(
        repr: ReprSpec,
        fields: &[FieldLayoutInput],
    ) -> Result<ComputedLayout, String> {
        let mut cur_offset = 0u32;
        let mut max_align = 1u32;
        let mut field_offsets = Vec::with_capacity(fields.len());
        let mut field_slots = Vec::with_capacity(fields.len());

        for f in fields {
            let eff_align = effective_field_align(f.align, repr.packed)?;
            let offset = Self::align_up(cur_offset, eff_align)?;
            cur_offset = offset
                .checked_add(f.size)
                .ok_or_else(|| "struct layout size overflow".to_string())?;
            max_align = max_align.max(eff_align);
            field_offsets.push(offset);
            field_slots.push(offset / 4);
        }

        let align_bytes = max_align.max(repr.align.unwrap_or(1)).max(1);
        let size_bytes = Self::align_up(cur_offset, align_bytes)?;
        Ok(ComputedLayout {
            size_bytes,
            align_bytes,
            total_slots: size_bytes.div_ceil(4),
            field_offsets,
            field_slots,
            is_zst: size_bytes == 0,
        })
    }

    fn layout_reordered_rust_struct(
        repr: ReprSpec,
        fields: &[FieldLayoutInput],
    ) -> Result<ComputedLayout, String> {
        let mut eff_aligns = Vec::with_capacity(fields.len());
        let mut non_zst_indices = Vec::new();
        let mut max_align = 1u32;

        for (idx, f) in fields.iter().enumerate() {
            let eff = effective_field_align(f.align, repr.packed)?;
            eff_aligns.push(eff);
            max_align = max_align.max(eff);
            if f.size > 0 {
                non_zst_indices.push(idx);
            }
        }

        // Order descending by effective alignment (tie-breaking by source order) to minimize
        // interior padding while mapping offsets back to each original declaration index.
        non_zst_indices.sort_by_key(|&idx| (Reverse(eff_aligns[idx]), idx));

        let mut field_offsets = vec![0u32; fields.len()];
        let mut field_slots = vec![0u32; fields.len()];
        let mut cur_offset = 0u32;
        for idx in non_zst_indices {
            let offset = Self::align_up(cur_offset, eff_aligns[idx])?;
            cur_offset = offset
                .checked_add(fields[idx].size)
                .ok_or_else(|| "struct layout size overflow".to_string())?;
            field_offsets[idx] = offset;
            field_slots[idx] = offset / 4;
        }

        let align_bytes = max_align.max(repr.align.unwrap_or(1)).max(1);
        let size_bytes = Self::align_up(cur_offset, align_bytes)?;
        Ok(ComputedLayout {
            size_bytes,
            align_bytes,
            total_slots: size_bytes.div_ceil(4),
            field_offsets,
            field_slots,
            is_zst: size_bytes == 0,
        })
    }

    fn layout_transparent_enum(variants: &[&[FieldLayoutInput]]) -> Result<EnumComputedLayout, String> {
        if variants.len() != 1 {
            return Err("transparent enum must have exactly one variant".to_string());
        }
        let vl = Self::layout_transparent_struct(variants[0])?;
        Ok(EnumComputedLayout {
            size_bytes: vl.size_bytes,
            align_bytes: vl.align_bytes,
            total_slots: vl.total_slots,
            tag_size_bytes: 0,
            tag_align_bytes: 1,
            tag_offset_bytes: 0,
            payload_offset_bytes: 0,
            max_payload_size_bytes: vl.size_bytes,
            max_payload_align_bytes: vl.align_bytes,
            max_payload_slots: vl.total_slots,
            variant_layouts: vec![vl],
            is_zst: false,
        })
    }
}

fn validate_field_align(align: u32) -> Result<(), String> {
    if !align.is_power_of_two() {
        return Err(format!(
            "invalid field alignment `{}`: must be a non-zero power of two",
            align
        ));
    }
    Ok(())
}

fn effective_field_align(field_align: u32, packed: Option<u32>) -> Result<u32, String> {
    validate_field_align(field_align)?;
    Ok(match packed {
        Some(p) => field_align.min(p).max(1),
        None => field_align,
    })
}

fn enum_tag_size_align(repr: ReprSpec, variant_count: usize) -> (u32, u32) {
    if let Some(int_r) = repr.int_repr {
        return int_r.size_align();
    }
    if repr.kind == ReprKind::C {
        return (4, 4);
    }
    match variant_count {
        0 | 1 => (0, 1),
        2..=256 => (1, 1),
        257..=65_536 => (2, 2),
        _ => (4, 4),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(ty: TypeId) -> FieldLayoutInput {
        FieldLayoutInput::from_primitive(ty).expect("primitive type should have known layout")
    }

    #[test]
    fn test_primitive_size_align_64bit_abi() {
        assert_eq!(primitive_size_align(TypeId::UNIT), Some((0, 1)));
        assert_eq!(primitive_size_align(TypeId::NEVER), Some((0, 1)));
        assert_eq!(primitive_size_align(TypeId::BOOL), Some((1, 1)));
        assert_eq!(primitive_size_align(TypeId::U8), Some((1, 1)));
        assert_eq!(primitive_size_align(TypeId::I8), Some((1, 1)));
        assert_eq!(primitive_size_align(TypeId::U16), Some((2, 2)));
        assert_eq!(primitive_size_align(TypeId::I16), Some((2, 2)));
        assert_eq!(primitive_size_align(TypeId::I32), Some((4, 4)));
        assert_eq!(primitive_size_align(TypeId::U32), Some((4, 4)));
        assert_eq!(primitive_size_align(TypeId::F32), Some((4, 4)));
        assert_eq!(primitive_size_align(TypeId::CHAR), Some((4, 4)));
        assert_eq!(primitive_size_align(TypeId::I64), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::U64), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::F64), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::ISIZE), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::USIZE), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::REF_I32), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::MUT_REF_I32), Some((8, 8)));
        let ref_vec = TypeId::ref_of_elem(TypeId::VEC_I32, crate::core::BorrowKind::Shared);
        assert_eq!(primitive_size_align(ref_vec), Some((8, 8)));
        assert_eq!(primitive_size_align(TypeId::STR), Some((16, 8)));
        assert_eq!(primitive_size_align(TypeId::BYTES), Some((16, 8)));
        assert_eq!(primitive_size_align(TypeId::STRING), Some((16, 8)));
        assert_eq!(primitive_size_align(TypeId::VEC_I32), Some((16, 8)));
        assert_eq!(
            primitive_size_align(TypeId::map_of(TypeId::I32, TypeId::I64)),
            Some((16, 8))
        );
        assert_eq!(primitive_size_align(TypeId::array_i32(3)), Some((12, 4)));
        assert_eq!(primitive_size_align(TypeId::struct_type(0)), None);
    }

    #[test]
    fn test_resolve_nested_array_and_composite_query() {
        let query = |ty: TypeId| -> Option<(u32, u32)> {
            if ty == TypeId::struct_type(7) {
                Some((24, 8))
            } else {
                None
            }
        };
        let arr_s = TypeId::array_of(TypeId::struct_type(7), 3);
        assert_eq!(resolve_type_size_align(arr_s, &query), Some((72, 8)));
        let nested_arr = TypeId::array_of(arr_s, 2);
        assert_eq!(resolve_type_size_align(nested_arr, &query), Some((144, 8)));
    }

    #[test]
    fn test_repr_spec_validation_and_conflicts() {
        let mut base = ReprSpec::c();
        assert!(base.merge(ReprSpec::transparent()).is_err());

        let packed_and_align = ReprSpec {
            kind: ReprKind::C,
            packed: Some(2),
            align: Some(8),
            int_repr: None,
        };
        assert!(packed_and_align.validate_for(ReprTarget::Generic).is_err());

        let bad_packed = ReprSpec {
            kind: ReprKind::C,
            packed: Some(3),
            align: None,
            int_repr: None,
        };
        assert!(bad_packed.validate_for(ReprTarget::Generic).is_err());

        let zero_align = ReprSpec {
            kind: ReprKind::Rust,
            packed: None,
            align: Some(0),
            int_repr: None,
        };
        assert!(zero_align.validate_for(ReprTarget::Generic).is_err());

        let trans_align = ReprSpec {
            kind: ReprKind::Transparent,
            packed: None,
            align: Some(4),
            int_repr: None,
        };
        assert!(trans_align.validate_for(ReprTarget::Generic).is_err());

        let struct_int = ReprSpec {
            kind: ReprKind::Rust,
            packed: None,
            align: None,
            int_repr: Some(ReprInt::U8),
        };
        assert!(struct_int.validate_for(ReprTarget::Struct).is_err());
        assert!(struct_int.validate_for(ReprTarget::Enum).is_ok());

        let enum_packed = ReprSpec {
            kind: ReprKind::C,
            packed: Some(1),
            align: None,
            int_repr: None,
        };
        assert!(enum_packed.validate_for(ReprTarget::Enum).is_err());
    }

    #[test]
    fn test_repr_c_padding_tail_and_align_modifiers_match_rustc() {
        // #[repr(C)] struct S { a: u8, b: i32, c: u8, d: i64 } -> size=24, align=8, off=(0,4,8,16)
        let fields = [f(TypeId::U8), f(TypeId::I32), f(TypeId::U8), f(TypeId::I64)];
        let layout = LayoutEngine::compute_struct_layout(
            ReprSpec::c(),
            &fields,
            LayoutOptions::default(),
        )
        .unwrap();
        assert_eq!(layout.size_bytes, 24);
        assert_eq!(layout.align_bytes, 8);
        assert_eq!(layout.field_offsets, vec![0, 4, 8, 16]);
        assert_eq!(layout.total_slots, 6);
        assert!(!layout.is_zst);

        // #[repr(C, align(16))] struct A { a: u8, b: i32 } -> size=16, align=16, off=(0,4)
        let align16 = ReprSpec {
            kind: ReprKind::C,
            packed: None,
            align: Some(16),
            int_repr: None,
        };
        let l_align16 = LayoutEngine::compute_struct_layout(
            align16,
            &[f(TypeId::U8), f(TypeId::I32)],
            LayoutOptions::default(),
        )
        .unwrap();
        assert_eq!(l_align16.size_bytes, 16);
        assert_eq!(l_align16.align_bytes, 16);
        assert_eq!(l_align16.field_offsets, vec![0, 4]);
    }

    #[test]
    fn test_repr_c_packed_1_and_2_match_rustc() {
        let fields = [f(TypeId::U8), f(TypeId::I32), f(TypeId::U8), f(TypeId::I64)];

        let p1 = ReprSpec {
            kind: ReprKind::C,
            packed: Some(1),
            align: None,
            int_repr: None,
        };
        let l1 =
            LayoutEngine::compute_struct_layout(p1, &fields, LayoutOptions::default()).unwrap();
        assert_eq!(l1.size_bytes, 14);
        assert_eq!(l1.align_bytes, 1);
        assert_eq!(l1.field_offsets, vec![0, 1, 5, 6]);

        let p2 = ReprSpec {
            kind: ReprKind::C,
            packed: Some(2),
            align: None,
            int_repr: None,
        };
        let l2 =
            LayoutEngine::compute_struct_layout(p2, &fields, LayoutOptions::default()).unwrap();
        assert_eq!(l2.size_bytes, 16);
        assert_eq!(l2.align_bytes, 2);
        assert_eq!(l2.field_offsets, vec![0, 2, 6, 8]);
    }

    #[test]
    fn test_repr_rust_reordering_and_original_index_mapping_match_rustc() {
        // struct RustReordered { a: u8, b: i32, c: u8, d: i64 } -> size=16, align=8, off=(12,8,13,0)
        let fields = [f(TypeId::U8), f(TypeId::I32), f(TypeId::U8), f(TypeId::I64)];
        let layout = LayoutEngine::compute_struct_layout(
            ReprSpec::rust(),
            &fields,
            LayoutOptions::default(),
        )
        .unwrap();
        assert_eq!(layout.size_bytes, 16);
        assert_eq!(layout.align_bytes, 8);
        assert_eq!(layout.field_offsets, vec![12, 8, 13, 0]);
        assert_eq!(layout.field_slots, vec![3, 2, 3, 0]);

        // #[repr(packed(2))] on repr(Rust) -> size=14, align=2, off=(12,0,13,4)
        let rp2 = ReprSpec {
            kind: ReprKind::Rust,
            packed: Some(2),
            align: None,
            int_repr: None,
        };
        let l_rp2 =
            LayoutEngine::compute_struct_layout(rp2, &fields, LayoutOptions::default()).unwrap();
        assert_eq!(l_rp2.size_bytes, 14);
        assert_eq!(l_rp2.align_bytes, 2);
        assert_eq!(l_rp2.field_offsets, vec![12, 0, 13, 4]);

        // Legacy decl-order compatibility mode preserves declaration order.
        let l_decl = LayoutEngine::compute_struct_layout(
            ReprSpec::rust(),
            &[f(TypeId::I32), f(TypeId::I64), f(TypeId::I32)],
            LayoutOptions {
                preserve_decl_order: true,
            },
        )
        .unwrap();
        assert_eq!(l_decl.field_offsets, vec![0, 8, 16]);
        assert_eq!(l_decl.size_bytes, 24);
    }

    #[test]
    fn test_repr_transparent_valid_and_invalid() {
        let fields = [f(TypeId::UNIT), f(TypeId::I32), f(TypeId::NEVER)];
        let layout = LayoutEngine::compute_struct_layout(
            ReprSpec::transparent(),
            &fields,
            LayoutOptions::default(),
        )
        .unwrap();
        assert_eq!(layout.size_bytes, 4);
        assert_eq!(layout.align_bytes, 4);
        assert_eq!(layout.field_offsets, vec![0, 0, 0]);
        assert!(!layout.is_zst);

        let all_zst = [f(TypeId::UNIT), f(TypeId::NEVER)];
        let zst_layout = LayoutEngine::compute_struct_layout(
            ReprSpec::transparent(),
            &all_zst,
            LayoutOptions::default(),
        )
        .unwrap();
        assert_eq!(zst_layout.size_bytes, 0);
        assert_eq!(zst_layout.align_bytes, 1);
        assert!(zst_layout.is_zst);

        let err = LayoutEngine::compute_struct_layout(
            ReprSpec::transparent(),
            &[f(TypeId::I32), f(TypeId::U8)],
            LayoutOptions::default(),
        )
        .unwrap_err();
        assert!(err.contains("more than one non-zero-sized field"));
    }

    #[test]
    fn test_zst_structs() {
        let empty =
            LayoutEngine::compute_struct_layout(ReprSpec::c(), &[], LayoutOptions::default())
                .unwrap();
        assert_eq!(empty.size_bytes, 0);
        assert_eq!(empty.align_bytes, 1);
        assert_eq!(empty.total_slots, 0);
        assert!(empty.is_zst);

        let empty_align16 = LayoutEngine::compute_struct_layout(
            ReprSpec {
                kind: ReprKind::C,
                packed: None,
                align: Some(16),
                int_repr: None,
            },
            &[],
            LayoutOptions::default(),
        )
        .unwrap();
        assert_eq!(empty_align16.size_bytes, 0);
        assert_eq!(empty_align16.align_bytes, 16);
        assert!(empty_align16.is_zst);
    }

    #[test]
    fn test_union_overlapping_layout_and_union_def() {
        // #[repr(C)] union U { a: u8, b: i32, c: [u8; 5] } -> size=8, align=4
        let inputs = [
            f(TypeId::U8),
            f(TypeId::I32),
            FieldLayoutInput::new(TypeId::UNKNOWN, 5, 1),
        ];
        let u = LayoutEngine::compute_union_layout(ReprSpec::c(), &inputs).unwrap();
        assert_eq!(u.size_bytes, 8);
        assert_eq!(u.align_bytes, 4);
        assert_eq!(u.field_offsets, vec![0, 0, 0]);
        assert_eq!(u.field_slots, vec![0, 0, 0]);
        assert_eq!(u.total_slots, 2);

        let udef = UnionDef {
            name: SymbolId(1),
            name_span: Span::new(0, 1),
            repr: ReprSpec::c(),
            fields: vec![
                UnionFieldDef {
                    name: SymbolId(2),
                    ty: TypeId::U8,
                    span: Span::new(2, 3),
                },
                UnionFieldDef {
                    name: SymbolId(3),
                    ty: TypeId::I64,
                    span: Span::new(4, 5),
                },
            ],
            size_bytes: 0,
            align_bytes: 0,
            total_slots: 0,
            is_copy: true,
            span: Span::new(0, 6),
        };
        let ul = udef.compute_layout(&|_| None).unwrap();
        assert_eq!(ul.size_bytes, 8);
        assert_eq!(ul.align_bytes, 8);
        assert_eq!(ul.field_offsets, vec![0, 0]);
    }

    #[test]
    fn test_enum_layouts_c_like_and_payload_match_rustc() {
        // #[repr(u8)] enum E { A, B, C } -> size=1, align=1
        let repr_u8 = ReprSpec {
            kind: ReprKind::Rust,
            packed: None,
            align: None,
            int_repr: Some(ReprInt::U8),
        };
        let eu8 = LayoutEngine::compute_enum_layout(repr_u8, &[&[], &[], &[]]).unwrap();
        assert_eq!(eu8.size_bytes, 1);
        assert_eq!(eu8.align_bytes, 1);
        assert_eq!(eu8.tag_size_bytes, 1);
        assert_eq!(eu8.max_payload_size_bytes, 0);

        // #[repr(u16)] enum E { A, B } -> size=2, align=2
        let repr_u16 = ReprSpec {
            kind: ReprKind::Rust,
            packed: None,
            align: None,
            int_repr: Some(ReprInt::U16),
        };
        let eu16 = LayoutEngine::compute_enum_layout(repr_u16, &[&[], &[]]).unwrap();
        assert_eq!(eu16.size_bytes, 2);
        assert_eq!(eu16.align_bytes, 2);
        assert_eq!(eu16.tag_size_bytes, 2);

        // #[repr(C, u8)] enum E { A(u8), B(i32) } -> size=8, align=4, tag_off=0, payload_off=4
        let repr_c_u8 = ReprSpec {
            kind: ReprKind::C,
            packed: None,
            align: None,
            int_repr: Some(ReprInt::U8),
        };
        let v_a = [f(TypeId::U8)];
        let v_b = [f(TypeId::I32)];
        let ec_u8 = LayoutEngine::compute_enum_layout(repr_c_u8, &[&v_a, &v_b]).unwrap();
        assert_eq!(ec_u8.size_bytes, 8);
        assert_eq!(ec_u8.align_bytes, 4);
        assert_eq!(ec_u8.tag_offset_bytes, 0);
        assert_eq!(ec_u8.payload_offset_bytes, 4);
        assert_eq!(ec_u8.max_payload_size_bytes, 4);

        // #[repr(C)] enum E { A(u8), B(i32) } -> size=8, align=4, tag=4B
        let ec = LayoutEngine::compute_enum_layout(ReprSpec::c(), &[&v_a, &v_b]).unwrap();
        assert_eq!(ec.size_bytes, 8);
        assert_eq!(ec.align_bytes, 4);
        assert_eq!(ec.tag_size_bytes, 4);
        assert_eq!(ec.payload_offset_bytes, 4);

        // Zero-variant enum with explicit repr(u8) is invalid.
        assert!(LayoutEngine::compute_enum_layout(repr_u8, &[]).is_err());
        // Zero-variant default Rust enum is uninhabited ZST.
        let empty = LayoutEngine::compute_enum_layout(ReprSpec::rust(), &[]).unwrap();
        assert_eq!(empty.size_bytes, 0);
        assert!(empty.is_zst);
    }

    #[test]
    fn test_overflow_guards() {
        let huge = [
            FieldLayoutInput::new(TypeId::UNKNOWN, u32::MAX - 4, 8),
            f(TypeId::I64),
        ];
        assert!(LayoutEngine::compute_struct_layout(ReprSpec::c(), &huge, LayoutOptions::default()).is_err());
        assert!(LayoutEngine::align_up(u32::MAX, 8).is_err());
        assert!(LayoutEngine::align_up(16, 3).is_err());
    }
}
