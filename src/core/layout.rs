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
/// - Fat pointers (`STR` / `BYTES` / `&dyn` / `&mut dyn` / `*const dyn` / `*mut dyn`): `(16, 8)`
/// - Rux heap descriptors (`STRING` / `VEC` / `MAP`): `(16, 8)` (4-slot descriptor)
pub fn primitive_size_align(ty: TypeId) -> Option<(u32, u32)> {
    // `Pin<P>` is `#[repr(transparent)]`, delegating layout directly to `P`.
    if let Some(inner) = ty.pin_inner_ty() {
        return primitive_size_align(inner);
    }
    // Check dynamic trait and slice fat pointers before thin references/raw pointers so
    // `&dyn`/`&mut dyn`/`*const dyn`/`*mut dyn` and `&[T]`/`&mut [T]`/`*const [T]`/`*mut [T]`
    // resolve to 16 bytes.
    if ty.is_dyn_fat_ptr() || ty.is_slice_fat_ptr() {
        return Some((16, 8));
    }
    // Check explicit thin references, raw pointers, and function pointers before `classify()`,
    // because `classify()` strips leading references.
    if ty.is_explicit_ref() || ty.is_raw_ptr() || ty.is_fn_ptr() {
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

impl TypeId {
    /// Returns default `(size_bytes, align_bytes)` for built-in/primitive/pointer `TypeId`s.
    ///
    /// Unnormalized `AssocProj`, `ImplTrait`, and `Self` safely return `None`.
    #[inline]
    pub fn default_size_align(self) -> Option<(u32, u32)> {
        primitive_size_align(self)
    }
}

/// Resolves any `TypeId` (including nested arrays and user composites) via `query`.
pub fn resolve_type_size_align(ty: TypeId, query: &dyn TypeLayoutQuery) -> Option<(u32, u32)> {
    if let Some(inner) = ty.pin_inner_ty() {
        return resolve_type_size_align(inner, query);
    }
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
#[path = "tests/layout_tests.rs"]
mod tests;
