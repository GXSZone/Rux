//! # DP1 `core::cold_meta` — Cold Metadata Pool for `AstTable`
//!
//! Keeps hot 16-byte POD expression/statement nodes and `AstTable` headers compact by
//! storing out-of-line constant pools and future cold extension tables with zero upfront
//! heap allocation (`Vec::new()`).

use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
use crate::core::{ExprId, Span, StructFieldDef, SymbolId, SymbolInterner};
use std::collections::HashMap;

/// Compiler-known language items registered via `#[lang = "..."]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LangItem {
    Sized,
    Copy,
    Clone,
    DropInPlace,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    PartialOrd,
    Index,
    IndexMut,
    Deref,
    DerefMut,
    Panic,
    PanicFmt,
    EhPersonality,
    Start,
    PhantomData,
    ManuallyDrop,
}

impl LangItem {
    /// Parses a canonical `#[lang = "..."]` attribute name into a [`LangItem`].
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "sized" => Some(Self::Sized),
            "copy" => Some(Self::Copy),
            "clone" => Some(Self::Clone),
            "drop_in_place" => Some(Self::DropInPlace),
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "rem" => Some(Self::Rem),
            "eq" => Some(Self::Eq),
            "partial_ord" => Some(Self::PartialOrd),
            "index" => Some(Self::Index),
            "index_mut" => Some(Self::IndexMut),
            "deref" => Some(Self::Deref),
            "deref_mut" => Some(Self::DerefMut),
            "panic" => Some(Self::Panic),
            "panic_fmt" => Some(Self::PanicFmt),
            "eh_personality" => Some(Self::EhPersonality),
            "start" => Some(Self::Start),
            "phantom_data" => Some(Self::PhantomData),
            "manually_drop" => Some(Self::ManuallyDrop),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Sized => 0,
            Self::Copy => 1,
            Self::Clone => 2,
            Self::DropInPlace => 3,
            Self::Add => 4,
            Self::Sub => 5,
            Self::Mul => 6,
            Self::Div => 7,
            Self::Rem => 8,
            Self::Eq => 9,
            Self::PartialOrd => 10,
            Self::Index => 11,
            Self::IndexMut => 12,
            Self::Deref => 13,
            Self::DerefMut => 14,
            Self::Panic => 15,
            Self::PanicFmt => 16,
            Self::EhPersonality => 17,
            Self::Start => 18,
            Self::PhantomData => 19,
            Self::ManuallyDrop => 20,
        }
    }
}

/// Function inlining preference parsed from `#[inline(always)]` / `#[inline(never)]`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum InlineHint {
    #[default]
    None,
    Always,
    Never,
}

impl InlineHint {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Always => 1,
            Self::Never => 2,
        }
    }
}

/// Operand direction qualifier for `core::arch::asm!` inline assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmDir {
    In,
    Out,
    InOut,
    LateOut,
}

impl AsmDir {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::In => 0,
            Self::Out => 1,
            Self::InOut => 2,
            Self::LateOut => 3,
        }
    }
}

/// Behavioral option flags parsed from `options(...)` in `core::arch::asm!`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AsmOptions {
    pub nomem: bool,
    pub nostack: bool,
    pub preserves_flags: bool,
    pub readonly: bool,
    pub pure: bool,
}

/// Single operand descriptor in an `InlineAsmSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmOperand {
    pub dir: AsmDir,
    pub fixed_reg: Option<String>,
    pub expr: ExprId,
    pub out_target: Option<SymbolId>,
}

/// Out-of-line inline assembly descriptor stored in `AstColdMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineAsmSpec {
    pub template: String,
    pub operands: Vec<AsmOperand>,
    pub options: AsmOptions,
}

/// Union declaration descriptor stored in cold metadata (`AstColdMeta`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnionDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub fields: Vec<StructFieldDef>,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u32,
    pub repr: ReprSpec,
    pub span: Span,
}

const CRATE_FLAG_NO_STD: u8 = 1 << 0;
const CRATE_FLAG_NO_MAIN: u8 = 1 << 1;

/// Cold metadata storage attached to `AstTable`.
///
/// All backing vectors initialize empty with zero heap allocation until populated.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AstColdMeta {
    /// Interned IEEE-754 bit patterns (`f64::to_bits`, or zero-extended `f32::to_bits`).
    pub float_consts: Vec<u64>,
    /// Reserved cold attribute payload pool for upcoming syntax/macro waves.
    pub attr_blobs: Vec<u64>,
    /// Reserved cold generic/lifetime span table for upcoming type-system waves.
    pub cold_spans: Vec<u32>,
    /// Representation specs indexed by `struct_idx`.
    pub struct_reprs: Vec<ReprSpec>,
    /// Representation specs indexed by `enum_idx`.
    pub enum_reprs: Vec<ReprSpec>,
    /// Declared union types indexed by `TypeKind::Union(idx)`.
    pub unions: Vec<UnionDef>,
    /// Per-function `unsafe` qualifiers indexed by `fn_idx`.
    pub fn_is_unsafe: Vec<bool>,
    /// Out-of-line `core::arch::asm!` descriptors indexed by `ExprView::InlineAsm(idx)`.
    pub inline_asms: Vec<InlineAsmSpec>,
    /// Packed crate-level `#![no_std]` / `#![no_main]` flags.
    crate_flags: u8,
    /// Crate-level `#![feature(...)]` entries.
    features: Vec<String>,
    /// Registered `#[lang = "..."]` item symbols.
    pub lang_items: HashMap<LangItem, SymbolId>,
    /// Per-function `#[inline(...)]` hints indexed by `fn_idx`.
    pub fn_inline_hints: Vec<InlineHint>,
    /// Per-function `#[cold]` flags indexed by `fn_idx`.
    pub fn_is_cold: Vec<bool>,
    /// Per-function intrinsic flags indexed by `fn_idx`.
    pub fn_is_intrinsic: Vec<bool>,
}

impl AstColdMeta {
    /// Creates an empty cold metadata pool with zero upfront heap allocation.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn struct_repr(&self, struct_idx: usize) -> ReprSpec {
        self.struct_reprs
            .get(struct_idx)
            .copied()
            .unwrap_or_else(|| ReprSpec::of(ReprKind::Rust))
    }

    pub fn set_struct_repr(&mut self, struct_idx: usize, repr: ReprSpec) {
        if self.struct_reprs.len() <= struct_idx {
            self.struct_reprs
                .resize(struct_idx + 1, ReprSpec::of(ReprKind::Rust));
        }
        self.struct_reprs[struct_idx] = repr;
    }

    #[inline]
    pub fn enum_repr(&self, enum_idx: usize) -> ReprSpec {
        self.enum_reprs
            .get(enum_idx)
            .copied()
            .unwrap_or_else(|| ReprSpec::of(ReprKind::Rust))
    }

    pub fn set_enum_repr(&mut self, enum_idx: usize, repr: ReprSpec) {
        if self.enum_reprs.len() <= enum_idx {
            self.enum_reprs
                .resize(enum_idx + 1, ReprSpec::of(ReprKind::Rust));
        }
        self.enum_reprs[enum_idx] = repr;
    }

    #[inline]
    pub fn union_def(&self, union_idx: usize) -> Option<&UnionDef> {
        self.unions.get(union_idx)
    }

    #[inline]
    pub fn find_union_index(&self, name: SymbolId) -> Option<usize> {
        self.unions.iter().position(|u| u.name == name)
    }

    #[inline]
    pub(super) fn last_union_span_end(&self) -> Option<u32> {
        self.unions.last().map(|u| u.span.end)
    }

    pub(super) fn append_union_interface_stream(
        &self,
        symbols: &SymbolInterner,
        out: &mut Vec<u8>,
    ) {
        for udef in &self.unions {
            let uname = symbols.resolve(udef.name).as_bytes();
            out.extend_from_slice(&(uname.len() as u32).to_le_bytes());
            out.extend_from_slice(uname);
            out.extend_from_slice(&udef.size_bytes.to_le_bytes());
            out.extend_from_slice(&udef.align_bytes.to_le_bytes());
            Self::append_repr_bytes(out, udef.repr);
            out.extend_from_slice(&(udef.fields.len() as u32).to_le_bytes());
            for field in &udef.fields {
                let fname = symbols.resolve(field.name).as_bytes();
                out.extend_from_slice(&(fname.len() as u32).to_le_bytes());
                out.extend_from_slice(fname);
                out.extend_from_slice(&field.ty.0.to_le_bytes());
                out.extend_from_slice(&field.offset_bytes.to_le_bytes());
            }
        }
    }

    pub fn push_union(&mut self, def: UnionDef) -> usize {
        let idx = self.unions.len();
        self.unions.push(def);
        idx
    }

    #[inline]
    pub fn fn_is_unsafe(&self, fn_idx: usize) -> bool {
        self.fn_is_unsafe.get(fn_idx).copied().unwrap_or(false)
    }

    pub fn set_fn_unsafe(&mut self, fn_idx: usize, is_unsafe: bool) {
        if self.fn_is_unsafe.len() <= fn_idx {
            self.fn_is_unsafe.resize(fn_idx + 1, false);
        }
        self.fn_is_unsafe[fn_idx] = is_unsafe;
    }

    /// Marks the crate as `#![no_std]`.
    #[inline]
    pub fn set_no_std(&mut self, enabled: bool) {
        if enabled {
            self.crate_flags |= CRATE_FLAG_NO_STD;
        } else {
            self.crate_flags &= !CRATE_FLAG_NO_STD;
        }
    }

    /// Returns whether `#![no_std]` is enabled.
    #[inline]
    pub fn is_no_std(&self) -> bool {
        (self.crate_flags & CRATE_FLAG_NO_STD) != 0
    }

    /// Marks the crate as `#![no_main]`.
    #[inline]
    pub fn set_no_main(&mut self, enabled: bool) {
        if enabled {
            self.crate_flags |= CRATE_FLAG_NO_MAIN;
        } else {
            self.crate_flags &= !CRATE_FLAG_NO_MAIN;
        }
    }

    /// Returns whether `#![no_main]` is enabled.
    #[inline]
    pub fn is_no_main(&self) -> bool {
        (self.crate_flags & CRATE_FLAG_NO_MAIN) != 0
    }

    /// Registers a `#![feature(...)]` flag if not already present.
    pub fn add_feature(&mut self, feature: String) {
        if !self.features.iter().any(|f| f == &feature) {
            self.features.push(feature);
        }
    }

    /// Returns whether `feature` is registered via `#![feature(...)]`.
    #[inline]
    pub fn has_feature(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }

    /// Returns all registered `#![feature(...)]` flags in declaration order.
    #[inline]
    pub fn features(&self) -> &[String] {
        &self.features
    }

    /// Registers a `#[lang = "..."]` item symbol.
    #[inline]
    pub fn set_lang_item(&mut self, item: LangItem, sym: SymbolId) {
        self.lang_items.insert(item, sym);
    }

    /// Resolves the symbol registered for `item`, if any.
    #[inline]
    pub fn lang_item(&self, item: LangItem) -> Option<SymbolId> {
        self.lang_items.get(&item).copied()
    }

    /// Returns whether `sym` is registered as any `#[lang = "..."]` item.
    #[inline]
    pub fn is_lang_item_symbol(&self, sym: SymbolId) -> bool {
        self.lang_items.values().any(|&s| s == sym)
    }

    pub(super) fn append_crate_interface_stream(
        &self,
        symbols: &SymbolInterner,
        out: &mut Vec<u8>,
    ) {
        out.push(u8::from(self.is_no_std()));
        out.push(u8::from(self.is_no_main()));
        out.extend_from_slice(&(self.features.len() as u32).to_le_bytes());
        for feat in &self.features {
            let fb = feat.as_bytes();
            out.extend_from_slice(&(fb.len() as u32).to_le_bytes());
            out.extend_from_slice(fb);
        }
        let mut sorted_lang: Vec<(u8, SymbolId)> = self
            .lang_items
            .iter()
            .map(|(item, &sym)| (item.as_u8(), sym))
            .collect();
        sorted_lang.sort_unstable_by_key(|&(tag, sym)| (tag, sym.0));
        out.extend_from_slice(&(sorted_lang.len() as u32).to_le_bytes());
        for (tag, sym) in sorted_lang {
            out.push(tag);
            let sbytes = symbols.resolve(sym).as_bytes();
            out.extend_from_slice(&(sbytes.len() as u32).to_le_bytes());
            out.extend_from_slice(sbytes);
        }
    }

    /// Returns the inline hint for `fn_idx`, defaulting to [`InlineHint::None`].
    #[inline]
    pub fn fn_inline_hint(&self, fn_idx: usize) -> InlineHint {
        self.fn_inline_hints
            .get(fn_idx)
            .copied()
            .unwrap_or(InlineHint::None)
    }

    /// Sets the inline hint for `fn_idx`, growing the backing vector on demand.
    pub fn set_fn_inline_hint(&mut self, fn_idx: usize, hint: InlineHint) {
        if self.fn_inline_hints.len() <= fn_idx {
            self.fn_inline_hints.resize(fn_idx + 1, InlineHint::None);
        }
        self.fn_inline_hints[fn_idx] = hint;
    }

    /// Returns whether `fn_idx` is marked `#[cold]`.
    #[inline]
    pub fn fn_is_cold(&self, fn_idx: usize) -> bool {
        self.fn_is_cold.get(fn_idx).copied().unwrap_or(false)
    }

    /// Marks whether `fn_idx` has `#[cold]`, growing the backing vector on demand.
    pub fn set_fn_cold(&mut self, fn_idx: usize, is_cold: bool) {
        if self.fn_is_cold.len() <= fn_idx {
            self.fn_is_cold.resize(fn_idx + 1, false);
        }
        self.fn_is_cold[fn_idx] = is_cold;
    }

    /// Returns whether `fn_idx` is an intrinsic function.
    #[inline]
    pub fn fn_is_intrinsic(&self, fn_idx: usize) -> bool {
        self.fn_is_intrinsic.get(fn_idx).copied().unwrap_or(false)
    }

    /// Marks whether `fn_idx` is an intrinsic function, growing the backing vector on demand.
    pub fn set_fn_intrinsic(&mut self, fn_idx: usize, is_intrinsic: bool) {
        if self.fn_is_intrinsic.len() <= fn_idx {
            self.fn_is_intrinsic.resize(fn_idx + 1, false);
        }
        self.fn_is_intrinsic[fn_idx] = is_intrinsic;
    }

    pub(super) fn append_repr_bytes(out: &mut Vec<u8>, repr: ReprSpec) {
        out.push(match repr.kind {
            ReprKind::Rust => 0,
            ReprKind::C => 1,
            ReprKind::Transparent => 2,
        });
        match repr.packed {
            Some(p) => {
                out.push(1);
                out.extend_from_slice(&p.to_le_bytes());
            }
            None => out.push(0),
        }
        match repr.align {
            Some(a) => {
                out.push(1);
                out.extend_from_slice(&a.to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(match repr.int_repr {
            None => 0,
            Some(ReprInt::U8) => 1,
            Some(ReprInt::I8) => 2,
            Some(ReprInt::U16) => 3,
            Some(ReprInt::I16) => 4,
            Some(ReprInt::U32) => 5,
            Some(ReprInt::I32) => 6,
            Some(ReprInt::U64) => 7,
            Some(ReprInt::I64) => 8,
            Some(ReprInt::Usize) => 9,
            Some(ReprInt::Isize) => 10,
        });
    }

    /// Interns an IEEE-754 bit pattern into `float_consts`, preserving exact bit identity
    /// (so `+0.0`, `-0.0`, and distinct NaN payloads never collide).
    pub fn intern_float(&mut self, bits: u64) -> u32 {
        if let Some(pos) = self.float_consts.iter().position(|&existing| existing == bits) {
            return u32::try_from(pos).expect("Float constant pool exceeded u32 index space");
        }
        let idx = u32::try_from(self.float_consts.len())
            .expect("Float constant pool exceeded u32 index space");
        self.float_consts.push(bits);
        idx
    }

    /// Resolves the interned 64-bit IEEE-754 pattern for a `FloatLit` pool index.
    #[inline]
    pub fn float_bits(&self, pool_idx: u32) -> Option<u64> {
        self.float_consts.get(pool_idx as usize).copied()
    }

    /// Interns a 64-bit integer bit pattern into `attr_blobs`, deduplicating identical patterns.
    pub fn intern_int64(&mut self, bits: u64) -> u32 {
        if let Some(pos) = self.attr_blobs.iter().position(|&existing| existing == bits) {
            return u32::try_from(pos).expect("Int64 constant pool exceeded u32 index space");
        }
        let idx = u32::try_from(self.attr_blobs.len())
            .expect("Int64 constant pool exceeded u32 index space");
        self.attr_blobs.push(bits);
        idx
    }

    /// Resolves the interned 64-bit integer pattern for an `Int64Lit` pool index.
    #[inline]
    pub fn int64_bits(&self, pool_idx: u32) -> Option<u64> {
        self.attr_blobs.get(pool_idx as usize).copied()
    }

    /// Appends an out-of-line `InlineAsmSpec` and returns its pool index for `ExprView::InlineAsm`.
    pub fn push_inline_asm(&mut self, spec: InlineAsmSpec) -> u32 {
        let idx = u32::try_from(self.inline_asms.len())
            .expect("InlineAsm pool exceeded u32 index space");
        self.inline_asms.push(spec);
        idx
    }

    /// Resolves an out-of-line `InlineAsmSpec` by pool index.
    #[inline]
    pub fn inline_asm(&self, asm_idx: u32) -> Option<&InlineAsmSpec> {
        self.inline_asms.get(asm_idx as usize)
    }

    pub(super) fn append_inline_asm_bytes(out: &mut Vec<u8>, spec: &InlineAsmSpec) {
        let tmpl = spec.template.as_bytes();
        out.extend_from_slice(&(tmpl.len() as u32).to_le_bytes());
        out.extend_from_slice(tmpl);
        out.push(u8::from(spec.options.nomem));
        out.push(u8::from(spec.options.nostack));
        out.push(u8::from(spec.options.preserves_flags));
        out.push(u8::from(spec.options.readonly));
        out.push(u8::from(spec.options.pure));
        out.extend_from_slice(&(spec.operands.len() as u32).to_le_bytes());
        for op in &spec.operands {
            out.push(op.dir.as_u8());
            match &op.fixed_reg {
                Some(reg) => {
                    out.push(1);
                    let rb = reg.as_bytes();
                    out.extend_from_slice(&(rb.len() as u32).to_le_bytes());
                    out.extend_from_slice(rb);
                }
                None => out.push(0),
            }
            out.extend_from_slice(&op.expr.0.to_le_bytes());
            match op.out_target {
                Some(sym) => {
                    out.push(1);
                    out.extend_from_slice(&sym.0.to_le_bytes());
                }
                None => out.push(0),
            }
        }
    }

    fn append_u64_pool(out: &mut Vec<u8>, vals: &[u64]) {
        out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn append_repr_pool(out: &mut Vec<u8>, reprs: &[ReprSpec]) {
        out.extend_from_slice(&(reprs.len() as u32).to_le_bytes());
        for &repr in reprs {
            Self::append_repr_bytes(out, repr);
        }
    }

    fn append_union_bytes(out: &mut Vec<u8>, u: &UnionDef) {
        out.extend_from_slice(&u.name.0.to_le_bytes());
        out.extend_from_slice(&u.size_bytes.to_le_bytes());
        out.extend_from_slice(&u.align_bytes.to_le_bytes());
        Self::append_repr_bytes(out, u.repr);
        out.extend_from_slice(&(u.fields.len() as u32).to_le_bytes());
        for f in &u.fields {
            out.extend_from_slice(&f.name.0.to_le_bytes());
            out.extend_from_slice(&f.ty.0.to_le_bytes());
            out.extend_from_slice(&f.offset_bytes.to_le_bytes());
        }
    }

    /// Appends canonical cold metadata bytes into a semantic hash stream.
    pub(super) fn append_semantic_stream(&self, out: &mut Vec<u8>) {
        if self.float_consts.is_empty()
            && self.attr_blobs.is_empty()
            && self.cold_spans.is_empty()
            && self.struct_reprs.is_empty()
            && self.enum_reprs.is_empty()
            && self.unions.is_empty()
            && self.fn_is_unsafe.is_empty()
            && self.inline_asms.is_empty()
            && self.crate_flags == 0
            && self.features.is_empty()
            && self.lang_items.is_empty()
            && self.fn_inline_hints.is_empty()
            && self.fn_is_cold.is_empty()
            && self.fn_is_intrinsic.is_empty()
        {
            return;
        }
        out.push(b'M');
        Self::append_u64_pool(out, &self.float_consts);
        Self::append_u64_pool(out, &self.attr_blobs);
        out.extend_from_slice(&(self.cold_spans.len() as u32).to_le_bytes());
        for &sp in &self.cold_spans {
            out.extend_from_slice(&sp.to_le_bytes());
        }
        Self::append_repr_pool(out, &self.struct_reprs);
        Self::append_repr_pool(out, &self.enum_reprs);
        out.extend_from_slice(&(self.unions.len() as u32).to_le_bytes());
        for u in &self.unions {
            Self::append_union_bytes(out, u);
        }
        out.extend_from_slice(&(self.fn_is_unsafe.len() as u32).to_le_bytes());
        for &u in &self.fn_is_unsafe {
            out.push(u8::from(u));
        }
        out.extend_from_slice(&(self.inline_asms.len() as u32).to_le_bytes());
        for spec in &self.inline_asms {
            Self::append_inline_asm_bytes(out, spec);
        }
        out.push(u8::from(self.is_no_std()));
        out.push(u8::from(self.is_no_main()));
        out.extend_from_slice(&(self.features.len() as u32).to_le_bytes());
        for feat in &self.features {
            let fb = feat.as_bytes();
            out.extend_from_slice(&(fb.len() as u32).to_le_bytes());
            out.extend_from_slice(fb);
        }
        let mut sorted_lang: Vec<(u8, u32)> = self
            .lang_items
            .iter()
            .map(|(item, sym)| (item.as_u8(), sym.0))
            .collect();
        sorted_lang.sort_unstable();
        out.extend_from_slice(&(sorted_lang.len() as u32).to_le_bytes());
        for (tag, sym_id) in sorted_lang {
            out.push(tag);
            out.extend_from_slice(&sym_id.to_le_bytes());
        }
        out.extend_from_slice(&(self.fn_inline_hints.len() as u32).to_le_bytes());
        for &hint in &self.fn_inline_hints {
            out.push(hint.as_u8());
        }
        out.extend_from_slice(&(self.fn_is_cold.len() as u32).to_le_bytes());
        for &c in &self.fn_is_cold {
            out.push(u8::from(c));
        }
        out.extend_from_slice(&(self.fn_is_intrinsic.len() as u32).to_le_bytes());
        for &i in &self.fn_is_intrinsic {
            out.push(u8::from(i));
        }
    }

    /// Returns total allocated heap capacity in bytes across all cold metadata vectors.
    #[inline]
    #[cfg(test)]
    pub(super) fn heap_bytes(&self) -> usize {
        self.float_consts.capacity() * std::mem::size_of::<u64>()
            + self.attr_blobs.capacity() * std::mem::size_of::<u64>()
            + self.cold_spans.capacity() * std::mem::size_of::<u32>()
            + self.struct_reprs.capacity() * std::mem::size_of::<ReprSpec>()
            + self.enum_reprs.capacity() * std::mem::size_of::<ReprSpec>()
            + self.unions.capacity() * std::mem::size_of::<UnionDef>()
            + self.fn_is_unsafe.capacity() * std::mem::size_of::<bool>()
            + self.inline_asms.capacity() * std::mem::size_of::<InlineAsmSpec>()
            + self.features.capacity() * std::mem::size_of::<String>()
            + self.lang_items.capacity() * std::mem::size_of::<(LangItem, SymbolId)>()
            + self.fn_inline_hints.capacity() * std::mem::size_of::<InlineHint>()
            + self.fn_is_cold.capacity() * std::mem::size_of::<bool>()
            + self.fn_is_intrinsic.capacity() * std::mem::size_of::<bool>()
    }

    /// Releases all cold backing allocations and returns the reclaimed byte count.
    #[cfg(test)]
    fn reclaim(&mut self) -> usize {
        let before = self.heap_bytes();
        self.float_consts.clear();
        self.float_consts.shrink_to_fit();
        self.attr_blobs.clear();
        self.attr_blobs.shrink_to_fit();
        self.cold_spans.clear();
        self.cold_spans.shrink_to_fit();
        self.struct_reprs.clear();
        self.struct_reprs.shrink_to_fit();
        self.enum_reprs.clear();
        self.enum_reprs.shrink_to_fit();
        self.unions.clear();
        self.unions.shrink_to_fit();
        self.fn_is_unsafe.clear();
        self.fn_is_unsafe.shrink_to_fit();
        self.inline_asms.clear();
        self.inline_asms.shrink_to_fit();
        self.features.clear();
        self.features.shrink_to_fit();
        self.lang_items.clear();
        self.lang_items.shrink_to_fit();
        self.fn_inline_hints.clear();
        self.fn_inline_hints.shrink_to_fit();
        self.fn_is_cold.clear();
        self.fn_is_cold.shrink_to_fit();
        self.fn_is_intrinsic.clear();
        self.fn_is_intrinsic.shrink_to_fit();
        let after = self.heap_bytes();
        before.saturating_sub(after)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cold_meta_zero_alloc_default_and_exact_bit_interning() {
        let mut cold = AstColdMeta::default();
        assert_eq!(cold.heap_bytes(), 0);
        assert_eq!(cold.float_consts.capacity(), 0);

        let pos_zero = 0.0f64.to_bits();
        let neg_zero = (-0.0f64).to_bits();
        let pi = std::f64::consts::PI.to_bits();

        let idx0 = cold.intern_float(pos_zero);
        let idx1 = cold.intern_float(neg_zero);
        let idx2 = cold.intern_float(pi);
        let idx0_dup = cold.intern_float(pos_zero);
        let idx1_dup = cold.intern_float(neg_zero);

        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(idx2, 2);
        assert_eq!(idx0_dup, idx0);
        assert_eq!(idx1_dup, idx1);
        assert_eq!(cold.float_bits(idx1), Some(neg_zero));
        assert_eq!(cold.float_bits(99), None);

        let mut stream_a = Vec::new();
        let mut stream_b = Vec::new();
        cold.append_semantic_stream(&mut stream_a);
        assert!(!stream_a.is_empty());

        let mut cold_reordered = AstColdMeta::new();
        cold_reordered.intern_float(neg_zero);
        cold_reordered.intern_float(pos_zero);
        cold_reordered.append_semantic_stream(&mut stream_b);
        assert_ne!(stream_a, stream_b);

        assert!(cold.reclaim() > 0);
        assert_eq!(cold.heap_bytes(), 0);
    }

    #[test]
    fn test_cold_meta_a2_repr_union_and_unsafe_flags() {
        let mut cold = AstColdMeta::new();
        assert_eq!(cold.heap_bytes(), 0);
        assert_eq!(cold.struct_repr(0), ReprSpec::of(ReprKind::Rust));
        assert_eq!(cold.enum_repr(0), ReprSpec::of(ReprKind::Rust));
        assert!(!cold.fn_is_unsafe(0));
        assert!(cold.union_def(0).is_none());

        cold.set_struct_repr(1, ReprSpec::of(ReprKind::C));
        assert_eq!(cold.struct_repr(0), ReprSpec::of(ReprKind::Rust));
        assert_eq!(cold.struct_repr(1), ReprSpec::of(ReprKind::C));

        let mut u8_repr = ReprSpec::of(ReprKind::Rust);
        u8_repr.int_repr = Some(ReprInt::U8);
        cold.set_enum_repr(0, u8_repr);
        assert_eq!(cold.enum_repr(0), u8_repr);

        let u_idx = cold.push_union(UnionDef {
            name: SymbolId(42),
            name_span: Span::new(0, 5),
            fields: vec![],
            size_bytes: 8,
            align_bytes: 8,
            total_slots: 2,
            repr: ReprSpec::of(ReprKind::C),
            span: Span::new(0, 20),
        });
        assert_eq!(u_idx, 0);
        assert_eq!(cold.union_def(0).map(|u| u.name), Some(SymbolId(42)));

        cold.set_fn_unsafe(2, true);
        assert!(!cold.fn_is_unsafe(1));
        assert!(cold.fn_is_unsafe(2));

        let mut stream = Vec::new();
        cold.append_semantic_stream(&mut stream);
        assert!(!stream.is_empty());

        assert!(cold.reclaim() > 0);
        assert_eq!(cold.heap_bytes(), 0);
    }

    #[test]
    fn test_cold_meta_a3_inline_asm_pool_and_semantic_hash() {
        let mut cold = AstColdMeta::new();
        assert_eq!(cold.heap_bytes(), 0);
        assert!(cold.inline_asm(0).is_none());

        let idx = cold.push_inline_asm(InlineAsmSpec {
            template: "nop".to_string(),
            operands: vec![AsmOperand {
                dir: AsmDir::In,
                fixed_reg: Some("rax".to_string()),
                expr: ExprId(10),
                out_target: None,
            }],
            options: AsmOptions {
                nomem: true,
                nostack: true,
                preserves_flags: false,
                readonly: false,
                pure: false,
            },
        });
        assert_eq!(idx, 0);
        let resolved = cold.inline_asm(0).expect("inline asm spec must exist");
        assert_eq!(resolved.template, "nop");
        assert_eq!(resolved.operands.len(), 1);

        let mut s1 = Vec::new();
        cold.append_semantic_stream(&mut s1);
        assert!(!s1.is_empty());

        assert!(cold.reclaim() > 0);
        assert_eq!(cold.heap_bytes(), 0);
    }

    #[test]
    fn test_cold_meta_a5_no_std_lang_items_and_fn_hints() {
        let cases = [
            ("sized", LangItem::Sized),
            ("copy", LangItem::Copy),
            ("clone", LangItem::Clone),
            ("drop_in_place", LangItem::DropInPlace),
            ("add", LangItem::Add),
            ("sub", LangItem::Sub),
            ("mul", LangItem::Mul),
            ("div", LangItem::Div),
            ("rem", LangItem::Rem),
            ("eq", LangItem::Eq),
            ("partial_ord", LangItem::PartialOrd),
            ("index", LangItem::Index),
            ("index_mut", LangItem::IndexMut),
            ("deref", LangItem::Deref),
            ("deref_mut", LangItem::DerefMut),
            ("panic", LangItem::Panic),
            ("panic_fmt", LangItem::PanicFmt),
            ("eh_personality", LangItem::EhPersonality),
            ("start", LangItem::Start),
            ("phantom_data", LangItem::PhantomData),
            ("manually_drop", LangItem::ManuallyDrop),
        ];
        for (name, expected) in cases {
            assert_eq!(LangItem::parse(name), Some(expected));
        }
        assert_eq!(LangItem::parse("unknown_item"), None);

        let mut cold = AstColdMeta::new();
        assert_eq!(cold.heap_bytes(), 0);
        assert!(!cold.is_no_std());
        assert!(!cold.is_no_main());
        assert_eq!(cold.fn_inline_hint(0), InlineHint::None);
        assert!(!cold.fn_is_cold(0));
        assert!(!cold.fn_is_intrinsic(0));
        assert_eq!(cold.lang_item(LangItem::Panic), None);

        let mut empty_stream = Vec::new();
        cold.append_semantic_stream(&mut empty_stream);
        assert!(empty_stream.is_empty());

        cold.set_no_std(true);
        cold.set_no_main(true);
        cold.add_feature("intrinsics".to_string());
        assert!(cold.is_no_std());
        assert!(cold.is_no_main());
        assert!(cold.has_feature("intrinsics"));
        cold.set_lang_item(LangItem::Panic, SymbolId(10));
        cold.set_lang_item(LangItem::Start, SymbolId(20));
        cold.set_fn_inline_hint(2, InlineHint::Always);
        cold.set_fn_inline_hint(1, InlineHint::Never);
        cold.set_fn_cold(2, true);
        cold.set_fn_intrinsic(3, true);

        assert_eq!(cold.lang_item(LangItem::Panic), Some(SymbolId(10)));
        assert_eq!(cold.fn_inline_hint(0), InlineHint::None);
        assert_eq!(cold.fn_inline_hint(1), InlineHint::Never);
        assert_eq!(cold.fn_inline_hint(2), InlineHint::Always);
        assert!(cold.fn_is_cold(2));
        assert!(!cold.fn_is_cold(1));
        assert!(cold.fn_is_intrinsic(3));
        assert!(!cold.fn_is_intrinsic(0));

        let mut s1 = Vec::new();
        cold.append_semantic_stream(&mut s1);
        assert!(!s1.is_empty());

        let mut cold_reordered = AstColdMeta::new();
        cold_reordered.set_no_std(true);
        cold_reordered.set_no_main(true);
        cold_reordered.add_feature("intrinsics".to_string());
        cold_reordered.set_lang_item(LangItem::Start, SymbolId(20));
        cold_reordered.set_lang_item(LangItem::Panic, SymbolId(10));
        cold_reordered.set_fn_inline_hint(2, InlineHint::Always);
        cold_reordered.set_fn_inline_hint(1, InlineHint::Never);
        cold_reordered.set_fn_cold(2, true);
        cold_reordered.set_fn_intrinsic(3, true);

        let mut s2 = Vec::new();
        cold_reordered.append_semantic_stream(&mut s2);
        assert_eq!(s1, s2);

        assert!(cold.reclaim() > 0);
        assert_eq!(cold.heap_bytes(), 0);
    }
}
