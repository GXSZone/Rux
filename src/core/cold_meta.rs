//! # DP1 `core::cold_meta` — Cold Metadata Pool for `AstTable`
//!
//! Keeps hot 16-byte POD expression/statement nodes and `AstTable` headers compact by
//! storing out-of-line constant pools and future cold extension tables with zero upfront
//! heap allocation (`Vec::new()`).

use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
use crate::core::{ExprId, Span, StructFieldDef, SymbolId, SymbolInterner};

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
}

impl AstColdMeta {
    /// Creates an empty cold metadata pool with zero upfront heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            float_consts: Vec::new(),
            attr_blobs: Vec::new(),
            cold_spans: Vec::new(),
            struct_reprs: Vec::new(),
            enum_reprs: Vec::new(),
            unions: Vec::new(),
            fn_is_unsafe: Vec::new(),
            inline_asms: Vec::new(),
        }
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
}
