//! # DP1 `core::pod_pool` — Deep 16B POD Node Pool (`PodPool`) and `RUXAST01` Snapshot Codec
//!
//! Extracted from `pod_ast.rs` to isolate contiguous 16B SoA backing arrays and
//! zero-deserialization `RUXAST01` binary snapshot encoding/validation behind narrow APIs.

use crate::core::cold_meta::AstColdMeta;
use crate::core::pod_ast::{
    ConstDef, EnumDef, ExprView, FnAttrFlags, FunctionDef, ImportDecl, MatchArm, PodExpr, PodStmt,
    StmtView, StructDef, TraitDef, TraitImplDef,
};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolInterner, TypeId, TypeKind};

const RUXAST_MAGIC: [u8; 8] = *b"RUXAST01";
const RUXAST_HDR_ALIGNED: usize = 48;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct PodAstHeader {
    magic: [u8; 8],
    expr_count: u32,
    stmt_count: u32,
    exprs_offset: u64,
    stmts_offset: u64,
    spans_offset: u64,
}

/// Deeply encapsulated 16B SoA node pool hiding all backing vectors behind narrow semantic queries.
#[derive(Debug, Clone)]
pub struct PodPool {
    exprs: Vec<PodExpr>,
    expr_spans: Vec<Span>,
    stmts: Vec<PodStmt>,
    stmt_spans: Vec<Span>,
    expr_lists: Vec<ExprId>,
    match_arms: Vec<MatchArm>,
    arm_mut_masks: Vec<u8>,
    arm_ref_masks: Vec<u8>,
}

impl Default for PodPool {
    fn default() -> Self {
        Self {
            exprs: Vec::with_capacity(128),
            expr_spans: Vec::with_capacity(128),
            stmts: Vec::with_capacity(64),
            stmt_spans: Vec::with_capacity(64),
            expr_lists: Vec::with_capacity(32),
            match_arms: Vec::with_capacity(16),
            arm_mut_masks: Vec::with_capacity(16),
            arm_ref_masks: Vec::with_capacity(16),
        }
    }
}

impl PodPool {
    #[inline(always)]
    pub fn push_expr(&mut self, view: ExprView, span: Span) -> ExprId {
        let id = self.exprs.len() as u32;
        self.exprs.push(PodExpr::encode(view));
        self.expr_spans.push(span);
        ExprId(id)
    }

    pub fn push_expr_list(&mut self, items: &[ExprId]) -> (u32, u16) {
        let start = self.expr_lists.len() as u32;
        self.expr_lists.extend_from_slice(items);
        (start, items.len().min(u16::MAX as usize) as u16)
    }

    pub fn push_match_arms(&mut self, arms: &[MatchArm]) -> (u32, u16) {
        self.push_match_arms_with_muts_and_refs(arms, &[], &[])
    }

    pub fn push_match_arms_with_muts_and_refs(
        &mut self,
        arms: &[MatchArm],
        mut_masks: &[u8],
        ref_masks: &[u8],
    ) -> (u32, u16) {
        let start = self.match_arms.len() as u32;
        self.match_arms.extend_from_slice(arms);
        for i in 0..arms.len() {
            self.arm_mut_masks.push(mut_masks.get(i).copied().unwrap_or(0));
            self.arm_ref_masks.push(ref_masks.get(i).copied().unwrap_or(0));
        }
        (start, arms.len().min(u16::MAX as usize) as u16)
    }

    pub fn push_stmts(&mut self, items: &[(StmtView, Span)]) -> (u32, u32) {
        let start = self.stmts.len() as u32;
        let len = items.len() as u32;
        for &(view, span) in items {
            self.stmts.push(PodStmt::encode(view));
            self.stmt_spans.push(span);
        }
        (start, len)
    }

    pub fn replace_stmt(&mut self, id: StmtId, view: StmtView) {
        if let Some(slot) = self.stmts.get_mut(id.0 as usize) {
            *slot = PodStmt::encode(view);
        }
    }

    #[inline(always)]
    pub fn expr_node(&self, id: ExprId) -> Option<(ExprView, Span)> {
        let idx = id.0 as usize;
        let pod = *self.exprs.get(idx)?;
        Some((pod.decode(), self.expr_spans[idx]))
    }

    #[inline(always)]
    pub fn expr_list(&self, start: u32, len: u16) -> &[ExprId] {
        let s = start as usize;
        let e = (s + len as usize).min(self.expr_lists.len());
        &self.expr_lists[s..e]
    }

    #[inline(always)]
    pub fn match_arms(&self, start: u32, len: u16) -> &[MatchArm] {
        let s = start as usize;
        let e = (s + len as usize).min(self.match_arms.len());
        &self.match_arms[s..e]
    }

    #[inline(always)]
    pub fn match_arm_mut_masks(&self, start: u32, len: u16) -> &[u8] {
        let s = start as usize;
        let e = (s + len as usize).min(self.arm_mut_masks.len());
        if s >= e {
            &[]
        } else {
            &self.arm_mut_masks[s..e]
        }
    }

    #[inline(always)]
    pub fn match_arm_ref_masks(&self, start: u32, len: u16) -> &[u8] {
        let s = start as usize;
        let e = (s + len as usize).min(self.arm_ref_masks.len());
        if s >= e {
            &[]
        } else {
            &self.arm_ref_masks[s..e]
        }
    }

    #[inline(always)]
    pub fn stmt_node(&self, id: StmtId) -> Option<(StmtView, Span)> {
        let idx = id.0 as usize;
        let pod = *self.stmts.get(idx)?;
        Some((pod.decode(), self.stmt_spans[idx]))
    }

    /// Returns `(expr_count, stmt_count, pod_heap_bytes)`; shrinks and reclaims body buffers when `reclaim_bodies` is true.
    pub fn govern_memory(&mut self, reclaim_bodies: bool) -> (usize, usize, usize) {
        let before = self.heap_bytes();
        if reclaim_bodies {
            self.exprs.clear();
            self.exprs.shrink_to_fit();
            self.expr_spans.clear();
            self.expr_spans.shrink_to_fit();
            self.stmts.clear();
            self.stmts.shrink_to_fit();
            self.stmt_spans.clear();
            self.stmt_spans.shrink_to_fit();
            self.expr_lists.clear();
            self.expr_lists.shrink_to_fit();
            self.match_arms.clear();
            self.match_arms.shrink_to_fit();
            self.arm_mut_masks.clear();
            self.arm_mut_masks.shrink_to_fit();
            self.arm_ref_masks.clear();
            self.arm_ref_masks.shrink_to_fit();
            let after = self.heap_bytes();
            return (0, 0, before.saturating_sub(after));
        }
        (self.exprs.len(), self.stmts.len(), before)
    }

    #[inline]
    pub fn footprint(&self) -> (usize, usize, usize) {
        (self.exprs.len(), self.stmts.len(), self.heap_bytes())
    }

    fn heap_bytes(&self) -> usize {
        self.exprs.capacity() * std::mem::size_of::<PodExpr>()
            + self.expr_spans.capacity() * std::mem::size_of::<Span>()
            + self.stmts.capacity() * std::mem::size_of::<PodStmt>()
            + self.stmt_spans.capacity() * std::mem::size_of::<Span>()
            + self.expr_lists.capacity() * std::mem::size_of::<ExprId>()
            + self.match_arms.capacity() * std::mem::size_of::<MatchArm>()
            + self.arm_mut_masks.capacity()
            + self.arm_ref_masks.capacity()
    }

    pub(in crate::core) fn append_semantic_stream(&self, out: &mut Vec<u8>) {
        for &pod in &self.exprs {
            pod.write_semantic_bytes(out);
        }
        for &st in &self.stmts {
            st.write_semantic_bytes(out);
        }
        for (idx, arm) in self.match_arms.iter().enumerate() {
            out.extend_from_slice(&arm.enum_name.0.to_le_bytes());
            out.extend_from_slice(&arm.variant_name.0.to_le_bytes());
            out.push(u8::from(arm.is_wildcard));
            out.push(self.arm_mut_masks.get(idx).copied().unwrap_or(0));
            out.push(self.arm_ref_masks.get(idx).copied().unwrap_or(0));
            out.extend_from_slice(&arm.body.0.to_le_bytes());
        }
    }

    pub(in crate::core) fn encode_ruxast_snapshot(&self) -> Vec<u8> {
        let expr_bytes_len = self.exprs.len() * std::mem::size_of::<PodExpr>();
        let stmt_bytes_len = self.stmts.len() * std::mem::size_of::<PodStmt>();
        let span_bytes_len = self.expr_spans.len() * std::mem::size_of::<Span>();

        let exprs_offset = RUXAST_HDR_ALIGNED as u64;
        let stmts_offset = exprs_offset + expr_bytes_len as u64;
        let spans_offset = stmts_offset + stmt_bytes_len as u64;
        let total_len = spans_offset as usize + span_bytes_len;

        let header = PodAstHeader {
            magic: RUXAST_MAGIC,
            expr_count: self.exprs.len() as u32,
            stmt_count: self.stmts.len() as u32,
            exprs_offset,
            stmts_offset,
            spans_offset,
        };

        let mut buf = vec![0u8; total_len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&header as *const PodAstHeader) as *const u8,
                buf.as_mut_ptr(),
                std::mem::size_of::<PodAstHeader>(),
            );
            if expr_bytes_len > 0 {
                std::ptr::copy_nonoverlapping(
                    self.exprs.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(exprs_offset as usize),
                    expr_bytes_len,
                );
            }
            if stmt_bytes_len > 0 {
                std::ptr::copy_nonoverlapping(
                    self.stmts.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(stmts_offset as usize),
                    stmt_bytes_len,
                );
            }
            if span_bytes_len > 0 {
                std::ptr::copy_nonoverlapping(
                    self.expr_spans.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(spans_offset as usize),
                    span_bytes_len,
                );
            }
        }
        buf
    }
}

/// Validates the header and section bounds of a `RUXAST01` binary snapshot buffer.
pub fn validate_ruxast_bytes(raw: &[u8]) -> Result<(), String> {
    if raw.len() < RUXAST_HDR_ALIGNED {
        return Err("Truncated .ruxast header".into());
    }
    let header: PodAstHeader =
        unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const PodAstHeader) };
    if header.magic != RUXAST_MAGIC {
        return Err("Invalid .ruxast magic".into());
    }
    let min_off = RUXAST_HDR_ALIGNED as u64;
    if header.exprs_offset < min_off
        || header.stmts_offset < header.exprs_offset
        || header.spans_offset < header.stmts_offset
    {
        return Err("Non-monotonic .ruxast section offsets".into());
    }
    let raw_len = raw.len() as u64;
    let expr_bytes = (header.expr_count as u64)
        .checked_mul(std::mem::size_of::<PodExpr>() as u64)
        .ok_or_else(|| "Overflow in .ruxast expr section size".to_string())?;
    let stmt_bytes = (header.stmt_count as u64)
        .checked_mul(std::mem::size_of::<PodStmt>() as u64)
        .ok_or_else(|| "Overflow in .ruxast stmt section size".to_string())?;
    let span_bytes = (header.expr_count as u64)
        .checked_mul(std::mem::size_of::<Span>() as u64)
        .ok_or_else(|| "Overflow in .ruxast span section size".to_string())?;

    let exprs_end = header
        .exprs_offset
        .checked_add(expr_bytes)
        .ok_or_else(|| "Overflow in .ruxast exprs_end".to_string())?;
    let stmts_end = header
        .stmts_offset
        .checked_add(stmt_bytes)
        .ok_or_else(|| "Overflow in .ruxast stmts_end".to_string())?;
    let spans_end = header
        .spans_offset
        .checked_add(span_bytes)
        .ok_or_else(|| "Overflow in .ruxast spans_end".to_string())?;

    if exprs_end > header.stmts_offset
        || stmts_end > header.spans_offset
        || exprs_end > raw_len
        || stmts_end > raw_len
        || spans_end > raw_len
    {
        return Err("Out-of-bounds .ruxast section extent".into());
    }
    Ok(())
}

/// Decodes an expression node and its span directly from a validated `RUXAST01` byte slice.
pub(in crate::core) fn read_mapped_expr(raw: &[u8], id: ExprId) -> Option<(ExprView, Span)> {
    if raw.len() < std::mem::size_of::<PodAstHeader>() {
        return None;
    }
    let header: PodAstHeader =
        unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const PodAstHeader) };
    let idx = usize::try_from(id.0).ok()?;
    let expr_count = usize::try_from(header.expr_count).ok()?;
    if idx >= expr_count {
        return None;
    }
    let exprs_offset = usize::try_from(header.exprs_offset).ok()?;
    let spans_offset = usize::try_from(header.spans_offset).ok()?;
    let expr_off = exprs_offset.checked_add(idx.checked_mul(std::mem::size_of::<PodExpr>())?)?;
    let span_off = spans_offset.checked_add(idx.checked_mul(std::mem::size_of::<Span>())?)?;
    if expr_off.checked_add(std::mem::size_of::<PodExpr>())? > raw.len()
        || span_off.checked_add(std::mem::size_of::<Span>())? > raw.len()
    {
        return None;
    }
    unsafe {
        let pod = std::ptr::read_unaligned(raw.as_ptr().add(expr_off) as *const PodExpr);
        let span = std::ptr::read_unaligned(raw.as_ptr().add(span_off) as *const Span);
        Some((pod.decode(), span))
    }
}

/// Decodes a statement node directly from a validated `RUXAST01` byte slice.
pub(in crate::core) fn read_mapped_stmt(raw: &[u8], id: StmtId) -> Option<StmtView> {
    if raw.len() < std::mem::size_of::<PodAstHeader>() {
        return None;
    }
    let header: PodAstHeader =
        unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const PodAstHeader) };
    let idx = usize::try_from(id.0).ok()?;
    let stmt_count = usize::try_from(header.stmt_count).ok()?;
    if idx >= stmt_count {
        return None;
    }
    let stmts_offset = usize::try_from(header.stmts_offset).ok()?;
    let off = stmts_offset.checked_add(idx.checked_mul(std::mem::size_of::<PodStmt>())?)?;
    if off.checked_add(std::mem::size_of::<PodStmt>())? > raw.len() {
        return None;
    }
    let pod: PodStmt = unsafe { std::ptr::read_unaligned(raw.as_ptr().add(off) as *const PodStmt) };
    Some(pod.decode())
}

/// Module-level compilation unit holding public declaration contracts (`imports`, `structs`, `enums`, `functions`, `symbols`) and deep body storage (`pod`).
#[derive(Debug, Default, Clone)]
pub struct AstTable {
    pub imports: Vec<ImportDecl>,
    pub constants: Vec<ConstDef>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub traits: Vec<TraitDef>,
    pub trait_impls: Vec<TraitImplDef>,
    pub functions: Vec<FunctionDef>,
    pub symbols: SymbolInterner,
    pub pod: PodPool,
    pub fn_attrs: Vec<FnAttrFlags>,
    pub struct_has_drop: Vec<bool>,
    pub struct_field_borrows: Vec<Vec<Option<BorrowKind>>>,
    pub fn_param_borrows: Vec<Vec<Option<BorrowKind>>>,
    pub fn_param_muts: Vec<Vec<bool>>,
    pub fn_ret_borrows: Vec<Option<BorrowKind>>,
    pub cold: AstColdMeta,
}

impl AstTable {
    #[inline]
    pub fn fn_attrs(&self, fn_idx: usize) -> FnAttrFlags {
        self.fn_attrs.get(fn_idx).copied().unwrap_or_default()
    }

    pub fn set_fn_attrs(&mut self, fn_idx: usize, attrs: FnAttrFlags) {
        if self.fn_attrs.len() <= fn_idx {
            self.fn_attrs.resize(fn_idx + 1, FnAttrFlags::default());
        }
        self.fn_attrs[fn_idx] = attrs;
    }

    #[inline]
    pub fn param_borrow(&self, fn_idx: usize, param_idx: usize) -> Option<BorrowKind> {
        self.fn_param_borrows
            .get(fn_idx)
            .and_then(|v| v.get(param_idx))
            .copied()
            .flatten()
    }

    pub fn set_fn_param_borrows(&mut self, fn_idx: usize, borrows: Vec<Option<BorrowKind>>) {
        if self.fn_param_borrows.len() <= fn_idx {
            self.fn_param_borrows.resize_with(fn_idx + 1, Vec::new);
        }
        self.fn_param_borrows[fn_idx] = borrows;
    }

    #[inline]
    pub(in crate::core) fn param_is_mut(&self, fn_idx: usize, param_idx: usize) -> Option<bool> {
        self.fn_param_muts
            .get(fn_idx)
            .and_then(|v| v.get(param_idx))
            .copied()
    }

    pub fn set_fn_param_muts(&mut self, fn_idx: usize, muts: Vec<bool>) {
        if self.fn_param_muts.len() <= fn_idx {
            self.fn_param_muts.resize_with(fn_idx + 1, Vec::new);
        }
        self.fn_param_muts[fn_idx] = muts;
    }

    #[inline]
    pub fn ret_borrow(&self, fn_idx: usize) -> Option<BorrowKind> {
        self.fn_ret_borrows.get(fn_idx).copied().flatten()
    }

    pub fn set_fn_ret_borrow(&mut self, fn_idx: usize, borrow: Option<BorrowKind>) {
        if self.fn_ret_borrows.len() <= fn_idx {
            self.fn_ret_borrows.resize(fn_idx + 1, None);
        }
        self.fn_ret_borrows[fn_idx] = borrow;
    }

    #[inline]
    pub fn struct_has_drop(&self, struct_idx: usize) -> bool {
        self.struct_has_drop.get(struct_idx).copied().unwrap_or(false)
    }

    pub fn set_struct_has_drop(&mut self, struct_idx: usize, has_drop: bool) {
        if self.struct_has_drop.len() <= struct_idx {
            self.struct_has_drop.resize(struct_idx + 1, false);
        }
        self.struct_has_drop[struct_idx] = has_drop;
    }

    #[inline]
    pub fn struct_field_borrow(&self, struct_idx: usize, field_idx: usize) -> Option<BorrowKind> {
        self.struct_field_borrows
            .get(struct_idx)
            .and_then(|v| v.get(field_idx))
            .copied()
            .flatten()
    }

    pub fn set_struct_field_borrows(
        &mut self,
        struct_idx: usize,
        borrows: Vec<Option<BorrowKind>>,
    ) {
        if self.struct_field_borrows.len() <= struct_idx {
            self.struct_field_borrows.resize_with(struct_idx + 1, Vec::new);
        }
        self.struct_field_borrows[struct_idx] = borrows;
    }

    pub fn format_type(&self, ty: TypeId) -> String {
        let stripped = ty.strip_ref();
        if stripped != ty {
            let pfx = match ty.borrow_kind() {
                Some(BorrowKind::Mutable) => "&mut ",
                _ => "&",
            };
            return format!("{}{}", pfx, self.format_type(stripped));
        }
        match ty.classify() {
            TypeKind::Struct(idx) => self
                .structs
                .get(idx)
                .map(|def| self.symbols.resolve(def.name).to_string())
                .unwrap_or_else(|| "Struct".to_string()),
            TypeKind::Enum(idx) => self
                .enums
                .get(idx)
                .map(|def| self.symbols.resolve(def.name).to_string())
                .unwrap_or_else(|| "Enum".to_string()),
            TypeKind::Union(idx) => self
                .cold
                .union_def(idx)
                .map(|def| self.symbols.resolve(def.name).to_string())
                .unwrap_or_else(|| "Union".to_string()),
            TypeKind::ArrayI32(len) => format!("[i32; {}]", len),
            TypeKind::Array(elem, len) => format!("[{}; {}]", self.format_type(elem), len),
            TypeKind::Vec(elem) => format!("Vec<{}>", self.format_type(elem)),
            TypeKind::Map(k, v) => format!("HashMap<{}, {}>", self.format_type(k), self.format_type(v)),
            TypeKind::RawPtr { inner, mutable } => format!(
                "{}{}",
                if mutable { "*mut " } else { "*const " },
                self.format_type(inner)
            ),
            TypeKind::Primitive(label) => label.to_string(),
        }
    }
}
