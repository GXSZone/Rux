//! # DP3 `sema::view_mask` — Inter-Procedural Method Field-Access Summary Engine
//!
//! Solves `rustc`'s notorious whole-`&mut self` lock-out problem from first principles:
//! computes fixed-point `(read_field_mask, write_field_mask)` summaries for every `impl` method
//! so callers holding `&mut obj.field_a` can safely invoke `&self` or `&mut self` methods
//! whose transitive field footprint is disjoint from `field_a`.

use super::diagnostic::{DiagnosticLabel, SemaDiagnostic};
use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, FunctionSignature, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId, TypeId};
use std::borrow::Cow;
use std::collections::HashMap;

/// Reserved bit in `FunctionSignature._reserved` marking `>16`-field overflow into bit 15.
pub const VIEW_MASK_OVERFLOW_BIT: u16 = FunctionSignature::FN_FLAG_VIEW_MASK_OVERFLOW;

/// Per-method field read/write footprint.
///
/// Structs with `<= 16` fields stay 100% inline in `u16` bitmasks with zero heap allocation.
/// Structs with `> 16` fields retain exact high-order (`pos >= 15`) bits in `ext_read` / `ext_write`
/// for intra-module split-borrow precision while folding `pos >= 15` into bit 15 of the inline masks
/// for compact 64B `FunctionSignature` export.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct FieldAccessFootprint {
    inline_read: u16,
    inline_write: u16,
    ext_read: Option<Vec<u64>>,
    ext_write: Option<Vec<u64>>,
    overflow_fields: bool,
    whole_read: bool,
    whole_write: bool,
}

impl FieldAccessFootprint {
    #[inline]
    fn new(field_count: usize) -> Self {
        Self {
            inline_read: 0,
            inline_write: 0,
            ext_read: None,
            ext_write: None,
            overflow_fields: field_count > 16,
            whole_read: false,
            whole_write: false,
        }
    }

    #[inline]
    fn from_inline_masks(field_count: usize, inline_read: u16, inline_write: u16) -> Self {
        Self {
            inline_read,
            inline_write,
            ext_read: None,
            ext_write: None,
            overflow_fields: field_count > 16,
            whole_read: false,
            whole_write: false,
        }
    }

    #[inline]
    fn inline_masks(&self) -> (u16, u16) {
        (self.inline_read, self.inline_write)
    }

    pub(super) fn from_external_sig(sig: &FunctionSignature) -> Self {
        let overflow = signature_has_view_mask_overflow(sig);
        let has_high_bit =
            (sig.self_read_mask & (1 << 15)) != 0 || (sig.self_write_mask & (1 << 15)) != 0;
        let mut inline_read = sig.self_read_mask;
        let mut inline_write = sig.self_write_mask;
        // If only `_reserved` overflow bit is set on an otherwise zeroed mask, conservatively
        // treat high fields as both read and written.
        if (sig._reserved & FunctionSignature::FN_FLAG_VIEW_MASK_OVERFLOW) != 0
            && !has_high_bit
            && sig.self_read_mask == 0
            && sig.self_write_mask == 0
        {
            inline_read |= 1 << 15;
            inline_write |= 1 << 15;
        }
        Self {
            inline_read,
            inline_write,
            ext_read: None,
            ext_write: None,
            overflow_fields: overflow,
            whole_read: false,
            whole_write: false,
        }
    }

    #[inline]
    fn set_ext_bit(slot: &mut Option<Vec<u64>>, pos: usize) {
        let word = pos >> 6;
        let vec = slot.get_or_insert_with(Vec::new);
        if word >= vec.len() {
            vec.resize(word + 1, 0);
        }
        vec[word] |= 1u64 << (pos & 63);
    }

    #[inline]
    fn has_ext_bit(slot: &Option<Vec<u64>>, pos: usize) -> bool {
        let Some(vec) = slot.as_ref() else {
            return false;
        };
        let word = pos >> 6;
        word < vec.len() && (vec[word] & (1u64 << (pos & 63))) != 0
    }

    #[inline]
    fn has_any_ext_bit(slot: &Option<Vec<u64>>) -> bool {
        slot.as_ref().is_some_and(|v| v.iter().any(|&w| w != 0))
    }

    fn merge_ext_bits(dst: &mut Option<Vec<u64>>, src: &Option<Vec<u64>>) -> bool {
        let Some(src_vec) = src.as_ref() else {
            return false;
        };
        if !src_vec.iter().any(|&w| w != 0) {
            return false;
        }
        let dst_vec = dst.get_or_insert_with(Vec::new);
        let mut changed = false;
        if src_vec.len() > dst_vec.len() {
            dst_vec.resize(src_vec.len(), 0);
        }
        for (d, &s) in dst_vec.iter_mut().zip(src_vec.iter()) {
            let next = *d | s;
            if next != *d {
                *d = next;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    pub(super) fn mark_read_pos(&mut self, pos: usize) {
        self.inline_read |= 1u16 << pos.min(15);
        if self.overflow_fields && pos >= 15 {
            Self::set_ext_bit(&mut self.ext_read, pos);
        }
    }

    #[inline]
    pub(super) fn mark_write_pos(&mut self, pos: usize) {
        self.inline_write |= 1u16 << pos.min(15);
        if self.overflow_fields && pos >= 15 {
            Self::set_ext_bit(&mut self.ext_write, pos);
        }
    }

    #[inline]
    pub(super) fn mark_whole_read(&mut self) {
        self.inline_read = 0xFFFF;
        if self.overflow_fields {
            self.whole_read = true;
        }
    }

    #[inline]
    pub(super) fn mark_whole_write(&mut self) {
        self.inline_write = 0xFFFF;
        if self.overflow_fields {
            self.whole_write = true;
        }
    }

    pub(super) fn merge_from(&mut self, other: &Self) -> bool {
        let nr = self.inline_read | other.inline_read;
        let nw = self.inline_write | other.inline_write;
        let nwr = self.whole_read | other.whole_read;
        let nww = self.whole_write | other.whole_write;
        let mut changed = nr != self.inline_read
            || nw != self.inline_write
            || nwr != self.whole_read
            || nww != self.whole_write;
        self.inline_read = nr;
        self.inline_write = nw;
        self.whole_read = nwr;
        self.whole_write = nww;
        if other.overflow_fields {
            if !self.overflow_fields && (other.whole_read || other.whole_write || Self::has_any_ext_bit(&other.ext_read) || Self::has_any_ext_bit(&other.ext_write)) {
                self.overflow_fields = true;
                changed = true;
            }
            if Self::merge_ext_bits(&mut self.ext_read, &other.ext_read) {
                changed = true;
            }
            if Self::merge_ext_bits(&mut self.ext_write, &other.ext_write) {
                changed = true;
            }
        }
        changed
    }

    #[inline]
    pub(super) fn reads_pos(&self, pos: usize) -> bool {
        if self.whole_read {
            return true;
        }
        if !self.overflow_fields || pos < 15 {
            (self.inline_read & (1u16 << pos.min(15))) != 0
        } else {
            Self::has_ext_bit(&self.ext_read, pos)
        }
    }

    #[inline]
    pub(super) fn writes_pos(&self, pos: usize) -> bool {
        if self.whole_write {
            return true;
        }
        if !self.overflow_fields || pos < 15 {
            (self.inline_write & (1u16 << pos.min(15))) != 0
        } else {
            Self::has_ext_bit(&self.ext_write, pos)
        }
    }

    #[inline]
    pub(super) fn any_read(&self) -> bool {
        self.inline_read != 0 || self.whole_read || Self::has_any_ext_bit(&self.ext_read)
    }

    #[inline]
    pub(super) fn any_write(&self) -> bool {
        self.inline_write != 0 || self.whole_write || Self::has_any_ext_bit(&self.ext_write)
    }
}

#[derive(Debug, Clone)]
pub(super) struct MethodViewSummary {
    pub struct_idx: Option<usize>,
    pub receiver_borrow: Option<BorrowKind>,
    footprint: FieldAccessFootprint,
    pub is_external_sig: bool,
}

impl MethodViewSummary {
    #[inline]
    pub(super) fn any_read(&self) -> bool {
        self.footprint.any_read()
    }

    #[inline]
    pub(super) fn any_write(&self) -> bool {
        self.footprint.any_write()
    }

    #[inline]
    pub(super) fn has_high_field_read(&self) -> bool {
        (self.footprint.inline_read & (1 << 15)) != 0
    }

    #[inline]
    pub(super) fn has_high_field_write(&self) -> bool {
        (self.footprint.inline_write & (1 << 15)) != 0
    }

    /// Returns `(reads, writes)` for field ordinal `pos`.
    ///
    /// Intra-module summaries use exact bits even for `pos >= 15` (`> 16` fields).
    /// Cross-module `FunctionSignature` summaries conservatively fold all `pos >= 15`
    /// fields onto bit 15 so high-field writes/reads never produce unsound misses.
    #[inline]
    pub(super) fn accesses_field_pos(&self, pos: usize) -> (bool, bool) {
        if !self.is_external_sig {
            (self.footprint.reads_pos(pos), self.footprint.writes_pos(pos))
        } else if pos < 15 {
            let bit = 1u16 << pos;
            (
                (self.footprint.inline_read & bit) != 0,
                (self.footprint.inline_write & bit) != 0,
            )
        } else {
            (self.has_high_field_read(), self.has_high_field_write())
        }
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct ViewMaskIndex {
    pub local: HashMap<SymbolId, MethodViewSummary>,
    pub external_sigs: HashMap<u64, FunctionSignature>,
}

impl ViewMaskIndex {
    pub(super) fn from_table_and_external_sigs(
        table: &AstTable,
        ext_sigs: &[FunctionSignature],
    ) -> Self {
        let local = compute_method_view_masks(table);
        let mut external_sigs = HashMap::with_capacity(ext_sigs.len());
        for &sig in ext_sigs {
            external_sigs.insert(sig.name_hash, sig);
        }
        Self {
            local,
            external_sigs,
        }
    }

    fn lookup_external_sig(
        &self,
        table: &AstTable,
        callee: SymbolId,
        receiver_struct_name: Option<&str>,
    ) -> Option<&FunctionSignature> {
        if self.external_sigs.is_empty() {
            return None;
        }
        let cname = table.symbols.resolve(callee);
        if let Some(sig) = self.external_sigs.get(&fnv1a_64(cname.as_bytes())) {
            return Some(sig);
        }
        if let Some(mname) = cname.strip_prefix("Self::") {
            if let Some(sname) = receiver_struct_name {
                let candidate = format!("{}::{}", sname, mname);
                if let Some(sig) = self.external_sigs.get(&fnv1a_64(candidate.as_bytes())) {
                    return Some(sig);
                }
            }
        }
        // Strip leading module path segments (`mod_a::Struct::method` -> `Struct::method`)
        // while keeping `Struct::method` qualified to avoid spurious free-fn collisions.
        let mut tail = cname;
        while let Some((_, rest)) = tail.split_once("::") {
            if rest.contains("::") {
                if let Some(sig) = self.external_sigs.get(&fnv1a_64(rest.as_bytes())) {
                    return Some(sig);
                }
            }
            tail = rest;
        }
        for imp in &table.imports {
            let mod_name = table.symbols.resolve(imp.module_name);
            if imp.item_name == Some(callee) || !cname.contains("::") {
                let candidate = format!("{}::{}", mod_name, cname);
                if let Some(sig) = self.external_sigs.get(&fnv1a_64(candidate.as_bytes())) {
                    return Some(sig);
                }
            }
        }
        None
    }

    pub(super) fn has_external_sig(&self, table: &AstTable, callee: SymbolId) -> bool {
        self.lookup_external_sig(table, callee, None).is_some()
    }

    pub(super) fn resolve_call_summary(
        &self,
        table: &AstTable,
        callee: SymbolId,
        base_struct_idx: Option<usize>,
        call_borrow: Option<BorrowKind>,
    ) -> Option<Cow<'_, MethodViewSummary>> {
        if let Some(local_sum) = self.local.get(&callee) {
            return Some(Cow::Borrowed(local_sum));
        }
        let sname = base_struct_idx
            .and_then(|idx| table.structs.get(idx))
            .map(|sd| table.symbols.resolve(sd.name));
        let sig = self.lookup_external_sig(table, callee, sname)?;
        let has_view_info = signature_has_view_mask_overflow(sig)
            || sig.self_read_mask != 0
            || sig.self_write_mask != 0;
        let first_param_borrow = TypeId(sig.param_types[0]).borrow_kind();
        if !has_view_info && first_param_borrow.is_none() && call_borrow.is_none() {
            return None;
        }
        let footprint = FieldAccessFootprint::from_external_sig(sig);
        let receiver_borrow = call_borrow
            .or(first_param_borrow)
            .or_else(|| {
                if footprint.any_write() {
                    Some(BorrowKind::Mutable)
                } else if footprint.any_read() {
                    Some(BorrowKind::Shared)
                } else {
                    None
                }
            });
        Some(Cow::Owned(MethodViewSummary {
            struct_idx: base_struct_idx,
            receiver_borrow,
            footprint,
            is_external_sig: true,
        }))
    }
}

/// Returns `true` when `sig` carries the reserved overflow bit or bit-15 high-field activity.
#[inline]
pub fn signature_has_view_mask_overflow(sig: &FunctionSignature) -> bool {
    (sig._reserved & FunctionSignature::FN_FLAG_VIEW_MASK_OVERFLOW) != 0
        || (sig.self_write_mask & (1 << 15)) != 0
        || (sig.self_read_mask & (1 << 15)) != 0
}

/// Synchronizes `func`'s View-Mask summary into a 64B `FunctionSignature` and sets
/// `VIEW_MASK_OVERFLOW_BIT` when a `> 16`-field struct folds high-order accesses into bit 15.
pub fn populate_signature_view_mask(
    table: &AstTable,
    func: &FunctionDef,
    sig: &mut FunctionSignature,
) {
    sig.self_read_mask = func.self_read_mask;
    sig.self_write_mask = func.self_write_mask;
    let is_wide_struct = func
        .receiver_struct
        .and_then(|sidx| table.structs.get(sidx))
        .is_some_and(|sd| sd.fields.len() > 16);
    if is_wide_struct
        && ((sig.self_read_mask & (1 << 15)) != 0 || (sig.self_write_mask & (1 << 15)) != 0)
    {
        sig._reserved |= FunctionSignature::FN_FLAG_VIEW_MASK_OVERFLOW;
    }
}

/// Computes transitive field read/write footprints for all `impl` receiver methods in `table`.
pub(super) fn compute_method_view_masks(table: &AstTable) -> HashMap<SymbolId, MethodViewSummary> {
    let mut map: HashMap<SymbolId, MethodViewSummary> = HashMap::new();
    let mut callee_edges: HashMap<SymbolId, Vec<SymbolId>> = HashMap::new();

    for func in &table.functions {
        let Some(sidx) = func.receiver_struct else {
            continue;
        };
        let field_count = table.structs.get(sidx).map_or(0, |sd| sd.fields.len());
        if func.stmt_len == 0 && (func.self_read_mask != 0 || func.self_write_mask != 0) {
            let footprint = FieldAccessFootprint::from_inline_masks(
                field_count,
                func.self_read_mask,
                func.self_write_mask,
            );
            map.insert(
                func.name,
                MethodViewSummary {
                    struct_idx: Some(sidx),
                    receiver_borrow: func.receiver_borrow,
                    footprint,
                    is_external_sig: true,
                },
            );
            continue;
        }
        let Some(&(self_sym, _)) = func.params.first() else {
            continue;
        };
        let mut footprint = FieldAccessFootprint::new(field_count);
        let mut edges = Vec::new();

        scan_stmts_for_self_fields(
            table,
            sidx,
            self_sym,
            func.stmt_start as usize,
            func.stmt_len as usize,
            &mut footprint,
            &mut edges,
        );

        map.insert(
            func.name,
            MethodViewSummary {
                struct_idx: Some(sidx),
                receiver_borrow: func.receiver_borrow,
                footprint,
                is_external_sig: false,
            },
        );
        callee_edges.insert(func.name, edges);
    }

    // Fixed-point propagation across `self.other_method(...)` chains.
    loop {
        let mut changed = false;
        let keys: Vec<SymbolId> = map.keys().copied().collect();
        for fn_sym in keys {
            let Some(edges) = callee_edges.get(&fn_sym) else {
                continue;
            };
            let mut merged = FieldAccessFootprint::default();
            for &target_sym in edges {
                if let Some(sub) = map.get(&target_sym) {
                    merged.merge_from(&sub.footprint);
                }
            }
            if let Some(entry) = map.get_mut(&fn_sym) {
                if entry.footprint.merge_from(&merged) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    map
}

/// Writes computed `(self_read_mask, self_write_mask)` summaries back into `AstTable` (64B signatures).
pub fn populate_ast_view_masks(table: &mut AstTable) {
    let summaries = compute_method_view_masks(table);
    for func in &mut table.functions {
        if let Some(sum) = summaries.get(&func.name) {
            let (r, w) = sum.footprint.inline_masks();
            func.self_read_mask = r;
            func.self_write_mask = w;
        }
    }
}

fn extract_top_self_field(
    table: &AstTable,
    mut expr_id: ExprId,
    self_sym: SymbolId,
) -> Option<SymbolId> {
    let mut top_field = None;
    for _ in 0..16 {
        let (view, _) = table.pod.expr_node(expr_id)?;
        match view {
            ExprView::FieldAccess { base, field } => {
                top_field = Some(field);
                expr_id = base;
            }
            ExprView::SliceIndex { base, .. } => {
                top_field = None;
                expr_id = base;
            }
            ExprView::Var(sym) if sym == self_sym => return top_field,
            _ => return None,
        }
    }
    None
}

fn scan_lvalue_indices_for_self(
    table: &AstTable,
    sidx: usize,
    self_sym: SymbolId,
    mut expr_id: ExprId,
    footprint: &mut FieldAccessFootprint,
    edges: &mut Vec<SymbolId>,
) {
    for _ in 0..16 {
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => expr_id = base,
            ExprView::SliceIndex { base, index } => {
                scan_expr_for_self(table, sidx, self_sym, index, footprint, edges);
                expr_id = base;
            }
            ExprView::ArrayIndex { index, .. } => {
                scan_expr_for_self(table, sidx, self_sym, index, footprint, edges);
                return;
            }
            _ => return,
        }
    }
}

#[inline]
fn field_pos_in_struct(table: &AstTable, sidx: usize, field: SymbolId) -> Option<usize> {
    table
        .structs
        .get(sidx)
        .and_then(|sd| sd.fields.iter().position(|f| f.name == field))
}

#[inline]
fn mark_self_field_access(
    table: &AstTable,
    sidx: usize,
    field: SymbolId,
    footprint: &mut FieldAccessFootprint,
    is_read: bool,
    is_write: bool,
) {
    if let Some(pos) = field_pos_in_struct(table, sidx, field) {
        if is_read {
            footprint.mark_read_pos(pos);
        }
        if is_write {
            footprint.mark_write_pos(pos);
        }
    } else {
        if is_read {
            footprint.mark_whole_read();
        }
        if is_write {
            footprint.mark_whole_write();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_stmts_for_self_fields(
    table: &AstTable,
    sidx: usize,
    self_sym: SymbolId,
    start: usize,
    len: usize,
    footprint: &mut FieldAccessFootprint,
    edges: &mut Vec<SymbolId>,
) {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. } => {
                scan_expr_for_self(table, sidx, self_sym, init, footprint, edges);
            }
            StmtView::Move { source, .. } => {
                if source == self_sym {
                    footprint.mark_whole_read();
                    footprint.mark_whole_write();
                }
            }
            StmtView::Assign { target, value } => {
                if target == self_sym {
                    footprint.mark_whole_write();
                }
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::FieldAssign { base, field, value } => {
                if base == self_sym {
                    mark_self_field_access(table, sidx, field, footprint, false, true);
                }
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::IndexAssign { index, value, .. } => {
                scan_expr_for_self(table, sidx, self_sym, index, footprint, edges);
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::PathFieldAssign { target_expr, value } => {
                if let Some(top_field) = extract_top_self_field(table, target_expr, self_sym) {
                    mark_self_field_access(table, sidx, top_field, footprint, false, true);
                    scan_lvalue_indices_for_self(
                        table,
                        sidx,
                        self_sym,
                        target_expr,
                        footprint,
                        edges,
                    );
                } else {
                    scan_expr_for_self(table, sidx, self_sym, target_expr, footprint, edges);
                }
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::DerefAssign { value, .. } => {
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::RawDerefAssign { ptr_expr, value } => {
                scan_expr_for_self(table, sidx, self_sym, ptr_expr, footprint, edges);
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_for_self(table, sidx, self_sym, cond, footprint, edges);
                scan_stmts_for_self_fields(
                    table,
                    sidx,
                    self_sym,
                    body_start as usize,
                    body_len as usize,
                    footprint,
                    edges,
                );
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_for_self(table, sidx, self_sym, cond, footprint, edges);
                scan_stmts_for_self_fields(
                    table,
                    sidx,
                    self_sym,
                    then_start as usize,
                    (then_len + else_len) as usize,
                    footprint,
                    edges,
                );
            }
            StmtView::Print { value, .. } | StmtView::Return(value) | StmtView::Expr(value) => {
                scan_expr_for_self(table, sidx, self_sym, value, footprint, edges);
            }
            StmtView::Break | StmtView::Continue => {}
        }
    }
}

fn scan_expr_for_self(
    table: &AstTable,
    sidx: usize,
    self_sym: SymbolId,
    expr_id: ExprId,
    footprint: &mut FieldAccessFootprint,
    edges: &mut Vec<SymbolId>,
) {
    if expr_id == ExprId::NONE {
        return;
    }
    let Some((expr, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match expr {
        ExprView::Var(sym) => {
            if sym == self_sym {
                footprint.mark_whole_read();
            }
        }
        ExprView::Borrow { kind, target } => {
            if target == self_sym {
                match kind {
                    BorrowKind::Shared => footprint.mark_whole_read(),
                    BorrowKind::Mutable => {
                        footprint.mark_whole_read();
                        footprint.mark_whole_write();
                    }
                }
            }
        }
        ExprView::BorrowField { kind, base, field } => {
            if base == self_sym {
                mark_self_field_access(
                    table,
                    sidx,
                    field,
                    footprint,
                    true,
                    kind == BorrowKind::Mutable,
                );
            }
        }
        ExprView::FieldAccess { base, field } => {
            if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                if bsym == self_sym {
                    mark_self_field_access(table, sidx, field, footprint, true, false);
                    return;
                }
            }
            scan_expr_for_self(table, sidx, self_sym, base, footprint, edges);
        }
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let args = table.pod.expr_list(list_start, arg_count);
            let is_self_method_call = args
                .first()
                .and_then(|&a0| table.pod.expr_node(a0))
                .map(|(v, _)| v == ExprView::Var(self_sym))
                .unwrap_or(false)
                && table
                    .functions
                    .iter()
                    .any(|f: &FunctionDef| f.name == callee && f.receiver_struct == Some(sidx));

            if is_self_method_call {
                edges.push(callee);
                for &arg in args.iter().skip(1) {
                    scan_expr_for_self(table, sidx, self_sym, arg, footprint, edges);
                }
            } else {
                for &arg in args {
                    scan_expr_for_self(table, sidx, self_sym, arg, footprint, edges);
                }
            }
        }
        ExprView::Deref(t)
        | ExprView::UnaryNeg(t)
        | ExprView::UnsafeBlock(t)
        | ExprView::RawAddrOf { target: t, .. }
        | ExprView::UnionInit { value: t, .. }
        | ExprView::SliceLen(t)
        | ExprView::Try(t)
        | ExprView::Transmute { expr: t, .. }
        | ExprView::Cast { expr: t, .. } => {
            scan_expr_for_self(table, sidx, self_sym, t, footprint, edges);
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_for_self(table, sidx, self_sym, base, footprint, edges);
            scan_expr_for_self(table, sidx, self_sym, start, footprint, edges);
            scan_expr_for_self(table, sidx, self_sym, end, footprint, edges);
        }
        ExprView::ArrayIndex { index, .. } => {
            scan_expr_for_self(table, sidx, self_sym, index, footprint, edges);
        }
        ExprView::SliceIndex { base, index } | ExprView::Binary { lhs: base, rhs: index, .. } => {
            scan_expr_for_self(table, sidx, self_sym, base, footprint, edges);
            scan_expr_for_self(table, sidx, self_sym, index, footprint, edges);
        }
        ExprView::StructInit {
            list_start,
            list_len,
            ..
        }
        | ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            for &item in table.pod.expr_list(list_start, list_len) {
                scan_expr_for_self(table, sidx, self_sym, item, footprint, edges);
            }
        }
        ExprView::EnumInit {
            list_start,
            payload_len,
            ..
        } => {
            for &item in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr_for_self(table, sidx, self_sym, item, footprint, edges);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmts_for_self_fields(
                table,
                sidx,
                self_sym,
                stmt_start as usize,
                stmt_len as usize,
                footprint,
                edges,
            );
            scan_expr_for_self(table, sidx, self_sym, tail, footprint, edges);
        }
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => {
            scan_expr_for_self(table, sidx, self_sym, scrutinee, footprint, edges);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr_for_self(table, sidx, self_sym, arm.body, footprint, edges);
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            scan_expr_for_self(table, sidx, self_sym, cond, footprint, edges);
            scan_expr_for_self(table, sidx, self_sym, then_expr, footprint, edges);
            if has_else {
                scan_expr_for_self(table, sidx, self_sym, else_expr, footprint, edges);
            }
        }
        _ => {}
    }
}

/// Verifies that every `impl Trait for Struct` block implements all required methods declared by `Trait` (`E0046`).
pub(super) fn verify_trait_impls(table: &AstTable) -> Vec<SemaDiagnostic> {
    let mut diags = Vec::new();
    for imp in &table.trait_impls {
        let Some(tdef) = table.traits.iter().find(|t| t.name == imp.trait_name) else {
            continue;
        };
        let missing: Vec<&str> = tdef
            .required_methods
            .iter()
            .filter(|&&req| !imp.implemented_methods.contains(&req))
            .map(|&req| table.symbols.resolve(req))
            .collect();
        if !missing.is_empty() {
            let tname = table.symbols.resolve(imp.trait_name);
            let sname = table.symbols.resolve(imp.struct_name);
            diags.push(SemaDiagnostic {
                code: "E0046",
                message: format!(
                    "Not all trait items implemented in `impl {} for {}`, missing: `{}`",
                    tname,
                    sname,
                    missing.join("`, `")
                ),
                span: imp.span,
                labels: vec![DiagnosticLabel {
                    span: tdef.name_span,
                    message: format!("trait `{}` requires `{}`", tname, missing.join("`, `")),
                }],
                help: Some(format!(
                    "implement missing method(s) `{}` inside `impl {} for {}`",
                    missing.join("`, `"),
                    tname,
                    sname
                )),
                fix: None,
            });
        }
    }
    diags
}
