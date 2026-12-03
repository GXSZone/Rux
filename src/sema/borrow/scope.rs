//! Scope, branch snapshot, loop backedge, NLL release, and causal diagnostic
//! state management for `rux::sema::borrow`.
//!
//! Boundary invariant: strictly downward-only on `super::super::{diagnostic, type_info}`
//! and `crate::core` (never imports `super::mod` or sibling borrow submodules).

use super::super::diagnostic::{DiagnosticLabel, SemaReport};
use super::super::type_info::{
    infer_expr_type_with, infer_match_payload_info_with, is_struct_non_copy, is_type_copy,
    lookup_var_type_maps, DynBitSet,
};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::sema) struct MutBorrowOrigin {
    pub(in crate::sema) sym: SymbolId,
    pub(in crate::sema) decl_depth: usize,
    pub(in crate::sema) is_non_ref_local: bool,
}

#[derive(Clone)]
pub(in crate::sema) struct BranchStateSnapshot {
    pub(super) moved_vars: DynBitSet,
    pub(super) move_origins: HashMap<u32, Span>,
    pub(super) nested_moved_paths: HashMap<(SymbolId, Vec<SymbolId>), Span>,
    pub(super) shared_loans: DynBitSet,
    pub(super) mutable_loans: DynBitSet,
    pub(super) loan_origins: HashMap<u32, ActiveLoanOrigin>,
    pub(super) holder_loans: HashMap<SymbolId, (u32, BorrowKind)>,
    pub(super) container_held_loans: HashMap<SymbolId, Vec<u32>>,
    pub(super) mut_borrow_origins: HashMap<SymbolId, Vec<MutBorrowOrigin>>,
    pub(super) stmt_temp_loans: Vec<(u32, BorrowKind)>,
    pub(super) ref_kinds: HashMap<SymbolId, BorrowKind>,
    pub(super) field_ref_kinds: HashMap<(SymbolId, Vec<SymbolId>), BorrowKind>,
    pub(super) array_elem_ref_kinds: HashMap<SymbolId, BorrowKind>,
    pub(super) array_elem_field_ref_kinds: HashMap<(SymbolId, Vec<SymbolId>), BorrowKind>,
}

fn merge_borrow_map<K: Eq + std::hash::Hash + Clone>(
    dst: &mut HashMap<K, BorrowKind>,
    src: &HashMap<K, BorrowKind>,
) {
    for (k, &bk) in src {
        dst.entry(k.clone())
            .and_modify(|prev| {
                if bk == BorrowKind::Shared {
                    *prev = BorrowKind::Shared;
                }
            })
            .or_insert(bk);
    }
}

fn borrow_map_adds_constraint<K: Eq + std::hash::Hash>(
    before: &HashMap<K, BorrowKind>,
    after: &HashMap<K, BorrowKind>,
) -> bool {
    after.iter().any(|(k, &bk)| match before.get(k).copied() {
        None => true,
        Some(prev) => prev == BorrowKind::Mutable && bk == BorrowKind::Shared,
    })
}

#[derive(Clone, Copy)]
pub(super) struct ActiveLoanOrigin {
    pub(super) loan_span: Span,
    pub(super) holder: Option<SymbolId>,
    pub(super) kind: BorrowKind,
}

pub(super) struct ShadowedVarState {
    pub(super) decl_span: Option<Span>,
    pub(super) var_bit: Option<u32>,
    pub(super) ref_kind: Option<BorrowKind>,
    pub(super) holder_loan: Option<(u32, BorrowKind)>,
    pub(super) container_held_loans: Option<Vec<u32>>,
    pub(super) mut_borrow_origins: Option<Vec<MutBorrowOrigin>>,
    pub(super) var_enum: Option<usize>,
    pub(super) var_struct: Option<usize>,
    pub(super) var_type: Option<TypeId>,
    pub(super) var_match_payload: Option<(TypeId, bool)>,
    pub(super) field_bits: Vec<(SymbolId, u32)>,
    pub(super) field_ref_kinds: Vec<(Vec<SymbolId>, BorrowKind)>,
    pub(super) array_elem_ref_kind: Option<BorrowKind>,
    pub(super) array_elem_field_ref_kinds: Vec<(Vec<SymbolId>, BorrowKind)>,
    pub(super) base_field_mask: Option<DynBitSet>,
    pub(super) nested_moved_paths: Vec<(Vec<SymbolId>, Span)>,
}

pub(super) struct ScopeVarEntry {
    pub(super) sym: SymbolId,
    pub(super) shadowed: Option<ShadowedVarState>,
}

pub(in crate::sema) struct BorrowChecker {
    pub(super) mutable_vars: DynBitSet,
    pub(super) shared_loans: DynBitSet,
    pub(super) mutable_loans: DynBitSet,
    pub(super) moved_vars: DynBitSet,
    pub(super) declared_vars: HashSet<SymbolId>,
    pub(super) param_vars: HashSet<SymbolId>,
    pub(super) decl_spans: HashMap<SymbolId, Span>,
    pub(super) move_origins: HashMap<u32, Span>,
    pub(super) nested_moved_paths: HashMap<(SymbolId, Vec<SymbolId>), Span>,
    pub(super) loan_origins: HashMap<u32, ActiveLoanOrigin>,
    pub(super) ref_kinds: HashMap<SymbolId, BorrowKind>,
    pub(super) field_ref_kinds: HashMap<(SymbolId, Vec<SymbolId>), BorrowKind>,
    pub(super) array_elem_ref_kinds: HashMap<SymbolId, BorrowKind>,
    pub(super) array_elem_field_ref_kinds: HashMap<(SymbolId, Vec<SymbolId>), BorrowKind>,
    pub(super) holder_loans: HashMap<SymbolId, (u32, BorrowKind)>,
    pub(super) container_held_loans: HashMap<SymbolId, Vec<u32>>,
    pub(super) mut_borrow_origins: HashMap<SymbolId, Vec<MutBorrowOrigin>>,
    pub(super) expr_mut_origins: HashMap<ExprId, Vec<MutBorrowOrigin>>,
    pub(super) stmt_temp_loans: Vec<(u32, BorrowKind)>,
    pub(super) staging_let_sym: Option<SymbolId>,
    pub(super) staged_let_loans: Vec<(u32, BorrowKind, Span)>,
    pub(super) scoped_shared_loan_counts: HashMap<u32, usize>,
    pub(super) last_use_stmt: HashMap<SymbolId, usize>,
    pub(super) var_bits: HashMap<SymbolId, u32>,
    pub(super) field_bits: HashMap<(SymbolId, SymbolId), u32>,
    pub(super) base_field_masks: HashMap<SymbolId, DynBitSet>,
    pub(super) var_enums: HashMap<SymbolId, usize>,
    pub(super) var_structs: HashMap<SymbolId, usize>,
    pub(super) var_types: HashMap<SymbolId, TypeId>,
    pub(super) var_match_payloads: HashMap<SymbolId, (TypeId, bool)>,
    pub(super) scope_stack: Vec<Vec<ScopeVarEntry>>,
    pub(super) loop_outer_vars: Vec<HashMap<SymbolId, Option<u32>>>,
    pub(super) loop_continue_snaps: Vec<Vec<BranchStateSnapshot>>,
    pub(super) loop_break_snaps: Vec<Vec<BranchStateSnapshot>>,
    pub(super) next_loan_bit: u32,
    pub(super) in_unsafe_depth: usize,
}

impl BorrowChecker {
    pub(super) fn new_checker() -> Self {
        Self {
            mutable_vars: DynBitSet::new(),
            shared_loans: DynBitSet::new(),
            mutable_loans: DynBitSet::new(),
            moved_vars: DynBitSet::new(),
            declared_vars: HashSet::new(),
            param_vars: HashSet::new(),
            decl_spans: HashMap::new(),
            move_origins: HashMap::new(),
            nested_moved_paths: HashMap::new(),
            loan_origins: HashMap::new(),
            ref_kinds: HashMap::new(),
            field_ref_kinds: HashMap::new(),
            array_elem_ref_kinds: HashMap::new(),
            array_elem_field_ref_kinds: HashMap::new(),
            holder_loans: HashMap::new(),
            container_held_loans: HashMap::new(),
            mut_borrow_origins: HashMap::new(),
            expr_mut_origins: HashMap::new(),
            stmt_temp_loans: Vec::new(),
            staging_let_sym: None,
            staged_let_loans: Vec::new(),
            scoped_shared_loan_counts: HashMap::new(),
            last_use_stmt: HashMap::new(),
            var_bits: HashMap::new(),
            field_bits: HashMap::new(),
            base_field_masks: HashMap::new(),
            var_enums: HashMap::new(),
            var_structs: HashMap::new(),
            var_types: HashMap::new(),
            var_match_payloads: HashMap::new(),
            scope_stack: Vec::new(),
            loop_outer_vars: Vec::new(),
            loop_continue_snaps: Vec::new(),
            loop_break_snaps: Vec::new(),
            next_loan_bit: 0,
            in_unsafe_depth: 0,
        }
    }

    #[inline]
    pub(super) fn enter_unsafe(&mut self) {
        self.in_unsafe_depth = self.in_unsafe_depth.saturating_add(1);
    }

    #[inline]
    pub(super) fn exit_unsafe(&mut self) {
        self.in_unsafe_depth = self.in_unsafe_depth.saturating_sub(1);
    }

    #[inline]
    pub(super) fn is_in_unsafe(&self) -> bool {
        self.in_unsafe_depth > 0
    }

    #[inline]
    pub(super) fn ensure_var_bit(&mut self, sym: SymbolId) -> u32 {
        if let Some(&b) = self.var_bits.get(&sym) {
            return b;
        }
        let bit = self.next_loan_bit;
        self.next_loan_bit += 1;
        self.var_bits.insert(sym, bit);
        bit
    }

    #[inline]
    pub(super) fn lookup_var_bit(&self, sym: SymbolId) -> Option<u32> {
        self.var_bits.get(&sym).copied()
    }

    pub(super) fn enter_scope(&mut self) {
        self.scope_stack.push(Vec::new());
    }

    fn capture_and_clear_for_shadow(&mut self, sym: SymbolId) -> ShadowedVarState {
        let var_bit = self.var_bits.remove(&sym);
        let mut field_bits = Vec::new();
        self.field_bits.retain(|&(b, f), &mut bit| {
            if b == sym {
                field_bits.push((f, bit));
                false
            } else {
                true
            }
        });
        let mut field_ref_kinds = Vec::new();
        self.field_ref_kinds.retain(|(b, path), &mut rk| {
            if *b == sym {
                field_ref_kinds.push((path.clone(), rk));
                false
            } else {
                true
            }
        });
        let mut array_elem_field_ref_kinds = Vec::new();
        self.array_elem_field_ref_kinds.retain(|(b, path), &mut rk| {
            if *b == sym {
                array_elem_field_ref_kinds.push((path.clone(), rk));
                false
            } else {
                true
            }
        });
        let mut nested_moved_paths = Vec::new();
        self.nested_moved_paths.retain(|(b, path), &mut sp| {
            if *b == sym {
                nested_moved_paths.push((path.clone(), sp));
                false
            } else {
                true
            }
        });
        ShadowedVarState {
            decl_span: self.decl_spans.remove(&sym),
            var_bit,
            ref_kind: self.ref_kinds.remove(&sym),
            holder_loan: self.holder_loans.remove(&sym),
            container_held_loans: self.container_held_loans.remove(&sym),
            mut_borrow_origins: self.mut_borrow_origins.remove(&sym),
            var_enum: self.var_enums.remove(&sym),
            var_struct: self.var_structs.remove(&sym),
            var_type: self.var_types.remove(&sym),
            var_match_payload: self.var_match_payloads.remove(&sym),
            field_bits,
            field_ref_kinds,
            array_elem_ref_kind: self.array_elem_ref_kinds.remove(&sym),
            array_elem_field_ref_kinds,
            base_field_mask: self.base_field_masks.remove(&sym),
            nested_moved_paths,
        }
    }

    fn clear_current_binding(&mut self, sym: SymbolId) {
        self.decl_spans.remove(&sym);
        self.var_structs.remove(&sym);
        self.var_enums.remove(&sym);
        self.var_types.remove(&sym);
        self.var_match_payloads.remove(&sym);
        self.ref_kinds.remove(&sym);
        self.field_ref_kinds.retain(|(b, _), _| *b != sym);
        self.array_elem_ref_kinds.remove(&sym);
        self.array_elem_field_ref_kinds.retain(|(b, _), _| *b != sym);
        if let Some((bit, kind)) = self.holder_loans.remove(&sym) {
            self.release_loan_bit_if_unused(bit, kind);
        }
        if let Some(bits) = self.container_held_loans.remove(&sym) {
            for bit in bits {
                self.release_loan_bit_if_unused(bit, BorrowKind::Mutable);
            }
        }
        self.mut_borrow_origins.remove(&sym);
        if let Some(vbit) = self.var_bits.remove(&sym) {
            self.mutable_vars.remove(vbit);
            self.moved_vars.remove(vbit);
            self.move_origins.remove(&vbit);
            self.shared_loans.remove(vbit);
            self.mutable_loans.remove(vbit);
            self.loan_origins.remove(&vbit);
        }
        self.field_bits.retain(|&(b, _), &mut fbit| {
            if b == sym {
                self.moved_vars.remove(fbit);
                self.move_origins.remove(&fbit);
                self.shared_loans.remove(fbit);
                self.mutable_loans.remove(fbit);
                self.loan_origins.remove(&fbit);
                false
            } else {
                true
            }
        });
        self.nested_moved_paths.retain(|(b, _), _| *b != sym);
        self.base_field_masks.remove(&sym);
    }

    fn restore_shadowed_state(&mut self, sym: SymbolId, prev: ShadowedVarState) {
        if let Some(sp) = prev.decl_span {
            self.decl_spans.insert(sym, sp);
        }
        if let Some(bit) = prev.var_bit {
            self.var_bits.insert(sym, bit);
        }
        if let Some(rk) = prev.ref_kind {
            self.ref_kinds.insert(sym, rk);
        }
        if let Some(hl) = prev.holder_loan {
            self.holder_loans.insert(sym, hl);
        }
        if let Some(chl) = prev.container_held_loans {
            self.container_held_loans.insert(sym, chl);
        }
        if let Some(mo) = prev.mut_borrow_origins {
            self.mut_borrow_origins.insert(sym, mo);
        }
        if let Some(eidx) = prev.var_enum {
            self.var_enums.insert(sym, eidx);
        }
        if let Some(sidx) = prev.var_struct {
            self.var_structs.insert(sym, sidx);
        }
        if let Some(ty) = prev.var_type {
            self.var_types.insert(sym, ty);
        }
        if let Some(mp) = prev.var_match_payload {
            self.var_match_payloads.insert(sym, mp);
        }
        for (f, fbit) in prev.field_bits {
            self.field_bits.insert((sym, f), fbit);
        }
        for (path, rk) in prev.field_ref_kinds {
            self.field_ref_kinds.insert((sym, path), rk);
        }
        if let Some(erk) = prev.array_elem_ref_kind {
            self.array_elem_ref_kinds.insert(sym, erk);
        }
        for (path, rk) in prev.array_elem_field_ref_kinds {
            self.array_elem_field_ref_kinds.insert((sym, path), rk);
        }
        if let Some(mask) = prev.base_field_mask {
            self.base_field_masks.insert(sym, mask);
        }
        for (path, sp) in prev.nested_moved_paths {
            self.nested_moved_paths.insert((sym, path), sp);
        }
    }

    pub(super) fn exit_scope(&mut self) {
        if let Some(vars) = self.scope_stack.pop() {
            for entry in vars.into_iter().rev() {
                self.clear_current_binding(entry.sym);
                if let Some(prev) = entry.shadowed {
                    self.restore_shadowed_state(entry.sym, prev);
                } else {
                    self.declared_vars.remove(&entry.sym);
                }
            }
        }
    }

    pub(super) fn bind_in_current_scope(&mut self, sym: SymbolId, newly_declared: bool) {
        let shadowed = if newly_declared {
            None
        } else {
            Some(self.capture_and_clear_for_shadow(sym))
        };
        if let Some(frame) = self.scope_stack.last_mut() {
            frame.push(ScopeVarEntry { sym, shadowed });
        }
    }

    pub(super) fn snapshot_branch_state(&self) -> BranchStateSnapshot {
        BranchStateSnapshot {
            moved_vars: self.moved_vars.clone(),
            move_origins: self.move_origins.clone(),
            nested_moved_paths: self.nested_moved_paths.clone(),
            shared_loans: self.shared_loans.clone(),
            mutable_loans: self.mutable_loans.clone(),
            loan_origins: self.loan_origins.clone(),
            holder_loans: self.holder_loans.clone(),
            container_held_loans: self.container_held_loans.clone(),
            stmt_temp_loans: self.stmt_temp_loans.clone(),
            ref_kinds: self.ref_kinds.clone(),
            field_ref_kinds: self.field_ref_kinds.clone(),
            array_elem_ref_kinds: self.array_elem_ref_kinds.clone(),
            array_elem_field_ref_kinds: self.array_elem_field_ref_kinds.clone(),
            mut_borrow_origins: self.mut_borrow_origins.clone(),
        }
    }

    pub(super) fn restore_branch_state(&mut self, snap: &BranchStateSnapshot) {
        self.moved_vars = snap.moved_vars.clone();
        self.move_origins = snap.move_origins.clone();
        self.nested_moved_paths = snap.nested_moved_paths.clone();
        self.shared_loans = snap.shared_loans.clone();
        self.mutable_loans = snap.mutable_loans.clone();
        self.loan_origins = snap.loan_origins.clone();
        self.holder_loans = snap.holder_loans.clone();
        self.container_held_loans = snap.container_held_loans.clone();
        self.stmt_temp_loans = snap.stmt_temp_loans.clone();
        self.ref_kinds = snap.ref_kinds.clone();
        self.field_ref_kinds = snap.field_ref_kinds.clone();
        self.array_elem_ref_kinds = snap.array_elem_ref_kinds.clone();
        self.array_elem_field_ref_kinds = snap.array_elem_field_ref_kinds.clone();
        self.mut_borrow_origins = snap.mut_borrow_origins.clone();
    }

    pub(super) fn merge_branch_states(&mut self, snaps: &[BranchStateSnapshot]) {
        if snaps.is_empty() {
            return;
        }
        self.moved_vars = DynBitSet::new();
        self.move_origins.clear();
        self.nested_moved_paths.clear();
        self.shared_loans = DynBitSet::new();
        self.mutable_loans = DynBitSet::new();
        self.loan_origins.clear();
        self.holder_loans.clear();
        self.container_held_loans.clear();
        self.stmt_temp_loans.clear();
        self.ref_kinds.clear();
        self.field_ref_kinds.clear();
        self.array_elem_ref_kinds.clear();
        self.array_elem_field_ref_kinds.clear();
        self.mut_borrow_origins.clear();
        for s in snaps {
            self.moved_vars.union_with(&s.moved_vars);
            for (&bit, &sp) in &s.move_origins {
                if s.moved_vars.contains(bit) {
                    self.move_origins.entry(bit).or_insert(sp);
                }
            }
            for (k, &sp) in &s.nested_moved_paths {
                self.nested_moved_paths.entry(k.clone()).or_insert(sp);
            }
            self.shared_loans.union_with(&s.shared_loans);
            self.mutable_loans.union_with(&s.mutable_loans);
            for (&bit, &orig) in &s.loan_origins {
                self.loan_origins.entry(bit).or_insert(orig);
            }
            for (&sym, &val) in &s.holder_loans {
                self.holder_loans.entry(sym).or_insert(val);
            }
            for (&sym, bits) in &s.container_held_loans {
                let entry = self.container_held_loans.entry(sym).or_default();
                for &b in bits {
                    if !entry.contains(&b) {
                        entry.push(b);
                    }
                }
            }
            self.stmt_temp_loans.extend_from_slice(&s.stmt_temp_loans);
            merge_borrow_map(&mut self.ref_kinds, &s.ref_kinds);
            merge_borrow_map(&mut self.field_ref_kinds, &s.field_ref_kinds);
            merge_borrow_map(&mut self.array_elem_ref_kinds, &s.array_elem_ref_kinds);
            merge_borrow_map(
                &mut self.array_elem_field_ref_kinds,
                &s.array_elem_field_ref_kinds,
            );
            for (&sym, origins) in &s.mut_borrow_origins {
                let entry = self.mut_borrow_origins.entry(sym).or_default();
                for &orig in origins {
                    if !entry.contains(&orig) {
                        entry.push(orig);
                    }
                }
            }
        }
    }

    pub(super) fn propagate_borrowed_alias(&mut self, src: SymbolId, dest: SymbolId) {
        if let Some(&kind) = self.ref_kinds.get(&src) {
            self.ref_kinds.insert(dest, kind);
        }
        let copied_field_refs: Vec<(Vec<SymbolId>, BorrowKind)> = self
            .field_ref_kinds
            .iter()
            .filter_map(|((b, path), &rk)| {
                if *b == src {
                    Some((path.clone(), rk))
                } else {
                    None
                }
            })
            .collect();
        for (path, rk) in copied_field_refs {
            self.field_ref_kinds.insert((dest, path), rk);
        }
        if let Some(&erk) = self.array_elem_ref_kinds.get(&src) {
            self.array_elem_ref_kinds.insert(dest, erk);
        }
        let copied_arr_field_refs: Vec<(Vec<SymbolId>, BorrowKind)> = self
            .array_elem_field_ref_kinds
            .iter()
            .filter_map(|((b, path), &rk)| {
                if *b == src {
                    Some((path.clone(), rk))
                } else {
                    None
                }
            })
            .collect();
        for (path, rk) in copied_arr_field_refs {
            self.array_elem_field_ref_kinds.insert((dest, path), rk);
        }
        if let Some(&hl) = self.holder_loans.get(&src) {
            self.holder_loans.insert(dest, hl);
        }
        if let Some(&ty) = self.var_types.get(&src) {
            self.var_types.insert(dest, ty);
        }
        if let Some(&sidx) = self.var_structs.get(&src) {
            self.var_structs.insert(dest, sidx);
        }
        if let Some(&eidx) = self.var_enums.get(&src) {
            self.var_enums.insert(dest, eidx);
        }
        if let Some(&mp) = self.var_match_payloads.get(&src) {
            self.var_match_payloads.insert(dest, mp);
        }
    }

    fn snapshot_outer_moves(
        &self,
        outer_vars: &HashMap<SymbolId, Option<u32>>,
    ) -> BranchStateSnapshot {
        let mut snap = BranchStateSnapshot {
            moved_vars: DynBitSet::new(),
            move_origins: HashMap::new(),
            nested_moved_paths: HashMap::new(),
            shared_loans: DynBitSet::new(),
            mutable_loans: DynBitSet::new(),
            loan_origins: HashMap::new(),
            holder_loans: HashMap::new(),
            container_held_loans: HashMap::new(),
            mut_borrow_origins: HashMap::new(),
            stmt_temp_loans: Vec::new(),
            ref_kinds: HashMap::new(),
            field_ref_kinds: HashMap::new(),
            array_elem_ref_kinds: HashMap::new(),
            array_elem_field_ref_kinds: HashMap::new(),
        };
        for (&sym, &outer_bit) in outer_vars {
            let cur_bit = self.var_bits.get(&sym).copied();
            if cur_bit != outer_bit {
                continue;
            }
            if let Some(&rk) = self.ref_kinds.get(&sym) {
                snap.ref_kinds.insert(sym, rk);
            }
            for ((b, p), &rk) in &self.field_ref_kinds {
                if *b == sym {
                    snap.field_ref_kinds.insert((*b, p.clone()), rk);
                }
            }
            if let Some(&erk) = self.array_elem_ref_kinds.get(&sym) {
                snap.array_elem_ref_kinds.insert(sym, erk);
            }
            for ((b, p), &rk) in &self.array_elem_field_ref_kinds {
                if *b == sym {
                    snap.array_elem_field_ref_kinds.insert((*b, p.clone()), rk);
                }
            }
            if let Some(bit) = cur_bit {
                if self.moved_vars.contains(bit) {
                    snap.moved_vars.insert(bit);
                    if let Some(&sp) = self.move_origins.get(&bit) {
                        snap.move_origins.insert(bit, sp);
                    }
                }
            }
            if let Some(mask) = self.base_field_masks.get(&sym) {
                for (w_idx, &w) in mask.words.iter().enumerate() {
                    let mut rem = w;
                    while rem != 0 {
                        let tz = rem.trailing_zeros();
                        let fbit = (w_idx as u32) * 64 + tz;
                        if self.moved_vars.contains(fbit) {
                            snap.moved_vars.insert(fbit);
                            if let Some(&sp) = self.move_origins.get(&fbit) {
                                snap.move_origins.insert(fbit, sp);
                            }
                        }
                        rem &= rem - 1;
                    }
                }
            }
            for ((b, path), &sp) in &self.nested_moved_paths {
                if *b == sym {
                    snap.nested_moved_paths.insert((*b, path.clone()), sp);
                }
            }
        }
        snap
    }

    pub(super) fn push_loop_frames(&mut self) {
        let mut outer = HashMap::with_capacity(self.declared_vars.len());
        for &sym in &self.declared_vars {
            outer.insert(sym, self.var_bits.get(&sym).copied());
        }
        self.loop_outer_vars.push(outer);
        self.loop_continue_snaps.push(Vec::new());
        self.loop_break_snaps.push(Vec::new());
    }

    pub(super) fn record_continue_snap(&mut self) {
        let snap = match self.loop_outer_vars.last() {
            Some(outer) => self.snapshot_outer_moves(outer),
            None => self.snapshot_branch_state(),
        };
        if let Some(top) = self.loop_continue_snaps.last_mut() {
            top.push(snap);
        }
    }

    pub(super) fn record_break_snap(&mut self) {
        let snap = match self.loop_outer_vars.last() {
            Some(outer) => self.snapshot_outer_moves(outer),
            None => self.snapshot_branch_state(),
        };
        if let Some(top) = self.loop_break_snaps.last_mut() {
            top.push(snap);
        }
    }

    pub(super) fn pop_loop_frames(
        &mut self,
    ) -> (Vec<BranchStateSnapshot>, Vec<BranchStateSnapshot>) {
        let _ = self.loop_outer_vars.pop();
        let conts = self.loop_continue_snaps.pop().unwrap_or_default();
        let brks = self.loop_break_snaps.pop().unwrap_or_default();
        (conts, brks)
    }

    pub(super) fn snaps_add_new_moves(
        before: &BranchStateSnapshot,
        backedges: &[BranchStateSnapshot],
    ) -> bool {
        backedges.iter().any(|s| {
            s.moved_vars.has_any_outside(&before.moved_vars)
                || s.nested_moved_paths
                    .keys()
                    .any(|k| !before.nested_moved_paths.contains_key(k))
                || borrow_map_adds_constraint(&before.ref_kinds, &s.ref_kinds)
                || borrow_map_adds_constraint(&before.field_ref_kinds, &s.field_ref_kinds)
                || borrow_map_adds_constraint(
                    &before.array_elem_ref_kinds,
                    &s.array_elem_ref_kinds,
                )
                || borrow_map_adds_constraint(
                    &before.array_elem_field_ref_kinds,
                    &s.array_elem_field_ref_kinds,
                )
        })
    }

    pub(super) fn merge_loop_backedge_moves(
        before: &BranchStateSnapshot,
        backedges: &[BranchStateSnapshot],
    ) -> BranchStateSnapshot {
        let mut out = before.clone();
        for s in backedges {
            out.moved_vars.union_with(&s.moved_vars);
            for (&bit, &sp) in &s.move_origins {
                if s.moved_vars.contains(bit) {
                    out.move_origins.entry(bit).or_insert(sp);
                }
            }
            for (k, &sp) in &s.nested_moved_paths {
                out.nested_moved_paths.entry(k.clone()).or_insert(sp);
            }
            merge_borrow_map(&mut out.ref_kinds, &s.ref_kinds);
            merge_borrow_map(&mut out.field_ref_kinds, &s.field_ref_kinds);
            merge_borrow_map(&mut out.array_elem_ref_kinds, &s.array_elem_ref_kinds);
            merge_borrow_map(
                &mut out.array_elem_field_ref_kinds,
                &s.array_elem_field_ref_kinds,
            );
        }
        out
    }

    pub(super) fn merge_borrow_from_snap(&mut self, snap: &BranchStateSnapshot) {
        merge_borrow_map(&mut self.ref_kinds, &snap.ref_kinds);
        merge_borrow_map(&mut self.field_ref_kinds, &snap.field_ref_kinds);
        merge_borrow_map(&mut self.array_elem_ref_kinds, &snap.array_elem_ref_kinds);
        merge_borrow_map(
            &mut self.array_elem_field_ref_kinds,
            &snap.array_elem_field_ref_kinds,
        );
    }

    pub(super) fn field_bit(&mut self, base: SymbolId, field: SymbolId) -> u32 {
        if let Some(&b) = self.field_bits.get(&(base, field)) {
            return b;
        }
        let bit = self.next_loan_bit;
        self.next_loan_bit += 1;
        self.field_bits.insert((base, field), bit);
        self.base_field_masks.entry(base).or_default().insert(bit);
        bit
    }

    pub(super) fn any_field_loaned(
        &self,
        base: SymbolId,
        shared: bool,
        mutable: bool,
    ) -> Option<u32> {
        let mask = self.base_field_masks.get(&base)?;
        if mutable {
            if let Some(bit) = self.mutable_loans.first_intersecting_bit(mask) {
                return Some(bit);
            }
        }
        if shared {
            if let Some(bit) = self.shared_loans.first_intersecting_bit(mask) {
                return Some(bit);
            }
        }
        None
    }

    pub(super) fn any_field_moved(&self, base: SymbolId) -> Option<u32> {
        let mask = self.base_field_masks.get(&base)?;
        self.moved_vars.first_intersecting_bit(mask)
    }

    pub(super) fn any_nested_field_moved(&self, base: SymbolId) -> Option<Span> {
        self.nested_moved_paths
            .iter()
            .find(|((b, _), _)| *b == base)
            .map(|(_, &sp)| sp)
    }

    pub(super) fn nested_child_moved(&self, base: SymbolId, prefix: &[SymbolId]) -> Option<Span> {
        self.nested_moved_paths
            .iter()
            .find(|((b, path), _)| {
                *b == base && path.len() > prefix.len() && path.starts_with(prefix)
            })
            .map(|(_, &sp)| sp)
    }

    pub(super) fn nested_ancestor_moved(&self, base: SymbolId, target: &[SymbolId]) -> Option<Span> {
        self.nested_moved_paths
            .iter()
            .find(|((b, path), _)| {
                *b == base && target.len() >= path.len() && target.starts_with(path)
            })
            .map(|(_, &sp)| sp)
    }


    #[inline]
    pub(super) fn record_use(
        &mut self,
        sym: SymbolId,
        stmt_idx: usize,
        loop_anchor: Option<usize>,
    ) {
        let eff = loop_anchor.map(|l| l.max(stmt_idx)).unwrap_or(stmt_idx);
        self.last_use_stmt
            .entry(sym)
            .and_modify(|prev| {
                if eff > *prev {
                    *prev = eff
                }
            })
            .or_insert(eff);
    }

    pub(super) fn build_loan_causal_chain(
        &self,
        table: &AstTable,
        conflict_bit: u32,
        conflict_span: Span,
        conflict_desc: &str,
    ) -> (Vec<DiagnosticLabel>, Option<String>) {
        let mut labels = Vec::new();
        let mut help = None;
        if let Some(orig) = self.loan_origins.get(&conflict_bit) {
            let kind_str = match orig.kind {
                BorrowKind::Shared => "immutable (`&`)",
                BorrowKind::Mutable => "mutable (`&mut`)",
            };
            labels.push(DiagnosticLabel {
                span: orig.loan_span,
                message: format!("[1] {} borrow originates here", kind_str),
            });
            labels.push(DiagnosticLabel {
                span: conflict_span,
                message: format!("[2] {}", conflict_desc),
            });
            if let Some(holder) = orig.holder {
                if let Some(&last_idx) = self.last_use_stmt.get(&holder) {
                    if let Some((_, rel_sp)) = table.pod.stmt_node(StmtId(last_idx as u32)) {
                        let hname = table.symbols.resolve(holder);
                        labels.push(DiagnosticLabel {
                            span: rel_sp,
                            message: format!(
                                "[3] borrow held by `{}` stays live until its last NLL use here",
                                hname
                            ),
                        });
                        help = Some(format!(
                            "Polonius NLL automatically releases `{}` right after that last use; move the conflicting statement past it",
                            hname
                        ));
                    }
                }
            }
        }
        (labels, help)
    }

    pub(super) fn build_immutable_causal_hint(
        &self,
        sym: SymbolId,
        name: &str,
        conflict_span: Span,
        action: &str,
    ) -> (Vec<DiagnosticLabel>, Option<String>) {
        let mut labels = Vec::new();
        if let Some(&dsp) = self.decl_spans.get(&sym) {
            labels.push(DiagnosticLabel {
                span: dsp,
                message: format!("[1] `{}` declared as immutable binding here", name),
            });
            labels.push(DiagnosticLabel {
                span: conflict_span,
                message: format!("[2] {}", action),
            });
        }
        (
            labels,
            Some(format!(
                "declare `{}` as mutable: `let mut {} = ...;`",
                name, name
            )),
        )
    }

    pub(super) fn report_loan_conflict(
        &self,
        table: &AstTable,
        report: &mut SemaReport,
        code: &'static str,
        conflict_bit: u32,
        span: Span,
        msg: String,
        desc: &str,
    ) {
        let (labels, help) = self.build_loan_causal_chain(table, conflict_bit, span, desc);
        report.push_rich(code, msg, span, labels, help, None);
    }

    pub(super) fn report_immutable_error(
        &self,
        report: &mut SemaReport,
        code: &'static str,
        sym: SymbolId,
        name: &str,
        span: Span,
        msg: String,
        action: &str,
    ) {
        let (labels, help) = self.build_immutable_causal_hint(sym, name, span, action);
        report.push_rich(code, msg, span, labels, help, None);
    }

    pub(super) fn emit_e0382_moved_at(
        &self,
        table: &AstTable,
        sym: SymbolId,
        move_span: Option<Span>,
        use_span: Span,
        partial: bool,
        action_desc: &str,
        report: &mut SemaReport,
    ) {
        let name = table.symbols.resolve(sym);
        let mut labels = Vec::new();
        if let Some(msp) = move_span {
            let m_msg = if partial {
                format!("[1] field of `{}` moved here", name)
            } else {
                format!("[1] value `{}` moved here", name)
            };
            labels.push(DiagnosticLabel {
                span: msp,
                message: m_msg,
            });
            labels.push(DiagnosticLabel {
                span: use_span,
                message: format!("[2] {}", action_desc),
            });
        }
        let headline = if partial {
            format!("Use of partially moved value `{}`", name)
        } else {
            format!("Use of moved value `{}`", name)
        };
        report.push_rich(
            "E0382",
            headline,
            use_span,
            labels,
            Some(format!(
                "borrow `&{}` instead of moving if you still need `{}`",
                name, name
            )),
            None,
        );
    }

    pub(super) fn release_scoped_iter_loan(&mut self, bit: u32) {
        if let Some(cnt) = self.scoped_shared_loan_counts.get_mut(&bit) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.scoped_shared_loan_counts.remove(&bit);
            }
        }
        self.release_loan_bit_if_unused(bit, BorrowKind::Shared);
    }

    pub(super) fn release_loan_bit_if_unused(&mut self, bit: u32, kind: BorrowKind) {
        let held_by_var = self
            .holder_loans
            .values()
            .any(|&(b, k)| b == bit && k == kind)
            || (kind == BorrowKind::Mutable
                && self
                    .container_held_loans
                    .values()
                    .any(|bits| bits.contains(&bit)));
        let held_by_scope = kind == BorrowKind::Shared
            && self
                .scoped_shared_loan_counts
                .get(&bit)
                .copied()
                .unwrap_or(0)
                > 0;
        if !held_by_var && !held_by_scope {
            match kind {
                BorrowKind::Shared => self.shared_loans.remove(bit),
                BorrowKind::Mutable => self.mutable_loans.remove(bit),
            }
        }
        let any_held = self.holder_loans.values().any(|&(b, _)| b == bit)
            || self
                .container_held_loans
                .values()
                .any(|bits| bits.contains(&bit))
            || self
                .scoped_shared_loan_counts
                .get(&bit)
                .copied()
                .unwrap_or(0)
                > 0;
        if !any_held {
            self.loan_origins.remove(&bit);
        }
    }

    pub(super) fn record_loan_holder(
        &mut self,
        bit: u32,
        kind: BorrowKind,
        holder: Option<SymbolId>,
        span: Span,
    ) {
        self.loan_origins.insert(
            bit,
            ActiveLoanOrigin {
                loan_span: span,
                holder,
                kind,
            },
        );
        if let Some(h) = holder {
            if self.staging_let_sym == Some(h) {
                self.staged_let_loans.push((bit, kind, span));
            } else {
                self.ref_kinds.insert(h, kind);
                self.holder_loans.insert(h, (bit, kind));
            }
        } else {
            self.stmt_temp_loans.push((bit, kind));
        }
    }

    pub(super) fn release_expired_nll(&mut self, stmt_idx: usize) {
        for (tbit, tkind) in std::mem::take(&mut self.stmt_temp_loans) {
            self.release_loan_bit_if_unused(tbit, tkind);
        }
        let expired: Vec<SymbolId> = self
            .holder_loans
            .keys()
            .copied()
            .filter(|sym| {
                self.last_use_stmt
                    .get(sym)
                    .map(|&last| last <= stmt_idx)
                    .unwrap_or(true)
            })
            .collect();
        for sym in expired {
            if let Some((bit, kind)) = self.holder_loans.remove(&sym) {
                self.release_loan_bit_if_unused(bit, kind);
            }
        }
    }

    pub(super) fn lookup_var_type(&self, sym: SymbolId) -> Option<TypeId> {
        lookup_var_type_maps(&self.var_types, &self.var_structs, &self.var_enums, sym)
    }

    pub(super) fn infer_expr_type(&self, table: &AstTable, expr_id: ExprId) -> Option<TypeId> {
        infer_expr_type_with(table, &self.var_types, &self.var_structs, &self.var_enums, expr_id)
    }

    pub(super) fn infer_match_payload_info(
        &self,
        table: &AstTable,
        scrutinee: ExprId,
    ) -> Option<(TypeId, bool)> {
        infer_match_payload_info_with(
            table,
            &self.var_types,
            &self.var_structs,
            &self.var_enums,
            &self.var_match_payloads,
            scrutinee,
        )
    }

    pub(super) fn var_was_moved_in_scope(&self, sym: SymbolId) -> bool {
        if let Some(bit) = self.lookup_var_bit(sym) {
            if self.moved_vars.contains(bit) {
                return true;
            }
        }
        self.any_field_moved(sym).is_some() || self.any_nested_field_moved(sym).is_some()
    }

    pub(super) fn var_is_non_copy_struct(&self, table: &AstTable, sym: SymbolId) -> bool {
        if let Some(&sidx) = self.var_structs.get(&sym) {
            return is_struct_non_copy(table, sidx);
        }
        if let Some(&ty) = self.var_types.get(&sym) {
            if let TypeKind::Struct(sidx) = ty.classify() {
                return is_struct_non_copy(table, sidx);
            }
        }
        false
    }

    pub(super) fn underlying_type_is_non_copy(&self, table: &AstTable, sym: SymbolId) -> bool {
        if self.var_is_non_copy_struct(table, sym) {
            return true;
        }
        if let Some(&ty) = self.var_types.get(&sym) {
            return !is_type_copy(table, ty);
        }
        false
    }

    pub(super) fn var_is_non_copy(&self, table: &AstTable, sym: SymbolId) -> bool {
        if self.ref_kinds.contains_key(&sym) {
            return false;
        }
        self.underlying_type_is_non_copy(table, sym)
    }

    pub(super) fn is_ref_var(&self, sym: SymbolId) -> bool {
        self.ref_kinds.contains_key(&sym)
    }

    #[inline]
    pub(super) fn is_binding_mutably_accessible(&self, sym: SymbolId, bit: u32) -> bool {
        match self.ref_kinds.get(&sym).copied() {
            Some(BorrowKind::Shared) => false,
            Some(BorrowKind::Mutable) => true,
            None => self.mutable_vars.contains(bit),
        }
    }

    pub(super) fn decl_span(&self, sym: SymbolId) -> Option<Span> {
        self.decl_spans.get(&sym).copied()
    }

    pub(super) fn begin_let_init(&mut self, sym: SymbolId) {
        self.staging_let_sym = Some(sym);
        self.staged_let_loans.clear();
    }

    pub(super) fn propagate_match_source_loan(
        &mut self,
        table: &AstTable,
        expr_id: ExprId,
        dest: SymbolId,
        span: Span,
    ) {
        if let Some((ExprView::Match { scrutinee, .. }, _)) = table.pod.expr_node(expr_id) {
            if let Some((ExprView::Var(scrut_sym), _)) = table.pod.expr_node(scrutinee) {
                if let Some(&(bit, kind)) = self.holder_loans.get(&scrut_sym) {
                    self.holder_loans.insert(dest, (bit, kind));
                    self.loan_origins.entry(bit).or_insert(ActiveLoanOrigin {
                        loan_span: span,
                        holder: Some(dest),
                        kind,
                    });
                }
            }
        }
    }

    pub(super) fn register_param(
        &mut self,
        sym: SymbolId,
        ty: TypeId,
        borrow_kind: Option<BorrowKind>,
        mutable: bool,
        span: Span,
    ) {
        self.declared_vars.insert(sym);
        self.param_vars.insert(sym);
        self.decl_spans.insert(sym, span);
        self.var_types.insert(sym, ty);
        if let Some(bk) = borrow_kind.or_else(|| {
            ty.is_explicit_ref()
                .then(|| ty.borrow_kind())
                .flatten()
        }) {
            self.ref_kinds.insert(sym, bk);
        }
        let vbit = self.ensure_var_bit(sym);
        if mutable {
            self.mutable_vars.insert(vbit);
        } else {
            self.mutable_vars.remove(vbit);
        }
        match ty.classify() {
            TypeKind::Enum(idx) => {
                self.var_enums.insert(sym, idx);
            }
            TypeKind::Struct(idx) => {
                self.var_structs.insert(sym, idx);
            }
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) => {
                if let Some(ebk) = elem.borrow_kind() {
                    self.array_elem_ref_kinds.insert(sym, ebk);
                }
            }
            _ => {}
        }
    }

    pub(super) fn declare_let(
        &mut self,
        name: SymbolId,
        mutable: bool,
        ty: TypeId,
        inferred_enum: Option<usize>,
        inferred_struct: Option<usize>,
        span: Span,
    ) {
        let newly_declared = self.declared_vars.insert(name);
        self.bind_in_current_scope(name, newly_declared);
        self.decl_spans.insert(name, span);
        self.var_types.insert(name, ty);
        if ty.is_explicit_ref() {
            if let Some(bk) = ty.borrow_kind() {
                self.ref_kinds.entry(name).or_insert(bk);
            }
        }
        let vbit = self.ensure_var_bit(name);
        if mutable {
            self.mutable_vars.insert(vbit);
        } else {
            self.mutable_vars.remove(vbit);
        }
        self.moved_vars.remove(vbit);
        match ty.classify() {
            TypeKind::Enum(idx) => {
                self.var_enums.insert(name, idx);
            }
            TypeKind::Struct(idx) => {
                self.var_structs.insert(name, idx);
            }
            TypeKind::Array(elem, _) | TypeKind::Vec(elem) => {
                if let Some(ebk) = elem.borrow_kind() {
                    self.array_elem_ref_kinds.entry(name).or_insert(ebk);
                }
            }
            _ => {
                if let Some(idx) = inferred_enum {
                    self.var_enums.insert(name, idx);
                }
                if let Some(idx) = inferred_struct {
                    self.var_structs.insert(name, idx);
                }
            }
        }
    }

    pub(super) fn copy_src_type_hints_if_missing(&mut self, source: SymbolId, dest: SymbolId) {
        if !self.var_structs.contains_key(&dest) {
            if let Some(&sidx) = self.var_structs.get(&source) {
                self.var_structs.insert(dest, sidx);
            }
        }
        if !self.var_enums.contains_key(&dest) {
            if let Some(&eidx) = self.var_enums.get(&source) {
                self.var_enums.insert(dest, eidx);
            }
        }
        if !self.var_types.contains_key(&dest) {
            if let Some(&ty) = self.var_types.get(&source) {
                self.var_types.insert(dest, ty);
            }
        }
    }

    pub(super) fn is_declared_var(&self, sym: SymbolId) -> bool {
        self.declared_vars.contains(&sym)
    }

    pub(super) fn is_non_ref_declared_local(&self, sym: SymbolId) -> bool {
        self.declared_vars.contains(&sym)
            && !self.param_vars.contains(&sym)
            && !self.ref_kinds.contains_key(&sym)
    }

    pub(super) fn var_scope_depth(&self, sym: SymbolId) -> usize {
        if self.param_vars.contains(&sym) {
            return 0;
        }
        self.scope_stack
            .iter()
            .rposition(|sc| sc.iter().any(|e| e.sym == sym))
            .map(|i| i + 1)
            .unwrap_or(0)
    }

    pub(super) fn mut_origins_of(&self, sym: SymbolId) -> &[MutBorrowOrigin] {
        self.mut_borrow_origins
            .get(&sym)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub(super) fn set_mut_origins(&mut self, sym: SymbolId, origins: Vec<MutBorrowOrigin>) {
        if origins.is_empty() {
            self.mut_borrow_origins.remove(&sym);
        } else {
            self.mut_borrow_origins.insert(sym, origins);
        }
    }

    pub(super) fn merge_mut_origins(&mut self, sym: SymbolId, origins: &[MutBorrowOrigin]) {
        if origins.is_empty() {
            return;
        }
        let entry = self.mut_borrow_origins.entry(sym).or_default();
        for &o in origins {
            if !entry.contains(&o) {
                entry.push(o);
            }
        }
    }

    pub(super) fn make_mut_origin(&self, sym: SymbolId) -> MutBorrowOrigin {
        MutBorrowOrigin {
            sym,
            decl_depth: self.var_scope_depth(sym),
            is_non_ref_local: self.is_non_ref_declared_local(sym),
        }
    }

    pub(super) fn min_effective_store_depth(&self, target_sym: SymbolId, deref_write: bool) -> usize {
        let base = self.var_scope_depth(target_sym);
        if !deref_write {
            return base;
        }
        self.mut_origins_of(target_sym)
            .iter()
            .map(|o| o.decl_depth)
            .min()
            .map(|m| m.min(base))
            .unwrap_or(base)
    }

    pub(super) fn ref_kind(&self, sym: SymbolId) -> Option<BorrowKind> {
        self.ref_kinds.get(&sym).copied()
    }

    pub(super) fn clear_expr_mut_origins(&mut self, expr_id: ExprId) {
        self.expr_mut_origins.remove(&expr_id);
    }

    pub(super) fn get_expr_mut_origins(&self, expr_id: ExprId) -> &[MutBorrowOrigin] {
        self.expr_mut_origins
            .get(&expr_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub(super) fn set_expr_mut_origins(
        &mut self,
        expr_id: ExprId,
        origins: Vec<MutBorrowOrigin>,
    ) {
        if origins.is_empty() {
            self.expr_mut_origins.remove(&expr_id);
        } else {
            self.expr_mut_origins.insert(expr_id, origins);
        }
    }

    pub(super) fn extend_expr_mut_origins(&mut self, expr_id: ExprId, origins: &[MutBorrowOrigin]) {
        if origins.is_empty() {
            return;
        }
        let entry = self.expr_mut_origins.entry(expr_id).or_default();
        for &o in origins {
            if !entry.contains(&o) {
                entry.push(o);
            }
        }
    }

    pub(super) fn acquire_container_mut_handle_loan(
        &mut self,
        table: &AstTable,
        container_sym: Option<SymbolId>,
        arg_sym: SymbolId,
        span: Span,
        report: &mut SemaReport,
    ) {
        let bit = self.ensure_var_bit(arg_sym);
        if self.mutable_loans.contains(bit) || self.shared_loans.contains(bit) {
            let name = table.symbols.resolve(arg_sym);
            let msg = format!(
                "Cannot borrow `{}` as mutable more than once at a time",
                name
            );
            self.report_loan_conflict(
                table,
                report,
                "E0499",
                bit,
                span,
                msg,
                "mutable reference handle already stored in active container",
            );
            return;
        }
        self.mutable_loans.insert(bit);
        self.loan_origins.insert(
            bit,
            ActiveLoanOrigin {
                loan_span: span,
                holder: None,
                kind: BorrowKind::Mutable,
            },
        );
        if let Some(csym) = container_sym {
            let entry = self.container_held_loans.entry(csym).or_default();
            if !entry.contains(&bit) {
                entry.push(bit);
            }
        } else {
            self.stmt_temp_loans.push((bit, BorrowKind::Mutable));
        }
    }
}
