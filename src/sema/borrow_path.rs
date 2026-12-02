//! Nested struct/tuple/array borrow path tracking, flow-sensitive collection,
//! move inheritance, and assignment refresh for `rux::sema`.
//!
//! Boundary invariant: strictly downward-only on `super::{borrow_scope, type_info}`
//! and `crate::core` (never imports `super::borrow` or `super::ownership`).

use super::borrow_scope::{ActiveLoanOrigin, BorrowChecker};
use super::type_info::{
    extract_field_access_chain, extract_field_path_shared, infer_expr_type_with, is_type_copy,
    step_struct_init_chain, struct_field_borrow_from_type, struct_field_borrow_is_leaf_ref,
};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Default)]
struct LocalBorrowEnv {
    shadowed_vars: HashSet<SymbolId>,
    ref_kinds: HashMap<SymbolId, BorrowKind>,
    field_ref_kinds: HashMap<(SymbolId, Vec<SymbolId>), BorrowKind>,
    array_elem_ref_kinds: HashMap<SymbolId, BorrowKind>,
    array_elem_field_ref_kinds: HashMap<(SymbolId, Vec<SymbolId>), BorrowKind>,
}

impl LocalBorrowEnv {
    fn clear_var(&mut self, sym: SymbolId) {
        self.shadowed_vars.insert(sym);
        self.ref_kinds.remove(&sym);
        self.field_ref_kinds.retain(|(b, _), _| *b != sym);
        self.array_elem_ref_kinds.remove(&sym);
        self.array_elem_field_ref_kinds
            .retain(|(b, _), _| *b != sym);
    }
}

impl BorrowChecker {
    pub(super) fn struct_field_borrow_from_expr_type(
        &self,
        table: &AstTable,
        root_expr: ExprId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        let ty = self.infer_expr_type(table, root_expr)?;
        struct_field_borrow_from_type(table, ty, fields)
    }

    pub(super) fn field_ref_kind_along_path(
        &self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        if fields.is_empty() {
            return self.ref_kinds.get(&base).copied();
        }
        let mut acc = self.ref_kinds.get(&base).copied();
        if acc == Some(BorrowKind::Shared) {
            return Some(BorrowKind::Shared);
        }
        for end in 1..=fields.len() {
            if let Some(&rk) = self.field_ref_kinds.get(&(base, fields[..end].to_vec())) {
                if rk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                acc = Some(rk);
            }
        }
        if let Some(base_ty) = self.lookup_var_type(base) {
            if let Some(sbk) = struct_field_borrow_from_type(table, base_ty, fields) {
                if sbk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                if acc.is_none() {
                    acc = Some(sbk);
                }
            }
        }
        acc
    }

    pub(super) fn array_field_ref_kind_along_path(
        &self,
        table: &AstTable,
        arr_sym: SymbolId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        let mut acc = self.array_elem_ref_kinds.get(&arr_sym).copied();
        if acc == Some(BorrowKind::Shared) {
            return Some(BorrowKind::Shared);
        }
        for end in 1..=fields.len() {
            if let Some(&rk) = self
                .array_elem_field_ref_kinds
                .get(&(arr_sym, fields[..end].to_vec()))
            {
                if rk == BorrowKind::Shared {
                    return Some(BorrowKind::Shared);
                }
                acc = Self::merge_borrow_kinds(acc, Some(rk));
            }
        }
        if let Some(arr_ty) = self.lookup_var_type(arr_sym) {
            let elem_ty = match arr_ty.classify() {
                TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                _ => None,
            };
            if let Some(ety) = elem_ty {
                if let Some(sbk) = struct_field_borrow_from_type(table, ety, fields) {
                    if sbk == BorrowKind::Shared {
                        return Some(BorrowKind::Shared);
                    }
                    if acc.is_none() {
                        acc = Some(sbk);
                    }
                }
            }
        }
        acc
    }

    pub(super) fn prefix_field_ref_kind(
        &self,
        table: &AstTable,
        base: SymbolId,
        fields: &[SymbolId],
    ) -> Option<BorrowKind> {
        if fields.len() <= 1 {
            return self.ref_kinds.get(&base).copied();
        }
        self.field_ref_kind_along_path(table, base, &fields[..fields.len() - 1])
    }

    pub(super) fn expr_field_chain_borrow_kind(
        &self,
        table: &AstTable,
        expr_id: ExprId,
    ) -> Option<BorrowKind> {
        let masked = HashSet::new();
        self.expr_borrowed_kind_masked(table, expr_id, &masked, 0)
    }

    pub(super) fn array_elem_ref_kind(&self, base: SymbolId) -> Option<BorrowKind> {
        self.array_elem_ref_kinds.get(&base).copied()
    }

    #[inline]
    pub(super) fn merge_borrow_kinds(
        a: Option<BorrowKind>,
        b: Option<BorrowKind>,
    ) -> Option<BorrowKind> {
        match (a, b) {
            (Some(BorrowKind::Shared), _) | (_, Some(BorrowKind::Shared)) => {
                Some(BorrowKind::Shared)
            }
            (Some(k), _) | (_, Some(k)) => Some(k),
            (None, None) => None,
        }
    }

    fn collect_struct_type_field_borrows(
        table: &AstTable,
        ty: TypeId,
        prefix: &mut Vec<SymbolId>,
        out: &mut Vec<(Vec<SymbolId>, BorrowKind)>,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        let TypeKind::Struct(sidx) = ty.classify() else {
            return;
        };
        let Some(sdef) = table.structs.get(sidx) else {
            return;
        };
        for (fi, fdef) in sdef.fields.iter().enumerate() {
            prefix.push(fdef.name);
            let decl_bk = table
                .struct_field_borrow(sidx, fi)
                .or_else(|| fdef.ty.borrow_kind());
            if let Some(bk) = decl_bk {
                out.push((prefix.clone(), bk));
            }
            Self::collect_struct_type_field_borrows(table, fdef.ty, prefix, out, depth + 1);
            prefix.pop();
        }
    }

    fn env_lookup_ref_kind(&self, env: &LocalBorrowEnv, sym: SymbolId) -> Option<BorrowKind> {
        if env.shadowed_vars.contains(&sym) {
            env.ref_kinds.get(&sym).copied()
        } else {
            env.ref_kinds
                .get(&sym)
                .copied()
                .or_else(|| self.ref_kinds.get(&sym).copied())
        }
    }

    fn env_collect_var_field_borrows(
        &self,
        table: &AstTable,
        env: &LocalBorrowEnv,
        src_sym: SymbolId,
        prefix: &[SymbolId],
        out: &mut Vec<(Vec<SymbolId>, BorrowKind)>,
    ) {
        if env.shadowed_vars.contains(&src_sym) {
            for ((b, sub_path), &rk) in &env.field_ref_kinds {
                if *b == src_sym {
                    let mut full = Vec::with_capacity(prefix.len() + sub_path.len());
                    full.extend_from_slice(prefix);
                    full.extend_from_slice(sub_path);
                    out.push((full, rk));
                }
            }
            return;
        }
        for ((b, sub_path), &rk) in &self.field_ref_kinds {
            if *b == src_sym {
                let mut full = Vec::with_capacity(prefix.len() + sub_path.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(sub_path);
                out.push((full, rk));
            }
        }
        if let Some(ty) = self.lookup_var_type(src_sym) {
            let mut pfx = prefix.to_vec();
            Self::collect_struct_type_field_borrows(table, ty, &mut pfx, out, 0);
        }
    }

    fn env_collect_field_access_borrows(
        &self,
        table: &AstTable,
        env: &LocalBorrowEnv,
        root_sym: SymbolId,
        base_fields: &[SymbolId],
        prefix: &[SymbolId],
        out: &mut Vec<(Vec<SymbolId>, BorrowKind)>,
    ) {
        let source_map = if env.shadowed_vars.contains(&root_sym) {
            &env.field_ref_kinds
        } else {
            &self.field_ref_kinds
        };
        for ((b, path), &rk) in source_map {
            if *b == root_sym && path.len() > base_fields.len() && path.starts_with(base_fields) {
                let mut full = Vec::with_capacity(prefix.len() + path.len() - base_fields.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(&path[base_fields.len()..]);
                out.push((full, rk));
            }
        }
        if !env.shadowed_vars.contains(&root_sym) {
            if let Some(mut cur_ty) = self.lookup_var_type(root_sym) {
                for &fld in base_fields {
                    let TypeKind::Struct(sidx) = cur_ty.classify() else {
                        return;
                    };
                    let Some(fdef) = table
                        .structs
                        .get(sidx)
                        .and_then(|sd| sd.fields.iter().find(|f| f.name == fld))
                    else {
                        return;
                    };
                    cur_ty = fdef.ty;
                }
                let mut pfx = prefix.to_vec();
                Self::collect_struct_type_field_borrows(table, cur_ty, &mut pfx, out, 0);
            }
        }
    }

    fn expr_borrowed_kind_with_env(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        env: &LocalBorrowEnv,
        depth: usize,
    ) -> Option<BorrowKind> {
        if expr_id == ExprId::NONE || depth >= 16 {
            return None;
        }
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return None;
        };
        match view {
            ExprView::Var(sym) => self.env_lookup_ref_kind(env, sym),
            ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => Some(kind),
            ExprView::Deref(inner) => self.expr_borrowed_kind_with_env(table, inner, env, depth + 1),
            ExprView::FieldAccess { base, .. } => {
                if let Some((root, fields)) = extract_field_access_chain(table, expr_id) {
                    if let Some((ExprView::Var(root_sym), _)) = table.pod.expr_node(root) {
                        if env.shadowed_vars.contains(&root_sym) {
                            let mut acc = env.ref_kinds.get(&root_sym).copied();
                            for end in 1..=fields.len() {
                                if let Some(&rk) =
                                    env.field_ref_kinds.get(&(root_sym, fields[..end].to_vec()))
                                {
                                    acc = Self::merge_borrow_kinds(acc, Some(rk));
                                }
                            }
                            if acc.is_some() {
                                return acc;
                            }
                        }
                    } else if let Some((ExprView::ArrayIndex { base: arr_sym, .. }, _)) =
                        table.pod.expr_node(root)
                    {
                        if env.shadowed_vars.contains(&arr_sym) {
                            let mut acc = env.array_elem_ref_kinds.get(&arr_sym).copied();
                            for end in 1..=fields.len() {
                                if let Some(&rk) = env
                                    .array_elem_field_ref_kinds
                                    .get(&(arr_sym, fields[..end].to_vec()))
                                {
                                    acc = Self::merge_borrow_kinds(acc, Some(rk));
                                }
                            }
                            if acc.is_some() {
                                return acc;
                            }
                        }
                    }
                }
                if env.shadowed_vars.is_empty() {
                    self.expr_borrowed_kind(table, expr_id, depth)
                } else {
                    let mut masked = env.shadowed_vars.clone();
                    let _ = &mut masked;
                    self.expr_borrowed_kind_masked(table, expr_id, &masked, depth)
                        .or_else(|| self.expr_borrowed_kind_with_env(table, base, env, depth + 1))
                }
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let k1 = self.expr_borrowed_kind_with_env(table, then_expr, env, depth + 1);
                let k2 = if has_else && else_expr != ExprId::NONE {
                    self.expr_borrowed_kind_with_env(table, else_expr, env, depth + 1)
                } else {
                    None
                };
                Self::merge_borrow_kinds(k1, k2)
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                let mut sub_env = env.clone();
                self.step_block_env(table, stmt_start, stmt_len, &mut sub_env, depth + 1);
                self.expr_borrowed_kind_with_env(table, tail, &sub_env, depth + 1)
            }
            _ => self.expr_borrowed_kind_masked(table, expr_id, &env.shadowed_vars, depth),
        }
    }

    fn env_collect_var_array_borrows(
        &self,
        table: &AstTable,
        env: &LocalBorrowEnv,
        sym: SymbolId,
    ) -> (Option<BorrowKind>, Vec<(Vec<SymbolId>, BorrowKind)>) {
        if env.shadowed_vars.contains(&sym) {
            let erk = env.array_elem_ref_kinds.get(&sym).copied();
            let efields = env
                .array_elem_field_ref_kinds
                .iter()
                .filter_map(|((b, p), &rk)| (*b == sym).then(|| (p.clone(), rk)))
                .collect();
            return (erk, efields);
        }
        let erk = self.array_elem_ref_kinds.get(&sym).copied();
        let mut efields: Vec<(Vec<SymbolId>, BorrowKind)> = self
            .array_elem_field_ref_kinds
            .iter()
            .filter_map(|((b, p), &rk)| (*b == sym).then(|| (p.clone(), rk)))
            .collect();
        if let Some(arr_ty) = self.lookup_var_type(sym) {
            if let TypeKind::Array(elem_ty, _) | TypeKind::Vec(elem_ty) = arr_ty.classify() {
                let mut pfx = Vec::new();
                Self::collect_struct_type_field_borrows(table, elem_ty, &mut pfx, &mut efields, 0);
            }
        }
        (erk, efields)
    }

    fn merge_env_var_from_branches(
        &self,
        table: &AstTable,
        dst: &mut LocalBorrowEnv,
        sym: SymbolId,
        branches: &[&LocalBorrowEnv],
    ) {
        let mut merged_rk: Option<BorrowKind> = None;
        let mut merged_fields: HashMap<Vec<SymbolId>, BorrowKind> = HashMap::new();
        let mut merged_arr_rk: Option<BorrowKind> = None;
        let mut merged_arr_fields: HashMap<Vec<SymbolId>, BorrowKind> = HashMap::new();
        for br in branches {
            merged_rk = Self::merge_borrow_kinds(merged_rk, self.env_lookup_ref_kind(br, sym));
            let mut frefs = Vec::new();
            self.env_collect_var_field_borrows(table, br, sym, &[], &mut frefs);
            for (p, k) in frefs {
                let entry = merged_fields.entry(p).or_insert(k);
                if let Some(m) = Self::merge_borrow_kinds(Some(*entry), Some(k)) {
                    *entry = m;
                }
            }
            let (ak, af) = self.env_collect_var_array_borrows(table, br, sym);
            merged_arr_rk = Self::merge_borrow_kinds(merged_arr_rk, ak);
            for (p, k) in af {
                let entry = merged_arr_fields.entry(p).or_insert(k);
                if let Some(m) = Self::merge_borrow_kinds(Some(*entry), Some(k)) {
                    *entry = m;
                }
            }
        }
        dst.clear_var(sym);
        if let Some(k) = merged_rk {
            dst.ref_kinds.insert(sym, k);
        }
        for (p, k) in merged_fields {
            dst.field_ref_kinds.insert((sym, p), k);
        }
        if let Some(ak) = merged_arr_rk {
            dst.array_elem_ref_kinds.insert(sym, ak);
        }
        for (p, k) in merged_arr_fields {
            dst.array_elem_field_ref_kinds.insert((sym, p), k);
        }
    }

    fn step_block_env(
        &self,
        table: &AstTable,
        stmt_start: u32,
        stmt_len: u16,
        sub_env: &mut LocalBorrowEnv,
        depth: usize,
    ) {
        let mut declared = HashSet::new();
        let mut modified = HashSet::new();
        self.step_block_env_scope(
            table,
            stmt_start,
            stmt_len,
            sub_env,
            depth,
            &mut declared,
            &mut modified,
        );
    }

    fn env_assign_var_borrows(
        &self,
        table: &AstTable,
        sub_env: &mut LocalBorrowEnv,
        target: SymbolId,
        ty: TypeId,
        value: ExprId,
        depth: usize,
    ) {
        let rk = self.expr_borrowed_kind_with_env(table, value, sub_env, depth + 1);
        let mut collected = Vec::new();
        let mut prefix = Vec::new();
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            sub_env,
            &mut prefix,
            &mut collected,
            depth + 1,
        );
        if ty != TypeId::UNKNOWN {
            let mut tpfx = Vec::new();
            Self::collect_struct_type_field_borrows(table, ty, &mut tpfx, &mut collected, 0);
        }
        let (mut arr_rk, arr_fields) =
            self.collect_array_borrows_with_env(table, value, sub_env, depth + 1);
        if let TypeKind::Array(elem_ty, _) | TypeKind::Vec(elem_ty) = ty.classify() {
            arr_rk = Self::merge_borrow_kinds(arr_rk, elem_ty.borrow_kind());
        }
        sub_env.clear_var(target);
        if let Some(k) = rk {
            sub_env.ref_kinds.insert(target, k);
        }
        for (p, k) in collected {
            let entry = sub_env.field_ref_kinds.entry((target, p)).or_insert(k);
            if let Some(m) = Self::merge_borrow_kinds(Some(*entry), Some(k)) {
                *entry = m;
            }
        }
        if let Some(ak) = arr_rk {
            sub_env.array_elem_ref_kinds.insert(target, ak);
        }
        for (p, k) in arr_fields {
            let entry = sub_env
                .array_elem_field_ref_kinds
                .entry((target, p))
                .or_insert(k);
            if let Some(m) = Self::merge_borrow_kinds(Some(*entry), Some(k)) {
                *entry = m;
            }
        }
    }

    fn env_assign_field_borrows(
        &self,
        table: &AstTable,
        sub_env: &mut LocalBorrowEnv,
        base: SymbolId,
        fields: &[SymbolId],
        value: ExprId,
        depth: usize,
    ) {
        let mut pfx = fields.to_vec();
        let mut collected = Vec::new();
        if let Some(bk) = self.expr_borrowed_kind_with_env(table, value, sub_env, depth + 1) {
            collected.push((pfx.clone(), bk));
        }
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            sub_env,
            &mut pfx,
            &mut collected,
            depth + 1,
        );
        if !sub_env.shadowed_vars.contains(&base) {
            let mut existing = Vec::new();
            self.env_collect_var_field_borrows(table, sub_env, base, &[], &mut existing);
            sub_env.shadowed_vars.insert(base);
            for (p, k) in existing {
                sub_env.field_ref_kinds.insert((base, p), k);
            }
        }
        sub_env
            .field_ref_kinds
            .retain(|(b, p), _| !(*b == base && p.starts_with(fields)));
        for (p, k) in collected {
            sub_env.field_ref_kinds.insert((base, p), k);
        }
    }

    fn step_block_env_scope(
        &self,
        table: &AstTable,
        stmt_start: u32,
        stmt_len: u16,
        sub_env: &mut LocalBorrowEnv,
        depth: usize,
        declared_in_block: &mut HashSet<SymbolId>,
        modified_outer: &mut HashSet<SymbolId>,
    ) {
        if depth >= 16 {
            return;
        }
        for off in 0..stmt_len as usize {
            let Some((stmt, _)) = table.pod.stmt_node(StmtId(stmt_start + off as u32)) else {
                continue;
            };
            match stmt {
                StmtView::Let { name, ty, init, .. } => {
                    declared_in_block.insert(name);
                    self.env_assign_var_borrows(table, sub_env, name, ty, init, depth);
                }
                StmtView::Move { source, dest } => {
                    declared_in_block.insert(dest);
                    let rk = self.env_lookup_ref_kind(sub_env, source);
                    let mut field_refs = Vec::new();
                    self.env_collect_var_field_borrows(table, sub_env, source, &[], &mut field_refs);
                    let (arr_rk, arr_fields) =
                        self.env_collect_var_array_borrows(table, sub_env, source);
                    sub_env.clear_var(dest);
                    if let Some(k) = rk {
                        sub_env.ref_kinds.insert(dest, k);
                    }
                    for (p, k) in field_refs {
                        sub_env.field_ref_kinds.insert((dest, p), k);
                    }
                    if let Some(ak) = arr_rk {
                        sub_env.array_elem_ref_kinds.insert(dest, ak);
                    }
                    for (p, k) in arr_fields {
                        sub_env.array_elem_field_ref_kinds.insert((dest, p), k);
                    }
                }
                StmtView::Assign { target, value } => {
                    if !declared_in_block.contains(&target) {
                        modified_outer.insert(target);
                    }
                    self.env_assign_var_borrows(
                        table,
                        sub_env,
                        target,
                        TypeId::UNKNOWN,
                        value,
                        depth,
                    );
                }
                StmtView::FieldAssign { base, field, value } => {
                    if !declared_in_block.contains(&base) {
                        modified_outer.insert(base);
                    }
                    self.env_assign_field_borrows(table, sub_env, base, &[field], value, depth);
                }
                StmtView::PathFieldAssign { target_expr, value } => {
                    if let Some((base, fields)) = extract_field_path_shared(table, target_expr) {
                        if !declared_in_block.contains(&base) {
                            modified_outer.insert(base);
                        }
                        self.env_assign_field_borrows(table, sub_env, base, &fields, value, depth);
                    }
                }
                StmtView::IndexAssign { base, value, .. } => {
                    if !declared_in_block.contains(&base) {
                        modified_outer.insert(base);
                    }
                    let elem_bk =
                        self.expr_borrowed_kind_with_env(table, value, sub_env, depth + 1);
                    let mut pfx = Vec::new();
                    let mut collected = Vec::new();
                    self.collect_expr_field_borrows_with_env(
                        table,
                        value,
                        sub_env,
                        &mut pfx,
                        &mut collected,
                        depth + 1,
                    );
                    if !sub_env.shadowed_vars.contains(&base) {
                        let (erk, efields) =
                            self.env_collect_var_array_borrows(table, sub_env, base);
                        sub_env.shadowed_vars.insert(base);
                        if let Some(ak) = erk {
                            sub_env.array_elem_ref_kinds.insert(base, ak);
                        }
                        for (p, k) in efields {
                            sub_env.array_elem_field_ref_kinds.insert((base, p), k);
                        }
                    }
                    if let Some(bk) = elem_bk {
                        let entry = sub_env.array_elem_ref_kinds.entry(base).or_insert(bk);
                        if let Some(m) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                            *entry = m;
                        }
                    }
                    for (p, k) in collected {
                        let entry = sub_env
                            .array_elem_field_ref_kinds
                            .entry((base, p))
                            .or_insert(k);
                        if let Some(m) = Self::merge_borrow_kinds(Some(*entry), Some(k)) {
                            *entry = m;
                        }
                    }
                }
                StmtView::IfStmt {
                    then_start,
                    then_len,
                    else_len,
                    ..
                } => {
                    let mut then_env = sub_env.clone();
                    let (mut td, mut tm) = (HashSet::new(), HashSet::new());
                    self.step_block_env_scope(
                        table, then_start, then_len, &mut then_env, depth + 1, &mut td, &mut tm,
                    );
                    let mut else_env = sub_env.clone();
                    let (mut ed, mut em) = (HashSet::new(), HashSet::new());
                    if else_len > 0 {
                        self.step_block_env_scope(
                            table,
                            then_start + then_len as u32,
                            else_len,
                            &mut else_env,
                            depth + 1,
                            &mut ed,
                            &mut em,
                        );
                    }
                    tm.extend(em);
                    for sym in tm {
                        if !declared_in_block.contains(&sym) {
                            modified_outer.insert(sym);
                        }
                        self.merge_env_var_from_branches(
                            table,
                            sub_env,
                            sym,
                            &[&then_env, &else_env],
                        );
                    }
                }
                StmtView::While {
                    body_start,
                    body_len,
                    ..
                } => {
                    let mut body_env = sub_env.clone();
                    let (mut bd, mut bm) = (HashSet::new(), HashSet::new());
                    self.step_block_env_scope(
                        table, body_start, body_len as u16, &mut body_env, depth + 1, &mut bd, &mut bm,
                    );
                    let orig_env = sub_env.clone();
                    for sym in bm {
                        if !declared_in_block.contains(&sym) {
                            modified_outer.insert(sym);
                        }
                        self.merge_env_var_from_branches(
                            table,
                            sub_env,
                            sym,
                            &[&orig_env, &body_env],
                        );
                    }
                }
                _ => {}
            }
        }
    }

    fn collect_expr_field_borrows_with_env(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        env: &LocalBorrowEnv,
        prefix: &mut Vec<SymbolId>,
        out: &mut Vec<(Vec<SymbolId>, BorrowKind)>,
        depth: usize,
    ) {
        if expr_id == ExprId::NONE || depth >= 16 {
            return;
        }
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return;
        };
        match view {
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                if let Some((sidx, sdef)) = table
                    .structs
                    .iter()
                    .enumerate()
                    .find(|(_, s)| s.name == struct_name)
                {
                    let items = table.pod.expr_list(list_start, list_len);
                    for (fi, &arg_e) in items.iter().enumerate() {
                        if let Some(fdef) = sdef.fields.get(fi) {
                            prefix.push(fdef.name);
                            let decl_bk = table.struct_field_borrow(sidx, fi);
                            let arg_bk = self.expr_borrowed_kind_with_env(table, arg_e, env, 0);
                            if let Some(bk) = Self::merge_borrow_kinds(decl_bk, arg_bk) {
                                out.push((prefix.clone(), bk));
                            }
                            self.collect_expr_field_borrows_with_env(
                                table,
                                arg_e,
                                env,
                                prefix,
                                out,
                                depth + 1,
                            );
                            prefix.pop();
                        }
                    }
                }
            }
            ExprView::Var(src_sym) => {
                self.env_collect_var_field_borrows(table, env, src_sym, prefix, out);
            }
            ExprView::FieldAccess { .. } => {
                if let Some((root, base_fields)) = extract_field_access_chain(table, expr_id) {
                    if let Some((ExprView::Var(root_sym), _)) = table.pod.expr_node(root) {
                        self.env_collect_field_access_borrows(
                            table,
                            env,
                            root_sym,
                            &base_fields,
                            prefix,
                            out,
                        );
                    } else if let Some((ExprView::ArrayIndex { base: arr_sym, .. }, _)) =
                        table.pod.expr_node(root)
                    {
                        let src_map = if env.shadowed_vars.contains(&arr_sym) {
                            &env.array_elem_field_ref_kinds
                        } else {
                            &self.array_elem_field_ref_kinds
                        };
                        for ((b, path), &rk) in src_map {
                            if *b == arr_sym
                                && path.len() > base_fields.len()
                                && path.starts_with(&base_fields)
                            {
                                let mut full = Vec::with_capacity(
                                    prefix.len() + path.len() - base_fields.len(),
                                );
                                full.extend_from_slice(prefix);
                                full.extend_from_slice(&path[base_fields.len()..]);
                                out.push((full, rk));
                            }
                        }
                    } else if let Some(sub_expr) = step_struct_init_chain(table, root, &base_fields)
                    {
                        self.collect_expr_field_borrows_with_env(
                            table,
                            sub_expr,
                            env,
                            prefix,
                            out,
                            depth + 1,
                        );
                    }
                }
            }
            ExprView::Deref(inner) => {
                self.collect_expr_field_borrows_with_env(table, inner, env, prefix, out, depth + 1);
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.collect_expr_field_borrows_with_env(
                    table,
                    then_expr,
                    env,
                    prefix,
                    out,
                    depth + 1,
                );
                if has_else && else_expr != ExprId::NONE {
                    self.collect_expr_field_borrows_with_env(
                        table,
                        else_expr,
                        env,
                        prefix,
                        out,
                        depth + 1,
                    );
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_bk = self.expr_borrowed_kind_with_env(table, scrutinee, env, depth + 1);
                let payload_info = self.infer_match_payload_info(table, scrutinee);
                let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
                let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
                for (arm_idx, arm) in table.pod.match_arms(arm_start, arm_count).iter().enumerate() {
                    let mut arm_env = env.clone();
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                    let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                    for bi in 0..bind_cnt {
                        let bsym = arm.bindings[bi];
                        if bsym == SymbolId::NONE {
                            continue;
                        }
                        arm_env.clear_var(bsym);
                        if (ref_mask & (1u8 << bi)) != 0 {
                            let rk = if (mut_mask & (1u8 << bi)) != 0 {
                                BorrowKind::Mutable
                            } else {
                                BorrowKind::Shared
                            };
                            arm_env.ref_kinds.insert(bsym, rk);
                        } else if let Some((_, true)) = payload_info {
                            arm_env
                                .ref_kinds
                                .insert(bsym, scrut_bk.unwrap_or(BorrowKind::Shared));
                        } else if let Some(sbk) = scrut_bk {
                            arm_env.ref_kinds.insert(bsym, sbk);
                        }
                    }
                    self.collect_expr_field_borrows_with_env(
                        table,
                        arm.body,
                        &arm_env,
                        prefix,
                        out,
                        depth + 1,
                    );
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } if tail != ExprId::NONE => {
                let mut sub_env = env.clone();
                self.step_block_env(table, stmt_start, stmt_len, &mut sub_env, depth + 1);
                self.collect_expr_field_borrows_with_env(
                    table,
                    tail,
                    &sub_env,
                    prefix,
                    out,
                    depth + 1,
                );
            }
            ExprView::Call { callee, .. } => {
                if let Some(fdef) = table.functions.iter().find(|f| f.name == callee) {
                    if matches!(fdef.return_ty.classify(), TypeKind::Struct(_)) {
                        Self::collect_struct_type_field_borrows(
                            table,
                            fdef.return_ty,
                            prefix,
                            out,
                            depth + 1,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn collect_array_borrows_with_env(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        env: &LocalBorrowEnv,
        depth: usize,
    ) -> (Option<BorrowKind>, Vec<(Vec<SymbolId>, BorrowKind)>) {
        if expr_id == ExprId::NONE || depth >= 16 {
            return (None, Vec::new());
        }
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return (None, Vec::new());
        };
        match view {
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let mut merged_bk: Option<BorrowKind> = None;
                let mut elem_fields = Vec::new();
                for &item in table.pod.expr_list(list_start, list_len) {
                    if let Some(bk) = self.expr_borrowed_kind_with_env(table, item, env, depth + 1) {
                        merged_bk = Self::merge_borrow_kinds(merged_bk, Some(bk));
                    }
                    let mut pfx = Vec::new();
                    self.collect_expr_field_borrows_with_env(
                        table,
                        item,
                        env,
                        &mut pfx,
                        &mut elem_fields,
                        depth + 1,
                    );
                }
                (merged_bk, elem_fields)
            }
            ExprView::Var(src_sym) => self.env_collect_var_array_borrows(table, env, src_sym),
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let (k1, mut f1) =
                    self.collect_array_borrows_with_env(table, then_expr, env, depth + 1);
                if has_else && else_expr != ExprId::NONE {
                    let (k2, f2) =
                        self.collect_array_borrows_with_env(table, else_expr, env, depth + 1);
                    f1.extend(f2);
                    (Self::merge_borrow_kinds(k1, k2), f1)
                } else {
                    (k1, f1)
                }
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let mut merged_bk = None;
                let mut fields = Vec::new();
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    let (ak, af) =
                        self.collect_array_borrows_with_env(table, arm.body, env, depth + 1);
                    merged_bk = Self::merge_borrow_kinds(merged_bk, ak);
                    fields.extend(af);
                }
                (merged_bk, fields)
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } if tail != ExprId::NONE => {
                let mut sub_env = env.clone();
                self.step_block_env(table, stmt_start, stmt_len, &mut sub_env, depth + 1);
                self.collect_array_borrows_with_env(table, tail, &sub_env, depth + 1)
            }
            _ => (None, Vec::new()),
        }
    }

    fn apply_collected_borrows_to_var(
        &mut self,
        target: SymbolId,
        field_borrows: Vec<(Vec<SymbolId>, BorrowKind)>,
        arr_elem_bk: Option<BorrowKind>,
        arr_field_borrows: Vec<(Vec<SymbolId>, BorrowKind)>,
    ) {
        for (path, bk) in field_borrows {
            let entry = self.field_ref_kinds.entry((target, path)).or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
        if let Some(bk) = arr_elem_bk {
            let entry = self.array_elem_ref_kinds.entry(target).or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
        for (path, bk) in arr_field_borrows {
            let entry = self
                .array_elem_field_ref_kinds
                .entry((target, path))
                .or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
    }

    pub(super) fn commit_let_init(
        &mut self,
        table: &AstTable,
        name: SymbolId,
        effective_ty: TypeId,
        init: ExprId,
        span: Span,
    ) {
        self.staging_let_sym = None;
        let staged = std::mem::take(&mut self.staged_let_loans);
        let non_copy_val = !is_type_copy(table, effective_ty);
        if let Some((
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            },
            _,
        )) = table.pod.expr_node(init)
        {
            let cname = table.symbols.resolve(callee);
            if matches!(cname, "__rux_hashmap_slot_key" | "__rux_hashmap_slot_val") {
                for (bit, kind, lspan) in staged {
                    self.loan_origins.insert(
                        bit,
                        ActiveLoanOrigin {
                            loan_span: lspan,
                            holder: Some(name),
                            kind,
                        },
                    );
                    self.holder_loans.insert(name, (bit, kind));
                    if non_copy_val {
                        self.ref_kinds.insert(name, kind);
                    }
                }
                if non_copy_val {
                    self.ref_kinds.entry(name).or_insert(BorrowKind::Shared);
                }
                return;
            }
            if cname == "__elem_borrow" {
                for (bit, kind, lspan) in staged {
                    self.loan_origins.insert(
                        bit,
                        ActiveLoanOrigin {
                            loan_span: lspan,
                            holder: Some(name),
                            kind,
                        },
                    );
                    self.holder_loans.insert(name, (bit, kind));
                    self.ref_kinds.insert(name, kind);
                }
                let args = table.pod.expr_list(list_start, arg_count);
                if args.len() == 1 && non_copy_val {
                    self.ref_kinds.entry(name).or_insert(BorrowKind::Shared);
                    self.propagate_match_source_loan(table, args[0], name, span);
                }
                return;
            }
        }
        for (bit, kind, lspan) in staged {
            self.loan_origins.insert(
                bit,
                ActiveLoanOrigin {
                    loan_span: lspan,
                    holder: Some(name),
                    kind,
                },
            );
            self.ref_kinds.insert(name, kind);
            self.holder_loans.insert(name, (bit, kind));
        }
        if let Some(mp) = self.infer_match_payload_info(table, init) {
            self.var_match_payloads.insert(name, mp);
        }
        if matches!(
            table.pod.expr_node(init).map(|(v, _)| v),
            Some(ExprView::Match { .. })
        ) {
            if let Some((_, true)) = self.infer_match_payload_info(table, init) {
                if non_copy_val {
                    self.ref_kinds.entry(name).or_insert(BorrowKind::Shared);
                    self.propagate_match_source_loan(table, init, name, span);
                }
            }
        }
        let init_view = table.pod.expr_node(init).map(|(v, _)| v);
        let env = LocalBorrowEnv::default();
        let mut collected = Vec::new();
        let mut prefix = Vec::new();
        self.collect_expr_field_borrows_with_env(table, init, &env, &mut prefix, &mut collected, 0);
        if effective_ty != TypeId::UNKNOWN {
            let mut tpfx = Vec::new();
            Self::collect_struct_type_field_borrows(table, effective_ty, &mut tpfx, &mut collected, 0);
        }
        let (arr_bk, arr_fields) = self.collect_array_borrows_with_env(table, init, &env, 0);
        self.apply_collected_borrows_to_var(name, collected, arr_bk, arr_fields);

        if !self.ref_kinds.contains_key(&name) {
            if let Some(bk) = self.expr_borrowed_kind(table, init, 0) {
                let is_deref_copy =
                    matches!(init_view, Some(ExprView::Deref(_))) && !non_copy_val;
                if !is_deref_copy
                    && (non_copy_val
                        || bk == BorrowKind::Mutable
                        || !is_type_copy(table, effective_ty))
                {
                    self.ref_kinds.insert(name, bk);
                }
            }
        }
    }

    pub(super) fn snapshot_move_borrow_metadata(
        &self,
        source: SymbolId,
    ) -> (
        Option<BorrowKind>,
        Vec<(Vec<SymbolId>, BorrowKind)>,
        Option<BorrowKind>,
        Vec<(Vec<SymbolId>, BorrowKind)>,
        Option<(TypeId, bool)>,
    ) {
        let rk = self.ref_kinds.get(&source).copied();
        let fields = self
            .field_ref_kinds
            .iter()
            .filter_map(|((b, path), &k)| (*b == source).then(|| (path.clone(), k)))
            .collect();
        let arr_rk = self.array_elem_ref_kinds.get(&source).copied();
        let arr_fields = self
            .array_elem_field_ref_kinds
            .iter()
            .filter_map(|((b, path), &k)| (*b == source).then(|| (path.clone(), k)))
            .collect();
        let mp = self.var_match_payloads.get(&source).copied();
        (rk, fields, arr_rk, arr_fields, mp)
    }

    pub(super) fn apply_move_borrow_metadata(
        &mut self,
        dest: SymbolId,
        snap: (
            Option<BorrowKind>,
            Vec<(Vec<SymbolId>, BorrowKind)>,
            Option<BorrowKind>,
            Vec<(Vec<SymbolId>, BorrowKind)>,
            Option<(TypeId, bool)>,
        ),
    ) {
        let (rk, fields, arr_rk, arr_fields, mp) = snap;
        self.field_ref_kinds.retain(|(b, _), _| *b != dest);
        self.array_elem_field_ref_kinds
            .retain(|(b, _), _| *b != dest);
        if let Some(k) = rk {
            self.ref_kinds.insert(dest, k);
        } else {
            self.ref_kinds.remove(&dest);
        }
        if let Some(k) = arr_rk {
            self.array_elem_ref_kinds.insert(dest, k);
        } else {
            self.array_elem_ref_kinds.remove(&dest);
        }
        for (path, k) in fields {
            self.field_ref_kinds.insert((dest, path), k);
        }
        for (path, k) in arr_fields {
            self.array_elem_field_ref_kinds.insert((dest, path), k);
        }
        if let Some(m) = mp {
            self.var_match_payloads.insert(dest, m);
        }
    }

    pub(super) fn refresh_assign_borrows(
        &mut self,
        table: &AstTable,
        target: SymbolId,
        value: ExprId,
    ) {
        let env = LocalBorrowEnv::default();
        let new_rk = self.expr_borrowed_kind(table, value, 0);
        let mut collected = Vec::new();
        let mut prefix = Vec::new();
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        let (arr_rk, arr_fields) = self.collect_array_borrows_with_env(table, value, &env, 0);
        self.field_ref_kinds.retain(|(b, _), _| *b != target);
        self.array_elem_ref_kinds.remove(&target);
        self.array_elem_field_ref_kinds
            .retain(|(b, _), _| *b != target);
        if let Some(rk) = new_rk {
            let target_non_copy = self.underlying_type_is_non_copy(table, target);
            let is_deref_copy = matches!(
                table.pod.expr_node(value).map(|(v, _)| v),
                Some(ExprView::Deref(_))
            ) && !target_non_copy;
            if !is_deref_copy && (target_non_copy || rk == BorrowKind::Mutable) {
                self.ref_kinds.insert(target, rk);
            }
        } else if self.ref_kinds.contains_key(&target) && !self.param_vars.contains(&target) {
            self.ref_kinds.remove(&target);
        }
        self.apply_collected_borrows_to_var(target, collected, arr_rk, arr_fields);
    }

    pub(super) fn refresh_field_assign_borrows(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        field: SymbolId,
        value: ExprId,
    ) {
        let env = LocalBorrowEnv::default();
        let mut prefix = vec![field];
        let mut collected = Vec::new();
        if let Some(bk) = self.expr_borrowed_kind(table, value, 0) {
            collected.push((prefix.clone(), bk));
        }
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        self.field_ref_kinds
            .retain(|(b, path), _| !(*b == base && path.first() == Some(&field)));
        for (path, bk) in collected {
            let entry = self.field_ref_kinds.entry((base, path)).or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
    }

    pub(super) fn refresh_path_field_assign_borrows(
        &mut self,
        table: &AstTable,
        target_expr: ExprId,
        value: ExprId,
    ) {
        let env = LocalBorrowEnv::default();
        if let Some((base, fields)) = extract_field_path_shared(table, target_expr) {
            let mut prefix = fields.clone();
            let mut collected = Vec::new();
            if let Some(bk) = self.expr_borrowed_kind(table, value, 0) {
                collected.push((prefix.clone(), bk));
            }
            self.collect_expr_field_borrows_with_env(
                table,
                value,
                &env,
                &mut prefix,
                &mut collected,
                0,
            );
            self.field_ref_kinds
                .retain(|(b, path), _| !(*b == base && path.starts_with(&fields)));
            for (path, bk) in collected {
                let entry = self.field_ref_kinds.entry((base, path)).or_insert(bk);
                if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                    *entry = merged;
                }
            }
            return;
        }
        if let Some((root, fields)) = extract_field_access_chain(table, target_expr) {
            if let Some((ExprView::ArrayIndex { base: arr_sym, .. }, _)) =
                table.pod.expr_node(root)
            {
                let mut prefix = fields;
                let mut collected = Vec::new();
                if let Some(bk) = self.expr_borrowed_kind(table, value, 0) {
                    collected.push((prefix.clone(), bk));
                }
                self.collect_expr_field_borrows_with_env(
                    table,
                    value,
                    &env,
                    &mut prefix,
                    &mut collected,
                    0,
                );
                for (path, bk) in collected {
                    let entry = self
                        .array_elem_field_ref_kinds
                        .entry((arr_sym, path))
                        .or_insert(bk);
                    if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                        *entry = merged;
                    }
                }
            }
        }
    }

    pub(super) fn refresh_index_assign_borrows(
        &mut self,
        table: &AstTable,
        base: SymbolId,
        value: ExprId,
    ) {
        let env = LocalBorrowEnv::default();
        let elem_bk = self.expr_borrowed_kind(table, value, 0);
        let mut prefix = Vec::new();
        let mut collected = Vec::new();
        self.collect_expr_field_borrows_with_env(
            table,
            value,
            &env,
            &mut prefix,
            &mut collected,
            0,
        );
        if let Some(bk) = elem_bk {
            let entry = self.array_elem_ref_kinds.entry(base).or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
        for (path, bk) in collected {
            let entry = self
                .array_elem_field_ref_kinds
                .entry((base, path))
                .or_insert(bk);
            if let Some(merged) = Self::merge_borrow_kinds(Some(*entry), Some(bk)) {
                *entry = merged;
            }
        }
    }

    pub(super) fn expr_borrowed_kind(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        depth: usize,
    ) -> Option<BorrowKind> {
        let masked = HashSet::new();
        self.expr_borrowed_kind_masked(table, expr_id, &masked, depth)
    }

    pub(super) fn expr_borrowed_kind_masked(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> Option<BorrowKind> {
        if expr_id == ExprId::NONE || depth >= 16 {
            return None;
        }
        let (view, _) = table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => Some(kind),
            ExprView::Var(sym) => {
                if masked.contains(&sym) {
                    None
                } else {
                    self.ref_kinds.get(&sym).copied()
                }
            }
            ExprView::Deref(inner) => {
                self.expr_borrowed_kind_masked(table, inner, masked, depth + 1)
            }
            ExprView::FieldAccess { base, .. } => {
                if let Some((root, fields)) = extract_field_access_chain(table, expr_id) {
                    let field_non_copy = infer_expr_type_with(
                        table,
                        &self.var_types,
                        &self.var_structs,
                        &self.var_enums,
                        expr_id,
                    )
                    .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t));
                    match table.pod.expr_node(root).map(|(v, _)| v) {
                        Some(ExprView::Var(bsym)) if !masked.contains(&bsym) => {
                            let mut direct_acc: Option<BorrowKind> = None;
                            let mut prefix_acc = self.ref_kinds.get(&bsym).copied();
                            for end in 1..=fields.len() {
                                if let Some(&rk) =
                                    self.field_ref_kinds.get(&(bsym, fields[..end].to_vec()))
                                {
                                    if end == fields.len() {
                                        direct_acc = Self::merge_borrow_kinds(direct_acc, Some(rk));
                                    } else {
                                        prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(rk));
                                    }
                                }
                            }
                            if let Some(sbk) = self.lookup_var_type(bsym).and_then(|bty| {
                                struct_field_borrow_from_type(table, bty, &fields)
                            }) {
                                if field_non_copy
                                    || struct_field_borrow_is_leaf_ref(
                                        table,
                                        self.lookup_var_type(bsym),
                                        &fields,
                                    )
                                {
                                    direct_acc = Self::merge_borrow_kinds(direct_acc, Some(sbk));
                                } else {
                                    prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(sbk));
                                }
                            }
                            if direct_acc.is_some() {
                                return Self::merge_borrow_kinds(prefix_acc, direct_acc);
                            }
                            if field_non_copy {
                                return prefix_acc;
                            }
                            return None;
                        }
                        Some(ExprView::ArrayIndex { base: arr_sym, .. })
                            if !masked.contains(&arr_sym) =>
                        {
                            let mut direct_acc: Option<BorrowKind> = None;
                            let mut prefix_acc = self.array_elem_ref_kinds.get(&arr_sym).copied();
                            for end in 1..=fields.len() {
                                if let Some(&rk) = self
                                    .array_elem_field_ref_kinds
                                    .get(&(arr_sym, fields[..end].to_vec()))
                                {
                                    if end == fields.len() {
                                        direct_acc = Self::merge_borrow_kinds(direct_acc, Some(rk));
                                    } else {
                                        prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(rk));
                                    }
                                }
                            }
                            let elem_ty = self.lookup_var_type(arr_sym).and_then(|t| {
                                match t.classify() {
                                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                                    _ => None,
                                }
                            });
                            if let Some(sbk) =
                                elem_ty.and_then(|ety| struct_field_borrow_from_type(table, ety, &fields))
                            {
                                if field_non_copy
                                    || struct_field_borrow_is_leaf_ref(table, elem_ty, &fields)
                                {
                                    direct_acc = Self::merge_borrow_kinds(direct_acc, Some(sbk));
                                } else {
                                    prefix_acc = Self::merge_borrow_kinds(prefix_acc, Some(sbk));
                                }
                            }
                            if direct_acc.is_some() {
                                return Self::merge_borrow_kinds(prefix_acc, direct_acc);
                            }
                            if field_non_copy {
                                return prefix_acc;
                            }
                            return None;
                        }
                        Some(ExprView::StructInit { .. }) => {
                            let mut walk = root;
                            for (step, &fld) in fields.iter().enumerate() {
                                if let Some((
                                    ExprView::StructInit {
                                        struct_name,
                                        list_start,
                                        list_len,
                                    },
                                    _,
                                )) = table.pod.expr_node(walk)
                                {
                                    if let Some(arg_e) = table
                                        .structs
                                        .iter()
                                        .find(|s| s.name == struct_name)
                                        .and_then(|sdef| {
                                            sdef.fields.iter().position(|f| f.name == fld)
                                        })
                                        .and_then(|fi| {
                                            table.pod.expr_list(list_start, list_len).get(fi).copied()
                                        })
                                    {
                                        if step + 1 == fields.len() {
                                            return self.expr_borrowed_kind_masked(
                                                table,
                                                arg_e,
                                                masked,
                                                depth + 1,
                                            );
                                        }
                                        walk = arg_e;
                                        continue;
                                    }
                                } else if let Some((ExprView::Var(wsym), _)) =
                                    table.pod.expr_node(walk)
                                {
                                    if !masked.contains(&wsym) {
                                        if let Some(k) = self.field_ref_kind_along_path(
                                            table,
                                            wsym,
                                            &fields[step..],
                                        ) {
                                            if field_non_copy
                                                || self
                                                    .field_ref_kinds
                                                    .contains_key(&(wsym, fields[step..].to_vec()))
                                                || struct_field_borrow_is_leaf_ref(
                                                    table,
                                                    self.lookup_var_type(wsym),
                                                    &fields[step..],
                                                )
                                            {
                                                return Some(k);
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                        }
                        _ => {
                            if let Some(sbk) =
                                self.struct_field_borrow_from_expr_type(table, root, &fields)
                            {
                                let rty = self.infer_expr_type(table, root);
                                if field_non_copy
                                    || struct_field_borrow_is_leaf_ref(table, rty, &fields)
                                {
                                    return Some(sbk);
                                }
                            }
                        }
                    }
                }
                let base_bk = self.expr_borrowed_kind_masked(table, base, masked, depth + 1)?;
                let field_non_copy = infer_expr_type_with(
                    table,
                    &self.var_types,
                    &self.var_structs,
                    &self.var_enums,
                    expr_id,
                )
                .is_some_and(|t| t != TypeId::UNKNOWN && !is_type_copy(table, t));
                if field_non_copy {
                    Some(base_bk)
                } else {
                    None
                }
            }
            ExprView::ArrayIndex { base, .. } => {
                if masked.contains(&base) {
                    None
                } else {
                    self.array_elem_ref_kinds
                        .get(&base)
                        .copied()
                        .or_else(|| {
                            self.lookup_var_type(base).and_then(|t| match t.classify() {
                                TypeKind::Array(elem, _) | TypeKind::Vec(elem) => elem.borrow_kind(),
                                _ => None,
                            })
                        })
                        .or_else(|| self.ref_kinds.get(&base).copied())
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let elem_bk = self.infer_expr_type(table, base).and_then(|t| {
                    match t.classify() {
                        TypeKind::Array(elem, _) | TypeKind::Vec(elem) => elem.borrow_kind(),
                        _ => None,
                    }
                });
                let var_bk = if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(base) {
                    (!masked.contains(&bsym))
                        .then(|| self.array_elem_ref_kinds.get(&bsym).copied())
                        .flatten()
                } else {
                    None
                };
                Self::merge_borrow_kinds(
                    Self::merge_borrow_kinds(elem_bk, var_bk),
                    self.expr_borrowed_kind_masked(table, base, masked, depth + 1),
                )
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = table.symbols.resolve(callee);
                if cname == "__elem_borrow" {
                    let args = table.pod.expr_list(list_start, arg_count);
                    return args
                        .first()
                        .and_then(|&a| self.expr_borrowed_kind_masked(table, a, masked, depth + 1))
                        .or(Some(BorrowKind::Shared));
                }
                if matches!(
                    cname,
                    "HashMap::get"
                        | "HashMap::index"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "String::as_str"
                        | "String::as_bytes"
                ) {
                    return Some(BorrowKind::Shared);
                }
                table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| table.fn_ret_borrows.get(idx).copied().flatten())
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                let k_then = self.expr_borrowed_kind_masked(table, then_expr, masked, depth + 1);
                let k_else = if has_else && else_expr != ExprId::NONE {
                    self.expr_borrowed_kind_masked(table, else_expr, masked, depth + 1)
                } else {
                    None
                };
                Self::merge_borrow_kinds(k_then, k_else)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_bk = self.expr_borrowed_kind_masked(table, scrutinee, masked, depth + 1);
                let arm_refs = table.pod.match_arm_ref_masks(arm_start, arm_count);
                let arm_muts = table.pod.match_arm_mut_masks(arm_start, arm_count);
                let mut acc: Option<BorrowKind> = None;
                for (arm_idx, arm) in table.pod.match_arms(arm_start, arm_count).iter().enumerate() {
                    let mut arm_masked = masked.clone();
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    for bi in 0..bind_cnt {
                        if arm.bindings[bi] != SymbolId::NONE {
                            arm_masked.insert(arm.bindings[bi]);
                        }
                    }
                    let body_bk =
                        self.expr_borrowed_kind_masked(table, arm.body, &arm_masked, depth + 1);
                    acc = Self::merge_borrow_kinds(acc, body_bk);
                    let ref_mask = arm_refs.get(arm_idx).copied().unwrap_or(0);
                    let mut_mask = arm_muts.get(arm_idx).copied().unwrap_or(0);
                    let body_leaf = match table.pod.expr_node(arm.body).map(|(v, _)| v) {
                        Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                        _ => arm.body,
                    };
                    if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(body_leaf) {
                        if let Some(bi) = (0..bind_cnt).find(|&i| arm.bindings[i] == bsym) {
                            if (ref_mask & (1u8 << bi)) != 0 {
                                let rk = if (mut_mask & (1u8 << bi)) != 0 {
                                    BorrowKind::Mutable
                                } else {
                                    BorrowKind::Shared
                                };
                                acc = Self::merge_borrow_kinds(acc, Some(rk));
                            } else if let Some(sbk) = scrut_bk {
                                acc = Self::merge_borrow_kinds(acc, Some(sbk));
                            }
                        }
                    }
                }
                acc
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return None;
                }
                let mut sub_masked = masked.clone();
                let mut let_inits: Vec<(SymbolId, ExprId)> = Vec::new();
                for off in 0..stmt_len as usize {
                    if let Some((StmtView::Let { name, init, .. }, _)) =
                        table.pod.stmt_node(StmtId(stmt_start + off as u32))
                    {
                        sub_masked.insert(name);
                        let_inits.push((name, init));
                    }
                }
                if let Some((ExprView::Var(t), _)) = table.pod.expr_node(tail) {
                    if let Some((_, init_e)) = let_inits.iter().rev().find(|&&(n, _)| n == t) {
                        return self.expr_borrowed_kind_masked(table, *init_e, masked, depth + 1);
                    }
                }
                self.expr_borrowed_kind_masked(table, tail, &sub_masked, depth + 1)
            }
            _ => None,
        }
    }

    pub(super) fn expr_is_borrowed_place_impl(&self, table: &AstTable, expr_id: ExprId) -> bool {
        let masked = HashSet::new();
        self.expr_is_borrowed_place_masked(table, expr_id, &masked, 0)
    }

    fn expr_is_borrowed_place_masked(
        &self,
        table: &AstTable,
        expr_id: ExprId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> bool {
        if expr_id == ExprId::NONE || depth >= 32 {
            return false;
        }
        let Some((view, _)) = table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Borrow { .. }
            | ExprView::BorrowField { .. }
            | ExprView::ArrayIndex { .. }
            | ExprView::SliceIndex { .. } => true,
            ExprView::Var(sym) => !masked.contains(&sym) && self.ref_kinds.contains_key(&sym),
            ExprView::Deref(inner) => {
                self.expr_is_borrowed_place_masked(table, inner, masked, depth + 1)
            }
            ExprView::FieldAccess { base: inner, field } => {
                self.expr_is_borrowed_place_masked(table, inner, masked, depth + 1)
                    || self.expr_field_is_borrowed_masked(table, inner, field, masked, depth + 1)
            }
            ExprView::Call { callee, .. } => {
                if matches!(
                    table.symbols.resolve(callee),
                    "HashMap::get"
                        | "__rux_hashmap_slot_key"
                        | "__rux_hashmap_slot_val"
                        | "__elem_borrow"
                        | "String::as_str"
                        | "String::as_bytes"
                ) {
                    return true;
                }
                table
                    .functions
                    .iter()
                    .position(|f| f.name == callee)
                    .and_then(|idx| table.fn_ret_borrows.get(idx).copied().flatten())
                    .is_some()
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.expr_is_borrowed_place_masked(table, then_expr, masked, depth + 1)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.expr_is_borrowed_place_masked(table, else_expr, masked, depth + 1))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                let mut sub_masked = masked.clone();
                let mut let_inits: Vec<(SymbolId, ExprId)> = Vec::new();
                for off in 0..stmt_len as usize {
                    if let Some((StmtView::Let { name, init, .. }, _)) =
                        table.pod.stmt_node(StmtId(stmt_start + off as u32))
                    {
                        sub_masked.insert(name);
                        let_inits.push((name, init));
                    }
                }
                if let Some((ExprView::Var(tsym), _)) = table.pod.expr_node(tail) {
                    if let Some((_, init_e)) = let_inits.iter().rev().find(|&&(n, _)| n == tsym) {
                        return self.expr_is_borrowed_place_masked(table, *init_e, masked, depth + 1);
                    }
                }
                self.expr_is_borrowed_place_masked(table, tail, &sub_masked, depth + 1)
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut_borrowed =
                    self.expr_is_borrowed_place_masked(table, scrutinee, masked, depth + 1);
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    let mut arm_masked = masked.clone();
                    let bind_cnt = (arm.binding_count as usize).min(arm.bindings.len());
                    for bi in 0..bind_cnt {
                        if arm.bindings[bi] != SymbolId::NONE {
                            arm_masked.insert(arm.bindings[bi]);
                        }
                    }
                    if self.expr_is_borrowed_place_masked(table, arm.body, &arm_masked, depth + 1) {
                        return true;
                    }
                    if scrut_borrowed {
                        let body_leaf = match table.pod.expr_node(arm.body).map(|(v, _)| v) {
                            Some(ExprView::Block { tail, .. }) if tail != ExprId::NONE => tail,
                            _ => arm.body,
                        };
                        if let Some((ExprView::Var(bsym), _)) = table.pod.expr_node(body_leaf) {
                            if (0..bind_cnt).any(|i| arm.bindings[i] == bsym) {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn expr_field_is_borrowed_masked(
        &self,
        table: &AstTable,
        base: ExprId,
        field: SymbolId,
        masked: &HashSet<SymbolId>,
        depth: usize,
    ) -> bool {
        if base == ExprId::NONE || depth >= 32 {
            return false;
        }
        let mut fields = Vec::new();
        let mut cur = base;
        for _ in 0..32 {
            match table.pod.expr_node(cur).map(|(v, _)| v) {
                Some(ExprView::FieldAccess { base: inner, field: f }) => {
                    fields.push(f);
                    cur = inner;
                }
                Some(ExprView::Deref(inner)) => {
                    cur = inner;
                }
                _ => break,
            }
        }
        fields.reverse();
        fields.push(field);

        match table.pod.expr_node(cur).map(|(v, _)| v) {
            Some(ExprView::Var(bsym)) => {
                !masked.contains(&bsym)
                    && self.field_ref_kind_along_path(table, bsym, &fields).is_some()
            }
            Some(ExprView::ArrayIndex { base: arr_sym, .. }) => {
                !masked.contains(&arr_sym)
                    && self
                        .array_field_ref_kind_along_path(table, arr_sym, &fields)
                        .is_some()
            }
            Some(ExprView::StructInit { .. }) => {
                let mut walk = cur;
                for (step, &fld) in fields.iter().enumerate() {
                    if let Some((
                        ExprView::StructInit {
                            struct_name,
                            list_start,
                            list_len,
                        },
                        _,
                    )) = table.pod.expr_node(walk)
                    {
                        if let Some((sidx, sdef)) = table
                            .structs
                            .iter()
                            .enumerate()
                            .find(|(_, s)| s.name == struct_name)
                        {
                            if let Some(fi) = sdef.fields.iter().position(|f| f.name == fld) {
                                if table.struct_field_borrow(sidx, fi).is_some() {
                                    return true;
                                }
                                if let Some(&arg_e) =
                                    table.pod.expr_list(list_start, list_len).get(fi)
                                {
                                    if step + 1 == fields.len() {
                                        return self
                                            .expr_borrowed_kind_masked(
                                                table,
                                                arg_e,
                                                masked,
                                                depth + 1,
                                            )
                                            .is_some()
                                            || self.expr_is_borrowed_place_masked(
                                                table,
                                                arg_e,
                                                masked,
                                                depth + 1,
                                            );
                                    }
                                    walk = arg_e;
                                    continue;
                                }
                            }
                        }
                    } else if let Some((ExprView::Var(wsym), _)) = table.pod.expr_node(walk) {
                        if !masked.contains(&wsym)
                            && self
                                .field_ref_kind_along_path(table, wsym, &fields[step..])
                                .is_some()
                        {
                            return true;
                        }
                    }
                    break;
                }
                self.expr_borrowed_kind_masked(table, base, masked, depth + 1)
                    .is_some()
            }
            _ => {
                if self
                    .struct_field_borrow_from_expr_type(table, cur, &fields)
                    .is_some()
                {
                    return true;
                }
                self.expr_borrowed_kind_masked(table, base, masked, depth + 1)
                    .is_some()
            }
        }
    }
}
