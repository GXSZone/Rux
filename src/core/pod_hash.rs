//! # DP1 `core::pod_hash` — Position-Independent AST Hashing and Signatures
//!
//! Extracted from `pod_ast.rs` to keep modules concise while preserving `AstTable` encapsulation.

use crate::core::cold_meta::{
    ColdReprTarget, ColdStreamKind, Const64Kind, CrateAttrQuery, FnColdAttrs, InlineHint,
};
use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{
    AstTable, EnumDef, ExprView, FnAttrFlags, FunctionDef, FunctionSignature, ImportDecl, StmtView,
    StructDef, TraitDef, TraitImplDef, MAX_MATCH_BINDINGS,
};
use crate::core::{BorrowKind, ExprId, StmtId, SymbolId};
use std::collections::HashSet;

impl AstTable {
    #[inline]
    fn write_sym_bytes(&self, buf: &mut Vec<u8>, sym: SymbolId) {
        let s = self.symbols.resolve(sym).as_bytes();
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s);
    }

    fn write_import_bytes(&self, buf: &mut Vec<u8>, imp: &ImportDecl) {
        self.write_sym_bytes(buf, imp.module_name);
        if let Some(item) = imp.item_name {
            buf.push(1);
            self.write_sym_bytes(buf, item);
        } else {
            buf.push(0);
        }
    }

    fn write_trait_bytes(&self, buf: &mut Vec<u8>, tdef: &TraitDef) {
        self.write_sym_bytes(buf, tdef.name);
        buf.extend_from_slice(&(tdef.required_methods.len() as u32).to_le_bytes());
        for &m in &tdef.required_methods {
            self.write_sym_bytes(buf, m);
        }
    }

    fn write_trait_impl_bytes(&self, buf: &mut Vec<u8>, impl_def: &TraitImplDef) {
        self.write_sym_bytes(buf, impl_def.trait_name);
        self.write_sym_bytes(buf, impl_def.struct_name);
        buf.extend_from_slice(&(impl_def.implemented_methods.len() as u32).to_le_bytes());
        for &m in &impl_def.implemented_methods {
            self.write_sym_bytes(buf, m);
        }
    }

    /// Computes a 64-bit fingerprint of exported declarations (excluding function bodies) for cross-module Salsa early cutoff.
    pub fn interface_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(256);
        buf.push(b'I');
        for imp in &self.imports {
            self.write_import_bytes(&mut buf, imp);
        }
        buf.push(b'C');
        for cdef in &self.constants {
            self.write_sym_bytes(&mut buf, cdef.name);
            buf.extend_from_slice(&cdef.value.to_le_bytes());
        }
        buf.push(b'S');
        for (idx, sdef) in self.structs.iter().enumerate() {
            self.write_struct_bytes(&mut buf, sdef);
            self.cold
                .append_stream(ColdStreamKind::Repr(self.cold.repr(ColdReprTarget::Struct(idx))), &mut buf);
            buf.push(u8::from(self.struct_has_drop(idx)));
            for fi in 0..sdef.fields.len() {
                let bcode = match self.struct_field_borrow(idx, fi) {
                    Some(BorrowKind::Shared) => 1u8,
                    Some(BorrowKind::Mutable) => 2u8,
                    None => 0u8,
                };
                buf.push(bcode);
            }
        }
        buf.push(b'E');
        for (idx, edef) in self.enums.iter().enumerate() {
            self.write_enum_bytes(&mut buf, edef);
            self.cold
                .append_stream(ColdStreamKind::Repr(self.cold.repr(ColdReprTarget::Enum(idx))), &mut buf);
        }
        buf.push(b'U');
        self.cold
            .append_stream(ColdStreamKind::UnionInterface(&self.symbols), &mut buf);
        buf.push(b'T');
        for tdef in &self.traits {
            self.write_trait_bytes(&mut buf, tdef);
        }
        buf.push(b'P');
        for impl_def in &self.trait_impls {
            self.write_trait_impl_bytes(&mut buf, impl_def);
        }
        buf.push(b'F');
        for (idx, func) in self.functions.iter().enumerate() {
            self.write_fn_header_bytes(&mut buf, idx, func, self.fn_attrs(idx));
        }
        buf.push(b'K');
        self.cold
            .append_stream(ColdStreamKind::CrateTraitInterface(&self.symbols), &mut buf);
        fnv1a_64(&buf)
    }

    /// Computes a position-independent 64B cache-line `FunctionSignature` for single-function or whole-module early cutoff.
    pub fn signature(&self, scope_name: &str, target_fn: Option<&FunctionDef>) -> FunctionSignature {
        if let Some(func) = target_fn {
            return self.compute_single_fn_signature(func);
        }
        if self.functions.is_empty() {
            self.compute_scope_signature(scope_name)
        } else {
            self.compute_module_signature()
        }
    }

    fn compute_module_signature(&self) -> FunctionSignature {
        let first_fn = &self.functions[0];
        let mut sig = self.compute_single_fn_signature(first_fn);
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(&self.interface_hash().to_le_bytes());

        let mut all_stmts = HashSet::new();
        let mut all_exprs = HashSet::new();
        let mut max_span_end = first_fn.span.end;
        for (idx, func) in self.functions.iter().enumerate() {
            max_span_end = max_span_end.max(func.span.end);
            self.write_fn_header_bytes(&mut buf, idx, func, self.fn_attrs(idx));
            let mut fn_stmts = HashSet::new();
            let mut fn_exprs = HashSet::new();
            self.hash_fn_stmts(
                func.stmt_start,
                func.stmt_len,
                &mut fn_stmts,
                &mut fn_exprs,
                &mut buf,
            );
            all_stmts.extend(fn_stmts);
            all_exprs.extend(fn_exprs);
        }

        sig.semantic_hash = fnv1a_64(&buf);
        sig.expr_count = all_exprs.len() as u32;
        sig.stmt_count = all_stmts.len() as u32;
        sig.span_end = max_span_end;
        sig
    }

    fn compute_scope_signature(&self, scope_name: &str) -> FunctionSignature {
        let mut sig = FunctionSignature {
            name_hash: fnv1a_64(scope_name.as_bytes()),
            semantic_hash: 0,
            return_ty: 0,
            param_types: [0; 4],
            expr_count: 0,
            stmt_count: 0,
            span_start: 0,
            span_end: 0,
            param_count: 0,
            is_generic: 0,
            self_read_mask: 0,
            self_write_mask: 0,
            extra_param_digest: 0,
            _reserved: 0,
        };
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(scope_name.as_bytes());
        buf.extend_from_slice(&self.interface_hash().to_le_bytes());
        self.pod.append_semantic_stream(&mut buf);
        self.cold.append_stream(ColdStreamKind::Semantic, &mut buf);
        let (expr_cnt, stmt_cnt, _) = self.pod.footprint();
        let span_end = self
            .structs
            .last()
            .map(|s| s.span.end)
            .or_else(|| self.enums.last().map(|e| e.span.end))
            .or_else(|| self.cold.pools().unions.last().map(|u| u.span.end))
            .unwrap_or(0);
        sig.semantic_hash = fnv1a_64(&buf);
        sig.expr_count = expr_cnt as u32;
        sig.stmt_count = stmt_cnt as u32;
        sig.span_end = span_end;
        sig
    }

    fn hash_fn_expr(
        &self,
        root_expr: ExprId,
        visited_stmts: &mut HashSet<u32>,
        visited_exprs: &mut HashSet<u32>,
        out: &mut Vec<u8>,
    ) {
        enum HashWork {
            Expr(ExprId),
            MatchArmMeta {
                enum_name: SymbolId,
                variant_name: SymbolId,
                is_wildcard: bool,
                binding_count: u8,
                mut_mask: u8,
                ref_mask: u8,
                bindings: [SymbolId; MAX_MATCH_BINDINGS],
                body: ExprId,
            },
        }

        let mut stack = Vec::with_capacity(16);
        stack.push(HashWork::Expr(root_expr));
        while let Some(item) = stack.pop() {
            let expr_id = match item {
                HashWork::Expr(eid) => eid,
                HashWork::MatchArmMeta {
                    enum_name,
                    variant_name,
                    is_wildcard,
                    binding_count,
                    mut_mask,
                    ref_mask,
                    bindings,
                    body,
                } => {
                    self.write_sym_bytes(out, enum_name);
                    self.write_sym_bytes(out, variant_name);
                    out.push(u8::from(is_wildcard));
                    out.push(binding_count);
                    out.push(mut_mask);
                    out.push(ref_mask);
                    for i in 0..(binding_count as usize).min(MAX_MATCH_BINDINGS) {
                        if bindings[i] == SymbolId::NONE {
                            out.push(0);
                        } else {
                            out.push(1);
                            self.write_sym_bytes(out, bindings[i]);
                        }
                    }
                    stack.push(HashWork::Expr(body));
                    continue;
                }
            };
            if expr_id == ExprId::NONE {
                out.push(0xFF);
                continue;
            }
            let Some((view, _)) = self.pod.expr_node(expr_id) else {
                out.push(0xFE);
                continue;
            };
            visited_exprs.insert(expr_id.0);
            match view {
                ExprView::Tombstone => out.push(0),
                ExprView::IntLit(v) => {
                    out.push(1);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                ExprView::BoolLit(v) => {
                    out.push(2);
                    out.push(u8::from(v));
                }
                ExprView::StrLit(s) => {
                    out.push(3);
                    self.write_sym_bytes(out, s);
                }
                ExprView::Var(s) => {
                    out.push(4);
                    self.write_sym_bytes(out, s);
                }
                ExprView::Binary { op, lhs, rhs } => {
                    out.push(5);
                    out.push(op as u8);
                    stack.push(HashWork::Expr(rhs));
                    stack.push(HashWork::Expr(lhs));
                }
                ExprView::Borrow { kind, target } => {
                    out.push(6);
                    out.push(kind as u8);
                    self.write_sym_bytes(out, target);
                }
                ExprView::BorrowField { kind, base, field } => {
                    out.push(7);
                    out.push(kind as u8);
                    self.write_sym_bytes(out, base);
                    self.write_sym_bytes(out, field);
                }
                ExprView::Deref(inner) => {
                    out.push(8);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::FieldAccess { base, field } => {
                    out.push(9);
                    self.write_sym_bytes(out, field);
                    stack.push(HashWork::Expr(base));
                }
                ExprView::ArrayIndex { base, index } => {
                    out.push(10);
                    self.write_sym_bytes(out, base);
                    stack.push(HashWork::Expr(index));
                }
                ExprView::StructInit {
                    struct_name,
                    list_start,
                    list_len,
                } => {
                    out.push(11);
                    self.write_sym_bytes(out, struct_name);
                    let items = self.pod.expr_list(list_start, list_len);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::ArrayLit {
                    list_start,
                    list_len,
                } => {
                    out.push(12);
                    let items = self.pod.expr_list(list_start, list_len);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                } => {
                    out.push(13);
                    self.write_sym_bytes(out, callee);
                    let items = self.pod.expr_list(list_start, arg_count);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::If {
                    cond,
                    then_expr,
                    else_expr,
                    has_else,
                } => {
                    out.push(14);
                    out.push(u8::from(has_else));
                    if has_else {
                        stack.push(HashWork::Expr(else_expr));
                    }
                    stack.push(HashWork::Expr(then_expr));
                    stack.push(HashWork::Expr(cond));
                }
                ExprView::ByteStrLit(s) => {
                    out.push(15);
                    self.write_sym_bytes(out, s);
                }
                ExprView::SliceLen(inner) => {
                    out.push(16);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::SliceIndex { base, index } => {
                    out.push(17);
                    stack.push(HashWork::Expr(index));
                    stack.push(HashWork::Expr(base));
                }
                ExprView::EnumInit {
                    enum_name,
                    variant,
                    list_start,
                    payload_len,
                } => {
                    out.push(18);
                    self.write_sym_bytes(out, enum_name);
                    self.write_sym_bytes(out, variant);
                    let items = self.pod.expr_list(list_start, payload_len as u16);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::Match {
                    scrutinee,
                    arm_start,
                    arm_count,
                } => {
                    out.push(19);
                    let arms = self.pod.match_arms(arm_start, arm_count);
                    let arm_muts = self.pod.match_arm_mut_masks(arm_start, arm_count);
                    let arm_refs = self.pod.match_arm_ref_masks(arm_start, arm_count);
                    out.extend_from_slice(&(arms.len() as u32).to_le_bytes());
                    for (idx, arm) in arms.iter().enumerate().rev() {
                        stack.push(HashWork::MatchArmMeta {
                            enum_name: arm.enum_name,
                            variant_name: arm.variant_name,
                            is_wildcard: arm.is_wildcard,
                            binding_count: arm.binding_count,
                            mut_mask: arm_muts.get(idx).copied().unwrap_or(0),
                            ref_mask: arm_refs.get(idx).copied().unwrap_or(0),
                            bindings: arm.bindings,
                            body: arm.body,
                        });
                    }
                    stack.push(HashWork::Expr(scrutinee));
                }
                ExprView::SubSlice { base, start, end } => {
                    out.push(20);
                    stack.push(HashWork::Expr(end));
                    stack.push(HashWork::Expr(start));
                    stack.push(HashWork::Expr(base));
                }
                ExprView::Try(inner) => {
                    out.push(21);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::Block {
                    stmt_start,
                    stmt_len,
                    tail,
                } => {
                    out.push(22);
                    self.hash_fn_stmts(
                        stmt_start,
                        stmt_len as u32,
                        visited_stmts,
                        visited_exprs,
                        out,
                    );
                    stack.push(HashWork::Expr(tail));
                }
                ExprView::Cast { expr, ty } => {
                    out.push(23);
                    out.extend_from_slice(&ty.0.to_le_bytes());
                    stack.push(HashWork::Expr(expr));
                }
                ExprView::FloatLit { is_f64, pool_idx } => {
                    out.push(24);
                    out.push(u8::from(is_f64));
                    if let Some(bits) = self.cold.const64_bits(Const64Kind::Float, pool_idx) {
                        out.push(1);
                        out.extend_from_slice(&bits.to_le_bytes());
                    } else {
                        out.push(0);
                        out.extend_from_slice(&pool_idx.to_le_bytes());
                    }
                }
                ExprView::UnaryNeg(inner) => {
                    out.push(30);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::UnsafeBlock(inner) => {
                    out.push(25);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::RawAddrOf { is_mut, target } => {
                    out.push(26);
                    out.push(u8::from(is_mut));
                    stack.push(HashWork::Expr(target));
                }
                ExprView::SizeOf(ty) => {
                    out.push(28);
                    out.push(0);
                    out.extend_from_slice(&ty.0.to_le_bytes());
                }
                ExprView::AlignOf(ty) => {
                    out.push(28);
                    out.push(1);
                    out.extend_from_slice(&ty.0.to_le_bytes());
                }
                ExprView::UnionInit { union_name, field, value } => {
                    out.push(31);
                    self.write_sym_bytes(out, union_name);
                    self.write_sym_bytes(out, field);
                    stack.push(HashWork::Expr(value));
                }
                ExprView::InlineAsm(asm_idx) => {
                    out.push(27);
                    if let Some(spec) = self.cold.inline_asm(asm_idx) {
                        out.push(1);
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
                            match op.out_target {
                                Some(sym) => {
                                    out.push(1);
                                    self.write_sym_bytes(out, sym);
                                }
                                None => out.push(0),
                            }
                        }
                        for op in spec.operands.iter().rev() {
                            stack.push(HashWork::Expr(op.expr));
                        }
                    } else {
                        out.push(0);
                        out.extend_from_slice(&asm_idx.to_le_bytes());
                    }
                }
                ExprView::Int64Lit {
                    is_unsigned,
                    pool_idx,
                } => {
                    out.push(32);
                    out.push(u8::from(is_unsigned));
                    if let Some(bits) = self.cold.const64_bits(Const64Kind::Int, pool_idx) {
                        out.extend_from_slice(&bits.to_le_bytes());
                    } else {
                        out.extend_from_slice(&pool_idx.to_le_bytes());
                    }
                }
                ExprView::Transmute { expr, target_ty } => {
                    out.push(29);
                    out.extend_from_slice(&target_ty.0.to_le_bytes());
                    stack.push(HashWork::Expr(expr));
                }
                ExprView::Closure {
                    closure_idx,
                    env_init,
                    is_move,
                } => {
                    out.push(33);
                    out.push(u8::from(is_move));
                    out.extend_from_slice(&closure_idx.to_le_bytes());
                    stack.push(HashWork::Expr(env_init));
                }
                ExprView::DynCoerce {
                    expr,
                    vtable_spec_idx,
                    is_mut,
                } => {
                    out.push(34);
                    out.push(u8::from(is_mut));
                    out.extend_from_slice(&vtable_spec_idx.to_le_bytes());
                    stack.push(HashWork::Expr(expr));
                }
                ExprView::DynCall {
                    dyn_call_idx,
                    receiver,
                    list_start,
                    arg_count,
                } => {
                    out.push(35);
                    out.extend_from_slice(&dyn_call_idx.to_le_bytes());
                    let items = self.pod.expr_list(list_start, arg_count);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                    stack.push(HashWork::Expr(receiver));
                }
                ExprView::AsyncBlock {
                    machine_idx,
                    env_init,
                    is_move,
                } => {
                    out.push(36);
                    out.push(u8::from(is_move));
                    out.extend_from_slice(&machine_idx.to_le_bytes());
                    stack.push(HashWork::Expr(env_init));
                }
                ExprView::Await {
                    future_expr,
                    suspend_id,
                } => {
                    out.push(37);
                    out.extend_from_slice(&suspend_id.to_le_bytes());
                    stack.push(HashWork::Expr(future_expr));
                }
                ExprView::TupleLit {
                    list_start,
                    list_len,
                } => {
                    out.push(38);
                    let items = self.pod.expr_list(list_start, list_len);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::FnPtrCall {
                    fn_expr,
                    list_start,
                    arg_count,
                } => {
                    out.push(39);
                    let items = self.pod.expr_list(list_start, arg_count);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                    stack.push(HashWork::Expr(fn_expr));
                }
            }
        }
    }

    fn hash_fn_stmts(
        &self,
        start: u32,
        len: u32,
        visited_stmts: &mut HashSet<u32>,
        visited_exprs: &mut HashSet<u32>,
        out: &mut Vec<u8>,
    ) {
        enum StmtHashWork {
            Slice { start: u32, len: u32 },
            SliceIter { cur: u32, remaining: u32 },
        }

        let mut stack = vec![StmtHashWork::Slice { start, len }];
        while let Some(work) = stack.pop() {
            match work {
                StmtHashWork::Slice { start, len } => {
                    out.extend_from_slice(&len.to_le_bytes());
                    if len > 0 {
                        stack.push(StmtHashWork::SliceIter {
                            cur: start,
                            remaining: len,
                        });
                    }
                }
                StmtHashWork::SliceIter { cur, remaining } => {
                    let Some((stmt, _)) = self.pod.stmt_node(StmtId(cur)) else {
                        continue;
                    };
                    if remaining > 1 {
                        stack.push(StmtHashWork::SliceIter {
                            cur: cur.saturating_add(1),
                            remaining: remaining - 1,
                        });
                    }
                    if !visited_stmts.insert(cur) {
                        continue;
                    }
                    match stmt {
                        StmtView::Let { name, mutable, ty, init } => {
                            out.push(1);
                            out.push(u8::from(mutable));
                            out.extend_from_slice(&ty.0.to_le_bytes());
                            self.write_sym_bytes(out, name);
                            self.hash_fn_expr(init, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Assign { target, value } => {
                            out.push(2);
                            self.write_sym_bytes(out, target);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::FieldAssign { base, field, value } => {
                            out.push(3);
                            self.write_sym_bytes(out, base);
                            self.write_sym_bytes(out, field);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::IndexAssign { base, index, value } => {
                            out.push(4);
                            self.write_sym_bytes(out, base);
                            self.hash_fn_expr(index, visited_stmts, visited_exprs, out);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::DerefAssign { target, value } => {
                            out.push(5);
                            self.write_sym_bytes(out, target);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Move { source, dest } => {
                            out.push(6);
                            self.write_sym_bytes(out, source);
                            self.write_sym_bytes(out, dest);
                        }
                        StmtView::While { cond, body_start, body_len } => {
                            out.push(7);
                            self.hash_fn_expr(cond, visited_stmts, visited_exprs, out);
                            stack.push(StmtHashWork::Slice {
                                start: body_start,
                                len: body_len,
                            });
                        }
                        StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                            out.push(8);
                            self.hash_fn_expr(cond, visited_stmts, visited_exprs, out);
                            if else_len > 0 {
                                stack.push(StmtHashWork::Slice {
                                    start: then_start.saturating_add(then_len as u32),
                                    len: else_len as u32,
                                });
                            }
                            stack.push(StmtHashWork::Slice {
                                start: then_start,
                                len: then_len as u32,
                            });
                        }
                        StmtView::Print { value, newline } => {
                            out.push(9);
                            out.push(u8::from(newline));
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Return(e) => {
                            out.push(10);
                            self.hash_fn_expr(e, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Expr(e) => {
                            out.push(11);
                            self.hash_fn_expr(e, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Break => out.push(12),
                        StmtView::Continue => out.push(13),
                        StmtView::PathFieldAssign { target_expr, value } => {
                            out.push(14);
                            self.hash_fn_expr(target_expr, visited_stmts, visited_exprs, out);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::RawDerefAssign { ptr_expr, value } => {
                            out.push(15);
                            self.hash_fn_expr(ptr_expr, visited_stmts, visited_exprs, out);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::LetElse(idx) => {
                            out.push(16);
                            out.extend_from_slice(&idx.to_le_bytes());
                            if let Some(meta) = self.cold.let_else(idx) {
                                self.hash_fn_expr(meta.init, visited_stmts, visited_exprs, out);
                                stack.push(StmtHashWork::Slice {
                                    start: meta.else_start,
                                    len: meta.else_len,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    fn compute_single_fn_signature(&self, func: &FunctionDef) -> FunctionSignature {
        let name_str = self.symbols.resolve(func.name);
        let fn_idx = self
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .or_else(|| {
                self.functions.iter().position(|f| {
                    f.name == func.name
                        && f.stmt_start == func.stmt_start
                        && f.stmt_len == func.stmt_len
                })
            });
        let attrs = fn_idx.map(|i| self.fn_attrs(i)).unwrap_or_default();

        let mut buf = Vec::with_capacity((func.stmt_len as usize) * 32 + 64);
        self.write_fn_header_bytes(&mut buf, fn_idx.unwrap_or(usize::MAX), func, attrs);
        let mut visited_stmts = HashSet::new();
        let mut visited_exprs = HashSet::new();
        self.hash_fn_stmts(
            func.stmt_start,
            func.stmt_len,
            &mut visited_stmts,
            &mut visited_exprs,
            &mut buf,
        );

        let mut param_types = [0u32; 4];
        for (i, &(_, ty)) in func.params.iter().take(4).enumerate() {
            param_types[i] = ty.0;
        }
        let mut extra_hash = 0x811c_9dc5u32;
        for &(_, ty) in func.params.iter().skip(4) {
            extra_hash = extra_hash.wrapping_mul(16777619) ^ ty.0;
        }
        let fn_cold = fn_idx
            .map(|i| self.cold.fn_attrs(i))
            .unwrap_or_else(FnColdAttrs::default);
        let is_unsafe = fn_cold.is_unsafe;
        let inline_hint = fn_cold.inline_hint;
        let is_cold = fn_cold.is_cold;
        let is_intrinsic = fn_cold.is_intrinsic;
        let is_lang = self
            .cold
            .query_crate_attr(CrateAttrQuery::LangItemSymbol(func.name));
        let has_trait_bounds = fn_idx.is_some_and(|i| {
            self.cold
                .fn_trait_bounds(i)
                .is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty())
        });
        let is_async = fn_idx.is_some_and(|i| {
            let idx = i as u32;
            self.cold
                .pools()
                .async_machines
                .iter()
                .any(|m| m.fn_idx == Some(idx))
        });
        let is_proc_macro = fn_idx.is_some_and(|i| {
            let idx = i as u32;
            self.cold
                .pools()
                .proc_macro_defs
                .iter()
                .any(|m| m.fn_idx == Some(idx))
        });
        let fn_flags = u16::from(attrs.is_test)
            | (u16::from(attrs.is_cfg_test) << 1)
            | if is_unsafe { FunctionSignature::FN_FLAG_UNSAFE } else { 0 }
            | match inline_hint {
                InlineHint::Always => FunctionSignature::FN_FLAG_INLINE_ALWAYS,
                InlineHint::Never => FunctionSignature::FN_FLAG_INLINE_NEVER,
                InlineHint::None => 0,
            }
            | if is_cold { FunctionSignature::FN_FLAG_COLD } else { 0 }
            | if is_intrinsic || is_lang {
                FunctionSignature::FN_FLAG_LANG_OR_INTRINSIC
            } else {
                0
            }
            | if is_async {
                FunctionSignature::FN_FLAG_ASYNC
            } else {
                0
            }
            | if has_trait_bounds {
                FunctionSignature::FN_FLAG_HAS_TRAIT_BOUNDS
            } else {
                0
            }
            | if is_proc_macro {
                FunctionSignature::FN_FLAG_PROC_MACRO
            } else {
                0
            };
        FunctionSignature {
            name_hash: fnv1a_64(name_str.as_bytes()),
            semantic_hash: fnv1a_64(&buf),
            return_ty: func.return_ty.0,
            param_types,
            expr_count: visited_exprs.len() as u32,
            stmt_count: visited_stmts.len() as u32,
            span_start: func.span.start,
            span_end: func.span.end,
            param_count: func.params.len().min(255) as u8,
            is_generic: u8::from(func.is_generic),
            self_read_mask: func.self_read_mask,
            self_write_mask: func.self_write_mask,
            extra_param_digest: if func.params.len() > 4 { extra_hash } else { 0 },
            _reserved: fn_flags,
        }
    }

    fn write_fn_header_bytes(
        &self,
        out: &mut Vec<u8>,
        fn_idx: usize,
        func: &FunctionDef,
        attrs: FnAttrFlags,
    ) {
        self.write_sym_bytes(out, func.name);
        out.extend_from_slice(&func.return_ty.0.to_le_bytes());
        out.push(u8::from(func.is_generic));
        out.push(u8::from(attrs.is_test));
        out.push(u8::from(attrs.is_cfg_test));
        let fn_cold = if fn_idx != usize::MAX {
            self.cold.fn_attrs(fn_idx)
        } else {
            FnColdAttrs::default()
        };
        out.push(u8::from(fn_cold.is_unsafe));
        out.push(fn_cold.inline_hint.as_u8());
        out.push(u8::from(fn_cold.is_cold));
        out.push(u8::from(fn_cold.is_intrinsic));
        if fn_idx != usize::MAX {
            if let Some(bounds) = self.cold.fn_trait_bounds(fn_idx) {
                if !bounds.generic_params.is_empty() || !bounds.where_clauses.is_empty() {
                    out.push(b'B');
                    out.extend_from_slice(&(bounds.generic_params.len() as u32).to_le_bytes());
                    out.extend_from_slice(&(bounds.where_clauses.len() as u32).to_le_bytes());
                }
            }
            if self
                .cold
                .pools()
                .async_machines
                .iter()
                .any(|m| m.fn_idx == Some(fn_idx as u32))
            {
                out.push(b'A');
            }
            if self
                .cold
                .pools()
                .proc_macro_defs
                .iter()
                .any(|m| m.fn_idx == Some(fn_idx as u32))
            {
                out.push(b'P');
            }
        }
        match func.receiver_struct {
            Some(rs) => {
                out.push(1);
                out.extend_from_slice(&(rs as u64).to_le_bytes());
            }
            None => out.push(0),
        }
        match func.receiver_borrow {
            Some(BorrowKind::Shared) => out.push(1),
            Some(BorrowKind::Mutable) => out.push(2),
            None => out.push(0),
        }
        out.extend_from_slice(&func.self_read_mask.to_le_bytes());
        out.extend_from_slice(&func.self_write_mask.to_le_bytes());
        for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
            self.write_sym_bytes(out, psym);
            out.extend_from_slice(&pty.0.to_le_bytes());
            let bcode = match self.param_borrow(fn_idx, p_idx) {
                Some(BorrowKind::Shared) => 1u8,
                Some(BorrowKind::Mutable) => 2u8,
                None => 0u8,
            };
            out.push(bcode);
            out.push(u8::from(self.param_is_mut(fn_idx, p_idx).unwrap_or(false)));
        }
    }

    fn write_struct_bytes(&self, out: &mut Vec<u8>, sdef: &StructDef) {
        self.write_sym_bytes(out, sdef.name);
        out.extend_from_slice(&sdef.size_bytes.to_le_bytes());
        out.push(u8::from(sdef.is_copy));
        for field in &sdef.fields {
            self.write_sym_bytes(out, field.name);
            out.extend_from_slice(&field.ty.0.to_le_bytes());
            out.extend_from_slice(&field.offset_bytes.to_le_bytes());
        }
    }

    fn write_enum_bytes(&self, out: &mut Vec<u8>, edef: &EnumDef) {
        self.write_sym_bytes(out, edef.name);
        out.extend_from_slice(&edef.total_slots.to_le_bytes());
        for var in &edef.variants {
            self.write_sym_bytes(out, var.name);
            out.extend_from_slice(&var.discriminant.to_le_bytes());
            for &pty in &var.payload_types {
                out.extend_from_slice(&pty.0.to_le_bytes());
            }
        }
    }
}
