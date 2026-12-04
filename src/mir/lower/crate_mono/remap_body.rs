//! Function body, expression, and statement instantiation for `MonoAstRemapper`.

use super::registry::{compute_mono_sig_hash, infer_call_arg_types_in, qual_name, up_sym};
use super::remap::MonoAstRemapper;
use crate::core::cold_meta::{AsmOperand, Const64Kind, InlineAsmSpec};
use crate::core::ext_meta::{ExternAbi, ExternFnDecl};
use crate::core::pod_ast::{ExprView, FunctionDef, MatchArm, StmtView};
use crate::core::rmeta::mangle_mono_symbol;
use crate::core::{ExprId, StmtId, SymbolId, TypeId};

impl<'a> MonoAstRemapper<'a> {
    fn remap_const64(&mut self, kind: Const64Kind, idx: u32) -> u32 {
        let tag = match kind {
            Const64Kind::Float => 0u8,
            Const64Kind::Int => 1u8,
        };
        if let Some(&m) = self.const64_map.get(&(tag, idx)) {
            return m;
        }
        let bits = self.unit.cold.const64_bits(kind, idx).unwrap_or(0);
        let mapped = self.dst.cold.intern_const64(kind, bits);
        self.const64_map.insert((tag, idx), mapped);
        mapped
    }

    fn remap_asm_pool(&mut self, idx: u32) -> u32 {
        if let Some(&m) = self.asm_map.get(&idx) {
            return m;
        }
        let Some(spec) = self.unit.cold.inline_asm(idx).cloned() else {
            return idx;
        };
        let operands = spec
            .operands
            .into_iter()
            .map(|op| AsmOperand {
                dir: op.dir,
                fixed_reg: op.fixed_reg,
                expr: self.remap_expr(op.expr, 0),
                out_target: op.out_target.map(|s| self.remap_sym(s)),
            })
            .collect();
        let mapped = self.dst.cold.push_inline_asm(InlineAsmSpec {
            template: spec.template,
            operands,
            options: spec.options,
        });
        self.asm_map.insert(idx, mapped);
        mapped
    }

    fn remap_callee_symbol(&mut self, sym: SymbolId, args: &[ExprId]) -> SymbolId {
        let raw = up_sym(&self.unit.blob, sym).to_string();
        let resolved = self.import_aliases.get(&raw).cloned().unwrap_or_else(|| {
            let in_unit = !raw.starts_with("std::")
                && !raw.starts_with("core::")
                && self
                    .unit
                    .blob
                    .functions
                    .iter()
                    .any(|f| up_sym(&self.unit.blob, f.name) == raw);
            if in_unit {
                qual_name(self.crate_name, &raw)
            } else {
                raw.clone()
            }
        });
        if let Some((cn, item)) = resolved.split_once("::") {
            let arg_tys = infer_call_arg_types_in(self.dst, args);
            if let Some(&mono_sym) = self
                .callee_rewrites
                .get(&(resolved.clone(), arg_tys.clone()))
            {
                return mono_sym;
            }
            if let Some(u) = self.registry.get(cn) {
                if u.blob.functions.iter().any(|f| {
                    up_sym(&u.blob, f.name) == item
                        || qual_name(cn, up_sym(&u.blob, f.name)) == resolved
                }) {
                    self.pending_calls
                        .push((cn.to_string(), item.to_string(), arg_tys));
                    return self.dst.symbols.intern(&resolved);
                }
            }
        }
        self.remap_sym(sym)
    }

    fn remap_expr_list(&mut self, start: u32, len: u16, depth: usize) -> (u32, u16, Vec<ExprId>) {
        let items = self.unit.pod.expr_list(start, len).to_vec();
        let mapped: Vec<ExprId> = items
            .into_iter()
            .map(|e| self.remap_expr(e, depth + 1))
            .collect();
        let (s, l) = self.dst.pod.push_expr_list(&mapped);
        (s, l, mapped)
    }

    fn remap_expr(&mut self, eid: ExprId, depth: usize) -> ExprId {
        if eid == ExprId::NONE || depth >= 128 {
            return ExprId::NONE;
        }
        if let Some(&m) = self.expr_map.get(&eid) {
            return m;
        }
        let Some((view, span)) = self.unit.pod.expr_node(eid) else {
            return ExprId::NONE;
        };
        let new_view = match view {
            ExprView::Tombstone => ExprView::Tombstone,
            ExprView::IntLit(v) => ExprView::IntLit(v),
            ExprView::BoolLit(b) => ExprView::BoolLit(b),
            ExprView::StrLit(s) => ExprView::StrLit(self.remap_sym(s)),
            ExprView::ByteStrLit(s) => ExprView::ByteStrLit(self.remap_sym(s)),
            ExprView::Var(s) => ExprView::Var(self.remap_sym(s)),
            ExprView::Binary { op, lhs, rhs } => ExprView::Binary {
                op,
                lhs: self.remap_expr(lhs, depth + 1),
                rhs: self.remap_expr(rhs, depth + 1),
            },
            ExprView::Borrow { kind, target } => ExprView::Borrow {
                kind,
                target: self.remap_sym(target),
            },
            ExprView::BorrowField { kind, base, field } => ExprView::BorrowField {
                kind,
                base: self.remap_sym(base),
                field: self.remap_sym(field),
            },
            ExprView::Deref(inner) => ExprView::Deref(self.remap_expr(inner, depth + 1)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess {
                base: self.remap_expr(base, depth + 1),
                field: self.remap_sym(field),
            },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex {
                base: self.remap_sym(base),
                index: self.remap_expr(index, depth + 1),
            },
            ExprView::SliceLen(inner) => ExprView::SliceLen(self.remap_expr(inner, depth + 1)),
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex {
                base: self.remap_expr(base, depth + 1),
                index: self.remap_expr(index, depth + 1),
            },
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, list_len, depth + 1);
                let mapped_name = if let Some(idx) = self
                    .unit
                    .blob
                    .structs
                    .iter()
                    .position(|s| s.name == struct_name)
                {
                    self.ensure_struct_remapped(idx);
                    self.specialized_struct_qsym(idx, struct_name)
                } else {
                    self.remap_sym(struct_name)
                };
                ExprView::StructInit {
                    struct_name: mapped_name,
                    list_start: ls,
                    list_len: ll,
                }
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } => {
                let (ls, ll, _) =
                    self.remap_expr_list(list_start, payload_len as u16, depth + 1);
                let mapped_name = if self.unit.blob.enums.iter().any(|e| e.name == enum_name) {
                    self.remap_qual_sym(enum_name)
                } else {
                    self.remap_sym(enum_name)
                };
                ExprView::EnumInit {
                    enum_name: mapped_name,
                    variant: self.remap_sym(variant),
                    list_start: ls,
                    payload_len: ll.min(255) as u8,
                }
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::ArrayLit {
                    list_start: ls,
                    list_len: ll,
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let (ls, ac, mapped_args) =
                    self.remap_expr_list(list_start, arg_count, depth + 1);
                let mapped_callee = self.remap_callee_symbol(callee, &mapped_args);
                ExprView::Call {
                    callee: mapped_callee,
                    list_start: ls,
                    arg_count: ac,
                }
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => ExprView::If {
                cond: self.remap_expr(cond, depth + 1),
                then_expr: self.remap_expr(then_expr, depth + 1),
                else_expr: self.remap_expr(else_expr, depth + 1),
                has_else,
            },
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                let scrut = self.remap_expr(scrutinee, depth + 1);
                let orig_arms = self.unit.pod.match_arms(arm_start, arm_count).to_vec();
                let mut_masks = self
                    .unit
                    .pod
                    .match_arm_mut_masks(arm_start, arm_count)
                    .to_vec();
                let ref_masks = self
                    .unit
                    .pod
                    .match_arm_ref_masks(arm_start, arm_count)
                    .to_vec();
                let mut new_arms = Vec::with_capacity(orig_arms.len());
                for arm in orig_arms {
                    let mut bindings = [SymbolId(0); crate::core::pod_ast::MAX_MATCH_BINDINGS];
                    for (i, &b) in arm.bindings.iter().enumerate() {
                        bindings[i] = self.remap_sym(b);
                    }
                    new_arms.push(MatchArm {
                        enum_name: self.remap_sym(arm.enum_name),
                        variant_name: self.remap_sym(arm.variant_name),
                        is_wildcard: arm.is_wildcard,
                        bindings,
                        binding_count: arm.binding_count,
                        body: self.remap_expr(arm.body, depth + 1),
                        span: arm.span,
                    });
                }
                let (as_, ac) = self.dst.pod.push_match_arms_with_muts_and_refs(
                    &new_arms,
                    &mut_masks,
                    &ref_masks,
                );
                ExprView::Match {
                    scrutinee: scrut,
                    arm_start: as_,
                    arm_count: ac,
                }
            }
            ExprView::SubSlice { base, start, end } => ExprView::SubSlice {
                base: self.remap_expr(base, depth + 1),
                start: self.remap_expr(start, depth + 1),
                end: self.remap_expr(end, depth + 1),
            },
            ExprView::Try(inner) => ExprView::Try(self.remap_expr(inner, depth + 1)),
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                let (ns, nl) = self.remap_stmt_range(stmt_start, stmt_len as u32, depth + 1);
                ExprView::Block {
                    stmt_start: ns,
                    stmt_len: nl.min(u16::MAX as u32) as u16,
                    tail: self.remap_expr(tail, depth + 1),
                }
            }
            ExprView::Cast { expr, ty } => ExprView::Cast {
                expr: self.remap_expr(expr, depth + 1),
                ty: self.remap_type(ty, depth + 1),
            },
            ExprView::FloatLit { is_f64, pool_idx } => ExprView::FloatLit {
                is_f64,
                pool_idx: self.remap_const64(Const64Kind::Float, pool_idx),
            },
            ExprView::UnaryNeg(inner) => ExprView::UnaryNeg(self.remap_expr(inner, depth + 1)),
            ExprView::UnsafeBlock(inner) => {
                ExprView::UnsafeBlock(self.remap_expr(inner, depth + 1))
            }
            ExprView::RawAddrOf { is_mut, target } => ExprView::RawAddrOf {
                is_mut,
                target: self.remap_expr(target, depth + 1),
            },
            ExprView::SizeOf(ty) => ExprView::SizeOf(self.remap_type(ty, depth + 1)),
            ExprView::AlignOf(ty) => ExprView::AlignOf(self.remap_type(ty, depth + 1)),
            ExprView::UnionInit {
                union_name,
                field,
                value,
            } => ExprView::UnionInit {
                union_name: self.remap_sym(union_name),
                field: self.remap_sym(field),
                value: self.remap_expr(value, depth + 1),
            },
            ExprView::InlineAsm(asm_idx) => ExprView::InlineAsm(self.remap_asm_pool(asm_idx)),
            ExprView::Int64Lit {
                is_unsigned,
                pool_idx,
            } => ExprView::Int64Lit {
                is_unsigned,
                pool_idx: self.remap_const64(Const64Kind::Int, pool_idx),
            },
            ExprView::Transmute { expr, target_ty } => ExprView::Transmute {
                expr: self.remap_expr(expr, depth + 1),
                target_ty: self.remap_type(target_ty, depth + 1),
            },
            ExprView::Closure {
                closure_idx,
                env_init,
                is_move,
            } => ExprView::Closure {
                closure_idx,
                env_init: self.remap_expr(env_init, depth + 1),
                is_move,
            },
            ExprView::DynCoerce {
                expr,
                vtable_spec_idx,
                is_mut,
            } => ExprView::DynCoerce {
                expr: self.remap_expr(expr, depth + 1),
                vtable_spec_idx,
                is_mut,
            },
            ExprView::DynCall {
                dyn_call_idx,
                receiver,
                list_start,
                arg_count,
            } => {
                let (ls, ac, _) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::DynCall {
                    dyn_call_idx,
                    receiver: self.remap_expr(receiver, depth + 1),
                    list_start: ls,
                    arg_count: ac,
                }
            }
            ExprView::AsyncBlock {
                machine_idx,
                env_init,
                is_move,
            } => ExprView::AsyncBlock {
                machine_idx,
                env_init: self.remap_expr(env_init, depth + 1),
                is_move,
            },
            ExprView::Await {
                future_expr,
                suspend_id,
            } => ExprView::Await {
                future_expr: self.remap_expr(future_expr, depth + 1),
                suspend_id,
            },
            ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                let (ls, ll, _) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::TupleLit {
                    list_start: ls,
                    list_len: ll,
                }
            }
            ExprView::FnPtrCall {
                fn_expr,
                list_start,
                arg_count,
            } => {
                let (ls, ac, _) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::FnPtrCall {
                    fn_expr: self.remap_expr(fn_expr, depth + 1),
                    list_start: ls,
                    arg_count: ac,
                }
            }
        };
        let out_id = self.dst.pod.push_expr(new_view, span);
        self.expr_map.insert(eid, out_id);
        out_id
    }

    fn remap_stmt_range(&mut self, start: u32, len: u32, depth: usize) -> (u32, u32) {
        if len == 0 || depth >= 128 {
            return (0, 0);
        }
        let mut out = Vec::with_capacity(len as usize);
        for off in 0..len {
            let Some((sv, sp)) = self.unit.pod.stmt_node(StmtId(start + off)) else {
                continue;
            };
            let mapped = match sv {
                StmtView::Let {
                    name,
                    mutable,
                    ty,
                    init,
                } => StmtView::Let {
                    name: self.remap_sym(name),
                    mutable,
                    ty: self.remap_type(ty, depth + 1),
                    init: self.remap_expr(init, depth + 1),
                },
                StmtView::Assign { target, value } => StmtView::Assign {
                    target: self.remap_sym(target),
                    value: self.remap_expr(value, depth + 1),
                },
                StmtView::FieldAssign { base, field, value } => StmtView::FieldAssign {
                    base: self.remap_sym(base),
                    field: self.remap_sym(field),
                    value: self.remap_expr(value, depth + 1),
                },
                StmtView::IndexAssign { base, index, value } => StmtView::IndexAssign {
                    base: self.remap_sym(base),
                    index: self.remap_expr(index, depth + 1),
                    value: self.remap_expr(value, depth + 1),
                },
                StmtView::DerefAssign { target, value } => StmtView::DerefAssign {
                    target: self.remap_sym(target),
                    value: self.remap_expr(value, depth + 1),
                },
                StmtView::Move { source, dest } => StmtView::Move {
                    source: self.remap_sym(source),
                    dest: self.remap_sym(dest),
                },
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let (bs, bl) = self.remap_stmt_range(body_start, body_len, depth + 1);
                    StmtView::While {
                        cond: self.remap_expr(cond, depth + 1),
                        body_start: bs,
                        body_len: bl,
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    let c = self.remap_expr(cond, depth + 1);
                    let mut items = Vec::with_capacity((then_len + else_len) as usize);
                    for i in 0..then_len as u32 {
                        let (bs, bl) = self.remap_stmt_range(then_start + i, 1, depth + 1);
                        if bl == 1 {
                            if let Some(pair) = self.dst.pod.stmt_node(StmtId(bs)) {
                                items.push(pair);
                            }
                        }
                    }
                    let new_then_len = items.len() as u16;
                    for i in 0..else_len as u32 {
                        let (bs, bl) =
                            self.remap_stmt_range(then_start + then_len as u32 + i, 1, depth + 1);
                        if bl == 1 {
                            if let Some(pair) = self.dst.pod.stmt_node(StmtId(bs)) {
                                items.push(pair);
                            }
                        }
                    }
                    let new_else_len = (items.len() as u16).saturating_sub(new_then_len);
                    let (ts, _) = self.dst.pod.push_stmts(&items);
                    StmtView::IfStmt {
                        cond: c,
                        then_start: ts,
                        then_len: new_then_len,
                        else_len: new_else_len,
                    }
                }
                StmtView::Print { value, newline } => StmtView::Print {
                    value: self.remap_expr(value, depth + 1),
                    newline,
                },
                StmtView::Return(v) => StmtView::Return(self.remap_expr(v, depth + 1)),
                StmtView::Expr(v) => StmtView::Expr(self.remap_expr(v, depth + 1)),
                StmtView::PathFieldAssign { target_expr, value } => StmtView::PathFieldAssign {
                    target_expr: self.remap_expr(target_expr, depth + 1),
                    value: self.remap_expr(value, depth + 1),
                },
                StmtView::RawDerefAssign { ptr_expr, value } => StmtView::RawDerefAssign {
                    ptr_expr: self.remap_expr(ptr_expr, depth + 1),
                    value: self.remap_expr(value, depth + 1),
                },
                StmtView::Break => StmtView::Break,
                StmtView::Continue => StmtView::Continue,
                StmtView::LetElse(idx) => StmtView::LetElse(idx),
            };
            out.push((mapped, sp));
        }
        self.dst.pod.push_stmts(&out)
    }

    pub(super) fn register_extern_fn_from_upstream(
        &mut self,
        qsym: SymbolId,
        link_name: String,
        abi: ExternAbi,
        up_idx: usize,
        up_fn: &FunctionDef,
        is_unsafe: bool,
    ) {
        let params: Vec<TypeId> = up_fn
            .params
            .iter()
            .enumerate()
            .map(|(pidx, &(_, t))| {
                let mapped = self.remap_type(t, 0);
                let borrow = self
                    .unit
                    .blob
                    .fn_param_borrows
                    .get(up_idx)
                    .and_then(|v| v.get(pidx))
                    .copied()
                    .flatten()
                    .or_else(|| (pidx == 0).then_some(up_fn.receiver_borrow).flatten());
                if let Some(bk) = borrow {
                    if !mapped.is_explicit_ref() {
                        return TypeId::ref_of_elem(mapped, bk);
                    }
                }
                mapped
            })
            .collect();
        let return_ty = self.remap_type(up_fn.return_ty, 0);
        self.dst.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
            local_name: qsym,
            link_name,
            lib_name: Some(self.crate_name.to_string()),
            abi,
            params,
            return_ty,
            is_variadic: false,
            is_unsafe,
            span: up_fn.span,
        });
    }

    pub(super) fn instantiate_fn(
        &mut self,
        item: &str,
        qname: &str,
        qsym: SymbolId,
        arg_tys: &[TypeId],
        up_fn: &FunctionDef,
    ) -> (FunctionDef, SymbolId, Vec<(String, String, Vec<TypeId>)>) {
        let params: Vec<(SymbolId, TypeId)> = up_fn
            .params
            .iter()
            .map(|&(ps, pt)| (self.remap_sym(ps), self.remap_type(pt, 0)))
            .collect();
        let ret_ty = self.remap_type(up_fn.return_ty, 0);
        let recv_struct = up_fn
            .receiver_struct
            .map(|s| self.ensure_struct_remapped(s));
        let (stmt_start, stmt_len) = self.remap_stmt_range(up_fn.stmt_start, up_fn.stmt_len, 0);
        let pending = std::mem::take(&mut self.pending_calls);
        let param_tys: Vec<TypeId> = params.iter().map(|&(_, t)| t).collect();
        let sig_hash =
            compute_mono_sig_hash(self.crate_name, item, &param_tys, ret_ty, arg_tys, self.dst);
        let mono_sym = self
            .dst
            .symbols
            .intern(&mangle_mono_symbol(sig_hash, qname));
        self.dst
            .cold
            .pools_mut()
            .ext
            .extern_fns
            .retain(|ef| ef.local_name != qsym);
        let def = FunctionDef {
            name: mono_sym,
            name_span: up_fn.name_span,
            params,
            return_ty: ret_ty,
            is_generic: false,
            receiver_struct: recv_struct,
            receiver_borrow: up_fn.receiver_borrow,
            self_read_mask: up_fn.self_read_mask,
            self_write_mask: up_fn.self_write_mask,
            stmt_start,
            stmt_len,
            span: up_fn.span,
        };
        (def, mono_sym, pending)
    }
}
