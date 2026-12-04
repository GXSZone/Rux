//! Type, expression, and statement remapping for `CrateAstRemapper`.

use super::table::{qualify_extern_name, up_sym_str};
use crate::core::cold_meta::{
    AsmOperand, AssocBindingSpec, AssocProjMeta, AssocTypeSpec, AstColdMeta, Const64Kind,
    DynTraitSpec, FnPtrSig, GenericParamSpec, ImplTraitBoundsMeta, InlineAsmSpec, TraitBoundSpec,
    TupleMeta, WherePredicateSpec,
};
use crate::core::pod_ast::{AstTable, ExprView, MatchArm, StmtView};
use crate::core::pod_pool::PodPool;
use crate::core::rmeta::CrateMetadataBlob;
use crate::core::{ExprId, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

pub(super) struct CrateAstRemapper<'a> {
    pub(super) crate_name: &'a str,
    pub(super) blob: &'a CrateMetadataBlob,
    pub(super) up_pod: &'a PodPool,
    pub(super) up_cold: &'a AstColdMeta,
    pub(super) dst: &'a mut AstTable,
    sym_map: HashMap<SymbolId, SymbolId>,
    qual_sym_map: HashMap<SymbolId, SymbolId>,
    pub(super) struct_map: HashMap<usize, usize>,
    pub(super) enum_map: HashMap<usize, usize>,
    pub(super) union_map: HashMap<usize, usize>,
    pub(super) pending_unions: Vec<(usize, bool)>,
    float_map: HashMap<(u8, u32), u32>,
    asm_map: HashMap<u32, u32>,
    expr_map: HashMap<ExprId, ExprId>,
}

impl<'a> CrateAstRemapper<'a> {
    pub(super) fn new(
        crate_name: &'a str,
        blob: &'a CrateMetadataBlob,
        up_pod: &'a PodPool,
        up_cold: &'a AstColdMeta,
        dst: &'a mut AstTable,
    ) -> Self {
        Self {
            crate_name,
            blob,
            up_pod,
            up_cold,
            dst,
            sym_map: HashMap::new(),
            qual_sym_map: HashMap::new(),
            struct_map: HashMap::new(),
            enum_map: HashMap::new(),
            union_map: HashMap::new(),
            pending_unions: Vec::new(),
            float_map: HashMap::new(),
            asm_map: HashMap::new(),
            expr_map: HashMap::new(),
        }
    }

    pub(super) fn remap_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        if let Some(&m) = self.sym_map.get(&sym) {
            return m;
        }
        let s = up_sym_str(self.blob, sym);
        let mapped = if s.is_empty() {
            SymbolId::NONE
        } else {
            self.dst.symbols.intern(s)
        };
        self.sym_map.insert(sym, mapped);
        mapped
    }

    pub(super) fn remap_qual_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        if let Some(&m) = self.qual_sym_map.get(&sym) {
            return m;
        }
        let raw = up_sym_str(self.blob, sym);
        let mapped = if crate::core::rmeta::is_implicit_std_item_name(raw) {
            self.dst.symbols.intern(raw)
        } else {
            let qual = qualify_extern_name(self.crate_name, raw);
            self.dst.symbols.intern(&qual)
        };
        self.qual_sym_map.insert(sym, mapped);
        mapped
    }

    fn remap_item_sym(&mut self, sym: SymbolId) -> SymbolId {
        if sym == SymbolId::NONE {
            return SymbolId::NONE;
        }
        let is_decl = self.blob.structs.iter().any(|s| s.name == sym)
            || self.blob.enums.iter().any(|e| e.name == sym)
            || self.blob.traits.iter().any(|t| t.name == sym)
            || self.blob.constants.iter().any(|c| c.name == sym)
            || self.blob.functions.iter().any(|f| f.name == sym);
        if is_decl {
            self.remap_qual_sym(sym)
        } else {
            self.remap_sym(sym)
        }
    }

    pub(super) fn remap_type(&mut self, ty: TypeId, depth: usize) -> TypeId {
        if depth >= 32 {
            return ty;
        }
        if let Some((kind, a, b)) = self.blob.decode_type_entry(ty) {
            return match kind {
                0 => TypeId::vec_of(self.remap_type(TypeId(a), depth + 1)),
                1 => TypeId::map_of(
                    self.remap_type(TypeId(a), depth + 1),
                    self.remap_type(TypeId(b), depth + 1),
                ),
                2 => TypeId::array_of(self.remap_type(TypeId(a), depth + 1), b),
                3 => TypeId::ref_of_elem(self.remap_type(TypeId(a), depth + 1), crate::core::BorrowKind::Shared),
                4 => TypeId::ref_of_elem(self.remap_type(TypeId(a), depth + 1), crate::core::BorrowKind::Mutable),
                5 => TypeId::raw_ptr_of(self.remap_type(TypeId(a), depth + 1), false),
                6 => TypeId::raw_ptr_of(self.remap_type(TypeId(a), depth + 1), true),
                7 => TypeId::atomic_ptr_of(self.remap_type(TypeId(a), depth + 1)),
                8 => {
                    if let Some(sig) = self.up_cold.fn_ptr_sig(a).cloned() {
                        let (abi, is_var) = self.up_cold.fn_ptr_abi(a);
                        let fp = FnPtrSig {
                            param_types: sig
                                .param_types
                                .iter()
                                .map(|&p| self.remap_type(p, depth + 1))
                                .collect(),
                            return_ty: self.remap_type(sig.return_ty, depth + 1),
                            is_unsafe: sig.is_unsafe,
                            hrtb_lifetimes: sig
                                .hrtb_lifetimes
                                .iter()
                                .map(|&s| self.remap_sym(s))
                                .collect(),
                            span: sig.span,
                        };
                        self.dst.cold.intern_fn_ptr_with_abi(fp, abi, is_var)
                    } else {
                        ty
                    }
                }
                9 => {
                    if let Some(meta) = self.up_cold.tuple_meta(a).cloned() {
                        let elems = meta
                            .elem_types
                            .iter()
                            .map(|&e| self.remap_type(e, depth + 1))
                            .collect();
                        self.dst.cold.intern_tuple(TupleMeta {
                            elem_types: elems,
                            ..meta
                        })
                    } else {
                        ty
                    }
                }
                10 => {
                    if let Some(meta) = self.up_cold.pools().assoc_projs.get(a as usize).cloned() {
                        let p = AssocProjMeta {
                            self_ty: self.remap_type(meta.self_ty, depth + 1),
                            trait_name: meta.trait_name.map(|s| self.remap_qual_sym(s)),
                            trait_args: meta
                                .trait_args
                                .iter()
                                .map(|&t| self.remap_type(t, depth + 1))
                                .collect(),
                            assoc_name: self.remap_sym(meta.assoc_name),
                            gat_args: meta
                                .gat_args
                                .iter()
                                .map(|&t| self.remap_type(t, depth + 1))
                                .collect(),
                            resolved_ty: meta.resolved_ty.map(|t| self.remap_type(t, depth + 1)),
                            span: meta.span,
                        };
                        self.dst.cold.intern_assoc_proj(p)
                    } else {
                        ty
                    }
                }
                12 => {
                    if let Some(spec) = self.up_cold.pools().dyn_traits.get(a as usize).cloned() {
                        let d = DynTraitSpec {
                            trait_name: self.remap_qual_sym(spec.trait_name),
                            trait_args: spec
                                .trait_args
                                .iter()
                                .map(|&t| self.remap_type(t, depth + 1))
                                .collect(),
                            assoc_bindings: spec
                                .assoc_bindings
                                .iter()
                                .map(|ab| AssocBindingSpec {
                                    name: self.remap_sym(ab.name),
                                    ty: self.remap_type(ab.ty, depth + 1),
                                    span: ab.span,
                                })
                                .collect(),
                            auto_bounds: spec
                                .auto_bounds
                                .iter()
                                .map(|&s| self.remap_sym(s))
                                .collect(),
                            lifetime_bound: spec.lifetime_bound.map(|s| self.remap_sym(s)),
                            span: spec.span,
                        };
                        self.dst.cold.intern_dyn_trait(d)
                    } else {
                        ty
                    }
                }
                13 => {
                    if let Some(meta) = self
                        .up_cold
                        .pools()
                        .impl_trait_bounds
                        .get(a as usize)
                        .cloned()
                    {
                        let itb = ImplTraitBoundsMeta {
                            bounds: meta
                                .bounds
                                .iter()
                                .map(|b| self.remap_trait_bound(b, depth + 1))
                                .collect(),
                            lifetime_bounds: meta
                                .lifetime_bounds
                                .iter()
                                .map(|&s| self.remap_sym(s))
                                .collect(),
                            resolved_ty: meta.resolved_ty.map(|t| self.remap_type(t, depth + 1)),
                            is_return_position: meta.is_return_position,
                            span: meta.span,
                        };
                        self.dst.cold.intern_impl_trait_bounds(itb)
                    } else {
                        ty
                    }
                }
                14 => TypeId::pin_ty(self.remap_type(TypeId(a), depth + 1)),
                16 => TypeId::c_variadic(),
                17 => TypeId::slice_of(self.remap_type(TypeId(a), depth + 1)),
                18 => TypeId::extern_opaque(self.remap_qual_sym(SymbolId(a))),
                _ => ty,
            };
        }
        match ty.classify() {
            TypeKind::Struct(idx) => self
                .struct_map
                .get(&idx)
                .map(|&m| TypeId::struct_type(m as u32))
                .unwrap_or(ty),
            TypeKind::Enum(idx) => self
                .enum_map
                .get(&idx)
                .map(|&m| TypeId::enum_type(m as u32))
                .unwrap_or(ty),
            TypeKind::Union(idx) => self
                .union_map
                .get(&idx)
                .map(|&m| TypeId::union_type(m as u32))
                .unwrap_or(ty),
            TypeKind::Vec(e) => TypeId::vec_of(self.remap_type(e, depth + 1)),
            TypeKind::Map(k, v) => TypeId::map_of(
                self.remap_type(k, depth + 1),
                self.remap_type(v, depth + 1),
            ),
            TypeKind::Array(e, n) => TypeId::array_of(self.remap_type(e, depth + 1), n as u32),
            TypeKind::ArrayI32(_) | TypeKind::RawPtr { .. } | TypeKind::Primitive(_) => ty,
        }
    }

    pub(super) fn remap_trait_bound(&mut self, b: &TraitBoundSpec, depth: usize) -> TraitBoundSpec {
        TraitBoundSpec {
            trait_name: self.remap_qual_sym(b.trait_name),
            type_args: b
                .type_args
                .iter()
                .map(|&t| self.remap_type(t, depth + 1))
                .collect(),
            assoc_bindings: b
                .assoc_bindings
                .iter()
                .map(|ab| AssocBindingSpec {
                    name: self.remap_sym(ab.name),
                    ty: self.remap_type(ab.ty, depth + 1),
                    span: ab.span,
                })
                .collect(),
            higher_ranked_lifetimes: b
                .higher_ranked_lifetimes
                .iter()
                .map(|&s| self.remap_sym(s))
                .collect(),
            is_negative: b.is_negative,
            is_maybe: b.is_maybe,
            span: b.span,
        }
    }

    pub(super) fn remap_generic_param(
        &mut self,
        g: &GenericParamSpec,
        depth: usize,
    ) -> GenericParamSpec {
        GenericParamSpec {
            name: self.remap_sym(g.name),
            kind: g.kind,
            is_maybe_unsized: g.is_maybe_unsized,
            bounds: g
                .bounds
                .iter()
                .map(|b| self.remap_trait_bound(b, depth + 1))
                .collect(),
            default_ty: g.default_ty.map(|t| self.remap_type(t, depth + 1)),
            span: g.span,
        }
    }

    pub(super) fn remap_where_pred(
        &mut self,
        w: &WherePredicateSpec,
        depth: usize,
    ) -> WherePredicateSpec {
        WherePredicateSpec {
            target_ty: self.remap_type(w.target_ty, depth + 1),
            target_name: self.remap_sym(w.target_name),
            bounds: w
                .bounds
                .iter()
                .map(|b| self.remap_trait_bound(b, depth + 1))
                .collect(),
            lifetime_bounds: w
                .lifetime_bounds
                .iter()
                .map(|&s| self.remap_sym(s))
                .collect(),
            hrtb_lifetimes: w
                .hrtb_lifetimes
                .iter()
                .map(|&s| self.remap_sym(s))
                .collect(),
            span: w.span,
        }
    }

    pub(super) fn remap_assoc_type(&mut self, a: &AssocTypeSpec, depth: usize) -> AssocTypeSpec {
        AssocTypeSpec {
            name: self.remap_sym(a.name),
            generic_params: a
                .generic_params
                .iter()
                .map(|g| self.remap_generic_param(g, depth + 1))
                .collect(),
            bounds: a
                .bounds
                .iter()
                .map(|b| self.remap_trait_bound(b, depth + 1))
                .collect(),
            where_clauses: a
                .where_clauses
                .iter()
                .map(|w| self.remap_where_pred(w, depth + 1))
                .collect(),
            default_ty: a.default_ty.map(|t| self.remap_type(t, depth + 1)),
            assigned_ty: a.assigned_ty.map(|t| self.remap_type(t, depth + 1)),
            span: a.span,
        }
    }

    fn remap_const64_pool(&mut self, kind: Const64Kind, idx: u32) -> u32 {
        let key = (
            match kind {
                Const64Kind::Float => 0,
                Const64Kind::Int => 1,
            },
            idx,
        );
        if let Some(&m) = self.float_map.get(&key) {
            return m;
        }
        let bits = self.up_cold.const64_bits(kind, idx).unwrap_or(0);
        let mapped = self.dst.cold.intern_const64(kind, bits);
        self.float_map.insert(key, mapped);
        mapped
    }

    fn remap_asm_pool(&mut self, idx: u32) -> u32 {
        if let Some(&m) = self.asm_map.get(&idx) {
            return m;
        }
        let Some(spec) = self.up_cold.inline_asm(idx).cloned() else {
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

    fn remap_expr_list(&mut self, start: u32, len: u16, depth: usize) -> (u32, u16) {
        let items = self.up_pod.expr_list(start, len).to_vec();
        let mapped: Vec<ExprId> = items
            .into_iter()
            .map(|e| self.remap_expr(e, depth + 1))
            .collect();
        self.dst.pod.push_expr_list(&mapped)
    }

    fn remap_expr(&mut self, eid: ExprId, depth: usize) -> ExprId {
        if eid == ExprId::NONE || depth >= 128 {
            return ExprId::NONE;
        }
        if let Some(&m) = self.expr_map.get(&eid) {
            return m;
        }
        let Some((view, span)) = self.up_pod.expr_node(eid) else {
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
            ExprView::Deref(i) => ExprView::Deref(self.remap_expr(i, depth + 1)),
            ExprView::FieldAccess { base, field } => ExprView::FieldAccess {
                base: self.remap_expr(base, depth + 1),
                field: self.remap_sym(field),
            },
            ExprView::ArrayIndex { base, index } => ExprView::ArrayIndex {
                base: self.remap_sym(base),
                index: self.remap_expr(index, depth + 1),
            },
            ExprView::SliceLen(i) => ExprView::SliceLen(self.remap_expr(i, depth + 1)),
            ExprView::SliceIndex { base, index } => ExprView::SliceIndex {
                base: self.remap_expr(base, depth + 1),
                index: self.remap_expr(index, depth + 1),
            },
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let (ls, ll) = self.remap_expr_list(list_start, list_len, depth + 1);
                ExprView::StructInit {
                    struct_name: self.remap_item_sym(struct_name),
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
                let (ls, ll) = self.remap_expr_list(list_start, payload_len as u16, depth + 1);
                ExprView::EnumInit {
                    enum_name: self.remap_item_sym(enum_name),
                    variant: self.remap_sym(variant),
                    list_start: ls,
                    payload_len: ll.min(255) as u8,
                }
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => {
                let (ls, ll) = self.remap_expr_list(list_start, list_len, depth + 1);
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
                let (ls, ac) = self.remap_expr_list(list_start, arg_count, depth + 1);
                ExprView::Call {
                    callee: self.remap_item_sym(callee),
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
                let orig = self.up_pod.match_arms(arm_start, arm_count).to_vec();
                let mut_m = self.up_pod.match_arm_mut_masks(arm_start, arm_count).to_vec();
                let ref_m = self.up_pod.match_arm_ref_masks(arm_start, arm_count).to_vec();
                let mut arms = Vec::with_capacity(orig.len());
                for arm in orig {
                    let mut bindings = [SymbolId(0); crate::core::pod_ast::MAX_MATCH_BINDINGS];
                    for (i, &b) in arm.bindings.iter().enumerate() {
                        bindings[i] = self.remap_sym(b);
                    }
                    arms.push(MatchArm {
                        enum_name: self.remap_item_sym(arm.enum_name),
                        variant_name: self.remap_sym(arm.variant_name),
                        is_wildcard: arm.is_wildcard,
                        bindings,
                        binding_count: arm.binding_count,
                        body: self.remap_expr(arm.body, depth + 1),
                        span: arm.span,
                    });
                }
                let (as_, ac) = self
                    .dst
                    .pod
                    .push_match_arms_with_muts_and_refs(&arms, &mut_m, &ref_m);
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
            ExprView::Try(i) => ExprView::Try(self.remap_expr(i, depth + 1)),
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
                pool_idx: self.remap_const64_pool(Const64Kind::Float, pool_idx),
            },
            ExprView::UnaryNeg(i) => ExprView::UnaryNeg(self.remap_expr(i, depth + 1)),
            ExprView::UnsafeBlock(i) => ExprView::UnsafeBlock(self.remap_expr(i, depth + 1)),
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
                union_name: self.remap_item_sym(union_name),
                field: self.remap_sym(field),
                value: self.remap_expr(value, depth + 1),
            },
            ExprView::InlineAsm(idx) => ExprView::InlineAsm(self.remap_asm_pool(idx)),
            ExprView::Int64Lit {
                is_unsigned,
                pool_idx,
            } => ExprView::Int64Lit {
                is_unsigned,
                pool_idx: self.remap_const64_pool(Const64Kind::Int, pool_idx),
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
                let (ls, ac) = self.remap_expr_list(list_start, arg_count, depth + 1);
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
                let (ls, ll) = self.remap_expr_list(list_start, list_len, depth + 1);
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
                let (ls, ac) = self.remap_expr_list(list_start, arg_count, depth + 1);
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

    pub(super) fn remap_stmt_range(&mut self, start: u32, len: u32, depth: usize) -> (u32, u32) {
        if len == 0 || depth >= 128 {
            return (0, 0);
        }
        let mut out = Vec::with_capacity(len as usize);
        for off in 0..len {
            let Some((sv, sp)) = self.up_pod.stmt_node(StmtId(start + off)) else {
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
}
