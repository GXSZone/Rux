//! `async fn`, `async { ... }`, `async move { ... }`, and `.await` parsing and
//! stackless state machine synthesis (`__AsyncState_N` + `impl Future` + `AsyncMachineMeta`).

use super::async_liveness::{analyze_async_liveness, AsyncSlotGroup};
use crate::core::cold_meta::{
    AssocTypeSpec, AsyncMachineMeta, AsyncSuspendVarSpec, CaptureMode, ColdEntryUpdate,
    FnColdAttr, FnTraitBoundsMeta, InlineHint, TraitExtEntry, TraitImplExt,
};
use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::pod_ast::{
    ExprView, FnAttrFlags, FunctionDef, StmtView, TraitImplDef,
};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::parser::layout::ParsedStructField;
use crate::syntax::state::{ParsedAttrFlags, PodParser};
use std::collections::{HashMap, HashSet};

struct AsyncBodySpec {
    fn_name: Option<SymbolId>,
    fn_name_span: Span,
    params: Vec<(SymbolId, TypeId)>,
    param_borrows: Vec<Option<BorrowKind>>,
    param_muts: Vec<bool>,
    captures: Vec<(SymbolId, TypeId, CaptureMode)>,
    output_ty: TypeId,
    body_stmts: Vec<(StmtView, Span)>,
    local_var_types: HashMap<SymbolId, TypeId>,
    await_futures: Vec<(u16, TypeId, Span)>,
    suspend_count: u16,
    is_move: bool,
    is_unsafe: bool,
    attrs: ParsedAttrFlags,
    span: Span,
}

impl<'a> PodParser<'a> {
    fn collect_current_local_var_types(&self) -> HashMap<SymbolId, TypeId> {
        let mut syms: HashSet<SymbolId> = HashSet::new();
        syms.extend(self.local_structs.keys().copied());
        syms.extend(self.local_enums.keys().copied());
        syms.extend(self.local_unions.keys().copied());
        syms.extend(self.vec_vars.keys().copied());
        syms.extend(self.array_vars.keys().copied());
        syms.extend(self.map_vars.keys().copied());
        syms.extend(self.string_vars.iter().copied());
        syms.extend(self.str_vars.iter().copied());
        syms.extend(self.slice_vars.iter().copied());
        syms.extend(self.result_vars.iter().copied());
        syms.extend(self.scoped_scalars.iter().copied());
        syms.extend(self.scalar_var_types.keys().copied());
        syms.extend(self.fn_ptr_vars.keys().copied());
        let empty = HashMap::new();
        let mut out = HashMap::with_capacity(syms.len());
        for sym in syms {
            if let Some(mut ty) = self.resolve_sym_type_with_overrides(sym, &empty) {
                if !ty.is_explicit_ref() {
                    if let Some(&bk) = self.ref_param_kinds.get(&sym) {
                        if !matches!(ty, TypeId::STR | TypeId::BYTES) || bk == BorrowKind::Mutable {
                            ty = TypeId::ref_of_elem(ty, bk);
                        }
                    }
                }
                out.insert(sym, ty);
            }
        }
        out
    }

    fn has_explicit_marker_trait_impl(
        &self,
        ty: TypeId,
        trait_short: &str,
        is_negative: bool,
    ) -> bool {
        self.table.cold.pools().trait_impl_exts.iter().any(|imp| {
            imp.target_ty == ty
                && imp.is_negative == is_negative
                && self
                    .table
                    .symbols
                    .resolve(imp.trait_name)
                    .rsplit("::")
                    .next()
                    .is_some_and(|s| s == trait_short)
        })
    }

    fn is_marker_auto_trait_syntax(
        &self,
        ty: TypeId,
        want_sync: bool,
        depth: usize,
    ) -> bool {
        if depth >= 16 {
            return true;
        }
        let marker = if want_sync { "Sync" } else { "Send" };
        if self.has_explicit_marker_trait_impl(ty, marker, true) {
            return false;
        }
        if self.has_explicit_marker_trait_impl(ty, marker, false) {
            return true;
        }
        if let Some(inner) = ty.pin_inner_ty() {
            return self.is_marker_auto_trait_syntax(inner, want_sync, depth + 1);
        }
        if let Some(bk) = ty.borrow_kind() {
            let inner = ty.strip_one_ref();
            if inner == ty {
                return true;
            }
            return match bk {
                BorrowKind::Shared => self.is_marker_auto_trait_syntax(inner, true, depth + 1),
                BorrowKind::Mutable => {
                    self.is_marker_auto_trait_syntax(inner, want_sync, depth + 1)
                }
            };
        }
        if ty.is_raw_ptr() {
            return false;
        }
        if ty.is_fn_ptr() || ty.is_atomic() || ty == TypeId::WAKER {
            return true;
        }
        if let Some(tidx) = ty.tuple_idx() {
            return self.table.cold.tuple_meta(tidx).is_none_or(|m| {
                m.elem_types
                    .iter()
                    .all(|&et| self.is_marker_auto_trait_syntax(et, want_sync, depth + 1))
            });
        }
        if let Some(midx) = ty.future_sm_idx() {
            return self
                .table
                .cold
                .async_machine_meta(midx)
                .is_none_or(|m| m.is_send);
        }
        if let Some(cidx) = ty.closure_idx() {
            return self.table.cold.closure_meta(cidx).is_none_or(|c| {
                c.captures.iter().all(|cap| {
                    let cap_sync = cap.mode == CaptureMode::ByRef;
                    self.is_marker_auto_trait_syntax(
                        cap.ty.strip_one_ref(),
                        cap_sync || want_sync,
                        depth + 1,
                    )
                })
            });
        }
        if let Some(didx) = ty.dyn_trait_idx() {
            return self.table.cold.pools().dyn_traits.get(didx as usize).is_some_and(|spec| {
                spec.auto_bounds.iter().any(|&ab| {
                    let n = self.table.symbols.resolve(ab);
                    n == marker || (!want_sync && n == "Sync")
                })
            });
        }
        match ty.classify() {
            TypeKind::Vec(e) | TypeKind::Array(e, _) => {
                self.is_marker_auto_trait_syntax(e, want_sync, depth + 1)
            }
            TypeKind::Map(k, v) => {
                self.is_marker_auto_trait_syntax(k, want_sync, depth + 1)
                    && self.is_marker_auto_trait_syntax(v, want_sync, depth + 1)
            }
            TypeKind::Struct(sidx) => self.table.structs.get(sidx).is_none_or(|sd| {
                sd.fields.iter().enumerate().all(|(fi, f)| {
                    let fty = match self.table.struct_field_borrow(sidx, fi) {
                        Some(bk) => TypeId::ref_of_elem(f.ty, bk),
                        None => f.ty,
                    };
                    self.is_marker_auto_trait_syntax(fty, want_sync, depth + 1)
                })
            }),
            TypeKind::Enum(eidx) => self.table.enums.get(eidx).is_none_or(|ed| {
                ed.variants.iter().all(|v| {
                    v.payload_types
                        .iter()
                        .all(|&pt| self.is_marker_auto_trait_syntax(pt, want_sync, depth + 1))
                })
            }),
            _ => true,
        }
    }

    fn slot_field_ty_for_group(&self, group: &AsyncSlotGroup) -> TypeId {
        let (rep_sz, rep_al) = self.resolve_field_size_align(group.rep_ty, None);
        if rep_sz >= group.size_bytes && rep_al >= group.align_bytes {
            return group.rep_ty;
        }
        if group.align_bytes >= 8 {
            let count = group.size_bytes.div_ceil(8).max(1);
            TypeId::array_of(TypeId::U64, count)
        } else if group.align_bytes >= 4 {
            let count = group.size_bytes.div_ceil(4).max(1);
            TypeId::array_i32(count)
        } else {
            TypeId::array_of(TypeId::U8, group.size_bytes.max(1))
        }
    }

    fn synthesize_async_state_machine(&mut self, spec: AsyncBodySpec) -> (u32, ExprId) {
        let machine_idx = self.table.cold.pools().async_machines.len() as u32;
        let state_name = format!("__AsyncState_{}", machine_idx);
        let state_sym = self.table.symbols.intern(&state_name);
        let poll_name = format!("{}::poll", state_name);
        let poll_sym = self.table.symbols.intern(&poll_name);

        let cap_syms: Vec<SymbolId> = spec.captures.iter().map(|&(s, _, _)| s).collect();
        let liveness = analyze_async_liveness(
            &self.table,
            &spec.body_stmts,
            &spec.params,
            &cap_syms,
            &spec.local_var_types,
            &|eid| self.resolve_expr_type(eid),
            &|ty| self.resolve_field_size_align(ty, None),
            &|ty| self.type_needs_drop(ty, 0),
        );

        let sidx = self.table.structs.len();
        let dummy_tok = Token::new(TokenKind::Ident, spec.span);
        let mut parsed_fields: Vec<ParsedStructField> = Vec::new();
        let mut field_borrows: Vec<Option<BorrowKind>> = Vec::new();
        let mut env_init_args: Vec<ExprId> = Vec::new();

        // Field 0: `__state: i32` initialized to 0.
        let state_field_sym = self.table.symbols.intern("__state");
        parsed_fields.push(ParsedStructField {
            tok: dummy_tok,
            name: state_field_sym,
            ty: TypeId::I32,
            borrow: None,
            raw_ty: TypeId::I32,
        });
        field_borrows.push(None);
        env_init_args.push(self.table.pod.push_expr(ExprView::IntLit(0), spec.span));

        // Fields 1..: parameters (for `async fn`) or captured outer vars (for `async {}`).
        let mut is_send = true;
        for (pi, &(p_sym, p_ty)) in spec.params.iter().enumerate() {
            let p_bor = spec.param_borrows.get(pi).copied().flatten();
            let raw_ty = if let Some(bk) = p_bor {
                if p_ty.is_explicit_ref() {
                    p_ty
                } else {
                    TypeId::ref_of_elem(p_ty, bk)
                }
            } else {
                p_ty
            };
            let mut f_ty = raw_ty;
            if p_bor.is_some() && f_ty.is_explicit_ref() && !f_ty.is_dyn_fat_ptr() {
                f_ty = f_ty.strip_one_ref();
            }
            if !self.is_marker_auto_trait_syntax(raw_ty, false, 0) {
                is_send = false;
            }
            parsed_fields.push(ParsedStructField {
                tok: dummy_tok,
                name: p_sym,
                ty: f_ty,
                borrow: p_bor,
                raw_ty,
            });
            field_borrows.push(p_bor);
            env_init_args.push(self.table.pod.push_expr(ExprView::Var(p_sym), spec.span));
        }

        for &(cap_sym, cap_ty, mode) in &spec.captures {
            let (raw_ty, f_bor, init_expr) = match mode {
                CaptureMode::ByRef => {
                    if let Some(bk) = cap_ty.borrow_kind() {
                        let stored = if bk == BorrowKind::Mutable {
                            TypeId::ref_of_elem(cap_ty.strip_one_ref(), BorrowKind::Shared)
                        } else {
                            cap_ty
                        };
                        (
                            stored,
                            Some(BorrowKind::Shared),
                            self.table.pod.push_expr(ExprView::Var(cap_sym), spec.span),
                        )
                    } else {
                        (
                            TypeId::ref_of_elem(cap_ty, BorrowKind::Shared),
                            Some(BorrowKind::Shared),
                            self.table.pod.push_expr(
                                ExprView::Borrow {
                                    kind: BorrowKind::Shared,
                                    target: cap_sym,
                                },
                                spec.span,
                            ),
                        )
                    }
                }
                CaptureMode::ByMutRef => {
                    if cap_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                        (
                            cap_ty,
                            Some(BorrowKind::Mutable),
                            self.table.pod.push_expr(ExprView::Var(cap_sym), spec.span),
                        )
                    } else {
                        (
                            TypeId::ref_of_elem(cap_ty, BorrowKind::Mutable),
                            Some(BorrowKind::Mutable),
                            self.table.pod.push_expr(
                                ExprView::Borrow {
                                    kind: BorrowKind::Mutable,
                                    target: cap_sym,
                                },
                                spec.span,
                            ),
                        )
                    }
                }
                CaptureMode::ByMove => (
                    cap_ty,
                    cap_ty.borrow_kind(),
                    self.table.pod.push_expr(ExprView::Var(cap_sym), spec.span),
                ),
            };
            if !self.is_marker_auto_trait_syntax(raw_ty, false, 0) {
                is_send = false;
            }
            let mut f_ty = raw_ty;
            if f_bor.is_some() && f_ty.is_explicit_ref() && !f_ty.is_dyn_fat_ptr() {
                f_ty = f_ty.strip_one_ref();
            }
            parsed_fields.push(ParsedStructField {
                tok: dummy_tok,
                name: cap_sym,
                ty: f_ty,
                borrow: f_bor,
                raw_ty,
            });
            field_borrows.push(f_bor);
            env_init_args.push(init_expr);
        }

        // Persistent sub-future fields `__await_fut_<suspend_id>`.
        for &(suspend_id, fut_ty, aw_sp) in &spec.await_futures {
            let eff_fut_ty = if fut_ty == TypeId::UNKNOWN {
                TypeId::I32
            } else {
                fut_ty
            };
            if !self.is_marker_auto_trait_syntax(eff_fut_ty, false, 0) {
                is_send = false;
            }
            let fut_field_sym = self
                .table
                .symbols
                .intern(&format!("__await_fut_{}", suspend_id));
            parsed_fields.push(ParsedStructField {
                tok: Token::new(TokenKind::Ident, aw_sp),
                name: fut_field_sym,
                ty: eff_fut_ty,
                borrow: eff_fut_ty.borrow_kind(),
                raw_ty: eff_fut_ty,
            });
            field_borrows.push(eff_fut_ty.borrow_kind());
        }

        // Slot-group-aliased live-across-await fields `__live_slot_<group>`.
        let live_slot_base_idx = parsed_fields.len();
        for group in &liveness.slot_groups {
            let slot_sym = self
                .table
                .symbols
                .intern(&format!("__live_slot_{}", group.group_idx));
            let slot_ty = self.slot_field_ty_for_group(group);
            parsed_fields.push(ParsedStructField {
                tok: dummy_tok,
                name: slot_sym,
                ty: slot_ty,
                borrow: slot_ty.borrow_kind(),
                raw_ty: slot_ty,
            });
            field_borrows.push(slot_ty.borrow_kind());
        }

        self.finalize_struct_def(
            sidx,
            state_sym,
            spec.span,
            spec.span,
            false,
            ReprSpec::of(ReprKind::Rust),
            &parsed_fields,
            field_borrows,
        );

        let entry_field_count = spec.params.len() + spec.captures.len();
        let mut suspend_vars = Vec::with_capacity(entry_field_count + liveness.live_vars.len());
        if let Some(sdef) = self.table.structs.get(sidx) {
            for fi in 1..=entry_field_count {
                let Some(pf) = parsed_fields.get(fi) else {
                    continue;
                };
                let Some(sf) = sdef.fields.get(fi) else {
                    continue;
                };
                let fbor = pf.borrow;
                let is_ref_or_ptr = fbor.is_some()
                    || pf.raw_ty.is_explicit_ref()
                    || pf.raw_ty.is_raw_ptr()
                    || pf.raw_ty.is_fn_ptr();
                if is_ref_or_ptr {
                    continue;
                }
                let last_use = liveness.entry_last_uses.get(&sf.name).copied().unwrap_or(0);
                if last_use > 0 {
                    suspend_vars.push(AsyncSuspendVarSpec {
                        name: sf.name,
                        ty: pf.raw_ty,
                        def_stage: 0,
                        last_use_stage: last_use,
                        slot_offset: sf.offset_bytes,
                        field_idx: fi as u32,
                        span: spec.span,
                    });
                }
            }
            for lv in &liveness.live_vars {
                if !self.is_marker_auto_trait_syntax(lv.ty, false, 0) {
                    is_send = false;
                }
                let fidx = live_slot_base_idx + lv.slot_group as usize;
                let off_bytes = sdef.fields.get(fidx).map(|f| f.offset_bytes).unwrap_or(0);
                suspend_vars.push(AsyncSuspendVarSpec {
                    name: lv.name,
                    ty: lv.ty,
                    def_stage: lv.def_stage,
                    last_use_stage: lv.last_use_stage,
                    slot_offset: off_bytes,
                    field_idx: fidx as u32,
                    span: lv.span,
                });
            }
        }

        let (pushed_idx, sm_ty) = self.table.cold.push_async_machine(AsyncMachineMeta {
            machine_idx,
            fn_idx: None,
            state_struct_idx: Some(sidx),
            state_struct_name: state_sym,
            poll_fn_name: poll_sym,
            poll_fn_idx: None,
            output_ty: spec.output_ty,
            suspend_count: spec.suspend_count,
            is_move: spec.is_move,
            is_send,
            suspend_vars: suspend_vars.clone(),
            span: spec.span,
        });
        self.async_machine_by_name.insert(state_name, pushed_idx);
        self.async_machine_by_struct.insert(sidx, pushed_idx);

        // Ensure `Poll<Out>` exists and synthesize `__AsyncState_N::poll`.
        let poll_enum_idx = self.ensure_poll_enum(spec.output_ty);
        let poll_ret_ty = TypeId::enum_type(poll_enum_idx as u32);
        let self_sym = self.table.symbols.intern("self");
        let cx_sym = self.table.symbols.intern("cx");
        let pin_self_ty = TypeId::pin_ty(TypeId::ref_of_elem(sm_ty, BorrowKind::Mutable));
        let ctx_ty = self
            .lookup_struct_by_name("Context")
            .map(|(i, _)| TypeId::struct_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN);
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&spec.body_stmts);
        let poll_fn_idx = self.table.functions.len();
        self.table.functions.push(FunctionDef {
            name: poll_sym,
            name_span: spec.span,
            params: vec![(self_sym, pin_self_ty), (cx_sym, ctx_ty)],
            return_ty: poll_ret_ty,
            is_generic: false,
            receiver_struct: Some(sidx),
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: spec.span,
        });
        if spec.is_unsafe {
            self.table
                .cold
                .set_fn_attr(poll_fn_idx, FnColdAttr::Unsafe(true));
        }
        self.table.set_fn_attrs(poll_fn_idx, FnAttrFlags::default());
        self.table
            .set_fn_param_borrows(poll_fn_idx, vec![None, Some(BorrowKind::Mutable)]);
        self.table.set_fn_param_muts(poll_fn_idx, vec![false, true]);
        self.table.set_fn_ret_borrow(poll_fn_idx, None);

        self.table
            .cold
            .update_entry(ColdEntryUpdate::AsyncMachineResolved {
                machine_idx: pushed_idx,
                state_struct_idx: Some(sidx),
                poll_fn_idx: Some(poll_fn_idx as u32),
                is_send,
                suspend_vars,
            });

        // Register `impl Future for __AsyncState_N { type Output = Out; fn poll(...) }`.
        let future_sym = self.table.symbols.intern("Future");
        let output_sym = self.table.symbols.intern("Output");
        let poll_method_sym = self.table.symbols.intern("poll");
        let impl_idx = self.table.trait_impls.len() as u32;
        self.table.trait_impls.push(TraitImplDef {
            trait_name: future_sym,
            struct_name: state_sym,
            implemented_methods: vec![poll_method_sym],
            span: spec.span,
        });
        self.table
            .cold
            .register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
                impl_idx,
                trait_name: future_sym,
                trait_args: Vec::new(),
                target_ty: sm_ty,
                target_name: state_sym,
                generic_params: Vec::new(),
                where_clauses: Vec::new(),
                assoc_types: vec![AssocTypeSpec {
                    name: output_sym,
                    generic_params: Vec::new(),
                    bounds: Vec::new(),
                    where_clauses: Vec::new(),
                    default_ty: None,
                    assigned_ty: Some(spec.output_ty),
                    span: spec.span,
                }],
                is_negative: false,
                is_unsafe: false,
                span: spec.span,
            }));
        let out_src = self.type_id_to_rust_src(spec.output_ty);
        self.known_impl_assoc_srcs
            .insert((sm_ty, "Output".to_string()), (out_src.clone(), Vec::new()));
        self.known_impl_assoc_srcs.insert(
            (TypeId::struct_type(sidx as u32), "Output".to_string()),
            (out_src, Vec::new()),
        );

        let (list_start, list_len) = self.table.pod.push_expr_list(&env_init_args);
        let env_init = self.table.pod.push_expr(
            ExprView::StructInit {
                struct_name: state_sym,
                list_start,
                list_len,
            },
            spec.span,
        );
        let async_block_expr = self.table.pod.push_expr(
            ExprView::AsyncBlock {
                machine_idx: pushed_idx,
                env_init,
                is_move: spec.is_move,
            },
            spec.span,
        );

        // If `async fn`, also emit synchronous wrapper `foo(args...) -> FutureStateMachine(idx)`.
        if let Some(fn_name) = spec.fn_name {
            let wrapper_stmts = vec![(StmtView::Return(async_block_expr), spec.span)];
            let (w_start, w_len) = self.table.pod.push_stmts(&wrapper_stmts);
            let fn_idx = self.table.functions.len();
            self.table.cold.pools_mut().async_machines[pushed_idx as usize].fn_idx =
                Some(fn_idx as u32);
            let receiver_struct = self.current_impl.as_ref().and_then(|c| c.struct_idx);
            let receiver_borrow = if receiver_struct.is_some() {
                spec.param_borrows.first().copied().flatten()
            } else {
                None
            };
            self.table.functions.push(FunctionDef {
                name: fn_name,
                name_span: spec.fn_name_span,
                params: spec.params,
                return_ty: sm_ty,
                is_generic: false,
                receiver_struct,
                receiver_borrow,
                self_read_mask: 0,
                self_write_mask: 0,
                stmt_start: w_start,
                stmt_len: w_len,
                span: spec.span,
            });
            if spec.is_unsafe {
                self.table
                    .cold
                    .set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
            }
            if spec.attrs.inline_hint != InlineHint::None {
                self.table
                    .cold
                    .set_fn_attr(fn_idx, FnColdAttr::Inline(spec.attrs.inline_hint));
            }
            if spec.attrs.is_cold {
                self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Cold(true));
            }
            if spec.attrs.is_intrinsic {
                self.table
                    .cold
                    .set_fn_attr(fn_idx, FnColdAttr::Intrinsic(true));
            }
            self.table.set_fn_attrs(
                fn_idx,
                FnAttrFlags {
                    is_test: spec.attrs.is_test,
                    is_cfg_test: spec.attrs.is_cfg_test || self.in_cfg_test_mod,
                },
            );
            self.table.set_fn_param_borrows(fn_idx, spec.param_borrows);
            self.table.set_fn_param_muts(fn_idx, spec.param_muts);
            self.table.set_fn_ret_borrow(fn_idx, None);
        }

        (pushed_idx, async_block_expr)
    }

    pub(in crate::syntax) fn parse_async_function(&mut self, attrs: ParsedAttrFlags) {
        self.ensure_async_primitives();
        self.clear_fn_local_scopes();
        let saved_active_generics = self.active_generic_params.clone();
        self.active_generic_params.clear();

        let async_tok = self.advance(); // `async`
        let start_pos = async_tok.span.start;
        let mut is_unsafe = false;
        if self.peek().kind == TokenKind::KwUnsafe {
            is_unsafe = true;
            self.advance();
        }
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "extern" {
            self.advance();
            if self.peek().kind == TokenKind::StrLit {
                self.advance();
            }
        }
        if self.peek().kind == TokenKind::KwFn
            && self.peek_n(1).kind == TokenKind::Ident
            && self.peek_n(2).kind == TokenKind::Lt
        {
            let raw_fn = self.peek_n_lex(1).to_string();
            let tmpl_key = if let Some(ref ctx) = self.current_impl {
                format!("{}::{}", ctx.target_name, raw_fn)
            } else if !self.mod_stack.is_empty() {
                self.qualify_in_mod(&raw_fn)
            } else {
                raw_fn
            };
            if !self.generic_fn_templates.contains_key(&tmpl_key) {
                let saved = self.cursor;
                self.capture_generic_fn_template_with_async(attrs.clone(), true);
                if let Some(tmpl) = self.generic_fn_templates.get_mut(&tmpl_key) {
                    tmpl.is_unsafe |= is_unsafe;
                }
                self.cursor = saved;
            }
        }
        self.expect(TokenKind::KwFn, "`fn`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "function name");
        let name = if let Some(ref ctx) = self.current_impl {
            let full = format!("{}::{}", ctx.target_name, self.lex_at(name_idx));
            self.table.symbols.intern(&full)
        } else if !self.mod_stack.is_empty() {
            let raw_fn_name = self.lex_at(name_idx).to_string();
            let qual = self.qualify_in_mod(&raw_fn_name);
            self.mod_local_fns.insert(raw_fn_name, qual.clone());
            self.table.symbols.intern(&qual)
        } else {
            self.intern_at(name_idx)
        };
        let fn_gen_params = self.parse_generic_params_spec();
        self.expect(TokenKind::LParen, "`(`");
        let mut params = Vec::new();
        let mut param_borrows = Vec::new();
        let mut param_muts = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.try_parse_impl_self_param(&mut params, &mut param_borrows, &mut param_muts) {
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                continue;
            }
            let mut is_mut_binding = false;
            if self.peek().kind == TokenKind::KwMut {
                is_mut_binding = true;
                self.advance();
            }
            let (_, p_idx) = self.expect_idx(TokenKind::Ident, "parameter");
            let p_sym = self.intern_at(p_idx);
            self.expect(TokenKind::Colon, "`:`");
            let (p_ty, p_borrow) = self.parse_type_with_borrow();
            if let Some(bk) = p_borrow {
                self.ref_params.insert(p_sym);
                self.ref_param_kinds.insert(p_sym, bk);
            } else if let Some(bk) = p_ty.borrow_kind() {
                self.ref_param_kinds.insert(p_sym, bk);
                if p_ty.is_explicit_ref() {
                    self.ref_params.insert(p_sym);
                }
            }
            self.register_param_var_in_scope(p_sym, p_ty);
            params.push((p_sym, p_ty));
            param_borrows.push(p_borrow);
            param_muts.push(p_borrow == Some(BorrowKind::Mutable) || is_mut_binding);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen, "`)`");
        let mut output_ty = TypeId::UNIT;
        if self.peek().kind == TokenKind::Arrow {
            self.advance();
            let prev_ret_pos = self.in_return_type_pos;
            self.in_return_type_pos = true;
            let (rty, _) = self.parse_type_with_borrow();
            self.in_return_type_pos = prev_ret_pos;
            output_ty = rty;
        }
        let fn_where_clauses = self.parse_where_clauses();
        self.current_return_ty = output_ty;
        self.current_fn_name = Some(name);
        self.current_fn_params = params.clone();

        self.async_scope_stack.push(Default::default());
        let block_hook = self.parse_stmt_block;
        let (mut body_stmts, blk_span) = block_hook(self);
        let async_ctx = self.async_scope_stack.pop().unwrap_or_default();

        if output_ty == TypeId::F32 {
            if let Some((StmtView::Expr(e) | StmtView::Return(e), _)) = body_stmts.last_mut() {
                *e = self.retype_unsuffixed_float_to_f32(*e);
            }
        } else if Self::is_64bit_int_ty(output_ty) {
            if let Some((StmtView::Expr(e) | StmtView::Return(e), _)) = body_stmts.last_mut() {
                *e = self.retype_unsuffixed_int_to_64(*e, output_ty);
            }
        }
        if let Some((StmtView::Expr(e), sp)) = body_stmts.last().copied() {
            let len = body_stmts.len();
            body_stmts[len - 1] = (StmtView::Return(e), sp);
        }

        let local_var_types = self.collect_current_local_var_types();
        self.current_fn_name = None;
        self.current_fn_params.clear();
        self.active_generic_params = saved_active_generics;

        let fn_span = Span::new(start_pos, blk_span.end);
        let (_, _) = self.synthesize_async_state_machine(AsyncBodySpec {
            fn_name: Some(name),
            fn_name_span: name_tok.span,
            params,
            param_borrows,
            param_muts,
            captures: Vec::new(),
            output_ty,
            body_stmts,
            local_var_types,
            await_futures: async_ctx.await_futures,
            suspend_count: async_ctx.suspend_counter,
            is_move: false,
            is_unsafe,
            attrs,
            span: fn_span,
        });
        if !fn_gen_params.is_empty() || !fn_where_clauses.is_empty() {
            if let Some(m) = self.table.cold.pools().async_machines.last() {
                if let Some(fn_idx) = m.fn_idx {
                    self.table
                        .cold
                        .register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
                            fn_idx,
                            generic_params: fn_gen_params,
                            where_clauses: fn_where_clauses,
                            span: fn_span,
                        }));
                }
            }
        }
    }

    pub(in crate::syntax) fn parse_async_block_expr(
        &mut self,
        start_span: Span,
        is_move: bool,
    ) -> ExprId {
        self.ensure_async_primitives();
        if is_move && self.peek().kind == TokenKind::KwMove {
            self.advance();
        }
        let outer_locals = self.collect_outer_scope_locals();
        let snap = self.snapshot_scope();
        let prev_ret = self.current_return_ty;
        self.current_return_ty = TypeId::UNKNOWN;

        self.async_scope_stack.push(Default::default());
        let block_hook = self.parse_stmt_block;
        let (mut body_stmts, blk_span) = block_hook(self);
        let async_ctx = self.async_scope_stack.pop().unwrap_or_default();

        let output_ty = self.infer_closure_return_ty(&body_stmts);
        if let Some((StmtView::Expr(e), sp)) = body_stmts.last().copied() {
            let len = body_stmts.len();
            body_stmts[len - 1] = (StmtView::Return(e), sp);
        }
        let local_var_types = self.collect_current_local_var_types();

        self.restore_scope(snap);
        self.current_return_ty = prev_ret;

        let analysis =
            self.analyze_closure_captures(&body_stmts, &[], &outer_locals, is_move);
        let full_span = Span::new(start_span.start, blk_span.end);
        let (_, expr) = self.synthesize_async_state_machine(AsyncBodySpec {
            fn_name: None,
            fn_name_span: start_span,
            params: Vec::new(),
            param_borrows: Vec::new(),
            param_muts: Vec::new(),
            captures: analysis.captures,
            output_ty,
            body_stmts,
            local_var_types,
            await_futures: async_ctx.await_futures,
            suspend_count: async_ctx.suspend_counter,
            is_move,
            is_unsafe: false,
            attrs: ParsedAttrFlags::default(),
            span: full_span,
        });
        expr
    }

    pub(in crate::syntax) fn lower_await_postfix(
        &mut self,
        future_expr: ExprId,
        await_tok_span: Span,
    ) -> ExprId {
        self.ensure_async_primitives();
        let full_span = Span::new(self.span_of(future_expr).start, await_tok_span.end);
        let future_ty = self
            .resolve_expr_type(future_expr)
            .map(|t| self.unwrap_resolved_cold_ty(t))
            .unwrap_or(TypeId::UNKNOWN);
        let suspend_id = if let Some(ctx) = self.async_scope_stack.last_mut() {
            let id = ctx.suspend_counter;
            ctx.suspend_counter = ctx.suspend_counter.saturating_add(1);
            ctx.await_futures.push((id, future_ty, full_span));
            id
        } else {
            0
        };
        self.table.pod.push_expr(
            ExprView::Await {
                future_expr,
                suspend_id,
            },
            full_span,
        )
    }
}
