//! Dynamic method dispatch (`DynCall`) lowering helpers for `rux::syntax`.

use crate::core::cold_meta::{DynCallMeta, DynTraitSpec};
use crate::core::pod_ast::ExprView;
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::state::PodParser;
use super::dyn_trait::strip_trait_short;

impl<'a> PodParser<'a> {
    fn callable_dyn_method_meta(
        &self,
        spec: &DynTraitSpec,
        mname: &str,
    ) -> Option<(u16, BorrowKind, Vec<TypeId>, TypeId)> {
        let short = strip_trait_short(self.table.symbols.resolve(spec.trait_name));
        let ok = matches!(
            (short, mname),
            ("Fn", "call") | ("FnMut", "call_mut") | ("FnOnce", "call_once")
        );
        if !ok {
            return None;
        }
        let bk = if short == "FnMut" {
            BorrowKind::Mutable
        } else {
            BorrowKind::Shared
        };
        let ret = spec
            .assoc_bindings
            .iter()
            .find(|ab| self.table.symbols.resolve(ab.name) == "Output")
            .map(|ab| ab.ty)
            .unwrap_or(TypeId::UNIT);
        Some((0, bk, spec.trait_args.clone(), ret))
    }

    /// Parses direct call syntax `cb(args...)` on `&dyn Fn*`, `&mut dyn FnMut`, or `Box<dyn Fn*>`.
    pub(in crate::syntax) fn try_parse_callable_dyn_call(
        &mut self,
        sym: SymbolId,
        recv_ty: TypeId,
        tok_span: Span,
    ) -> Option<ExprId> {
        let dyn_ty = if recv_ty.is_dyn_fat_ptr() {
            recv_ty.strip_ref()
        } else {
            self.unwrap_box_dyn_trait_syntax(recv_ty)?
        };
        let didx = dyn_ty.dyn_trait_idx()?;
        let spec = self.table.cold.pools().dyn_traits.get(didx as usize)?.clone();
        let short = strip_trait_short(self.table.symbols.resolve(spec.trait_name));
        let mname = match short {
            "Fn" => "call",
            "FnMut" => "call_mut",
            "FnOnce" => "call_once",
            _ => return None,
        };
        let expected = spec.trait_args.clone();
        let (args, end_p) = self.parse_paren_args_with_expected(&expected);
        let call_sp = Span::new(tok_span.start, end_p);
        let recv_expr = self.table.pod.push_expr(ExprView::Var(sym), tok_span);
        Some(self.lower_dyn_method_call(recv_expr, recv_ty, mname, &args, call_sp))
    }

    /// Resolves expected explicit argument types when calling `mname` on a `dyn Trait` fat pointer.
    pub(in crate::syntax) fn dyn_call_expected_params(
        &self,
        recv_ty: TypeId,
        mname: &str,
    ) -> Option<Vec<TypeId>> {
        let dyn_ty = if let Some(inner) = self.unwrap_box_dyn_trait_syntax(recv_ty) {
            inner
        } else if recv_ty.is_explicit_ref() {
            recv_ty.strip_one_ref()
        } else if let Some((inner, _)) = recv_ty.strip_one_raw_ptr() {
            inner
        } else {
            return None;
        };
        let dyn_spec_idx = dyn_ty.dyn_trait_idx()?;
        let spec = self.table.cold.pools().dyn_traits.get(dyn_spec_idx as usize)?;
        if let Some((_, _, params, _)) = self.callable_dyn_method_meta(spec, mname) {
            return Some(params);
        }
        let trait_ext = self.resolve_dyn_trait_ext(spec.trait_name)?;
        let m_sig = trait_ext
            .methods
            .iter()
            .find(|m| self.table.symbols.resolve(m.name) == mname)?;
        Some(
            m_sig
                .param_types
                .iter()
                .map(|&pt| self.substitute_dyn_sig_ty(pt, spec))
                .collect(),
        )
    }

    /// Lowers a method call against a `dyn Trait` receiver into `ExprView::DynCall`.
    pub(in crate::syntax) fn lower_dyn_method_call(
        &mut self,
        receiver: ExprId,
        recv_ty: TypeId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> ExprId {
        let dyn_ty = if let Some(inner) = self.unwrap_box_dyn_trait_syntax(recv_ty) {
            inner
        } else if recv_ty.is_explicit_ref() {
            recv_ty.strip_one_ref()
        } else {
            recv_ty.strip_one_raw_ptr().map(|(i, _)| i).unwrap_or(recv_ty)
        };
        let m_sym = self.table.symbols.intern(mname);
        let (trait_name, method_slot, receiver_borrow, param_types, return_ty) = if let Some(spec) =
            dyn_ty
                .dyn_trait_idx()
                .and_then(|idx| self.table.cold.pools().dyn_traits.get(idx as usize))
                .cloned()
        {
            if let Some((slot, rb, params, ret)) = self.callable_dyn_method_meta(&spec, mname) {
                (spec.trait_name, slot, rb, params, ret)
            } else if let Some(trait_ext) = self.resolve_dyn_trait_ext(spec.trait_name) {
                if let Some((slot, m_sig)) = trait_ext
                    .methods
                    .iter()
                    .enumerate()
                    .find(|(_, m)| self.table.symbols.resolve(m.name) == mname)
                {
                    let params = m_sig
                        .param_types
                        .iter()
                        .map(|&pt| self.substitute_dyn_sig_ty(pt, &spec))
                        .collect();
                    let ret = self.substitute_dyn_sig_ty(m_sig.return_ty, &spec);
                    (
                        spec.trait_name,
                        slot as u16,
                        m_sig.receiver_borrow.unwrap_or(BorrowKind::Shared),
                        params,
                        ret,
                    )
                } else {
                    (
                        spec.trait_name,
                        u16::MAX,
                        BorrowKind::Shared,
                        Vec::new(),
                        TypeId::UNKNOWN,
                    )
                }
            } else {
                (
                    spec.trait_name,
                    u16::MAX,
                    BorrowKind::Shared,
                    Vec::new(),
                    TypeId::UNKNOWN,
                )
            }
        } else {
            (
                SymbolId::NONE,
                u16::MAX,
                BorrowKind::Shared,
                Vec::new(),
                TypeId::UNKNOWN,
            )
        };

        let dyn_call_idx = self.table.cold.push_dyn_call(DynCallMeta {
            dyn_ty,
            trait_name,
            method_name: m_sym,
            method_slot,
            receiver_borrow,
            param_types,
            return_ty,
            span: sp,
        });
        let (list_start, arg_count) = self.table.pod.push_expr_list(args);
        self.table.pod.push_expr(
            ExprView::DynCall {
                dyn_call_idx,
                receiver,
                list_start,
                arg_count,
            },
            sp,
        )
    }
}
