//! On-demand generic monomorphization, tuple struct synthesis, and type-source rendering.
//!
//! Boundary invariant: depends strictly one-way on `state`, `ty::generics`, `sugar`, and `lexer`.

use crate::core::cold_meta::LangItem;
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, TypeId, TypeKind};
use crate::syntax::generics::{
    build_monomorphized_fn_source, build_monomorphized_source, build_trait_default_method_source,
    canonicalize_type_str, infer_struct_type_args_from_method, mangle_generic_name,
    unify_generic_type_args,
};
use crate::syntax::state::{ImplTargetContext, PodParser};
use std::collections::HashMap;

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn ensure_monomorphized(
        &mut self,
        tmpl_name: &str,
        type_args: &[String],
    ) -> Option<String> {
        if !self.active_generic_params.is_empty()
            && type_args
                .iter()
                .any(|t| self.active_generic_params.contains(t.trim()))
        {
            return None;
        }
        let tmpl = self.generic_templates.get(tmpl_name)?.clone();
        let canon_args: Vec<String> = type_args.iter().map(|s| canonicalize_type_str(s)).collect();
        let mangled = mangle_generic_name(tmpl_name, &canon_args);
        if self.monomorphized_types.contains(&mangled) {
            return Some(mangled);
        }
        self.monomorphized_types.insert(mangled.clone());
        self.monomorphized_origins
            .insert(mangled.clone(), (tmpl_name.to_string(), canon_args.clone()));
        let mono_src = if tmpl_name == "Box"
            && canon_args
                .first()
                .is_some_and(|a| a.trim_start().starts_with("dyn "))
        {
            format!("pub struct {} {{ pub ptr: *mut {}; }}", mangled, canon_args[0])
        } else {
            build_monomorphized_source(&tmpl, &canon_args, &mangled)
        };
        let hook = self.parse_mono_items;
        let mut sub = self.spawn_sub_parser(&mono_src);
        sub.mod_stack.clear();
        (hook)(&mut sub);
        self.absorb_sub_parser(sub);
        Some(mangled)
    }

    fn format_dyn_trait_src_local(&self, dyn_spec_idx: u32) -> String {
        let Some(spec) = self.table.cold.pools().dyn_traits.get(dyn_spec_idx as usize) else {
            return "i32".to_string();
        };
        let mut out = format!("dyn {}", self.table.symbols.resolve(spec.trait_name));
        if !spec.trait_args.is_empty() || !spec.assoc_bindings.is_empty() {
            out.push('<');
            let mut first = true;
            for &arg in &spec.trait_args {
                if !first {
                    out.push_str(", ");
                }
                first = false;
                out.push_str(&self.type_id_to_rust_src(arg));
            }
            for ab in &spec.assoc_bindings {
                if !first {
                    out.push_str(", ");
                }
                first = false;
                out.push_str(self.table.symbols.resolve(ab.name));
                out.push_str(" = ");
                out.push_str(&self.type_id_to_rust_src(ab.ty));
            }
            out.push('>');
        }
        for &ab in &spec.auto_bounds {
            out.push_str(" + ");
            out.push_str(self.table.symbols.resolve(ab));
        }
        if let Some(lt) = spec.lifetime_bound {
            out.push_str(" + ");
            out.push_str(self.table.symbols.resolve(lt));
        }
        out
    }

    pub(in crate::syntax) fn type_id_to_rust_src(&self, ty: TypeId) -> String {
        let stripped = ty.strip_ref();
        if stripped != ty {
            let pfx = match ty.borrow_kind() {
                Some(BorrowKind::Mutable) => "&mut ",
                _ => "&",
            };
            return format!("{}{}", pfx, self.type_id_to_rust_src(stripped));
        }
        if ty == TypeId::STRING {
            return "String".to_string();
        }
        if ty == TypeId::STR {
            return "&str".to_string();
        }
        if ty == TypeId::BYTES {
            return "&[u8]".to_string();
        }
        if ty == TypeId::BOOL {
            return "bool".to_string();
        }
        if ty == TypeId::UNIT {
            return "()".to_string();
        }
        if ty == TypeId::REF_I32 {
            return "&i32".to_string();
        }
        if ty == TypeId::MUT_REF_I32 {
            return "&mut i32".to_string();
        }
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(meta) = self.table.cold.tuple_meta(tidx) {
                let parts: Vec<String> = meta
                    .elem_types
                    .iter()
                    .map(|&e| self.type_id_to_rust_src(e))
                    .collect();
                if parts.len() == 1 {
                    return format!("({},)", parts[0]);
                }
                return format!("({})", parts.join(", "));
            }
        }
        if let Some(fidx) = ty.fn_ptr_idx() {
            if let Some(sig) = self.table.cold.fn_ptr_sig(fidx) {
                let params: Vec<String> = sig
                    .param_types
                    .iter()
                    .map(|&p| self.type_id_to_rust_src(p))
                    .collect();
                let pfx = if sig.is_unsafe { "unsafe fn" } else { "fn" };
                if sig.return_ty == TypeId::UNIT {
                    return format!("{}({})", pfx, params.join(", "));
                }
                return format!(
                    "{}({}) -> {}",
                    pfx,
                    params.join(", "),
                    self.type_id_to_rust_src(sig.return_ty)
                );
            }
        }
        if let Some(cidx) = ty.closure_idx() {
            if let Some(meta) = self.table.cold.closure_meta(cidx) {
                return self.table.symbols.resolve(meta.env_struct_name).to_string();
            }
        }
        if let Some(didx) = ty.dyn_trait_idx() {
            return self.format_dyn_trait_src_local(didx);
        }
        if let Some(inner) = ty.pin_inner_ty() {
            return format!("Pin<{}>", self.type_id_to_rust_src(inner));
        }
        if let Some(midx) = ty.future_sm_idx() {
            if let Some(meta) = self.table.cold.async_machine_meta(midx) {
                return self.table.symbols.resolve(meta.state_struct_name).to_string();
            }
        }
        if ty == TypeId::WAKER {
            return "Waker".to_string();
        }
        match ty.classify() {
            TypeKind::Primitive(lbl) => {
                if lbl == "?" || lbl == "Custom" || lbl == "T" {
                    "i32".to_string()
                } else {
                    lbl.to_string()
                }
            }
            TypeKind::Vec(elem) => format!("Vec<{}>", self.type_id_to_rust_src(elem)),
            TypeKind::Map(k, v) => format!(
                "HashMap<{}, {}>",
                self.type_id_to_rust_src(k),
                self.type_id_to_rust_src(v)
            ),
            TypeKind::ArrayI32(n) => format!("[i32; {}]", n),
            TypeKind::Array(elem, n) => format!("[{}; {}]", self.type_id_to_rust_src(elem), n),
            TypeKind::Struct(sidx) => {
                if let Some(sd) = self.table.structs.get(sidx) {
                    let sname = self.table.symbols.resolve(sd.name);
                    if let Some((base, args)) = self.monomorphized_origins.get(sname) {
                        return format!("{}<{}>", base, args.join(", "));
                    }
                    if sname.starts_with("__Tuple2_") && sd.fields.len() == 2 {
                        let fmt_elem = |fi: usize, fty: TypeId| {
                            let s = self.type_id_to_rust_src(fty);
                            if fty.is_explicit_ref()
                                || matches!(
                                    fty,
                                    TypeId::STR | TypeId::BYTES | TypeId::REF_I32 | TypeId::MUT_REF_I32
                                )
                            {
                                return s;
                            }
                            match self.table.struct_field_borrow(sidx, fi) {
                                Some(BorrowKind::Shared) => format!("&{}", s),
                                Some(BorrowKind::Mutable) => format!("&mut {}", s),
                                None => s,
                            }
                        };
                        return format!(
                            "({}, {})",
                            fmt_elem(0, sd.fields[0].ty),
                            fmt_elem(1, sd.fields[1].ty)
                        );
                    }
                    sname.to_string()
                } else {
                    "i32".to_string()
                }
            }
            TypeKind::Enum(eidx) => {
                if let Some(ed) = self.table.enums.get(eidx) {
                    let ename = self.table.symbols.resolve(ed.name);
                    if ename == "Option" {
                        return "Option<i32>".to_string();
                    }
                    if ename.starts_with("__Option_") {
                        let inner = ed
                            .variants
                            .iter()
                            .find(|v| self.table.symbols.resolve(v.name) == "Some")
                            .and_then(|v| v.payload_types.first().copied())
                            .unwrap_or(TypeId::I32);
                        return format!("Option<{}>", self.type_id_to_rust_src(inner));
                    }
                    if ename == "Result" {
                        return "Result<i32, i32>".to_string();
                    }
                    if ename.starts_with("__Result_") {
                        let ok = ed
                            .variants
                            .iter()
                            .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                            .and_then(|v| v.payload_types.first().copied())
                            .unwrap_or(TypeId::I32);
                        let err = ed
                            .variants
                            .iter()
                            .find(|v| self.table.symbols.resolve(v.name) == "Err")
                            .and_then(|v| v.payload_types.first().copied())
                            .unwrap_or(TypeId::I32);
                        return format!(
                            "Result<{}, {}>",
                            self.type_id_to_rust_src(ok),
                            self.type_id_to_rust_src(err)
                        );
                    }
                    if ename == "Poll" {
                        return "Poll<i32>".to_string();
                    }
                    if ename.starts_with("__Poll_") {
                        let inner = ed
                            .variants
                            .iter()
                            .find(|v| self.table.symbols.resolve(v.name) == "Ready")
                            .and_then(|v| v.payload_types.first().copied())
                            .unwrap_or(TypeId::I32);
                        return format!("Poll<{}>", self.type_id_to_rust_src(inner));
                    }
                    if let Some((base, args)) = self.monomorphized_origins.get(ename) {
                        return format!("{}<{}>", base, args.join(", "));
                    }
                    ename.to_string()
                } else {
                    "i32".to_string()
                }
            }
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|u| self.table.symbols.resolve(u.name).to_string())
                .unwrap_or_else(|| "i32".to_string()),
            TypeKind::RawPtr { inner, mutable } => format!(
                "{}{}",
                if mutable { "*mut " } else { "*const " },
                self.type_id_to_rust_src(inner)
            ),
        }
    }

    pub(in crate::syntax) fn infer_expr_type_src(&self, expr: ExprId) -> String {
        if expr == ExprId::NONE {
            return "i32".to_string();
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Borrow { kind, target }) => {
                let empty_ov = HashMap::new();
                let inner = self
                    .resolve_sym_type_with_overrides(target, &empty_ov)
                    .map(|t| self.type_id_to_rust_src(t))
                    .unwrap_or_else(|| "i32".to_string());
                return if kind == BorrowKind::Mutable {
                    format!("&mut {}", inner)
                } else {
                    format!("&{}", inner)
                };
            }
            Some(ExprView::BorrowField { kind, base, field }) => {
                let empty_ov = HashMap::new();
                let f_ty = self
                    .resolve_sym_type_with_overrides(base, &empty_ov)
                    .and_then(|t| match t.classify() {
                        TypeKind::Struct(sidx) => self.table.structs.get(sidx),
                        _ => None,
                    })
                    .and_then(|sd| sd.fields.iter().find(|f| f.name == field))
                    .map(|f| self.type_id_to_rust_src(f.ty))
                    .unwrap_or_else(|| "i32".to_string());
                return if kind == BorrowKind::Mutable {
                    format!("&mut {}", f_ty)
                } else {
                    format!("&{}", f_ty)
                };
            }
            Some(ExprView::Closure { closure_idx, .. }) => {
                if let Some(meta) = self.table.cold.closure_meta(closure_idx) {
                    return self.table.symbols.resolve(meta.env_struct_name).to_string();
                }
            }
            Some(ExprView::TupleLit {
                list_start,
                list_len,
            }) => {
                if let Some(&tty) = self.tuple_lit_types.get(&expr) {
                    return self.type_id_to_rust_src(tty);
                }
                let elems = self.table.pod.expr_list(list_start, list_len).to_vec();
                let parts: Vec<String> = elems.iter().map(|&e| self.infer_expr_type_src(e)).collect();
                if parts.len() == 1 {
                    return format!("({},)", parts[0]);
                }
                return format!("({})", parts.join(", "));
            }
            Some(ExprView::Call { callee, .. })
                if matches!(
                    self.table.symbols.resolve(callee),
                    "HashMap::get" | "HashMap::remove" | "HashMap::insert" | "Vec::pop"
                ) =>
            {
                if let Some((vty, _)) = self.infer_pattern_payload_info(expr) {
                    return format!("Option<{}>", self.type_id_to_rust_src(vty));
                }
            }
            _ => {}
        }
        if let Some(ty) = self.resolve_expr_type(expr) {
            if ty != TypeId::UNKNOWN && ty != TypeId::GENERIC_T {
                return self.type_id_to_rust_src(ty);
            }
        }
        "i32".to_string()
    }

    /// Monomorphizes a generic function template, substituting concrete closure/fn types for `impl Fn*` params.
    pub(in crate::syntax) fn ensure_fn_monomorphized(
        &mut self,
        tmpl_key: &str,
        type_args: &[String],
        impl_fn_param_reps: &[(usize, String)],
    ) -> Option<String> {
        let tmpl = self.generic_fn_templates.get(tmpl_key)?.clone();
        let canon_args: Vec<String> = type_args.iter().map(|s| canonicalize_type_str(s)).collect();
        let mut mangle_args = canon_args.clone();
        for (_, rep) in impl_fn_param_reps {
            mangle_args.push(canonicalize_type_str(rep));
        }
        let mangled_short = mangle_generic_name(&format!("{}__mono", tmpl.name), &mangle_args);
        let mangled_full = if let Some((_, _, ref sname)) = tmpl.impl_struct {
            format!("{}::{}", sname, mangled_short)
        } else if let Some(ref mp) = tmpl.mod_prefix {
            format!("{}::{}", mp, mangled_short)
        } else {
            mangled_short.clone()
        };
        if self.monomorphized_fns.contains(&mangled_full) {
            return Some(mangled_full);
        }
        self.monomorphized_fns.insert(mangled_full.clone());

        let mono_src = build_monomorphized_fn_source(
            &tmpl,
            &canon_args,
            impl_fn_param_reps,
            &mangled_short,
        );
        let hook = self.parse_mono_items;
        let mut sub = self.spawn_sub_parser(&mono_src);
        sub.mod_stack = tmpl
            .mod_prefix
            .as_ref()
            .map(|m| m.split("::").map(|s| s.to_string()).collect())
            .unwrap_or_default();
        if let Some(ref mp) = tmpl.mod_prefix {
            let pfx = format!("{}::", mp);
            for f in &sub.table.functions {
                let full = sub.table.symbols.resolve(f.name).to_string();
                if let Some(short) = full.strip_prefix(&pfx) {
                    sub.mod_local_fns.entry(short.to_string()).or_insert(full);
                }
            }
            for (k, _) in &self.generic_fn_templates {
                if let Some(short) = k.strip_prefix(&pfx) {
                    sub.mod_local_fns
                        .entry(short.to_string())
                        .or_insert_with(|| k.clone());
                }
            }
            for (idx, sd) in sub.table.structs.iter().enumerate() {
                let full = sub.table.symbols.resolve(sd.name);
                if let Some(short) = full.strip_prefix(&pfx) {
                    sub.mod_local_structs.entry(short.to_string()).or_insert(idx);
                }
            }
            for (idx, ed) in sub.table.enums.iter().enumerate() {
                let full = sub.table.symbols.resolve(ed.name);
                if let Some(short) = full.strip_prefix(&pfx) {
                    sub.mod_local_enums.entry(short.to_string()).or_insert(idx);
                }
            }
        }
        sub.current_impl = tmpl.impl_struct.as_ref().map(|(sidx, target_ty, sname)| {
            let resolved_ty = if *target_ty != TypeId::UNKNOWN {
                *target_ty
            } else if let Some(idx) = sidx {
                TypeId::struct_type(*idx as u32)
            } else if let Some(eidx) = sub
                .table
                .enums
                .iter()
                .position(|e| sub.table.symbols.resolve(e.name) == sname)
            {
                TypeId::enum_type(eidx as u32)
            } else {
                TypeId::UNKNOWN
            };
            ImplTargetContext {
                struct_idx: *sidx,
                target_ty: resolved_ty,
                target_name: sname.clone(),
                trait_name: None,
                trait_args: Vec::new(),
                assoc_type_srcs: HashMap::new(),
                assoc_type_params: HashMap::new(),
            }
        });

        (hook)(&mut sub);
        self.absorb_sub_parser(sub);
        Some(mangled_full)
    }

    pub(in crate::syntax) fn try_monomorphize_fn_call(
        &mut self,
        fn_key: &str,
        explicit_targs: &[String],
        args: &[ExprId],
    ) -> Option<String> {
        if !self.active_generic_params.is_empty() {
            return None;
        }
        let resolved_key = if self.generic_fn_templates.contains_key(fn_key) {
            fn_key.to_string()
        } else if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(fn_key);
            if self.generic_fn_templates.contains_key(&qual) {
                qual
            } else {
                return None;
            }
        } else if let Some(al) = self.use_aliases.get(fn_key) {
            if self.generic_fn_templates.contains_key(al) {
                al.clone()
            } else {
                return None;
            }
        } else {
            return None;
        };
        let tmpl = self.generic_fn_templates.get(&resolved_key)?.clone();
        let arg_srcs: Vec<String> = args.iter().map(|&a| self.infer_expr_type_src(a)).collect();
        let mut unify_arg_srcs = arg_srcs.clone();
        let mut impl_fn_param_reps: Vec<(usize, String)> = Vec::new();
        for (p_idx, (pat_toks, &arg_e)) in tmpl.param_type_tokens.iter().zip(args.iter()).enumerate() {
            let has_impl = pat_toks.iter().any(|(_, t)| t == "impl");
            let has_impl_fn = has_impl
                && pat_toks.iter().any(|(_, t)| matches!(t.as_str(), "Fn" | "FnMut" | "FnOnce"));
            let has_impl_iter = has_impl
                && pat_toks
                    .iter()
                    .any(|(_, t)| matches!(t.as_str(), "IntoIterator" | "Into"));
            if has_impl_fn || has_impl_iter {
                impl_fn_param_reps.push((p_idx, arg_srcs[p_idx].clone()));
                if has_impl_fn {
                    let ret_ty = match self.table.pod.expr_node(arg_e).map(|(v, _)| v) {
                        Some(ExprView::Closure { closure_idx, .. }) => self
                            .table
                            .cold
                            .closure_meta(closure_idx)
                            .map(|m| m.return_ty),
                        _ => self
                            .resolve_expr_type(arg_e)
                            .and_then(|t| t.fn_ptr_idx())
                            .and_then(|fi| self.table.cold.fn_ptr_sig(fi))
                            .map(|s| s.return_ty),
                    };
                    if let Some(rt) = ret_ty.filter(|&t| t != TypeId::UNKNOWN && t != TypeId::UNIT) {
                        unify_arg_srcs[p_idx] = format!("__impl_ret:{}", self.type_id_to_rust_src(rt));
                    }
                }
            }
        }
        let canon_explicit: Vec<String> = explicit_targs
            .iter()
            .map(|t| canonicalize_type_str(t))
            .collect();
        let type_args = unify_generic_type_args(&tmpl, &canon_explicit, &unify_arg_srcs);
        self.ensure_fn_monomorphized(&resolved_key, &type_args, &impl_fn_param_reps)
    }

    pub(in crate::syntax) fn unify_array_lit_enum_elems(&mut self, items: &mut [ExprId]) {
        if items.len() < 2 {
            return;
        }
        let mut family: Option<&'static str> = None;
        let mut opt_ty: Option<TypeId> = None;
        let mut res_ok: Option<TypeId> = None;
        let mut res_err: Option<TypeId> = None;
        let mut has_enum_init = false;

        for &eid in items.iter() {
            let Some((view, _)) = self.table.pod.expr_node(eid) else {
                continue;
            };
            if let ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } = view
            {
                has_enum_init = true;
                let ename = self.table.symbols.resolve(enum_name).to_string();
                let vname = self.table.symbols.resolve(variant).to_string();
                let f = if ename == "Option" || ename.starts_with("__Option_") {
                    "Option"
                } else if ename == "Result" || ename.starts_with("__Result_") {
                    "Result"
                } else {
                    return;
                };
                if let Some(prev_f) = family {
                    if prev_f != f {
                        return;
                    }
                } else {
                    family = Some(f);
                }
                if payload_len == 1 {
                    let arg0 = self.table.pod.expr_list(list_start, 1)[0];
                    let pty = self
                        .resolve_elem_expr_type_preserving_borrow(arg0)
                        .filter(|&t| t != TypeId::UNKNOWN)
                        .unwrap_or(TypeId::I32);
                    if f == "Option" && vname == "Some" {
                        if let Some(prev) = opt_ty {
                            if prev != pty {
                                return;
                            }
                        } else {
                            opt_ty = Some(pty);
                        }
                    } else if f == "Result" && vname == "Ok" {
                        if let Some(prev) = res_ok {
                            if prev != pty {
                                return;
                            }
                        } else {
                            res_ok = Some(pty);
                        }
                    } else if f == "Result" && vname == "Err" {
                        if let Some(prev) = res_err {
                            if prev != pty {
                                return;
                            }
                        } else {
                            res_err = Some(pty);
                        }
                    }
                }
            } else if let Some(ty) = self.resolve_expr_type(eid) {
                if let TypeKind::Enum(eidx) = ty.classify() {
                    if let Some(edef) = self.table.enums.get(eidx) {
                        let ename = self.table.symbols.resolve(edef.name);
                        let f = if ename == "Option" || ename.starts_with("__Option_") {
                            "Option"
                        } else if ename == "Result" || ename.starts_with("__Result_") {
                            "Result"
                        } else {
                            return;
                        };
                        if let Some(prev_f) = family {
                            if prev_f != f {
                                return;
                            }
                        } else {
                            family = Some(f);
                        }
                        if f == "Option" && ename.starts_with("__Option_") {
                            if let Some(pty) = edef
                                .variants
                                .iter()
                                .find(|v| self.table.symbols.resolve(v.name) == "Some")
                                .and_then(|v| v.payload_types.first().copied())
                            {
                                if let Some(prev) = opt_ty {
                                    if prev != pty {
                                        return;
                                    }
                                } else {
                                    opt_ty = Some(pty);
                                }
                            }
                        } else if f == "Result" && ename.starts_with("__Result_") {
                            if let Some(ok_t) = edef
                                .variants
                                .iter()
                                .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                                .and_then(|v| v.payload_types.first().copied())
                            {
                                if ok_t != TypeId::I32 {
                                    if let Some(prev) = res_ok {
                                        if prev != ok_t {
                                            return;
                                        }
                                    } else {
                                        res_ok = Some(ok_t);
                                    }
                                }
                            }
                            if let Some(err_t) = edef
                                .variants
                                .iter()
                                .find(|v| self.table.symbols.resolve(v.name) == "Err")
                                .and_then(|v| v.payload_types.first().copied())
                            {
                                if err_t != TypeId::I32 {
                                    if let Some(prev) = res_err {
                                        if prev != err_t {
                                            return;
                                        }
                                    } else {
                                        res_err = Some(err_t);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !has_enum_init {
            return;
        }
        let target_sym = match family {
            Some("Option") => {
                let inner = opt_ty.unwrap_or(TypeId::I32);
                if inner == TypeId::I32 {
                    return;
                }
                let idx = self.ensure_option_enum(inner);
                self.table.enums[idx].name
            }
            Some("Result") => {
                let ok = res_ok.unwrap_or(TypeId::I32);
                let err = res_err.unwrap_or(TypeId::I32);
                if ok == TypeId::I32 && err == TypeId::I32 {
                    return;
                }
                let idx = self.ensure_result_enum(ok, err);
                self.table.enums[idx].name
            }
            _ => return,
        };

        for eid in items.iter_mut() {
            if let Some((
                ExprView::EnumInit {
                    enum_name,
                    variant,
                    list_start,
                    payload_len,
                },
                sp,
            )) = self.table.pod.expr_node(*eid)
            {
                if enum_name != target_sym {
                    *eid = self.table.pod.push_expr(
                        ExprView::EnumInit {
                            enum_name: target_sym,
                            variant,
                            list_start,
                            payload_len,
                        },
                        sp,
                    );
                }
            }
        }
    }

    pub(in crate::syntax) fn has_method_or_template(&self, prefix: &str, method: &str) -> bool {
        let full = format!("{}::{}", prefix, method);
        self.table
            .functions
            .iter()
            .any(|f| self.table.symbols.resolve(f.name) == full)
            || self.generic_fn_templates.contains_key(&full)
            || self
                .table
                .cold
                .pools()
                .ext
                .view()
                .extern_fns
                .iter()
                .any(|ef| self.table.symbols.resolve(ef.local_name) == full)
    }

    /// Monomorphizes an omitted trait default method into `target_prefix::method_name`
    /// on first call, giving explicit `impl` overrides strict priority.
    pub(in crate::syntax) fn ensure_trait_default_method_monomorphized(
        &mut self,
        target_prefix: &str,
        method_name: &str,
    ) -> Option<String> {
        let full_name = format!("{}::{}", target_prefix, method_name);
        if self.has_method_or_template(target_prefix, method_name)
            || self.monomorphized_trait_methods.contains(&full_name)
        {
            return Some(full_name);
        }

        let chosen = self
            .trait_impl_candidates
            .iter()
            .find_map(|cand| {
                if (cand.target_prefix != target_prefix && cand.target_src != target_prefix)
                    || cand.overridden_methods.contains(method_name)
                {
                    return None;
                }
                let tr_entry = self.trait_templates.get(&cand.trait_name).or_else(|| {
                    cand.trait_name
                        .rsplit_once("::")
                        .and_then(|(_, short)| self.trait_templates.get(short))
                })?;
                let tmpl = tr_entry.default_methods.get(method_name)?.clone();
                Some((
                    cand.clone(),
                    tmpl,
                    tr_entry.assoc_default_srcs.clone(),
                ))
            })?;

        let (cand, tmpl, assoc_defaults) = chosen;
        let synth_name = format!("{}::{}", cand.target_prefix, method_name);
        self.monomorphized_trait_methods.insert(full_name);
        self.monomorphized_trait_methods.insert(synth_name.clone());

        let mono_src = build_trait_default_method_source(&tmpl, &cand, &assoc_defaults);
        let hook = self.parse_mono_items;
        let mut sub = self.spawn_sub_parser(&mono_src);
        (hook)(&mut sub);
        self.absorb_sub_parser(sub);
        Some(synth_name)
    }

    fn custom_type_prefix_for_expr(&self, expr: ExprId) -> Option<String> {
        let ty = self.resolve_expr_type(expr)?.strip_ref();
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|sd| self.table.symbols.resolve(sd.name).to_string()),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|ed| self.table.symbols.resolve(ed.name).to_string()),
            TypeKind::Union(uidx) => self
                .table
                .cold
                .union_def(uidx)
                .map(|ud| self.table.symbols.resolve(ud.name).to_string()),
            _ => None,
        }
    }

    fn matches_lang_trait(&self, target_prefix: &str, lang: LangItem, fallback_trait: &str) -> bool {
        let lang_name = self
            .table
            .cold
            .lang_item(lang)
            .map(|sym| self.table.symbols.resolve(sym).to_string());
        self.trait_impl_candidates.iter().any(|cand| {
            (cand.target_prefix == target_prefix || cand.target_src == target_prefix)
                && (lang_name.as_deref() == Some(cand.trait_name.as_str())
                    || cand.trait_name == fallback_trait
                    || cand
                        .trait_name
                        .rsplit_once("::")
                        .is_some_and(|(_, s)| s == fallback_trait))
        })
    }

    fn prepare_op_call_arg(&mut self, arg: ExprId, fn_idx: usize, param_idx: usize) -> ExprId {
        let wants_borrow = self
            .table
            .fn_param_borrows
            .get(fn_idx)
            .and_then(|bs| bs.get(param_idx))
            .copied()
            .flatten();
        if let Some(bk) = wants_borrow {
            if let Some((ExprView::Var(sym), sp)) = self.table.pod.expr_node(arg) {
                if !self.ref_params.contains(&sym)
                    && !self.resolve_expr_type(arg).is_some_and(|t| t.is_explicit_ref())
                {
                    return self
                        .table
                        .pod
                        .push_expr(ExprView::Borrow { kind: bk, target: sym }, sp);
                }
            }
        }
        arg
    }

    /// Routes binary operators (`+ - * / % == != < <= > >=`) on custom aggregate types
    /// implementing `#[lang]` traits (`Add`, `Sub`, `Mul`, `Div`, `Rem`, `PartialEq`, `PartialOrd`).
    pub(in crate::syntax) fn try_lower_lang_binop(
        &mut self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let target_prefix = self.custom_type_prefix_for_expr(lhs)?;
        let (lang, fallback_trait, method, allow_ne_fallback) = match op {
            BinaryOp::Add => (LangItem::Add, "Add", "add", false),
            BinaryOp::Sub => (LangItem::Sub, "Sub", "sub", false),
            BinaryOp::Mul => (LangItem::Mul, "Mul", "mul", false),
            BinaryOp::Div | BinaryOp::UDiv => (LangItem::Div, "Div", "div", false),
            BinaryOp::Rem | BinaryOp::URem => (LangItem::Rem, "Rem", "rem", false),
            BinaryOp::Eq => (LangItem::Eq, "PartialEq", "eq", false),
            BinaryOp::Ne => (LangItem::Eq, "PartialEq", "ne", true),
            BinaryOp::Lt | BinaryOp::ULt => (LangItem::PartialOrd, "PartialOrd", "lt", false),
            BinaryOp::Le | BinaryOp::ULe => (LangItem::PartialOrd, "PartialOrd", "le", false),
            BinaryOp::Gt | BinaryOp::UGt => (LangItem::PartialOrd, "PartialOrd", "gt", false),
            BinaryOp::Ge | BinaryOp::UGe => (LangItem::PartialOrd, "PartialOrd", "ge", false),
            _ => return None,
        };

        let trait_matched = self.matches_lang_trait(&target_prefix, lang, fallback_trait);
        if trait_matched {
            let _ = self.ensure_trait_default_method_monomorphized(&target_prefix, method);
        }
        let full_method = format!("{}::{}", target_prefix, method);
        if let Some(fn_idx) = self
            .table
            .functions
            .iter()
            .position(|f| self.table.symbols.resolve(f.name) == full_method)
        {
            let lhs_arg = self.prepare_op_call_arg(lhs, fn_idx, 0);
            let rhs_arg = self.prepare_op_call_arg(rhs, fn_idx, 1);
            return Some(self.push_recv_call(&full_method, lhs_arg, &[rhs_arg], sp));
        }

        if allow_ne_fallback {
            if trait_matched {
                let _ = self.ensure_trait_default_method_monomorphized(&target_prefix, "eq");
            }
            let eq_method = format!("{}::eq", target_prefix);
            if let Some(fn_idx) = self
                .table
                .functions
                .iter()
                .position(|f| self.table.symbols.resolve(f.name) == eq_method)
            {
                let lhs_arg = self.prepare_op_call_arg(lhs, fn_idx, 0);
                let rhs_arg = self.prepare_op_call_arg(rhs, fn_idx, 1);
                let eq_call = self.push_recv_call(&eq_method, lhs_arg, &[rhs_arg], sp);
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                return Some(self.table.pod.push_expr(
                    ExprView::Binary {
                        op: BinaryOp::Eq,
                        lhs: eq_call,
                        rhs: zero,
                    },
                    sp,
                ));
            }
        }
        None
    }

    /// Lowers scalar `.eq(&b)` method sugar into `BinaryOp::Eq` when the receiver
    /// is not a custom aggregate type with an explicit/trait `eq` method.
    pub(in crate::syntax) fn try_lower_scalar_eq_method(
        &mut self,
        expr: ExprId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if mname != "eq" || args.len() != 1 {
            return None;
        }
        let rty = self.resolve_expr_type(expr)?.strip_ref();
        let is_custom = matches!(
            rty.classify(),
            TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Union(_)
        );
        if is_custom || self.has_method_or_template(&self.type_id_to_rust_src(rty), "eq") {
            return None;
        }
        let rhs_raw = args[0];
        let rhs_val = match self.table.pod.expr_node(rhs_raw).map(|(v, _)| v) {
            Some(ExprView::Borrow { target, .. }) => {
                self.table.pod.push_expr(ExprView::Var(target), sp)
            }
            _ if self
                .resolve_expr_type(rhs_raw)
                .is_some_and(|t| t.is_explicit_ref()) =>
            {
                self.table.pod.push_expr(ExprView::Deref(rhs_raw), sp)
            }
            _ => rhs_raw,
        };
        let eq_op = self.resolve_unsigned_binop(BinaryOp::Eq, expr, rhs_val);
        Some(self.table.pod.push_expr(
            ExprView::Binary {
                op: eq_op,
                lhs: expr,
                rhs: rhs_val,
            },
            sp,
        ))
    }

    /// Resolves qualified generic `std` type method calls such as `std::boxed::Box::<i32>::new`
    /// or `std::io::BufWriter::new(file)` into monomorphized callees.
    pub(in crate::syntax) fn resolve_qualified_std_generic_call(
        &mut self,
        joined: &str,
        explicit_targs: &[String],
        args: &[ExprId],
    ) -> Option<String> {
        if !joined.contains("::") {
            return None;
        }
        let (prefix, method) = joined.rsplit_once("::")?;
        let tmpl = resolve_std_generic_template_name(prefix, &self.generic_templates)?.to_string();
        if !explicit_targs.is_empty() {
            let mangled = self.ensure_monomorphized(&tmpl, explicit_targs)?;
            return Some(format!("{}::{}", mangled, method));
        }
        if let Some(ref exp) = self.expected_struct_name {
            let pfx = format!("{}__", tmpl);
            let is_box_dyn = tmpl == "Box" && exp.starts_with("Box__dyn_");
            if !is_box_dyn && exp.starts_with(&pfx) {
                return Some(format!("{}::{}", exp, method));
            }
        }
        if !args.is_empty() {
            let tmpl_def = self.generic_templates.get(&tmpl)?.clone();
            let arg_srcs: Vec<String> = args.iter().map(|&a| self.infer_expr_type_src(a)).collect();
            if let Some(inferred_targs) = infer_struct_type_args_from_method(&tmpl_def, method, &arg_srcs) {
                let mangled = self.ensure_monomorphized(&tmpl, &inferred_targs)?;
                return Some(format!("{}::{}", mangled, method));
            }
        }
        None
    }

    pub(in crate::syntax) fn ensure_thread_spawn_join_handle(&mut self, arg0: ExprId) {
        let ret_ty = self.resolve_thread_spawn_ret_ty(arg0);
        let ret_src = self.type_id_to_rust_src(ret_ty);
        let tmpl = resolve_std_generic_template_name("std::thread::JoinHandle", &self.generic_templates)
            .map(|s| s.to_string());
        if let Some(tname) = tmpl {
            let _ = self.ensure_monomorphized(&tname, &[ret_src]);
        }
    }
}

pub(super) fn resolve_std_generic_template_name<'a>(
    raw_name: &'a str,
    generic_templates: &HashMap<String, crate::syntax::state::GenericTemplate>,
) -> Option<&'a str> {
    if generic_templates.contains_key(raw_name) {
        return Some(raw_name);
    }
    if let Some((_, short)) = raw_name.rsplit_once("::") {
        if generic_templates.contains_key(short) {
            return Some(short);
        }
    }
    None
}
