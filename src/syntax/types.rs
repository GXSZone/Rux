//! Rust type signature parsing, pattern decomposition, and on-demand generic monomorphization.
//!
//! Boundary invariant: depends strictly one-way on `state`, `generics`, `sugar`, and `lexer`.

use crate::core::pod_ast::{ExprView, StructDef, StructFieldDef};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::{
    build_monomorphized_fn_source, build_monomorphized_source, canonicalize_type_str,
    mangle_generic_name, unify_generic_type_args,
};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{ensure_builtin_enum, resolve_prelude_variant};
use std::collections::HashMap;

pub(super) fn primitive_type_by_name(name: &str) -> Option<TypeId> {
    match name {
        "u8" => Some(TypeId::U8),
        "u16" => Some(TypeId::U16),
        "u32" => Some(TypeId::U32),
        "u64" => Some(TypeId::U64),
        "usize" => Some(TypeId::USIZE),
        "isize" => Some(TypeId::ISIZE),
        "i8" => Some(TypeId::I8),
        "i16" => Some(TypeId::I16),
        "i32" | "char" => Some(TypeId::I32),
        "i64" => Some(TypeId::I64),
        "f32" => Some(TypeId::F32),
        "f64" => Some(TypeId::F64),
        "bool" => Some(TypeId::BOOL),
        "str" => Some(TypeId::STR),
        "String" => Some(TypeId::STRING),
        "AtomicBool" => Some(TypeId::ATOMIC_BOOL),
        "AtomicI32" => Some(TypeId::ATOMIC_I32),
        "AtomicU32" => Some(TypeId::ATOMIC_U32),
        "AtomicI64" => Some(TypeId::ATOMIC_I64),
        "AtomicU64" => Some(TypeId::ATOMIC_U64),
        "AtomicIsize" => Some(TypeId::ATOMIC_ISIZE),
        "AtomicUsize" => Some(TypeId::ATOMIC_USIZE),
        "Ordering" => Some(TypeId::ORDERING),
        "!" => Some(TypeId::NEVER),
        _ => None,
    }
}

impl<'a> PodParser<'a> {
    fn effective_tuple_field_borrow(ty: TypeId, bor: Option<BorrowKind>) -> Option<BorrowKind> {
        bor.or_else(|| ty.borrow_kind())
    }

    fn format_tuple_elem_mangle(&self, ty: TypeId, bor: Option<BorrowKind>) -> String {
        let base = self.format_type_mangle(ty);
        if matches!(ty, TypeId::STR | TypeId::BYTES) && bor == Some(BorrowKind::Shared) {
            return base;
        }
        match bor {
            Some(BorrowKind::Shared) => format!("Ref_{}", base),
            Some(BorrowKind::Mutable) => format!("MutRef_{}", base),
            _ => base,
        }
    }

    pub(super) fn ensure_tuple2_struct_with_borrows(
        &mut self,
        ty_a: TypeId,
        bor_a: Option<BorrowKind>,
        ty_b: TypeId,
        bor_b: Option<BorrowKind>,
    ) -> usize {
        let eff_bor_a = Self::effective_tuple_field_borrow(ty_a, bor_a);
        let eff_bor_b = Self::effective_tuple_field_borrow(ty_b, bor_b);
        let field_ty_a = if bor_a.is_none() && eff_bor_a.is_some() && ty_a.is_explicit_ref() {
            ty_a.strip_one_ref()
        } else {
            ty_a
        };
        let field_ty_b = if bor_b.is_none() && eff_bor_b.is_some() && ty_b.is_explicit_ref() {
            ty_b.strip_one_ref()
        } else {
            ty_b
        };
        let name_str = format!(
            "__Tuple2_{}_{}",
            self.format_tuple_elem_mangle(field_ty_a, eff_bor_a),
            self.format_tuple_elem_mangle(field_ty_b, eff_bor_b)
        );
        if let Some((idx, _)) = self.lookup_struct_by_name(&name_str) {
            return idx;
        }
        let name = self.table.symbols.intern(&name_str);
        let f0 = self.table.symbols.intern("_0");
        let f1 = self.table.symbols.intern("_1");
        let slots_a = if eff_bor_a == Some(BorrowKind::Mutable) {
            2
        } else {
            self.type_slots(field_ty_a)
        };
        let slots_b = if eff_bor_b == Some(BorrowKind::Mutable) {
            2
        } else {
            self.type_slots(field_ty_b)
        };
        let total_slots = (slots_a + slots_b).max(1);
        let is_copy = self.is_copy_type_syntax(field_ty_a)
            && eff_bor_a != Some(BorrowKind::Mutable)
            && self.is_copy_type_syntax(field_ty_b)
            && eff_bor_b != Some(BorrowKind::Mutable);
        let zsp = Span::new(0, 0);
        let sidx = self.table.structs.len();
        self.table.structs.push(StructDef {
            name,
            name_span: zsp,
            fields: vec![
                StructFieldDef {
                    name: f0,
                    ty: field_ty_a,
                    offset_bytes: 0,
                    slot_index: 0,
                    span: zsp,
                },
                StructFieldDef {
                    name: f1,
                    ty: field_ty_b,
                    offset_bytes: slots_a * 4,
                    slot_index: slots_a,
                    span: zsp,
                },
            ],
            size_bytes: total_slots * 4,
            align_bytes: 4,
            total_slots,
            is_copy,
            span: zsp,
        });
        if eff_bor_a.is_some() || eff_bor_b.is_some() {
            self.table
                .set_struct_field_borrows(sidx, vec![eff_bor_a, eff_bor_b]);
        }
        sidx
    }

    pub(super) fn skip_angle_args(&mut self) {
        if self.peek().kind == TokenKind::Lt {
            self.advance();
            let mut depth = 1usize;
            while !self.is_eof() && depth > 0 {
                match self.advance().kind {
                    TokenKind::Lt => depth += 1,
                    TokenKind::Gt => depth -= 1,
                    TokenKind::Shr => depth = depth.saturating_sub(2),
                    _ => {}
                }
            }
        }
    }

    fn consume_gt_token(&mut self) {
        if self.pending_close_gt {
            self.pending_close_gt = false;
            return;
        }
        if self.peek().kind == TokenKind::Shr {
            self.advance();
            self.pending_close_gt = true;
            return;
        }
        if self.peek().kind == TokenKind::Gt {
            self.advance();
            return;
        }
        while !self.is_eof() && !matches!(self.peek().kind, TokenKind::Gt | TokenKind::Shr) {
            self.advance();
        }
        if self.peek().kind == TokenKind::Shr {
            self.advance();
            self.pending_close_gt = true;
        } else if self.peek().kind == TokenKind::Gt {
            self.advance();
        }
    }

    pub(super) fn parse_angle_type_args(&mut self) -> Vec<String> {
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return args;
        }
        self.advance(); // `<`
        let mut cur = String::new();
        let mut depth = 1usize;
        let mut paren_depth = 0usize;
        let mut brack_depth = 0usize;
        while !self.is_eof() && depth > 0 {
            let tok = self.peek();
            match tok.kind {
                TokenKind::LParen => {
                    self.advance();
                    paren_depth += 1;
                    cur.push('(');
                }
                TokenKind::RParen => {
                    self.advance();
                    paren_depth = paren_depth.saturating_sub(1);
                    cur.push(')');
                }
                TokenKind::LBracket => {
                    self.advance();
                    brack_depth += 1;
                    cur.push('[');
                }
                TokenKind::RBracket => {
                    self.advance();
                    brack_depth = brack_depth.saturating_sub(1);
                    cur.push(']');
                }
                TokenKind::Lt => {
                    self.advance();
                    depth += 1;
                    cur.push('<');
                }
                TokenKind::Gt => {
                    self.advance();
                    depth -= 1;
                    if depth == 0 {
                        let t = cur.trim().to_string();
                        if !t.is_empty() {
                            args.push(t);
                        }
                        break;
                    }
                    cur.push('>');
                }
                TokenKind::Shr => {
                    self.advance();
                    if depth == 1 {
                        let t = cur.trim().to_string();
                        if !t.is_empty() {
                            args.push(t);
                        }
                        self.pending_close_gt = true;
                        break;
                    }
                    depth -= 2;
                    cur.push_str(">>");
                    if depth == 0 {
                        let t = cur.trim().to_string();
                        if !t.is_empty() {
                            args.push(t);
                        }
                        break;
                    }
                }
                TokenKind::Comma if depth == 1 && paren_depth == 0 && brack_depth == 0 => {
                    self.advance();
                    let t = cur.trim().to_string();
                    if !t.is_empty() {
                        args.push(t);
                    }
                    cur.clear();
                }
                TokenKind::Amp => {
                    self.advance();
                    cur.push('&');
                    self.skip_optional_lifetime();
                }
                _ => {
                    let (_, tok_idx) = self.advance_idx();
                    if !cur.is_empty()
                        && (matches!(
                            tok.kind,
                            TokenKind::Ident | TokenKind::KwConst | TokenKind::KwMut | TokenKind::Star
                        ) && !(cur.ends_with('*')
                            && matches!(tok.kind, TokenKind::KwConst | TokenKind::KwMut)))
                    {
                        cur.push(' ');
                    }
                    cur.push_str(self.lex_at(tok_idx));
                }
            }
        }
        args
    }

    pub(super) fn ensure_monomorphized(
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
        let mono_src = build_monomorphized_source(&tmpl, &canon_args, &mangled);
        let tokens = SwarLexer::tokenize(&mono_src);
        let hook = self.parse_mono_items;
        let stmt_hook = self.parse_stmt_block;
        let expr_hook = self.parse_expr_hook;
        let mut sub = PodParser::new(&mono_src, tokens, hook, stmt_hook, expr_hook);
        sub.table = std::mem::take(&mut self.table);
        sub.const_values = self.const_values.clone();
        sub.const_int64_values = self.const_int64_values.clone();
        sub.std_fn_aliases = self.std_fn_aliases.clone();
        sub.use_aliases = self.use_aliases.clone();
        sub.inline_mods = self.inline_mods.clone();
        sub.mod_stack = self.mod_stack.clone();
        sub.mod_local_fns = self.mod_local_fns.clone();
        sub.mod_local_structs = self.mod_local_structs.clone();
        sub.mod_local_enums = self.mod_local_enums.clone();
        sub.mod_local_unions = self.mod_local_unions.clone();
        sub.generic_templates = self.generic_templates.clone();
        sub.generic_fn_templates = self.generic_fn_templates.clone();
        sub.monomorphized_types = self.monomorphized_types.clone();
        sub.monomorphized_fns = self.monomorphized_fns.clone();
        sub.monomorphized_origins = self.monomorphized_origins.clone();

        (hook)(&mut sub);

        self.table = sub.table;
        self.generic_templates = sub.generic_templates;
        self.generic_fn_templates = sub.generic_fn_templates;
        self.monomorphized_types = sub.monomorphized_types;
        self.monomorphized_fns = sub.monomorphized_fns;
        self.monomorphized_origins = sub.monomorphized_origins;
        self.errors.extend(sub.errors);
        Some(mangled)
    }

    pub(super) fn type_id_to_rust_src(&self, ty: TypeId) -> String {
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

    pub(super) fn infer_expr_type_src(&self, expr: ExprId) -> String {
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

    pub(super) fn ensure_fn_monomorphized(
        &mut self,
        tmpl_key: &str,
        type_args: &[String],
    ) -> Option<String> {
        let tmpl = self.generic_fn_templates.get(tmpl_key)?.clone();
        let canon_args: Vec<String> = type_args.iter().map(|s| canonicalize_type_str(s)).collect();
        let mangled_short = mangle_generic_name(&format!("{}__mono", tmpl.name), &canon_args);
        let mangled_full = if let Some((_, ref sname)) = tmpl.impl_struct {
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

        let mono_src = build_monomorphized_fn_source(&tmpl, &canon_args, &mangled_short);
        let tokens = SwarLexer::tokenize(&mono_src);
        let hook = self.parse_mono_items;
        let stmt_hook = self.parse_stmt_block;
        let expr_hook = self.parse_expr_hook;
        let mut sub = PodParser::new(&mono_src, tokens, hook, stmt_hook, expr_hook);
        sub.table = std::mem::take(&mut self.table);
        sub.const_values = self.const_values.clone();
        sub.const_int64_values = self.const_int64_values.clone();
        sub.std_fn_aliases = self.std_fn_aliases.clone();
        sub.use_aliases = self.use_aliases.clone();
        sub.inline_mods = self.inline_mods.clone();
        sub.mod_stack = tmpl
            .mod_prefix
            .as_ref()
            .map(|m| m.split("::").map(|s| s.to_string()).collect())
            .unwrap_or_default();
        sub.mod_local_fns = self.mod_local_fns.clone();
        sub.mod_local_structs = self.mod_local_structs.clone();
        sub.mod_local_enums = self.mod_local_enums.clone();
        sub.mod_local_unions = self.mod_local_unions.clone();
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
        sub.current_impl = tmpl.impl_struct.as_ref().map(|(sidx, sname)| {
            let sym = sub.table.symbols.intern(sname);
            (*sidx, sym, sname.clone())
        });
        sub.generic_templates = self.generic_templates.clone();
        sub.generic_fn_templates = self.generic_fn_templates.clone();
        sub.monomorphized_types = self.monomorphized_types.clone();
        sub.monomorphized_fns = self.monomorphized_fns.clone();
        sub.monomorphized_origins = self.monomorphized_origins.clone();

        (hook)(&mut sub);

        self.table = sub.table;
        self.generic_templates = sub.generic_templates;
        self.generic_fn_templates = sub.generic_fn_templates;
        self.monomorphized_types = sub.monomorphized_types;
        self.monomorphized_fns = sub.monomorphized_fns;
        self.monomorphized_origins = sub.monomorphized_origins;
        self.errors.extend(sub.errors);
        Some(mangled_full)
    }

    pub(super) fn try_monomorphize_fn_call(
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
        let canon_explicit: Vec<String> = explicit_targs
            .iter()
            .map(|t| canonicalize_type_str(t))
            .collect();
        let type_args = unify_generic_type_args(&tmpl, &canon_explicit, &arg_srcs);
        self.ensure_fn_monomorphized(&resolved_key, &type_args)
    }

    fn parse_borrowed_slice_type(&mut self, kind: BorrowKind) -> (TypeId, Option<BorrowKind>) {
        self.advance(); // `[`
        if self.peek().kind == TokenKind::Ident
            && self.peek_lex() == "u8"
            && self.peek_n(1).kind == TokenKind::RBracket
        {
            self.advance();
            self.expect(TokenKind::RBracket, "`]`");
            return (TypeId::BYTES, Some(kind));
        }
        let elem_ty = self.parse_elem_type_preserving_borrow();
        if self.peek().kind == TokenKind::Semi {
            self.advance();
            let (len_tok, len_idx) = self.advance_idx();
            let len = match len_tok.kind {
                TokenKind::IntLit(n) if n > 0 => n as u32,
                TokenKind::Ident => {
                    let s = self.intern_at(len_idx);
                    self.const_values.get(&s).copied().unwrap_or(1).max(1) as u32
                }
                _ => 1,
            };
            self.expect(TokenKind::RBracket, "`]`");
            return (TypeId::array_of(elem_ty, len), Some(kind));
        }
        self.expect(TokenKind::RBracket, "`]`");
        (TypeId::vec_of(elem_ty), Some(kind))
    }

    fn skip_optional_lifetime(&mut self) {
        let tok = self.peek();
        let lx = self.peek_lex().to_string();
        if tok.kind == TokenKind::Ident && lx.starts_with('\'') && !lx.ends_with('\'') {
            self.advance();
            return;
        }
        if let TokenKind::IntLit(_) = tok.kind {
            if lx.starts_with('\'') && !lx.ends_with('\'') {
                let mut last_end = tok.span.end;
                self.advance();
                while !self.is_eof() {
                    let nxt = self.peek();
                    if nxt.span.start != last_end {
                        break;
                    }
                    let nlx = self.peek_lex();
                    if nlx
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    {
                        last_end = nxt.span.end;
                        self.advance();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    pub(super) fn parse_elem_type_preserving_borrow(&mut self) -> TypeId {
        let (ty, bor) = self.parse_type_with_borrow();
        if ty.is_explicit_ref() {
            return ty;
        }
        match bor {
            Some(bk) => TypeId::ref_of_elem(ty, bk),
            None => ty,
        }
    }

    pub(super) fn parse_type(&mut self) -> TypeId {
        self.parse_type_with_borrow().0
    }

    pub(in crate::syntax) fn parse_type_from_str(&mut self, type_src: &str) -> TypeId {
        let tokens = SwarLexer::tokenize(type_src);
        let hook = self.parse_mono_items;
        let stmt_hook = self.parse_stmt_block;
        let expr_hook = self.parse_expr_hook;
        let mut sub = PodParser::new(type_src, tokens, hook, stmt_hook, expr_hook);
        sub.table = std::mem::take(&mut self.table);
        sub.const_values = self.const_values.clone();
        sub.const_int64_values = self.const_int64_values.clone();
        sub.std_fn_aliases = self.std_fn_aliases.clone();
        sub.use_aliases = self.use_aliases.clone();
        sub.inline_mods = self.inline_mods.clone();
        sub.mod_stack = self.mod_stack.clone();
        sub.mod_local_fns = self.mod_local_fns.clone();
        sub.mod_local_structs = self.mod_local_structs.clone();
        sub.mod_local_enums = self.mod_local_enums.clone();
        sub.mod_local_unions = self.mod_local_unions.clone();
        sub.current_impl = self.current_impl.clone();
        sub.generic_templates = self.generic_templates.clone();
        sub.generic_fn_templates = self.generic_fn_templates.clone();
        sub.monomorphized_types = self.monomorphized_types.clone();
        sub.monomorphized_fns = self.monomorphized_fns.clone();
        sub.monomorphized_origins = self.monomorphized_origins.clone();
        sub.active_generic_params = self.active_generic_params.clone();
        let ty = sub.parse_elem_type_preserving_borrow();
        self.table = sub.table;
        self.generic_templates = sub.generic_templates;
        self.generic_fn_templates = sub.generic_fn_templates;
        self.monomorphized_types = sub.monomorphized_types;
        self.monomorphized_fns = sub.monomorphized_fns;
        self.monomorphized_origins = sub.monomorphized_origins;
        self.errors.extend(sub.errors);
        ty
    }

    pub(super) fn parse_type_with_borrow(&mut self) -> (TypeId, Option<BorrowKind>) {
        if self.peek().kind == TokenKind::Bang {
            self.advance();
            return (TypeId::NEVER, None);
        }
        if self.peek().kind == TokenKind::Star {
            let star_tok = self.advance();
            let mutable = match self.peek().kind {
                TokenKind::KwConst => {
                    self.advance();
                    false
                }
                TokenKind::KwMut => {
                    self.advance();
                    true
                }
                _ => {
                    self.errors.push(crate::syntax::state::ParseError {
                        message: "Expected `const` or `mut` after `*` in raw pointer type".to_string(),
                        span: star_tok.span,
                    });
                    false
                }
            };
            let inner = self.parse_elem_type_preserving_borrow();
            return (TypeId::raw_ptr_of(inner, mutable), None);
        }
        if self.peek().kind == TokenKind::LParen {
            self.advance();
            if self.peek().kind == TokenKind::RParen {
                self.advance();
                return (TypeId::UNIT, None);
            }
            let (first, first_bor) = self.parse_type_with_borrow();
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    self.advance();
                    return (first, first_bor);
                }
                let (second, second_bor) = self.parse_type_with_borrow();
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                self.expect(TokenKind::RParen, "`)`");
                let sidx = self.ensure_tuple2_struct_with_borrows(
                    first,
                    first_bor,
                    second,
                    second_bor,
                );
                return (TypeId::struct_type(sidx as u32), None);
            }
            self.expect(TokenKind::RParen, "`)`");
            return (first, first_bor);
        }
        if self.peek().kind == TokenKind::Amp {
            self.advance();
            self.skip_optional_lifetime();
            if self.peek().kind == TokenKind::KwMut {
                self.advance();
                if self.peek().kind == TokenKind::LBracket {
                    return self.parse_borrowed_slice_type(BorrowKind::Mutable);
                }
                let inner = self.parse_type();
                if matches!(
                    inner.classify(),
                    TypeKind::Vec(_)
                        | TypeKind::Map(_, _)
                        | TypeKind::Struct(_)
                        | TypeKind::Enum(_)
                        | TypeKind::ArrayI32(_)
                        | TypeKind::Array(_, _)
                ) || inner == TypeId::STRING
                {
                    return (inner, Some(BorrowKind::Mutable));
                }
                if inner.is_explicit_ref()
                    || inner.is_float()
                    || Self::is_64bit_int_ty(inner)
                    || inner.atomic_info().is_some()
                    || inner == TypeId::ORDERING
                    || inner.is_raw_ptr()
                    || matches!(
                        inner,
                        TypeId::BOOL
                            | TypeId::U8
                            | TypeId::I8
                            | TypeId::U16
                            | TypeId::I16
                            | TypeId::U32
                    )
                {
                    return (
                        TypeId::ref_of_elem(inner, BorrowKind::Mutable),
                        Some(BorrowKind::Mutable),
                    );
                }
                return (TypeId::MUT_REF_I32, Some(BorrowKind::Mutable));
            }
            if self.peek().kind == TokenKind::LBracket {
                return self.parse_borrowed_slice_type(BorrowKind::Shared);
            }
            if self.peek().kind == TokenKind::Ident && self.peek_lex() == "str" {
                self.advance();
                return (TypeId::STR, Some(BorrowKind::Shared));
            }
            let inner = self.parse_type();
            if matches!(
                inner.classify(),
                TypeKind::Vec(_)
                    | TypeKind::Map(_, _)
                    | TypeKind::Struct(_)
                    | TypeKind::Enum(_)
                    | TypeKind::ArrayI32(_)
                    | TypeKind::Array(_, _)
            ) || inner == TypeId::STRING
            {
                return (inner, Some(BorrowKind::Shared));
            }
            if inner.is_explicit_ref()
                || inner.is_float()
                || Self::is_64bit_int_ty(inner)
                || inner.atomic_info().is_some()
                || inner == TypeId::ORDERING
                || inner.is_raw_ptr()
                || matches!(
                    inner,
                    TypeId::BOOL
                        | TypeId::U8
                        | TypeId::I8
                        | TypeId::U16
                        | TypeId::I16
                        | TypeId::U32
                )
            {
                return (
                    TypeId::ref_of_elem(inner, BorrowKind::Shared),
                    Some(BorrowKind::Shared),
                );
            }
            return (TypeId::REF_I32, Some(BorrowKind::Shared));
        }
        if self.peek().kind == TokenKind::LBracket {
            self.advance();
            let elem_ty = self.parse_elem_type_preserving_borrow();
            self.expect(TokenKind::Semi, "`;`");
            let (len_tok, len_idx) = self.advance_idx();
            let len = match len_tok.kind {
                TokenKind::IntLit(n) if n > 0 => n as u32,
                TokenKind::Ident => {
                    let s = self.intern_at(len_idx);
                    self.const_values.get(&s).copied().unwrap_or(1).max(1) as u32
                }
                _ => 1,
            };
            self.expect(TokenKind::RBracket, "`]`");
            return (TypeId::array_of(elem_ty, len), None);
        }
        let (_, tok_idx) = self.advance_idx();
        let mut raw_ty = self.lex_at(tok_idx).to_string();
        if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind != TokenKind::Lt {
            let mut segs = vec![raw_ty.clone()];
            while self.peek().kind == TokenKind::ColonColon
                && self.peek_n(1).kind != TokenKind::Lt
            {
                self.advance();
                let (_, seg_idx) = self.expect_idx(TokenKind::Ident, "type path segment");
                segs.push(self.lex_at(seg_idx).to_string());
            }
            let resolved = self.resolve_module_path(&segs);
            if !resolved.is_empty() {
                raw_ty = if resolved.len() >= 2 {
                    if let Some(pfx_al) = self.use_aliases.get(&resolved[0]) {
                        format!("{}::{}", pfx_al, resolved[1..].join("::"))
                    } else {
                        resolved.join("::")
                    }
                } else {
                    resolved.join("::")
                };
            }
        } else if let Some(al) = self.use_aliases.get(&raw_ty) {
            raw_ty = al.clone();
        }
        let atomic_short = raw_ty
            .strip_prefix("core::sync::atomic::")
            .or_else(|| raw_ty.strip_prefix("std::sync::atomic::"))
            .or_else(|| raw_ty.strip_prefix("atomic::"))
            .unwrap_or(&raw_ty);
        if atomic_short == "AtomicPtr" {
            if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind == TokenKind::Lt {
                self.advance();
            }
            let inner = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let t = self.parse_elem_type_preserving_borrow();
                self.consume_gt_token();
                t
            } else {
                TypeId::UNIT
            };
            return (TypeId::atomic_ptr_of(inner), None);
        }
        if let Some(prim) = primitive_type_by_name(atomic_short) {
            return (prim, None);
        }
        if raw_ty == "Vec" {
            let elem_ty = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let inner = self.parse_elem_type_preserving_borrow();
                self.consume_gt_token();
                inner
            } else {
                TypeId::I32
            };
            return (TypeId::vec_of(elem_ty), None);
        }
        if raw_ty == "HashMap" {
            let (k_ty, v_ty) = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let k = self.parse_elem_type_preserving_borrow();
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                let v = self.parse_elem_type_preserving_borrow();
                self.consume_gt_token();
                (k, v)
            } else {
                (TypeId::I32, TypeId::I32)
            };
            return (TypeId::map_of(k_ty, v_ty), None);
        }
        if raw_ty == "Option" {
            let inner_ty = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let inner = self.parse_elem_type_preserving_borrow();
                self.consume_gt_token();
                inner
            } else {
                TypeId::I32
            };
            let idx = self.ensure_option_enum(inner_ty);
            return (TypeId::enum_type(idx as u32), None);
        }
        if raw_ty == "Result" {
            let (ok_ty, err_ty) = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let ok = self.parse_elem_type_preserving_borrow();
                let err = if self.peek().kind == TokenKind::Comma {
                    self.advance();
                    self.parse_elem_type_preserving_borrow()
                } else {
                    TypeId::I32
                };
                self.consume_gt_token();
                (ok, err)
            } else {
                (TypeId::I32, TypeId::I32)
            };
            let idx = self.ensure_result_enum(ok_ty, err_ty);
            return (TypeId::enum_type(idx as u32), None);
        }
        if self.generic_templates.contains_key(&raw_ty) && self.peek().kind == TokenKind::Lt {
            let targs = self.parse_angle_type_args();
            if let Some(mangled) = self.ensure_monomorphized(&raw_ty, &targs) {
                let sym = self.table.symbols.intern(&mangled);
                if let Some((i, _)) = self.lookup_struct(sym) {
                    return (TypeId::struct_type(i as u32), None);
                }
                if let Some((i, _)) = self.lookup_enum(sym) {
                    return (TypeId::enum_type(i as u32), None);
                }
            }
            return (TypeId::UNIT, None);
        }
        self.skip_angle_args();
        let ty = match raw_ty.as_str() {
            "Option" => {
                let idx = ensure_builtin_enum(&mut self.table, "Option");
                TypeId::enum_type(idx as u32)
            }
            "Result" => {
                let idx = ensure_builtin_enum(&mut self.table, "Result");
                TypeId::enum_type(idx as u32)
            }
            "T" => TypeId::GENERIC_T,
            "()" => TypeId::UNIT,
            "Self" => {
                if let Some((sidx, _, _)) = &self.current_impl {
                    TypeId::struct_type(*sidx as u32)
                } else {
                    TypeId::UNIT
                }
            }
            other => {
                if let Some(prim) = primitive_type_by_name(other) {
                    return (prim, None);
                }
                if self.active_generic_params.contains(other) {
                    return (TypeId::GENERIC_T, None);
                }
                if let Some((i, _)) = self.lookup_struct_by_name(other) {
                    return (TypeId::struct_type(i as u32), None);
                }
                if let Some((i, _)) = self.lookup_enum_by_name(other) {
                    return (TypeId::enum_type(i as u32), None);
                }
                if let Some((i, _)) = self.lookup_union_by_name(other) {
                    return (TypeId::union_type(i as u32), None);
                }
                if let Some((_, short)) = other.rsplit_once("::") {
                    if let Some((i, _)) = self.lookup_struct_by_name(short) {
                        return (TypeId::struct_type(i as u32), None);
                    }
                    if let Some((i, _)) = self.lookup_enum_by_name(short) {
                        return (TypeId::enum_type(i as u32), None);
                    }
                    if let Some((i, _)) = self.lookup_union_by_name(short) {
                        return (TypeId::union_type(i as u32), None);
                    }
                }
                TypeId::UNIT
            }
        };
        (ty, None)
    }

    pub(super) fn parse_enum_pattern(&mut self) -> (SymbolId, SymbolId, [SymbolId; 8], u8, u8, u8) {
        let mut enum_name = SymbolId::NONE;
        let variant_name;
        let mut bindings = [SymbolId::NONE; 8];
        let mut binding_count = 0u8;
        let mut mut_mask = 0u8;
        let mut ref_mask = 0u8;

        let (_, p_idx) = self.advance_idx();
        let raw_first = self.lex_at(p_idx).to_string();
        if self.peek().kind == TokenKind::ColonColon {
            if raw_first == "Option" || raw_first == "Result" {
                let _ = ensure_builtin_enum(&mut self.table, &raw_first);
            }
            enum_name = self.table.symbols.intern(&raw_first);
            self.advance();
            let (_, v_idx) = self.expect_idx(TokenKind::Ident, "enum variant");
            variant_name = self.intern_at(v_idx);
        } else if let Some((e_str, v_str, _)) = resolve_prelude_variant(&raw_first) {
            let _ = ensure_builtin_enum(&mut self.table, e_str);
            enum_name = self.table.symbols.intern(e_str);
            variant_name = self.table.symbols.intern(v_str);
        } else {
            variant_name = self.table.symbols.intern(&raw_first);
        }

        if self.peek().kind == TokenKind::LParen {
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                let mut is_mut_bind = false;
                let mut is_ref_bind = false;
                loop {
                    if matches!(self.peek().kind, TokenKind::KwMut | TokenKind::Amp) {
                        if self.peek().kind == TokenKind::KwMut {
                            is_mut_bind = true;
                        }
                        self.advance();
                    } else if self.peek().kind == TokenKind::Ident && self.peek_lex() == "ref" {
                        is_ref_bind = true;
                        self.advance();
                    } else {
                        break;
                    }
                }
                let (_, b_idx) = self.expect_idx(TokenKind::Ident, "pattern binding");
                if (binding_count as usize) < bindings.len() {
                    if self.lex_at(b_idx) == "_" {
                        bindings[binding_count as usize] = SymbolId::NONE;
                    } else {
                        bindings[binding_count as usize] = self.intern_at(b_idx);
                        if is_mut_bind {
                            mut_mask |= 1u8 << binding_count;
                        }
                        if is_ref_bind {
                            ref_mask |= 1u8 << binding_count;
                        }
                    }
                    binding_count += 1;
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::RParen, "`)`");
        }
        (enum_name, variant_name, bindings, binding_count, mut_mask, ref_mask)
    }

    pub(super) fn unify_array_lit_enum_elems(&mut self, items: &mut [ExprId]) {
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
}
