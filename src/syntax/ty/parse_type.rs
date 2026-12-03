//! Rust type signature parsing and pattern decomposition for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `state`, `ty::mono_resolve`, `sugar`, and `lexer`.

use crate::core::cold_meta::{AssocProjMeta, FnPtrSig, ImplTraitBoundsMeta};
use crate::core::{BorrowKind, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::{ParseError, PodParser};
use crate::syntax::sugar::{ensure_builtin_enum, resolve_prelude_variant};

pub(in crate::syntax) fn primitive_type_by_name(name: &str) -> Option<TypeId> {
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
    pub(in crate::syntax) fn skip_angle_args(&mut self) {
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

    pub(in crate::syntax) fn parse_angle_type_args(&mut self) -> Vec<String> {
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
                        && !cur.ends_with('\'')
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

    pub(in crate::syntax) fn parse_elem_type_preserving_borrow(&mut self) -> TypeId {
        let (ty, bor) = self.parse_type_with_borrow();
        if ty.is_explicit_ref() {
            return ty;
        }
        match bor {
            Some(bk) => TypeId::ref_of_elem(ty, bk),
            None => ty,
        }
    }

    pub(in crate::syntax) fn parse_type(&mut self) -> TypeId {
        self.parse_type_with_borrow().0
    }

    pub(in crate::syntax) fn parse_type_from_str(&mut self, type_src: &str) -> TypeId {
        let mut sub = self.spawn_sub_parser(type_src);
        sub.current_impl = self.current_impl.clone();
        sub.current_trait_ctx = self.current_trait_ctx.clone();
        sub.in_return_type_pos = self.in_return_type_pos;
        sub.active_generic_params = self.active_generic_params.clone();
        let ty = sub.parse_elem_type_preserving_borrow();
        self.absorb_sub_parser(sub);
        ty
    }

    fn parse_gat_type_args(&mut self) -> Vec<TypeId> {
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::Lt {
            return args;
        }
        self.advance();
        while !self.is_eof()
            && !self.pending_close_gt
            && !matches!(self.peek().kind, TokenKind::Gt | TokenKind::Shr)
        {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            if self.try_parse_lifetime_sym().is_some() {
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                continue;
            }
            args.push(self.parse_elem_type_preserving_borrow());
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.consume_gt_token();
        args
    }

    fn parse_qualified_assoc_proj_type(&mut self) -> TypeId {
        let lt_tok = self.advance(); // `<`
        let self_ty = self.parse_elem_type_preserving_borrow();
        let mut trait_name = None;
        let mut trait_args = Vec::new();
        if self.peek().kind == TokenKind::KwAs {
            self.advance();
            if Self::is_ident_like(self.peek().kind) {
                let (_, first_idx) = self.advance_idx();
                let mut segs = vec![self.lex_at(first_idx).to_string()];
                while self.peek().kind == TokenKind::ColonColon
                    && Self::is_ident_like(self.peek_n(1).kind)
                {
                    self.advance();
                    let (_, seg_idx) = self.advance_idx();
                    segs.push(self.lex_at(seg_idx).to_string());
                }
                let resolved = self.resolve_module_path(&segs);
                let joined = if resolved.is_empty() {
                    segs.join("::")
                } else {
                    resolved.join("::")
                };
                let short = joined.rsplit_once("::").map(|(_, s)| s).unwrap_or(&joined);
                trait_name = Some(self.table.symbols.intern(short));
            }
            if self.peek().kind == TokenKind::Lt {
                trait_args = self.parse_gat_type_args();
            }
        }
        self.consume_gt_token();
        let mut end_pos = self.previous_tok_end(lt_tok.span.end);
        let (assoc_str, assoc_sym) = if self.peek().kind == TokenKind::ColonColon {
            self.advance();
            let (at_tok, at_idx) = self.expect_idx(TokenKind::Ident, "associated type name");
            end_pos = at_tok.span.end;
            (self.lex_at(at_idx).to_string(), self.intern_at(at_idx))
        } else {
            ("Item".to_string(), self.table.symbols.intern("Item"))
        };
        let gat_args = if self.peek().kind == TokenKind::Lt {
            let args = self.parse_gat_type_args();
            end_pos = self.previous_tok_end(end_pos);
            args
        } else {
            Vec::new()
        };
        let resolved_ty = if !matches!(self_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::SELF_TYPE)
        {
            self.known_impl_assoc_srcs
                .get(&(self_ty, assoc_str))
                .cloned()
                .and_then(|(bound_src, gat_param_names)| {
                    self.substitute_and_parse_gat_src(&bound_src, &gat_param_names, &gat_args)
                })
        } else {
            None
        };
        let proj_ty = self.table.cold.intern_assoc_proj(AssocProjMeta {
            self_ty,
            trait_name,
            trait_args,
            assoc_name: assoc_sym,
            gat_args,
            resolved_ty,
            span: Span::new(lt_tok.span.start, end_pos),
        });
        resolved_ty.unwrap_or(proj_ty)
    }

    fn substitute_and_parse_gat_src(
        &mut self,
        bound_src: &str,
        gat_param_names: &[String],
        gat_args: &[TypeId],
    ) -> Option<TypeId> {
        if gat_args.len() != gat_param_names.len() {
            return None;
        }
        let ty = if !gat_args.is_empty() {
            let mut substituted = String::with_capacity(bound_src.len());
            for tok in bound_src.split_whitespace() {
                if !substituted.is_empty() {
                    substituted.push(' ');
                }
                if let Some(pidx) = gat_param_names.iter().position(|p| p == tok) {
                    if let Some(&arg_ty) = gat_args.get(pidx) {
                        substituted.push_str(&self.type_id_to_rust_src(arg_ty));
                        continue;
                    }
                }
                substituted.push_str(tok);
            }
            self.parse_type_from_str(&substituted)
        } else {
            self.parse_type_from_str(bound_src)
        };
        (ty != TypeId::UNKNOWN).then_some(ty)
    }

    fn parse_impl_trait_type(&mut self) -> TypeId {
        let impl_tok = self.advance(); // `impl`
        let (bounds, lifetime_bounds) = self.parse_trait_bound_list();
        let end_pos = bounds
            .last()
            .map(|b| b.span.end)
            .unwrap_or(impl_tok.span.end);
        self.table.cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
            bounds,
            lifetime_bounds,
            resolved_ty: None,
            is_return_position: self.in_return_type_pos,
            span: Span::new(impl_tok.span.start, end_pos),
        })
    }

    fn combine_ty_borrow(ty: TypeId, bor: Option<BorrowKind>) -> TypeId {
        if ty.is_explicit_ref() {
            return ty;
        }
        match bor {
            Some(bk) => TypeId::ref_of_elem(ty, bk),
            None => ty,
        }
    }

    fn parse_fn_ptr_type(
        &mut self,
        is_unsafe: bool,
        hrtb_lifetimes: Vec<SymbolId>,
        start_pos: u32,
    ) -> TypeId {
        let fn_tok = self.expect(TokenKind::KwFn, "`fn`");
        self.expect(TokenKind::LParen, "`(`");
        let mut param_types = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            if Self::is_ident_like(self.peek().kind) && self.peek_n(1).kind == TokenKind::Colon {
                self.advance();
                self.advance();
            }
            param_types.push(self.parse_elem_type_preserving_borrow());
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rp = self.expect(TokenKind::RParen, "`)`");
        let mut end_pos = rp.span.end.max(fn_tok.span.end);
        let return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            let prev_ret = self.in_return_type_pos;
            self.in_return_type_pos = true;
            let rty = self.parse_elem_type_preserving_borrow();
            self.in_return_type_pos = prev_ret;
            end_pos = self.previous_tok_end(end_pos);
            rty
        } else {
            TypeId::UNIT
        };
        self.table.cold.intern_fn_ptr(FnPtrSig {
            param_types,
            return_ty,
            is_unsafe,
            hrtb_lifetimes,
            span: Span::new(start_pos, end_pos),
        })
    }

    pub(in crate::syntax) fn parse_type_with_borrow(&mut self) -> (TypeId, Option<BorrowKind>) {
        if self.peek().kind == TokenKind::KwFor && self.peek_n(1).kind == TokenKind::Lt {
            let start_pos = self.peek().span.start;
            let hrtb = self.parse_hrtb_lifetimes();
            let is_unsafe = if self.peek().kind == TokenKind::KwUnsafe {
                self.advance();
                true
            } else {
                false
            };
            return (self.parse_fn_ptr_type(is_unsafe, hrtb, start_pos), None);
        }
        if self.peek().kind == TokenKind::KwUnsafe && self.peek_n(1).kind == TokenKind::KwFn {
            let start_pos = self.advance().span.start;
            return (self.parse_fn_ptr_type(true, Vec::new(), start_pos), None);
        }
        if self.peek().kind == TokenKind::KwFn {
            let start_pos = self.peek().span.start;
            return (self.parse_fn_ptr_type(false, Vec::new(), start_pos), None);
        }
        if self.peek().kind == TokenKind::Lt {
            return (self.parse_qualified_assoc_proj_type(), None);
        }
        if self.peek().kind == TokenKind::KwImpl {
            return (self.parse_impl_trait_type(), None);
        }
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "dyn" {
            return (self.parse_dyn_trait_type(), None);
        }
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
                    self.errors.push(ParseError {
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
            let lp = self.advance();
            if self.peek().kind == TokenKind::RParen {
                self.advance();
                return (TypeId::UNIT, None);
            }
            let (first, first_bor) = self.parse_type_with_borrow();
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                let mut elem_types = vec![Self::combine_ty_borrow(first, first_bor)];
                while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                    let (et, ebor) = self.parse_type_with_borrow();
                    elem_types.push(Self::combine_ty_borrow(et, ebor));
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    } else {
                        break;
                    }
                }
                let rp = self.expect(TokenKind::RParen, "`)`");
                let tup_ty = self.intern_tuple_type(elem_types, Span::new(lp.span.start, rp.span.end));
                return (tup_ty, None);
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
                    || inner.is_fn_ptr()
                    || inner.is_tuple()
                    || inner.is_closure_ty()
                    || inner == TypeId::GENERIC_T
                    || inner.is_self_type()
                    || inner.is_assoc_proj()
                    || inner.is_impl_trait()
                    || inner.is_dyn_trait()
                    || inner.is_pin()
                    || inner.is_future_sm()
                    || inner == TypeId::WAKER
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
                || inner.is_fn_ptr()
                || inner.is_tuple()
                || inner.is_closure_ty()
                || inner == TypeId::GENERIC_T
                || inner.is_self_type()
                || inner.is_assoc_proj()
                || inner.is_impl_trait()
                || inner.is_dyn_trait()
                || inner.is_pin()
                || inner.is_future_sm()
                || inner == TypeId::WAKER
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
        let (first_tok, tok_idx) = self.advance_idx();
        let mut raw_ty = self.lex_at(tok_idx).to_string();
        if (raw_ty == "Self" || raw_ty == "T" || self.active_generic_params.contains(&raw_ty))
            && self.peek().kind == TokenKind::ColonColon
            && self.peek_n(1).kind != TokenKind::Lt
        {
            self.advance(); // `::`
            let (assoc_tok, assoc_idx) = self.expect_idx(TokenKind::Ident, "associated type");
            let assoc_str = self.lex_at(assoc_idx).to_string();
            let assoc_sym = self.table.symbols.intern(&assoc_str);
            let gat_args = if self.peek().kind == TokenKind::Lt {
                self.parse_gat_type_args()
            } else {
                Vec::new()
            };
            let end_pos = self.previous_tok_end(assoc_tok.span.end);
            let proj_sp = Span::new(first_tok.span.start, end_pos);
            if raw_ty == "Self" {
                if let Some(ctx) = self.current_impl.clone() {
                    let known = self.known_impl_assoc_srcs.get(&(ctx.target_ty, assoc_str.clone()));
                    let bound_src = ctx
                        .assoc_type_srcs
                        .get(&assoc_str)
                        .cloned()
                        .or_else(|| known.map(|(s, _)| s.clone()));
                    let gat_param_names = ctx
                        .assoc_type_params
                        .get(&assoc_str)
                        .cloned()
                        .or_else(|| known.map(|(_, p)| p.clone()))
                        .unwrap_or_default();
                    let resolved_ty = bound_src.as_deref().and_then(|s| {
                        self.substitute_and_parse_gat_src(s, &gat_param_names, &gat_args)
                    });
                    let trait_sym = ctx
                        .trait_name
                        .as_deref()
                        .map(|tn| self.table.symbols.intern(tn));
                    let proj_ty = self.table.cold.intern_assoc_proj(AssocProjMeta {
                        self_ty: ctx.target_ty,
                        trait_name: trait_sym,
                        trait_args: Vec::new(),
                        assoc_name: assoc_sym,
                        gat_args,
                        resolved_ty,
                        span: proj_sp,
                    });
                    if let Some(rty) = resolved_ty {
                        return (rty, rty.borrow_kind());
                    }
                    return (proj_ty, None);
                }
                let trait_sym = self.current_trait_ctx.as_ref().map(|(s, _)| *s);
                let proj_ty = self.table.cold.intern_assoc_proj(AssocProjMeta {
                    self_ty: TypeId::SELF_TYPE,
                    trait_name: trait_sym,
                    trait_args: Vec::new(),
                    assoc_name: assoc_sym,
                    gat_args,
                    resolved_ty: None,
                    span: proj_sp,
                });
                return (proj_ty, None);
            }
            let proj_ty = self.table.cold.intern_assoc_proj(AssocProjMeta {
                self_ty: TypeId::GENERIC_T,
                trait_name: None,
                trait_args: Vec::new(),
                assoc_name: assoc_sym,
                gat_args,
                resolved_ty: None,
                span: proj_sp,
            });
            return (proj_ty, None);
        }
        if self.peek().kind == TokenKind::ColonColon && self.peek_n(1).kind != TokenKind::Lt {
            let path_start = first_tok.span.start;
            let mut segs = vec![raw_ty.clone()];
            let mut last_end = first_tok.span.end;
            while self.peek().kind == TokenKind::ColonColon
                && self.peek_n(1).kind != TokenKind::Lt
            {
                self.advance();
                let (seg_tok, seg_idx) = self.expect_idx(TokenKind::Ident, "type path segment");
                last_end = seg_tok.span.end;
                segs.push(self.lex_at(seg_idx).to_string());
            }
            if segs.len() == 2 {
                let base_name = &segs[0];
                let assoc_name_str = &segs[1];
                let is_known_assoc = self.known_assoc_type_names.contains(assoc_name_str);
                if is_known_assoc
                    && self.lookup_struct_by_name(&segs.join("::")).is_none()
                    && self.lookup_enum_by_name(&segs.join("::")).is_none()
                {
                    let base_ty_opt = primitive_type_by_name(base_name)
                        .or_else(|| {
                            self.lookup_struct_by_name(base_name)
                                .map(|(i, _)| TypeId::struct_type(i as u32))
                        })
                        .or_else(|| {
                            self.lookup_enum_by_name(base_name)
                                .map(|(i, _)| TypeId::enum_type(i as u32))
                        })
                        .or_else(|| {
                            self.lookup_union_by_name(base_name)
                                .map(|(i, _)| TypeId::union_type(i as u32))
                        });
                    if let Some(self_ty) = base_ty_opt {
                        let assoc_sym = self.table.symbols.intern(assoc_name_str);
                        let gat_args = if self.peek().kind == TokenKind::Lt {
                            self.parse_gat_type_args()
                        } else {
                            Vec::new()
                        };
                        let resolved_ty = self
                            .known_impl_assoc_srcs
                            .get(&(self_ty, assoc_name_str.clone()))
                            .cloned()
                            .and_then(|(bound_src, gat_param_names)| {
                                self.substitute_and_parse_gat_src(
                                    &bound_src,
                                    &gat_param_names,
                                    &gat_args,
                                )
                            });
                        let proj_ty = self.table.cold.intern_assoc_proj(AssocProjMeta {
                            self_ty,
                            trait_name: None,
                            trait_args: Vec::new(),
                            assoc_name: assoc_sym,
                            gat_args,
                            resolved_ty,
                            span: Span::new(path_start, last_end),
                        });
                        if let Some(rty) = resolved_ty {
                            return (rty, rty.borrow_kind());
                        }
                        return (proj_ty, None);
                    }
                }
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
        let async_short = crate::syntax::ty::async_prim::strip_async_std_prefix(&raw_ty);
        if async_short == "Pin" && self.peek().kind == TokenKind::Lt {
            self.advance();
            let inner = self.parse_elem_type_preserving_borrow();
            self.consume_gt_token();
            return (TypeId::pin_ty(inner), None);
        }
        if async_short == "Poll" {
            let inner = if self.peek().kind == TokenKind::Lt {
                self.advance();
                let t = self.parse_elem_type_preserving_borrow();
                self.consume_gt_token();
                t
            } else {
                TypeId::I32
            };
            if self.generic_templates.contains_key("Poll") {
                let arg_src = self.type_id_to_rust_src(inner);
                if let Some(mangled) = self.ensure_monomorphized("Poll", &[arg_src]) {
                    let sym = self.table.symbols.intern(&mangled);
                    if let Some(idx) = self.table.enums.iter().position(|e| e.name == sym) {
                        return (TypeId::enum_type(idx as u32), None);
                    }
                }
            }
            return (TypeId::enum_type(self.ensure_poll_enum(inner) as u32), None);
        }
        if matches!(async_short, "Context" | "Waker" | "RawWaker" | "RawWakerVTable") {
            self.skip_angle_args();
        }
        if let Some(res) = self.resolve_async_struct_or_machine(&raw_ty) {
            return res;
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
                if let Some(ref ctx) = self.current_impl {
                    return (ctx.target_ty, ctx.target_ty.borrow_kind());
                } else if self.current_trait_ctx.is_some() {
                    TypeId::SELF_TYPE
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

    pub(in crate::syntax) fn parse_enum_pattern(&mut self) -> (SymbolId, SymbolId, [SymbolId; 8], u8, u8, u8) {
        let mut enum_name = SymbolId::NONE;
        let variant_name;
        let mut bindings = [SymbolId::NONE; 8];
        let mut binding_count = 0u8;
        let mut mut_mask = 0u8;
        let mut ref_mask = 0u8;

        let (_, p_idx) = self.advance_idx();
        let raw_first = self.lex_at(p_idx).to_string();
        if self.peek().kind == TokenKind::ColonColon {
            let mut segs = vec![raw_first.clone()];
            while self.peek().kind == TokenKind::ColonColon {
                self.advance();
                let (_, v_idx) = self.expect_idx(TokenKind::Ident, "enum variant");
                segs.push(self.lex_at(v_idx).to_string());
            }
            let last_var = segs.pop().unwrap();
            let base_path = segs.join("::");
            let short_base = crate::syntax::ty::async_prim::strip_async_std_prefix(&base_path);
            if short_base == "Option" || short_base == "Result" {
                let _ = ensure_builtin_enum(&mut self.table, short_base);
                enum_name = self.table.symbols.intern(short_base);
            } else if short_base == "Poll" {
                let _ = self.ensure_poll_enum(TypeId::I32);
                enum_name = self.table.symbols.intern("Poll");
            } else {
                enum_name = self.table.symbols.intern(&base_path);
            }
            variant_name = self.table.symbols.intern(&last_var);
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
}
