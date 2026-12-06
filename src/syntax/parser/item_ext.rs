//! Extended item, struct/enum variant, `static`, and const-length helpers for `rux::syntax`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `layout`, `macro_exp`, and `state`.

use crate::core::cold_meta::Const64Kind;
use crate::core::ext_meta::ExternStaticDecl;
use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::pod_ast::{EnumDef, EnumVariantDef, ExprView, FnAttrFlags, FunctionDef, StmtView, StructDef};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::parser::layout::ParsedStructField;
use crate::syntax::state::{ParsedAttrFlags, PodParser};

impl<'a> PodParser<'a> {
    /// Returns `true` when `const` introduces a `const [unsafe] [extern ["..."]] fn` item.
    pub(in crate::syntax) fn is_const_fn_start(&self) -> bool {
        if self.peek().kind != TokenKind::KwConst {
            return false;
        }
        let mut off = 1usize;
        if self.peek_n(off).kind == TokenKind::KwUnsafe {
            off += 1;
        }
        if self.peek_n(off).kind == TokenKind::Ident && self.peek_n_lex(off) == "extern" {
            off += 1;
            if self.peek_n(off).kind == TokenKind::StrLit {
                off += 1;
            }
        }
        self.peek_n(off).kind == TokenKind::KwFn
    }

    /// Parses a module-level or block-local `static [mut] NAME: Type = Expr;` declaration.
    pub(in crate::syntax) fn parse_static_decl(&mut self) {
        let st_tok = self.advance(); // `static`
        let is_mut = if self.peek().kind == TokenKind::KwMut {
            self.advance();
            true
        } else {
            false
        };
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "static name");
        let raw_name = self.lex_at(name_idx).to_string();
        let qual_name = self.qualify_in_mod(&raw_name);
        let local_name = self.table.symbols.intern(&qual_name);
        self.expect(TokenKind::Colon, "`:`");
        let ty = self.parse_elem_ty_by_hook();
        self.expect(TokenKind::Eq, "`=`");
        let saved_pending = std::mem::take(&mut self.pending_stmts);
        let prev_expected = self.expected_struct_name.take();
        match ty.classify() {
            TypeKind::Struct(sidx) => {
                if let Some(sd) = self.table.structs.get(sidx) {
                    self.expected_struct_name =
                        Some(self.table.symbols.resolve(sd.name).to_string());
                }
            }
            TypeKind::Enum(eidx) => {
                if let Some(ed) = self.table.enums.get(eidx) {
                    self.expected_struct_name =
                        Some(self.table.symbols.resolve(ed.name).to_string());
                }
            }
            _ => {}
        }
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        let prev_exp_transmute = self.expected_transmute_ty;
        self.expected_float_ty = (ty == TypeId::F32).then_some(TypeId::F32);
        self.expected_int_ty = Self::is_64bit_int_ty(ty).then_some(ty);
        self.expected_transmute_ty = (ty != TypeId::UNKNOWN).then_some(ty);
        let mut init = self.parse_sub_expr(0);
        let mut init_stmts = std::mem::take(&mut self.pending_stmts);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expected_transmute_ty = prev_exp_transmute;
        self.expected_struct_name = prev_expected;
        self.pending_stmts = saved_pending;
        let semi = self.expect(TokenKind::Semi, "`;`");
        let full_sp = Span::new(st_tok.span.start, semi.span.end);
        if ty != TypeId::UNKNOWN {
            init = (self.coerce_expected_hook)(self, init, ty, full_sp);
        }
        let decl = ExternStaticDecl {
            local_name,
            link_name: format!("__rux_local_static::{}", qual_name),
            ty,
            is_mut,
            span: full_sp,
        };
        self.table
            .cold
            .pools_mut()
            .ext
            .register_extern_static(decl.clone());
        if !self.mod_stack.is_empty() {
            let short_sym = self.intern_at(name_idx);
            if short_sym != local_name {
                self.table.cold.pools_mut().ext.register_extern_static(ExternStaticDecl {
                    local_name: short_sym,
                    ..decl
                });
            }
        }
        init_stmts.push((StmtView::Return(init), full_sp));
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&init_stmts);
        let init_fn_sym = self
            .table
            .symbols
            .intern(&format!("__rux_static_init::{}", qual_name));
        let fn_idx = self.table.functions.len();
        self.table.functions.push(FunctionDef {
            name: init_fn_sym,
            name_span: name_tok.span,
            params: Vec::new(),
            return_ty: ty,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: full_sp,
        });
        self.table.set_fn_attrs(fn_idx, FnAttrFlags::default());
        self.table.set_fn_param_borrows(fn_idx, Vec::new());
        self.table.set_fn_param_muts(fn_idx, Vec::new());
        self.table.set_fn_ret_borrow(fn_idx, ty.borrow_kind());
    }

    /// Parses unit (`;`), tuple (`(T, ...);`), or braced (`{ f: T, ... }`) struct field bodies.
    pub(in crate::syntax) fn parse_concrete_struct_body(
        &mut self,
        struct_sym: SymbolId,
    ) -> (Vec<ParsedStructField>, Vec<Option<crate::core::BorrowKind>>, Span) {
        if self.peek().kind == TokenKind::Semi {
            let semi = self.advance();
            self.unit_structs.insert(struct_sym);
            return (Vec::new(), Vec::new(), semi.span);
        }
        if self.peek().kind == TokenKind::LParen {
            self.advance(); // `(`
            let mut parsed_fields = Vec::new();
            let mut field_borrows = Vec::new();
            let mut idx = 0usize;
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                let mut field_attrs = ParsedAttrFlags::default();
                while self.peek().kind == TokenKind::Hash {
                    let sp = self.peek().span;
                    let f = self.parse_attribute_flags();
                    field_attrs.merge_from(f, &mut self.errors, sp);
                }
                if self.peek().kind == TokenKind::RParen {
                    break;
                }
                if field_attrs.cfg_disabled {
                    while !self.is_eof()
                        && !matches!(self.peek().kind, TokenKind::Comma | TokenKind::RParen)
                    {
                        self.advance();
                    }
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                    }
                    continue;
                }
                self.skip_visibility();
                let f_tok = self.peek();
                let f_sym = self.table.symbols.intern(&format!("_{}", idx));
                let (raw_ty, mut f_borrow) = self.parse_type_with_borrow_by_hook();
                let mut f_ty = raw_ty;
                if f_borrow.is_none() {
                    f_borrow = f_ty.borrow_kind();
                }
                if f_borrow.is_some() && f_ty.is_explicit_ref() && !f_ty.is_dyn_fat_ptr() {
                    f_ty = f_ty.strip_one_ref();
                }
                parsed_fields.push(ParsedStructField {
                    tok: f_tok,
                    name: f_sym,
                    ty: f_ty,
                    borrow: f_borrow,
                    raw_ty,
                });
                field_borrows.push(f_borrow);
                idx += 1;
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            let rp = self.expect(TokenKind::RParen, "`)`");
            while !self.is_eof() && !matches!(self.peek().kind, TokenKind::Semi | TokenKind::LBrace)
            {
                self.advance();
            }
            let end_sp = if self.peek().kind == TokenKind::Semi {
                self.advance().span
            } else {
                rp.span
            };
            self.tuple_structs.insert(struct_sym);
            return (parsed_fields, field_borrows, end_sp);
        }

        self.expect(TokenKind::LBrace, "`{`");
        let mut parsed_fields = Vec::new();
        let mut field_borrows = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let mut field_attrs = ParsedAttrFlags::default();
            while self.peek().kind == TokenKind::Hash {
                let sp = self.peek().span;
                let f = self.parse_attribute_flags();
                field_attrs.merge_from(f, &mut self.errors, sp);
            }
            if self.peek().kind == TokenKind::RBrace {
                break;
            }
            if field_attrs.cfg_disabled {
                while !self.is_eof()
                    && !matches!(
                        self.peek().kind,
                        TokenKind::Comma | TokenKind::Semi | TokenKind::RBrace
                    )
                {
                    self.advance();
                }
                if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                    self.advance();
                }
                continue;
            }
            self.skip_visibility();
            let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "field name");
            let f_sym = self.intern_at(f_idx);
            self.expect(TokenKind::Colon, "`:`");
            let (raw_ty, mut f_borrow) = self.parse_type_with_borrow_by_hook();
            let mut f_ty = raw_ty;
            if f_borrow.is_none() {
                f_borrow = f_ty.borrow_kind();
            }
            if f_borrow.is_some() && f_ty.is_explicit_ref() && !f_ty.is_dyn_fat_ptr() {
                f_ty = f_ty.strip_one_ref();
            }
            parsed_fields.push(ParsedStructField {
                tok: f_tok,
                name: f_sym,
                ty: f_ty,
                borrow: f_borrow,
                raw_ty,
            });
            field_borrows.push(f_borrow);
            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        (parsed_fields, field_borrows, rb.span)
    }

    /// Parses tuple, struct (`{ f: T, .. }`), or discriminant payload of an enum variant.
    pub(in crate::syntax) fn parse_enum_variant_payload(
        &mut self,
        enum_name: SymbolId,
        var_sym: SymbolId,
        v_tok: Token,
        discr: &mut i32,
    ) -> (Vec<TypeId>, u32) {
        let mut payload_types = Vec::new();
        let mut v_end = v_tok.span.end;
        if self.peek().kind == TokenKind::LParen {
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                payload_types.push(self.parse_elem_ty_by_hook());
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            v_end = self.expect(TokenKind::RParen, "`)`").span.end;
        } else if self.peek().kind == TokenKind::LBrace {
            self.advance();
            let mut field_names = Vec::new();
            while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                while self.peek().kind == TokenKind::Hash {
                    let _ = self.parse_attribute_flags();
                }
                if self.peek().kind == TokenKind::RBrace {
                    break;
                }
                self.skip_visibility();
                let (_, f_idx) = self.expect_idx(TokenKind::Ident, "variant field name");
                let f_sym = self.intern_at(f_idx);
                self.expect(TokenKind::Colon, "`:`");
                let f_ty = self.parse_elem_ty_by_hook();
                field_names.push(f_sym);
                payload_types.push(f_ty);
                if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                    self.advance();
                }
            }
            v_end = self.expect(TokenKind::RBrace, "`}`").span.end;
            self.enum_variant_fields
                .insert((enum_name, var_sym), field_names);
        } else if self.peek().kind == TokenKind::Eq {
            self.advance();
            let d_tok = self.advance();
            if let TokenKind::IntLit(v) = d_tok.kind {
                *discr = v;
                v_end = d_tok.span.end;
            }
        }
        (payload_types, v_end)
    }

    /// Parses and evaluates a constant array length expression (`[T; LEN]` or `[v; LEN]`).
    pub(in crate::syntax) fn parse_const_array_len(&mut self) -> u32 {
        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        let expr = self.parse_sub_expr(0);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        let val = self.eval_const_len_expr(expr);
        val.clamp(1, u32::MAX as u64) as u32
    }

    fn eval_const_len_expr(&self, expr: ExprId) -> u64 {
        let Some((view, _)) = self.table.pod.expr_node(expr) else {
            return 1;
        };
        match view {
            ExprView::IntLit(n) if n >= 0 => n as u64,
            ExprView::Int64Lit { pool_idx, .. } => self
                .table
                .cold
                .const64_bits(Const64Kind::Int, pool_idx)
                .unwrap_or(1),
            ExprView::Cast { expr: inner, .. } => self.eval_const_len_expr(inner),
            ExprView::Var(sym) => {
                if let Some(&(bits, _)) = self.const_int64_values.get(&sym) {
                    return bits;
                }
                if let Some(&v) = self.const_values.get(&sym) {
                    return v.max(0) as u64;
                }
                let raw = self.table.symbols.resolve(sym);
                if let Some(short) = raw.rsplit("::").next() {
                    if let Some(short_sym) = self.find_interned_sym(short) {
                        if let Some(&(bits, _)) = self.const_int64_values.get(&short_sym) {
                            return bits;
                        }
                        if let Some(&v) = self.const_values.get(&short_sym) {
                            return v.max(0) as u64;
                        }
                    }
                }
                1
            }
            ExprView::Binary { op, lhs, rhs } => {
                let l = self.eval_const_len_expr(lhs);
                let r = self.eval_const_len_expr(rhs);
                match op {
                    BinaryOp::Add => l.saturating_add(r),
                    BinaryOp::Sub => l.saturating_sub(r),
                    BinaryOp::Mul => l.saturating_mul(r),
                    BinaryOp::Div | BinaryOp::UDiv => if r != 0 { l / r } else { 1 },
                    BinaryOp::Rem | BinaryOp::URem => if r != 0 { l % r } else { 0 },
                    BinaryOp::Shl => l.wrapping_shl((r as u32) & 63),
                    BinaryOp::Shr | BinaryOp::UShr => l.wrapping_shr((r as u32) & 63),
                    BinaryOp::BitAnd => l & r,
                    BinaryOp::BitOr => l | r,
                    BinaryOp::BitXor => l ^ r,
                    _ => self.eval_const64_hook.map(|h| h(self, expr)).unwrap_or(0),
                }
            }
            _ => self.eval_const64_hook.map(|h| h(self, expr)).unwrap_or(0),
        }
    }

    fn find_interned_sym(&self, target: &str) -> Option<SymbolId> {
        self.const_int64_values
            .keys()
            .chain(self.const_values.keys())
            .find(|&&s| self.table.symbols.resolve(s) == target)
            .copied()
    }

    /// Parses `{ field: value, shorthand, ... }` for a struct enum variant constructor.
    pub(in crate::syntax) fn parse_enum_struct_variant_init(
        &mut self,
        enum_name: SymbolId,
        variant_sym: SymbolId,
        start_span: Span,
    ) -> ExprId {
        self.advance(); // `{`
        let expected_fields = self
            .enum_variant_fields
            .get(&(enum_name, variant_sym))
            .cloned()
            .unwrap_or_default();
        let expected_tys: Vec<TypeId> = self
            .lookup_enum(enum_name)
            .and_then(|(_, ed)| ed.variants.iter().find(|v| v.name == variant_sym))
            .map(|v| v.payload_types.clone())
            .unwrap_or_default();

        let mut provided: Vec<(SymbolId, ExprId)> = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::DotDot {
                let dd = self.advance();
                let parse_expr = self.parse_expr_hook;
                let base_e = parse_expr(self, 0);
                let base_sp = self.span_of(base_e);
                let fru_sym = self.fresh_synth_sym("vfru");
                self.pending_stmts.push((
                    StmtView::Let {
                        name: fru_sym,
                        mutable: false,
                        ty: TypeId::UNKNOWN,
                        init: base_e,
                    },
                    Span::new(dd.span.start, base_sp.end),
                ));
                for &f_sym in &expected_fields {
                    if !provided.iter().any(|&(k, _)| k == f_sym) {
                        let bvar = self.table.pod.push_expr(ExprView::Var(fru_sym), dd.span);
                        let facc = self.table.pod.push_expr(
                            ExprView::FieldAccess { base: bvar, field: f_sym },
                            dd.span,
                        );
                        provided.push((f_sym, facc));
                    }
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                break;
            }
            let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "variant field initializer");
            let f_sym = self.intern_at(f_idx);
            let f_ty = expected_fields
                .iter()
                .position(|&s| s == f_sym)
                .and_then(|pos| expected_tys.get(pos).copied());
            let val = if self.peek().kind == TokenKind::Colon {
                self.advance();
                let prev_exp_float = self.expected_float_ty;
                let prev_exp_int = self.expected_int_ty;
                self.expected_float_ty = (f_ty == Some(TypeId::F32)).then_some(TypeId::F32);
                self.expected_int_ty = f_ty.filter(|&t| Self::is_64bit_int_ty(t));
                let v = self.parse_sub_expr(0);
                self.expected_float_ty = prev_exp_float;
                self.expected_int_ty = prev_exp_int;
                v
            } else {
                self.table.pod.push_expr(ExprView::Var(f_sym), f_tok.span)
            };
            let val = if let Some(fty) = f_ty {
                let hook = self.coerce_expected_hook;
                hook(self, val, fty, self.span_of(val))
            } else {
                val
            };
            provided.push((f_sym, val));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        let ordered: Vec<ExprId> = if expected_fields.is_empty() {
            provided.into_iter().map(|(_, e)| e).collect()
        } else {
            expected_fields
                .iter()
                .map(|&f_sym| {
                    provided
                        .iter()
                        .find(|&&(k, _)| k == f_sym)
                        .map(|&(_, e)| e)
                        .unwrap_or_else(|| self.table.pod.push_expr(ExprView::IntLit(0), start_span))
                })
                .collect()
        };
        let (list_start, len) = self.table.pod.push_expr_list(&ordered);
        self.table.pod.push_expr(
            ExprView::EnumInit {
                enum_name,
                variant: variant_sym,
                list_start,
                payload_len: len.min(255) as u8,
            },
            Span::new(start_span.start, rb.span.end),
        )
    }

    /// Returns `true` when the cursor is at `{ ... }` structured like a struct literal.
    pub(in crate::syntax) fn looks_like_struct_lit_brace(&self) -> bool {
        if self.disallow_unknown_struct_lit || self.peek().kind != TokenKind::LBrace {
            return false;
        }
        match self.peek_n(1).kind {
            TokenKind::RBrace | TokenKind::DotDot => true,
            TokenKind::Ident => matches!(
                self.peek_n(2).kind,
                TokenKind::Colon | TokenKind::Comma | TokenKind::RBrace
            ),
            _ => false,
        }
    }

    /// Parses a block-local `enum Name { ... }` declaration inside a function body.
    pub(in crate::syntax) fn parse_local_enum_in_block(&mut self) {
        let kw = self.expect(TokenKind::KwEnum, "`enum`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "enum name");
        let raw_name = self.lex_at(name_idx).to_string();
        let eidx = self.table.enums.len();
        let qual_name = format!("__local_{}_{}", eidx, raw_name);
        let name = self.table.symbols.intern(&qual_name);
        self.table.enums.push(EnumDef {
            name,
            name_span: name_tok.span,
            variants: Vec::new(),
            max_payload_slots: 0,
            total_slots: 1,
            span: name_tok.span,
        });
        self.mod_local_enums.insert(raw_name, eidx);
        self.skip_angle_args();
        self.expect(TokenKind::LBrace, "`{`");
        let mut variants = Vec::new();
        let mut max_payload_slots = 0u32;
        let mut discr = 0i32;
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            while self.peek().kind == TokenKind::Hash {
                let _ = self.parse_attribute_flags();
            }
            if self.peek().kind == TokenKind::RBrace {
                break;
            }
            let (v_tok, v_idx) = self.expect_idx(TokenKind::Ident, "enum variant");
            let v_sym = self.intern_at(v_idx);
            let (payload_types, v_end) =
                self.parse_enum_variant_payload(name, v_sym, v_tok, &mut discr);
            let p_slots: u32 = payload_types.iter().map(|&t| self.type_slots(t)).sum();
            if p_slots > max_payload_slots {
                max_payload_slots = p_slots;
            }
            variants.push(EnumVariantDef {
                name: v_sym,
                name_span: v_tok.span,
                discriminant: discr,
                payload_types,
                span: Span::new(v_tok.span.start, v_end),
            });
            discr += 1;
            if matches!(self.peek().kind, TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        let total_slots = 1 + max_payload_slots;
        self.table.enums[eidx] = EnumDef {
            name,
            name_span: name_tok.span,
            variants,
            max_payload_slots,
            total_slots,
            span: Span::new(kw.span.start, rb.span.end),
        };
    }

    /// Parses a block-local `struct Name ...` declaration inside a function body.
    pub(in crate::syntax) fn parse_local_struct_in_block(&mut self) {
        let kw = self.expect(TokenKind::KwStruct, "`struct`");
        let (name_tok, name_idx) = self.expect_idx(TokenKind::Ident, "struct name");
        let raw_name = self.lex_at(name_idx).to_string();
        let sidx = self.table.structs.len();
        let qual_name = format!("__local_{}_{}", sidx, raw_name);
        let name = self.table.symbols.intern(&qual_name);
        self.table.structs.push(StructDef {
            name,
            name_span: name_tok.span,
            fields: Vec::new(),
            size_bytes: 0,
            align_bytes: 1,
            total_slots: 0,
            is_copy: false,
            span: name_tok.span,
        });
        self.mod_local_structs.insert(raw_name, sidx);
        self.skip_angle_args();
        let (parsed_fields, field_borrows, end_sp) = self.parse_concrete_struct_body(name);
        self.finalize_struct_def(
            sidx,
            name,
            name_tok.span,
            Span::new(kw.span.start, end_sp.end),
            false,
            ReprSpec::of(ReprKind::Rust),
            &parsed_fields,
            field_borrows,
        );
    }

    /// Skips a block-local `use ...;` declaration inside a function body.
    pub(in crate::syntax) fn skip_local_use_in_block(&mut self) {
        self.advance(); // `use`
        while !self.is_eof() && self.peek().kind != TokenKind::Semi {
            self.advance();
        }
        if self.peek().kind == TokenKind::Semi {
            self.advance();
        }
    }

    /// Parses a tuple struct constructor call `Name(args...)` when `name` refers to a tuple struct.
    pub(in crate::syntax) fn try_parse_tuple_struct_call(
        &mut self,
        name: &str,
        explicit_targs: &[String],
        tok_span: Span,
    ) -> Option<ExprId> {
        let mut resolved_name = name.to_string();
        if !explicit_targs.is_empty() && self.generic_templates.contains_key(name) {
            if let Some(mangled) = self.ensure_mono_hook.and_then(|h| h(self, name, explicit_targs)) {
                resolved_name = mangled;
            }
        }
        let sdef = self
            .lookup_struct_by_name(&resolved_name)
            .or_else(|| resolved_name.rsplit_once("::").and_then(|(_, s)| self.lookup_struct_by_name(s)))
            .map(|(_, d)| d.clone())?;
        let is_tuple_struct = self.tuple_structs.contains(&sdef.name)
            || (!sdef.fields.is_empty() && sdef.fields.iter().enumerate().all(|(i, f)| self.table.symbols.resolve(f.name) == format!("_{}", i)));
        if !is_tuple_struct {
            return None;
        }
        let expected_tys: Vec<TypeId> = sdef.fields.iter().map(|f| f.ty).collect();
        let (mut args, end_p) = self.parse_paren_args_with_expected(&expected_tys);
        self.coerce_args_by_hook(&mut args, &expected_tys);
        let (list_start, list_len) = self.table.pod.push_expr_list(&args);
        Some(self.table.pod.push_expr(ExprView::StructInit { struct_name: sdef.name, list_start, list_len }, Span::new(tok_span.start, end_p)))
    }

    /// Resolves a path or identifier to a declared `const` value or unit struct constructor.
    pub(in crate::syntax) fn try_resolve_const_or_unit_struct(
        &mut self,
        full_name: &str,
        segs: &[String],
        span: Span,
    ) -> Option<ExprId> {
        if segs.len() == 2 {
            let k = format!("{}::{}", segs[0], segs[1]);
            match k.as_str() {
                "u8::MIN" | "u16::MIN" | "u32::MIN" => return Some(self.table.pod.push_expr(ExprView::IntLit(0), span)),
                "u8::MAX" => return Some(self.table.pod.push_expr(ExprView::IntLit(u8::MAX as i32), span)),
                "u16::MAX" => return Some(self.table.pod.push_expr(ExprView::IntLit(u16::MAX as i32), span)),
                "u32::MAX" => return Some(self.push_int64_expr(u32::MAX as u64, TypeId::U32, span)),
                "u64::MIN" | "usize::MIN" => return Some(self.push_int64_expr(0, if segs[0] == "u64" { TypeId::U64 } else { TypeId::USIZE }, span)),
                "u64::MAX" => return Some(self.push_int64_expr(u64::MAX, TypeId::U64, span)),
                "usize::MAX" => return Some(self.push_int64_expr(usize::MAX as u64, TypeId::USIZE, span)),
                "i8::MIN" => return Some(self.table.pod.push_expr(ExprView::IntLit(i8::MIN as i32), span)),
                "i8::MAX" => return Some(self.table.pod.push_expr(ExprView::IntLit(i8::MAX as i32), span)),
                "i16::MIN" => return Some(self.table.pod.push_expr(ExprView::IntLit(i16::MIN as i32), span)),
                "i16::MAX" => return Some(self.table.pod.push_expr(ExprView::IntLit(i16::MAX as i32), span)),
                "i32::MIN" => return Some(self.table.pod.push_expr(ExprView::IntLit(i32::MIN), span)),
                "i32::MAX" => return Some(self.table.pod.push_expr(ExprView::IntLit(i32::MAX), span)),
                "i64::MIN" => return Some(self.push_int64_expr(i64::MIN as u64, TypeId::I64, span)),
                "i64::MAX" => return Some(self.push_int64_expr(i64::MAX as u64, TypeId::I64, span)),
                "isize::MIN" => return Some(self.push_int64_expr(isize::MIN as u64, TypeId::ISIZE, span)),
                "isize::MAX" => return Some(self.push_int64_expr(isize::MAX as u64, TypeId::ISIZE, span)),
                "char::REPLACEMENT_CHARACTER" => return Some(self.table.pod.push_expr(ExprView::IntLit(char::REPLACEMENT_CHARACTER as i32), span)),
                "char::MAX" => return Some(self.table.pod.push_expr(ExprView::IntLit(char::MAX as i32), span)),
                "u8::BITS" | "i8::BITS" => return Some(self.table.pod.push_expr(ExprView::IntLit(8), span)),
                "u16::BITS" | "i16::BITS" => return Some(self.table.pod.push_expr(ExprView::IntLit(16), span)),
                "u32::BITS" | "i32::BITS" => return Some(self.table.pod.push_expr(ExprView::IntLit(32), span)),
                "u64::BITS" | "i64::BITS" | "usize::BITS" | "isize::BITS" => return Some(self.table.pod.push_expr(ExprView::IntLit(64), span)),
                _ => {}
            }
        }
        let mut candidates = vec![full_name.to_string(), segs.join("::")];
        if let Some(short) = segs.last() {
            if segs.len() >= 2 {
                candidates.push(format!("{}::{}", segs[segs.len() - 2], short));
            }
            candidates.push(short.clone());
        }
        for cand in &candidates {
            let csym = self.table.symbols.intern(cand);
            if let Some(&(bits, cty)) = self.const_int64_values.get(&csym) {
                return Some(self.push_int64_expr(bits, cty, span));
            }
            if let Some(&val) = self.const_values.get(&csym) {
                return Some(self.table.pod.push_expr(ExprView::IntLit(val), span));
            }
            if let Some(sval) = self.const_str_values.get(&csym).cloned() {
                let ssym = self.table.symbols.intern(&sval);
                return Some(self.table.pod.push_expr(ExprView::StrLit(ssym), span));
            }
            if cand.contains("::") || segs.len() == 1 {
                if let Some(&ceid) = self.const_exprs.get(&csym) {
                    return Some(ceid);
                }
            }
        }
        if let Some((_, def)) = self.lookup_struct_by_name(full_name).or_else(|| {
            full_name
                .rsplit_once("::")
                .and_then(|(_, short)| self.lookup_struct_by_name(short))
        }) {
            if self.unit_structs.contains(&def.name) && def.fields.is_empty() {
                let sname = def.name;
                return Some(self.table.pod.push_expr(
                    ExprView::StructInit {
                        struct_name: sname,
                        list_start: 0,
                        list_len: 0,
                    },
                    span,
                ));
            }
        }
        None
    }

    /// Resolves an unqualified identifier to a unit struct value if it is not shadowed.
    pub(in crate::syntax) fn try_resolve_unit_struct_ident(
        &mut self,
        name: &str,
        span: Span,
    ) -> Option<ExprId> {
        let (_, def) = self.lookup_struct_by_name(name)?;
        if self.unit_structs.contains(&def.name) && def.fields.is_empty() {
            let sname = def.name;
            return Some(self.table.pod.push_expr(
                ExprView::StructInit {
                    struct_name: sname,
                    list_start: 0,
                    list_len: 0,
                },
                span,
            ));
        }
        None
    }

    /// Builds an assignment statement from a parsed l-value expression for `match` arm bodies.
    pub(in crate::syntax) fn build_match_arm_assign_stmt(
        &mut self,
        lhs: ExprId,
        op_kind: TokenKind,
        rhs: ExprId,
        sp: Span,
    ) -> StmtView {
        let compound_op = match op_kind {
            TokenKind::PlusEq => Some(BinaryOp::Add),
            TokenKind::MinusEq => Some(BinaryOp::Sub),
            TokenKind::StarEq => Some(BinaryOp::Mul),
            TokenKind::SlashEq => Some(BinaryOp::Div),
            TokenKind::PercentEq => Some(BinaryOp::Rem),
            TokenKind::AmpEq => Some(BinaryOp::BitAnd),
            TokenKind::PipeEq => Some(BinaryOp::BitOr),
            TokenKind::CaretEq => Some(BinaryOp::BitXor),
            TokenKind::ShlEq => Some(BinaryOp::Shl),
            TokenKind::ShrEq => Some(BinaryOp::Shr),
            _ => None,
        };
        let value = if let Some(bop) = compound_op {
            self.table.pod.push_expr(ExprView::Binary { op: bop, lhs, rhs }, sp)
        } else {
            rhs
        };
        match self.table.pod.expr_node(lhs).map(|(v, _)| v) {
            Some(ExprView::Var(target)) => StmtView::Assign { target, value },
            Some(ExprView::Deref(inner)) => {
                if let Some((ExprView::Var(t), _)) = self.table.pod.expr_node(inner) {
                    StmtView::DerefAssign { target: t, value }
                } else {
                    StmtView::RawDerefAssign { ptr_expr: inner, value }
                }
            }
            Some(ExprView::FieldAccess { base, field }) => {
                if let Some((ExprView::Var(b_sym), _)) = self.table.pod.expr_node(base) {
                    StmtView::FieldAssign { base: b_sym, field, value }
                } else {
                    StmtView::PathFieldAssign { target_expr: lhs, value }
                }
            }
            Some(ExprView::ArrayIndex { base, index }) => {
                StmtView::IndexAssign { base, index, value }
            }
            Some(ExprView::SliceIndex { base, index }) => {
                if let Some((ExprView::Var(b_sym), _)) = self.table.pod.expr_node(base) {
                    StmtView::IndexAssign { base: b_sym, index, value }
                } else {
                    StmtView::PathFieldAssign { target_expr: lhs, value }
                }
            }
            _ => StmtView::PathFieldAssign { target_expr: lhs, value },
        }
    }

    /// Parses a recursive `for` loop binding pattern supporting `&`, `mut`, `_`, and nested tuples.
    pub(in crate::syntax) fn parse_for_pat(&mut self) -> (ForPat, Span) {
        let start = self.peek().span.start;
        while matches!(
            self.peek().kind,
            TokenKind::Amp | TokenKind::AmpAmp | TokenKind::KwMut
        ) {
            self.advance();
        }
        if self.peek().kind == TokenKind::LParen {
            self.advance();
            let mut items = Vec::new();
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                let (sub, _) = self.parse_for_pat();
                items.push(sub);
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            let rp = self.expect(TokenKind::RParen, "`)`");
            return (ForPat::Tuple(items), Span::new(start, rp.span.end));
        }
        if self.peek().kind == TokenKind::Ident && self.peek_lex() == "_" {
            let tok = self.advance();
            return (ForPat::Wild, Span::new(start, tok.span.end));
        }
        let (tok, idx) = self.expect_idx(TokenKind::Ident, "loop variable");
        (ForPat::Ident(self.intern_at(idx)), Span::new(start, tok.span.end))
    }

    /// Emits destructuring `let` statements for a `ForPat` rooted at `root_sym: root_ty`.
    pub(in crate::syntax) fn emit_for_pat_destructure(
        &mut self,
        pat: &ForPat,
        root_sym: SymbolId,
        root_ty: TypeId,
        span: Span,
        binds: &mut Vec<(SymbolId, TypeId, bool)>,
        out: &mut Vec<(StmtView, Span)>,
    ) {
        match pat {
            ForPat::Wild => {}
            ForPat::Ident(sym) => {
                let borrowed = !self.is_copy_type_syntax(root_ty);
                binds.push((*sym, root_ty, borrowed));
                let init = self.table.pod.push_expr(ExprView::Var(root_sym), span);
                out.push((
                    StmtView::Let { name: *sym, mutable: false, ty: root_ty, init },
                    span,
                ));
            }
            ForPat::Tuple(elems) => {
                let sub_tys: Vec<TypeId> = root_ty
                    .strip_ref()
                    .tuple_idx()
                    .and_then(|tidx| self.table.cold.tuple_meta(tidx))
                    .map(|m| m.elem_types.clone())
                    .unwrap_or_default();
                let root_is_borrowed = root_ty.is_explicit_ref() || self.ref_params.contains(&root_sym);
                let borrow_kind = root_ty.borrow_kind().unwrap_or(BorrowKind::Shared);
                for (i, sub) in elems.iter().enumerate() {
                    if matches!(sub, ForPat::Wild) {
                        continue;
                    }
                    let sub_ty = sub_tys.get(i).copied().unwrap_or(TypeId::I32);
                    let fld = self.table.symbols.intern(&format!("_{}", i));
                    let borrow_field =
                        root_is_borrowed && !self.is_copy_type_syntax(sub_ty) && !sub_ty.is_explicit_ref();
                    let (bind_ty, borrowed, init) = if borrow_field {
                        let ref_ty = TypeId::ref_of_elem(sub_ty, borrow_kind);
                        let bf = self.table.pod.push_expr(
                            ExprView::BorrowField { kind: borrow_kind, base: root_sym, field: fld },
                            span,
                        );
                        (ref_ty, true, bf)
                    } else {
                        let base_e = self.table.pod.push_expr(ExprView::Var(root_sym), span);
                        let fa = self.table.pod.push_expr(
                            ExprView::FieldAccess { base: base_e, field: fld },
                            span,
                        );
                        (sub_ty, !self.is_copy_type_syntax(sub_ty), fa)
                    };
                    match sub {
                        ForPat::Ident(sym) => {
                            binds.push((*sym, bind_ty, borrowed));
                            out.push((
                                StmtView::Let { name: *sym, mutable: false, ty: bind_ty, init },
                                span,
                            ));
                        }
                        ForPat::Tuple(_) => {
                            let tmp = self.fresh_synth_sym("for_sub");
                            if borrowed {
                                binds.push((tmp, bind_ty, true));
                            }
                            out.push((
                                StmtView::Let { name: tmp, mutable: false, ty: bind_ty, init },
                                span,
                            ));
                            self.emit_for_pat_destructure(sub, tmp, bind_ty, span, binds, out);
                        }
                        ForPat::Wild => {}
                    }
                }
            }
        }
    }

    /// Lowers `(lo..hi).contains(&x)` / `(lo..=hi).contains(&x)` to bounded comparisons.
    pub(in crate::syntax) fn try_lower_range_contains(
        &mut self,
        recv: ExprId,
        arg: ExprId,
        sp: Span,
    ) -> Option<ExprId> {
        let Some((ExprView::Call { callee, list_start, arg_count }, _)) = self.table.pod.expr_node(recv) else {
            return None;
        };
        let cname = self.table.symbols.resolve(callee);
        let inclusive = match cname {
            "__rux_range" => false,
            "__rux_range_inclusive" => true,
            _ => return None,
        };
        if arg_count != 2 {
            return None;
        }
        let bounds = self.table.pod.expr_list(list_start, arg_count);
        let (lo, hi) = (bounds[0], bounds[1]);
        let val_expr = match self.table.pod.expr_node(arg).map(|(v, _)| v) {
            Some(ExprView::Borrow { target, .. }) => self.table.pod.push_expr(ExprView::Var(target), sp),
            _ => arg,
        };
        let val_sym = match self.table.pod.expr_node(val_expr).map(|(v, _)| v) {
            Some(ExprView::Var(s)) => s,
            _ => {
                let s = self.fresh_synth_sym("rng_v");
                self.pending_stmts.push((
                    StmtView::Let { name: s, mutable: false, ty: TypeId::UNKNOWN, init: val_expr },
                    sp,
                ));
                s
            }
        };
        let v1 = self.table.pod.push_expr(ExprView::Var(val_sym), sp);
        let v2 = self.table.pod.push_expr(ExprView::Var(val_sym), sp);
        let c1 = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Le, lhs: lo, rhs: v1 }, sp);
        let hi_op = if inclusive { BinaryOp::Le } else { BinaryOp::Lt };
        let c2 = self.table.pod.push_expr(ExprView::Binary { op: hi_op, lhs: v2, rhs: hi }, sp);
        Some(crate::syntax::sugar::build_short_circuit_expr(&mut self.table, false, c1, c2, sp, sp))
    }

    /// Infers the yielded element type of an iterator chain expression (`iter()`, `enumerate()`, etc.).
    pub(in crate::syntax) fn infer_iter_stream_elem_ty(&mut self, expr: ExprId, span: Span) -> Option<TypeId> {
        let Some((ExprView::Call { callee, list_start, arg_count }, _)) = self.table.pod.expr_node(expr) else {
            return None;
        };
        if arg_count == 0 {
            return None;
        }
        let cname = self.table.symbols.resolve(callee);
        let method = cname.rsplit("::").next().unwrap_or(cname);
        let args = self.table.pod.expr_list(list_start, arg_count).to_vec();
        let recv = args[0];
        match method {
            "iter" | "iter_mut" | "into_iter" => {
                let rty = self.resolve_elem_expr_type_preserving_borrow(recv).or_else(|| self.resolve_expr_type(recv))?;
                match rty.strip_ref().classify() {
                    TypeKind::Vec(et) | TypeKind::Array(et, _) => Some(et),
                    TypeKind::ArrayI32(_) => Some(TypeId::I32),
                    TypeKind::Map(k, v) => Some(self.intern_tuple_type(vec![k, v], span)),
                    _ => rty.strip_ref().slice_elem_ty(),
                }
            }
            "enumerate" => {
                let inner = self.infer_iter_stream_elem_ty(recv, span)?;
                Some(self.intern_tuple_type(vec![TypeId::USIZE, inner], span))
            }
            "zip" if args.len() >= 2 => {
                let ta = self.infer_iter_stream_elem_ty(recv, span)?;
                let tb = self.infer_iter_stream_elem_ty(args[1], span)
                    .or_else(|| match self.resolve_expr_type(args[1])?.strip_ref().classify() {
                        TypeKind::Vec(et) | TypeKind::Array(et, _) => Some(et),
                        TypeKind::ArrayI32(_) => Some(TypeId::I32),
                        _ => None,
                    })?;
                Some(self.intern_tuple_type(vec![ta, tb], span))
            }
            "filter" | "copied" | "cloned" | "take" | "skip" | "rev" | "step_by" | "inspect" => {
                self.infer_iter_stream_elem_ty(recv, span)
            }
            _ => None,
        }
    }

    /// Computes expected closure parameter types for `Option`/`Result` and iterator combinators.
    pub(in crate::syntax) fn infer_enum_combinator_expected_params(
        &mut self,
        expr: ExprId,
        recv_ty: Option<TypeId>,
        mname: &str,
        span: Span,
    ) -> Vec<TypeId> {
        let is_err_cb = matches!(mname, "map_err" | "or_else" | "unwrap_or_else");
        let payload_ty_opt = recv_ty
            .and_then(|t| {
                let TypeKind::Enum(eidx) = t.strip_ref().classify() else {
                    return None;
                };
                let ed = self.table.enums.get(eidx)?;
                ed.variants
                    .iter()
                    .find(|v| {
                        let vn = self.table.symbols.resolve(v.name);
                        if is_err_cb { vn == "Err" } else { vn == "Some" || vn == "Ok" }
                    })
                    .and_then(|v| v.payload_types.first().copied())
            })
            .or_else(|| {
                if matches!(mname, "sort_by_key" | "sort_by" | "retain") {
                    recv_ty.and_then(|t| match t.strip_ref().classify() {
                        TypeKind::Vec(et) | TypeKind::Array(et, _) => Some(et),
                        TypeKind::ArrayI32(_) => Some(TypeId::I32),
                        _ => None,
                    })
                } else if matches!(
                    mname,
                    "any" | "all" | "find" | "position" | "rposition" | "filter" | "map"
                        | "for_each" | "filter_map" | "flat_map" | "take_while"
                ) {
                    self.infer_iter_stream_elem_ty(expr, span)
                        .or_else(|| recv_ty.and_then(|t| t.strip_ref().slice_elem_ty()))
                } else {
                    None
                }
            });
        if let Some(pt) = payload_ty_opt {
            let eff_pt = if matches!(
                mname,
                "find" | "position" | "any" | "all" | "take_while" | "sort_by_key" | "sort_by" | "retain"
            ) {
                let is_mut = match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                    Some(ExprView::Call { callee, .. }) => self.table.symbols.resolve(callee).ends_with("iter_mut"),
                    _ => false,
                };
                if pt.is_explicit_ref() {
                    pt
                } else {
                    TypeId::ref_of_elem(pt, if is_mut { BorrowKind::Mutable } else { BorrowKind::Shared })
                }
            } else {
                pt
            };
            let fptr_ty = self.table.cold.intern_fn_ptr(crate::core::cold_meta::FnPtrSig {
                param_types: if mname == "sort_by" { vec![eff_pt, eff_pt] } else { vec![eff_pt] },
                return_ty: TypeId::UNKNOWN,
                is_unsafe: false,
                hrtb_lifetimes: Vec::new(),
                span,
            });
            if matches!(mname, "map_or" | "map_or_else") {
                vec![TypeId::UNKNOWN, fptr_ty]
            } else {
                vec![fptr_ty]
            }
        } else {
            Vec::new()
        }
    }
}

/// Recursive binding pattern parsed in a `for` header.
#[derive(Clone, Debug)]
pub(in crate::syntax) enum ForPat {
    Wild,
    Ident(SymbolId),
    Tuple(Vec<ForPat>),
}
