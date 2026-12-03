//! Parsers and lowering helpers for `core::arch::asm!` inline assembly and
//! `core::sync::atomic` types, `Ordering` constants, constructors, and fences.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`,
//! `macro_exp::legacy_builtin`, `state`, `parser`, and `types`.

use crate::core::cold_meta::{AsmDir, AsmOperand, AsmOptions, InlineAsmSpec};
use crate::core::pod_ast::ExprView;
use crate::core::{ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::TokenKind;
use crate::syntax::macro_exp::legacy_builtin::unescape_rust_str;
use crate::syntax::state::{ParseError, PodParser};

impl<'a> PodParser<'a> {
    fn strip_atomic_module_prefix(path: &str) -> &str {
        path.strip_prefix("core::sync::atomic::")
            .or_else(|| path.strip_prefix("std::sync::atomic::"))
            .or_else(|| path.strip_prefix("atomic::"))
            .unwrap_or(path)
    }

    fn ordering_code_by_name(variant: &str) -> Option<i32> {
        match variant {
            "Relaxed" => Some(0),
            "Acquire" => Some(1),
            "Release" => Some(2),
            "AcqRel" => Some(3),
            "SeqCst" => Some(4),
            _ => None,
        }
    }

    fn atomic_inner_by_type_name(short_ty: &str) -> Option<TypeId> {
        match short_ty {
            "AtomicBool" => Some(TypeId::BOOL),
            "AtomicI32" => Some(TypeId::I32),
            "AtomicU32" => Some(TypeId::U32),
            "AtomicI64" => Some(TypeId::I64),
            "AtomicU64" => Some(TypeId::U64),
            "AtomicIsize" => Some(TypeId::ISIZE),
            "AtomicUsize" => Some(TypeId::USIZE),
            _ => None,
        }
    }

    fn is_atomic_type_name(short_ty: &str) -> bool {
        short_ty == "AtomicPtr" || Self::atomic_inner_by_type_name(short_ty).is_some()
    }

    fn is_atomic_method_name(method: &str) -> bool {
        matches!(
            method,
            "load"
                | "store"
                | "swap"
                | "fetch_add"
                | "fetch_sub"
                | "fetch_and"
                | "fetch_or"
                | "fetch_xor"
                | "compare_exchange"
                | "compare_exchange_weak"
                | "into_inner"
        )
    }

    fn emit_ordering_const(&mut self, code: i32, span: Span) -> ExprId {
        let code_expr = self.table.pod.push_expr(ExprView::IntLit(code), span);
        self.table.pod.push_expr(
            ExprView::Cast {
                expr: code_expr,
                ty: TypeId::ORDERING,
            },
            span,
        )
    }

    pub(super) fn try_lower_atomic_unqualified(
        &mut self,
        ident: &str,
        start_span: Span,
    ) -> Option<ExprId> {
        let aliased = self
            .use_aliases
            .get(ident)
            .cloned()
            .unwrap_or_else(|| ident.to_string());
        if matches!(
            aliased.as_str(),
            "asm" | "core::arch::asm" | "std::arch::asm"
        ) && self.peek().kind == TokenKind::Bang
            && matches!(
                self.peek_n(1).kind,
                TokenKind::LParen | TokenKind::LBrace | TokenKind::LBracket
            )
        {
            return Some(self.parse_inline_asm_expr(start_span));
        }

        if self.peek().kind == TokenKind::LParen
            && matches!(
                aliased.as_str(),
                "core::sync::atomic::fence"
                    | "std::sync::atomic::fence"
                    | "core::sync::atomic::compiler_fence"
                    | "std::sync::atomic::compiler_fence"
            )
        {
            let is_compiler = aliased.ends_with("compiler_fence");
            let (args, end_p) = self.parse_paren_args_with_expected(&[TypeId::ORDERING]);
            let callee = self.table.symbols.intern(if is_compiler {
                "atomic::compiler_fence"
            } else {
                "atomic::fence"
            });
            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                Span::new(start_span.start, end_p),
            ));
        }

        if let Some(variant) = aliased
            .strip_prefix("core::sync::atomic::Ordering::")
            .or_else(|| aliased.strip_prefix("std::sync::atomic::Ordering::"))
        {
            if let Some(code) = Self::ordering_code_by_name(variant) {
                return Some(self.emit_ordering_const(code, start_span));
            }
        }
        None
    }

    pub(super) fn try_lower_atomic_path_expr(
        &mut self,
        joined: &str,
        explicit_targs: &[String],
        start_span: Span,
        last_end: u32,
    ) -> Option<ExprId> {
        if matches!(
            joined,
            "core::arch::asm" | "std::arch::asm" | "arch::asm" | "asm"
        ) && self.peek().kind == TokenKind::Bang
            && matches!(
                self.peek_n(1).kind,
                TokenKind::LParen | TokenKind::LBrace | TokenKind::LBracket
            )
        {
            return Some(self.parse_inline_asm_expr(start_span));
        }

        let rel = Self::strip_atomic_module_prefix(joined);
        if let Some(variant) = rel.strip_prefix("Ordering::") {
            let has_explicit_atomic_pfx = rel.len() < joined.len();
            if (has_explicit_atomic_pfx || self.lookup_enum_by_name("Ordering").is_none())
                && Self::ordering_code_by_name(variant).is_some()
            {
                let code = Self::ordering_code_by_name(variant).unwrap_or(0);
                return Some(self.emit_ordering_const(code, Span::new(start_span.start, last_end)));
            }
        }

        if self.peek().kind != TokenKind::LParen {
            return None;
        }

        if matches!(rel, "fence" | "compiler_fence") {
            let (args, end_p) = self.parse_paren_args_with_expected(&[TypeId::ORDERING]);
            let callee = self.table.symbols.intern(if rel == "compiler_fence" {
                "atomic::compiler_fence"
            } else {
                "atomic::fence"
            });
            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                Span::new(start_span.start, end_p),
            ));
        }

        let (ty_part, method_part) = rel.rsplit_once("::")?;
        let short_ty = Self::strip_atomic_module_prefix(ty_part);
        if !Self::is_atomic_type_name(short_ty) {
            return None;
        }

        if method_part == "new" {
            let expected_arg_ty = if short_ty == "AtomicPtr" {
                if explicit_targs.len() == 1 {
                    let inner = self.parse_type_from_str(&explicit_targs[0]);
                    Some(TypeId::raw_ptr_of(inner, true))
                } else {
                    self.expected_atomic_ty
                        .and_then(|t| t.atomic_info().map(|(ptr_ty, _)| ptr_ty))
                }
            } else {
                Self::atomic_inner_by_type_name(short_ty)
            };
            let expected_slice = expected_arg_ty.map(|t| [t]);
            let expected_ref: &[TypeId] = match expected_slice {
                Some(ref arr) => arr.as_slice(),
                None => &[],
            };
            let (args, end_p) = self.parse_paren_args_with_expected(expected_ref);
            let callee_name = format!("atomic::new::{}", short_ty);
            let callee = self.table.symbols.intern(&callee_name);
            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                Span::new(start_span.start, end_p),
            ));
        }

        if Self::is_atomic_method_name(method_part) {
            let expected_params: Vec<TypeId> =
                if let Some(inner) = Self::atomic_inner_by_type_name(short_ty) {
                    match method_part {
                        "store" | "swap" | "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_or"
                        | "fetch_xor" => vec![TypeId::UNKNOWN, inner, TypeId::ORDERING],
                        "compare_exchange" | "compare_exchange_weak" => vec![
                            TypeId::UNKNOWN,
                            inner,
                            inner,
                            TypeId::ORDERING,
                            TypeId::ORDERING,
                        ],
                        _ => Vec::new(),
                    }
                } else {
                    Vec::new()
                };
            let (args, end_p) = self.parse_paren_args_with_expected(&expected_params);
            if matches!(method_part, "compare_exchange" | "compare_exchange_weak") {
                if let Some(inner) = Self::atomic_inner_by_type_name(short_ty) {
                    let _ = self.ensure_result_enum(inner, inner);
                } else if let Some(recv) = args.first().copied() {
                    if let Some((inner, _)) = self
                        .resolve_expr_type(recv)
                        .and_then(|t| t.strip_ref().atomic_info())
                    {
                        let _ = self.ensure_result_enum(inner, inner);
                    }
                }
            }
            let callee = self.table.symbols.intern(&format!("atomic::{}", method_part));
            let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                Span::new(start_span.start, end_p),
            ));
        }

        None
    }

    pub(super) fn parse_inline_asm_expr(&mut self, start_span: Span) -> ExprId {
        self.expect(TokenKind::Bang, "`!`");
        let open_tok = self.advance();
        let (close_kind, close_desc) = match open_tok.kind {
            TokenKind::LBrace => (TokenKind::RBrace, "`}`"),
            TokenKind::LBracket => (TokenKind::RBracket, "`]`"),
            _ => (TokenKind::RParen, "`)`"),
        };

        let prev_exp_float = self.expected_float_ty;
        let prev_exp_int = self.expected_int_ty;
        let prev_exp_ptr = self.expected_ptr_ty;
        let prev_exp_atomic = self.expected_atomic_ty;
        let prev_exp_transmute = self.expected_transmute_ty;
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        self.expected_ptr_ty = None;
        self.expected_atomic_ty = None;
        self.expected_transmute_ty = None;

        let mut tmpl_parts: Vec<String> = Vec::new();
        while !self.is_eof() && self.peek().kind == TokenKind::StrLit {
            let (_, s_idx) = self.advance_idx();
            tmpl_parts.push(unescape_rust_str(self.lex_at(s_idx)));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        if tmpl_parts.is_empty() {
            self.errors.push(ParseError {
                message: "expected inline assembly template string literal".to_string(),
                span: self.peek().span,
            });
        }

        let mut operands: Vec<AsmOperand> = Vec::new();
        let mut options = AsmOptions::default();

        while !self.is_eof() && self.peek().kind != close_kind {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            if self.peek().kind == TokenKind::Ident
                && self.peek_lex() == "options"
                && self.peek_n(1).kind == TokenKind::LParen
            {
                self.parse_asm_options(&mut options);
            } else if let Some(op) = self.parse_asm_operand() {
                operands.push(op);
            } else {
                self.advance();
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }

        let close_tok = self.expect(close_kind, close_desc);
        self.expected_float_ty = prev_exp_float;
        self.expected_int_ty = prev_exp_int;
        self.expected_ptr_ty = prev_exp_ptr;
        self.expected_atomic_ty = prev_exp_atomic;
        self.expected_transmute_ty = prev_exp_transmute;

        let spec = InlineAsmSpec {
            template: tmpl_parts.join("\n"),
            operands,
            options,
        };
        let asm_idx = self.table.cold.push_inline_asm(spec);
        self.table.pod.push_expr(
            ExprView::InlineAsm(asm_idx),
            Span::new(start_span.start, close_tok.span.end),
        )
    }

    fn parse_asm_options(&mut self, options: &mut AsmOptions) {
        self.advance(); // `options`
        self.expect(TokenKind::LParen, "`(`");
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            let (opt_tok, opt_idx) = self.expect_idx(TokenKind::Ident, "asm option");
            match self.lex_at(opt_idx) {
                "nomem" => options.nomem = true,
                "nostack" => options.nostack = true,
                "preserves_flags" => options.preserves_flags = true,
                "readonly" => options.readonly = true,
                "pure" => options.pure = true,
                other => {
                    self.errors.push(ParseError {
                        message: format!("unknown inline assembly option `{}`", other),
                        span: opt_tok.span,
                    });
                }
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen, "`)`");
    }

    fn parse_asm_operand(&mut self) -> Option<AsmOperand> {
        if self.peek().kind == TokenKind::Ident && self.peek_n(1).kind == TokenKind::Eq {
            self.advance(); // optional `name`
            self.advance(); // `=`
        }
        let dir_tok = self.peek();
        let dir = match dir_tok.kind {
            TokenKind::KwIn => {
                self.advance();
                AsmDir::In
            }
            TokenKind::Ident => {
                let dir_name = self.peek_lex().to_string();
                self.advance();
                match dir_name.as_str() {
                    "out" => AsmDir::Out,
                    "lateout" => AsmDir::LateOut,
                    "inout" => AsmDir::InOut,
                    other => {
                        self.errors.push(ParseError {
                            message: format!("unsupported inline assembly operand `{}`", other),
                            span: dir_tok.span,
                        });
                        return None;
                    }
                }
            }
            _ => {
                self.errors.push(ParseError {
                    message: "expected inline assembly operand direction (`in`, `out`, `inout`, `lateout`)".to_string(),
                    span: dir_tok.span,
                });
                return None;
            }
        };

        self.expect(TokenKind::LParen, "`(`");
        let fixed_reg = if self.peek().kind == TokenKind::StrLit {
            let (_, r_idx) = self.advance_idx();
            Some(unescape_rust_str(self.lex_at(r_idx)))
        } else if self.peek().kind == TokenKind::Ident {
            let (_, r_idx) = self.advance_idx();
            let reg_cls = self.lex_at(r_idx);
            if matches!(reg_cls, "reg" | "reg_abcd" | "reg_byte") {
                None
            } else {
                Some(reg_cls.to_string())
            }
        } else {
            self.errors.push(ParseError {
                message: "expected register class or explicit register string inside `asm!` operand".to_string(),
                span: self.peek().span,
            });
            None
        };
        self.expect(TokenKind::RParen, "`)`");

        let parse_expr = self.parse_expr_hook;
        match dir {
            AsmDir::In => {
                let expr = parse_expr(self, 0);
                Some(AsmOperand {
                    dir,
                    fixed_reg,
                    expr,
                    out_target: None,
                })
            }
            AsmDir::Out | AsmDir::LateOut => {
                if self.peek().kind == TokenKind::Ident && self.peek_lex() == "_" {
                    let u_tok = self.advance();
                    let dummy = self.table.pod.push_expr(ExprView::IntLit(0), u_tok.span);
                    Some(AsmOperand {
                        dir,
                        fixed_reg,
                        expr: dummy,
                        out_target: None,
                    })
                } else {
                    let expr = parse_expr(self, 0);
                    let out_target = self.extract_var_symbol(expr);
                    Some(AsmOperand {
                        dir,
                        fixed_reg,
                        expr,
                        out_target,
                    })
                }
            }
            AsmDir::InOut => {
                let expr = parse_expr(self, 0);
                let out_target = if self.peek().kind == TokenKind::FatArrow {
                    self.advance();
                    if self.peek().kind == TokenKind::Ident && self.peek_lex() == "_" {
                        self.advance();
                        None
                    } else {
                        let out_e = parse_expr(self, 0);
                        self.extract_var_symbol(out_e)
                    }
                } else {
                    self.extract_var_symbol(expr)
                };
                Some(AsmOperand {
                    dir,
                    fixed_reg,
                    expr,
                    out_target,
                })
            }
        }
    }

    fn extract_var_symbol(&self, expr: ExprId) -> Option<SymbolId> {
        match self.table.pod.expr_node(expr) {
            Some((ExprView::Var(sym), _)) => Some(sym),
            _ => None,
        }
    }
}
