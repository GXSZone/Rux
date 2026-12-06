//! Parsers and lowering helpers for Wave A2 `unsafe { ... }` blocks, `&raw const`/`&raw mut`,
//! `union` literal initialization, `size_of`/`align_of`, and `core::ptr::null`/`null_mut`.
//!
//! Boundary invariant: depends strictly one-way on `crate::core`, `lexer`, `state`, and `types`.

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::state::{ParseError, PodParser};

impl<'a> PodParser<'a> {
    pub(super) fn parse_unsafe_block_expr(&mut self, kw_tok: Token) -> ExprId {
        let prev_in_expr_block = self.in_expr_block;
        self.in_expr_block = true;
        let saved_scope = self.save_lexical_scope();
        let block_hook = self.parse_stmt_block;
        let (mut stmts, blk_sp) = block_hook(self);
        self.restore_lexical_scope(saved_scope);
        self.in_expr_block = prev_in_expr_block;

        let blk_expr = if stmts.is_empty() {
            self.table.pod.push_expr(
                ExprView::Block {
                    stmt_start: 0,
                    stmt_len: 0,
                    tail: ExprId::NONE,
                },
                blk_sp,
            )
        } else {
            let tail = if let Some((StmtView::Expr(tail_e), _)) = stmts.last().copied() {
                stmts.pop();
                tail_e
            } else {
                ExprId::NONE
            };
            let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
            self.table.pod.push_expr(
                ExprView::Block {
                    stmt_start,
                    stmt_len: stmt_len as u16,
                    tail,
                },
                blk_sp,
            )
        };
        self.table.pod.push_expr(
            ExprView::UnsafeBlock(blk_expr),
            Span::new(kw_tok.span.start, blk_sp.end),
        )
    }

    pub(super) fn parse_raw_addr_of_expr(&mut self, amp_tok: Token) -> ExprId {
        self.advance(); // `raw`
        let is_mut = match self.peek().kind {
            TokenKind::KwMut => {
                self.advance();
                true
            }
            TokenKind::KwConst => {
                self.advance();
                false
            }
            _ => false,
        };
        let prev_stop = self.stop_postfix_at_as;
        self.stop_postfix_at_as = true;
        let expr_hook = self.parse_expr_hook;
        let target = expr_hook(self, 11);
        self.stop_postfix_at_as = prev_stop;
        let end = self.span_of(target).end.max(amp_tok.span.end);
        self.table.pod.push_expr(
            ExprView::RawAddrOf { is_mut, target },
            Span::new(amp_tok.span.start, end),
        )
    }

    pub(super) fn parse_struct_field_inits(
        &mut self,
        expected_fields: Option<&[(SymbolId, TypeId)]>,
    ) -> (Vec<(SymbolId, ExprId)>, Token) {
        self.advance();
        let expr_hook = self.parse_expr_hook;
        let mut provided = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::DotDot {
                let dd = self.advance();
                let base_e = expr_hook(self, 0);
                let base_sp = self.span_of(base_e);
                let fru_sym = self.fresh_synth_sym("fru");
                self.pending_stmts.push((
                    crate::core::pod_ast::StmtView::Let {
                        name: fru_sym,
                        mutable: false,
                        ty: TypeId::UNKNOWN,
                        init: base_e,
                    },
                    Span::new(dd.span.start, base_sp.end),
                ));
                if let Some(fs) = expected_fields {
                    for &(f_sym, _) in fs {
                        if !provided.iter().any(|&(k, _)| k == f_sym) {
                            let bvar = self.table.pod.push_expr(ExprView::Var(fru_sym), dd.span);
                            let facc = self.table.pod.push_expr(
                                ExprView::FieldAccess { base: bvar, field: f_sym },
                                dd.span,
                            );
                            provided.push((f_sym, facc));
                        }
                    }
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
                break;
            }
            let (f_tok, f_idx) = self.expect_idx(TokenKind::Ident, "field initializer");
            let f_sym = self.intern_at(f_idx);
            let field_ty = expected_fields.and_then(|fs| {
                fs.iter().find(|&&(k, _)| k == f_sym).map(|&(_, ty)| ty)
            });
            let val = if self.peek().kind == TokenKind::Colon {
                self.advance();
                let prev_exp_float = self.expected_float_ty;
                let prev_exp_int = self.expected_int_ty;
                let prev_exp_ptr = self.expected_ptr_ty;
                let prev_exp_atomic = self.expected_atomic_ty;
                let prev_exp_transmute = self.expected_transmute_ty;
                self.expected_float_ty = if field_ty == Some(TypeId::F32) {
                    Some(TypeId::F32)
                } else {
                    None
                };
                self.expected_int_ty = field_ty.filter(|&t| Self::is_64bit_int_ty(t));
                self.expected_ptr_ty = field_ty.filter(|t| t.is_raw_ptr());
                self.expected_atomic_ty = field_ty.filter(|t| t.atomic_info().is_some());
                self.expected_transmute_ty = field_ty.filter(|&t| t != TypeId::UNKNOWN);
                let pending_base = self.pending_stmts.len();
                let mut v = expr_hook(self, 0);
                if self.pending_stmts.len() > pending_base {
                    let stmts: Vec<_> = self.pending_stmts.drain(pending_base..).collect();
                    let v_sp = self.span_of(v);
                    let (stmt_start, stmt_len) = self.table.pod.push_stmts(&stmts);
                    v = self.table.pod.push_expr(
                        ExprView::Block {
                            stmt_start,
                            stmt_len: stmt_len as u16,
                            tail: v,
                        },
                        v_sp,
                    );
                }
                self.expected_float_ty = prev_exp_float;
                self.expected_int_ty = prev_exp_int;
                self.expected_ptr_ty = prev_exp_ptr;
                self.expected_atomic_ty = prev_exp_atomic;
                self.expected_transmute_ty = prev_exp_transmute;
                v
            } else {
                self.table.pod.push_expr(ExprView::Var(f_sym), f_tok.span)
            };
            let val = if let Some(fty) = field_ty {
                self.coerce_expr_for_expected_ty(val, fty, self.span_of(val))
            } else {
                val
            };
            provided.push((f_sym, val));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        (provided, rb)
    }

    pub(super) fn parse_union_init_body(
        &mut self,
        uidx: usize,
        union_sym: SymbolId,
        start_span: Span,
    ) -> ExprId {
        let field_types: Vec<(SymbolId, TypeId)> = self
            .table
            .cold
            .union_def(uidx)
            .map(|ud| ud.fields.iter().map(|f| (f.name, f.ty)).collect())
            .unwrap_or_default();
        let (provided, rb) = self.parse_struct_field_inits(Some(&field_types));
        let full_span = Span::new(start_span.start, rb.span.end);
        if provided.len() != 1 {
            self.errors.push(ParseError {
                message: "union literal must initialize exactly one field".to_string(),
                span: full_span,
            });
        }
        let (field, value) = provided.into_iter().next().unwrap_or_else(|| {
            let fallback_f = field_types
                .first()
                .map(|&(f, _)| f)
                .unwrap_or(SymbolId::NONE);
            let zero = self.table.pod.push_expr(ExprView::IntLit(0), full_span);
            (fallback_f, zero)
        });
        self.table.pod.push_expr(
            ExprView::UnionInit {
                union_name: union_sym,
                field,
                value,
            },
            full_span,
        )
    }

    fn is_transmute_path(full_name: &str) -> bool {
        matches!(
            full_name,
            "transmute"
                | "mem::transmute"
                | "core::mem::transmute"
                | "std::mem::transmute"
                | "intrinsics::transmute"
                | "core::intrinsics::transmute"
                | "std::intrinsics::transmute"
        )
    }

    pub(super) fn expected_params_for_intrinsic(
        &mut self,
        full_name: &str,
        explicit_targs: &[String],
    ) -> Vec<TypeId> {
        if matches!(
            full_name,
            "__rux_fs_read_to_string"
                | "__rux_fs_read"
                | "std::fs::read_to_string"
                | "std::fs::read"
                | "std::fs::create_dir_all"
                | "std::fs::remove_file"
                | "std::fs::remove_dir_all"
                | "std::fs::File::open"
                | "std::fs::File::create"
        ) {
            return vec![TypeId::STR];
        }
        if matches!(full_name, "__rux_fs_write" | "std::fs::write") {
            return vec![TypeId::STR, TypeId::STR];
        }
        if Self::is_transmute_path(full_name) && explicit_targs.len() >= 2 {
            let src = explicit_targs[0].trim();
            if !src.is_empty() && src != "_" {
                return vec![self.parse_type_from_str(src)];
            }
        }
        Vec::new()
    }

    fn push_intrinsic_call(&mut self, name: &str, args: &[ExprId], span: Span) -> ExprId {
        let callee = self.table.symbols.intern(name);
        let (list_start, arg_count) = self.table.pod.push_expr_list(args);
        self.table.pod.push_expr(
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            },
            span,
        )
    }

    pub(super) fn try_lower_intrinsic_call(
        &mut self,
        full_name: &str,
        explicit_targs: &[String],
        args: &[ExprId],
        span: Span,
    ) -> Option<ExprId> {
        if let Some(d5) = self.try_lower_d5_intrinsic_call(full_name, explicit_targs, args, span) {
            return Some(d5);
        }
        if Self::is_transmute_path(full_name) && args.len() == 1 {
            let explicit_dst = explicit_targs
                .last()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && *s != "_");
            let target_ty = match explicit_dst {
                Some(dst_src) => self.parse_type_from_str(dst_src),
                None => self
                    .expected_transmute_ty
                    .or(self.expected_ptr_ty)
                    .or(self.expected_float_ty)
                    .or(self.expected_int_ty)
                    .or(self.expected_atomic_ty)
                    .unwrap_or(TypeId::UNKNOWN),
            };
            return Some(self.table.pod.push_expr(
                ExprView::Transmute {
                    expr: args[0],
                    target_ty,
                },
                span,
            ));
        }
        if args.is_empty()
            && explicit_targs.len() == 1
            && matches!(
                full_name,
                "size_of" | "mem::size_of" | "core::mem::size_of" | "std::mem::size_of"
            )
        {
            let ty = self.parse_type_from_str(&explicit_targs[0]);
            return Some(self.table.pod.push_expr(ExprView::SizeOf(ty), span));
        }
        if args.is_empty()
            && explicit_targs.len() == 1
            && matches!(
                full_name,
                "align_of" | "mem::align_of" | "core::mem::align_of" | "std::mem::align_of"
            )
        {
            let ty = self.parse_type_from_str(&explicit_targs[0]);
            return Some(self.table.pod.push_expr(ExprView::AlignOf(ty), span));
        }
        if args.is_empty()
            && explicit_targs.len() == 1
            && matches!(
                full_name,
                "needs_drop"
                    | "mem::needs_drop"
                    | "core::mem::needs_drop"
                    | "std::mem::needs_drop"
                    | "intrinsics::needs_drop"
                    | "core::intrinsics::needs_drop"
                    | "std::intrinsics::needs_drop"
            )
        {
            let ty = self.parse_type_from_str(&explicit_targs[0]);
            let zero = self.table.pod.push_expr(ExprView::IntLit(0), span);
            let marker = self
                .table
                .pod
                .push_expr(ExprView::Cast { expr: zero, ty }, span);
            return Some(self.push_intrinsic_call("intrinsic::needs_drop", &[marker], span));
        }
        if args.is_empty()
            && matches!(
                full_name,
                "core::ptr::null"
                    | "ptr::null"
                    | "std::ptr::null"
                    | "core::ptr::null_mut"
                    | "ptr::null_mut"
                    | "std::ptr::null_mut"
            )
        {
            let is_mut = full_name.ends_with("_mut");
            if explicit_targs.len() == 1 {
                let inner = self.parse_type_from_str(&explicit_targs[0]);
                let ptr_ty = TypeId::raw_ptr_of(inner, is_mut);
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), span);
                return Some(
                    self.table
                        .pod
                        .push_expr(ExprView::Cast { expr: zero, ty: ptr_ty }, span),
                );
            }
            if let Some(exp_ty) = self.expected_ptr_ty.filter(|t| t.is_raw_ptr()) {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), span);
                return Some(
                    self.table
                        .pod
                        .push_expr(ExprView::Cast { expr: zero, ty: exp_ty }, span),
                );
            }
            return Some(self.push_intrinsic_call(
                if is_mut { "core::ptr::null_mut" } else { "core::ptr::null" },
                &[],
                span,
            ));
        }
        if args.len() == 3 {
            let mem_op = match full_name {
                "copy_nonoverlapping"
                | "intrinsics::copy_nonoverlapping"
                | "core::intrinsics::copy_nonoverlapping"
                | "std::intrinsics::copy_nonoverlapping"
                | "ptr::copy_nonoverlapping"
                | "core::ptr::copy_nonoverlapping"
                | "std::ptr::copy_nonoverlapping" => Some("intrinsic::copy_nonoverlapping"),
                "intrinsics::copy"
                | "core::intrinsics::copy"
                | "std::intrinsics::copy"
                | "ptr::copy"
                | "core::ptr::copy"
                | "std::ptr::copy" => Some("intrinsic::copy"),
                "write_bytes"
                | "intrinsics::write_bytes"
                | "core::intrinsics::write_bytes"
                | "std::intrinsics::write_bytes"
                | "ptr::write_bytes"
                | "core::ptr::write_bytes"
                | "std::ptr::write_bytes" => Some("intrinsic::write_bytes"),
                _ => None,
            };
            if let Some(callee) = mem_op {
                return Some(self.push_intrinsic_call(callee, args, span));
            }
        }
        if args.len() == 1 {
            let unary_op = match full_name {
                "ctlz" | "intrinsics::ctlz" | "core::intrinsics::ctlz"
                | "std::intrinsics::ctlz" => Some("intrinsic::ctlz"),
                "cttz" | "intrinsics::cttz" | "core::intrinsics::cttz"
                | "std::intrinsics::cttz" => Some("intrinsic::cttz"),
                "ctpop" | "intrinsics::ctpop" | "core::intrinsics::ctpop"
                | "std::intrinsics::ctpop" => Some("intrinsic::ctpop"),
                "bswap" | "intrinsics::bswap" | "core::intrinsics::bswap"
                | "std::intrinsics::bswap" => Some("intrinsic::bswap"),
                "likely" | "intrinsics::likely" | "core::intrinsics::likely"
                | "std::intrinsics::likely" => Some("intrinsic::likely"),
                "unlikely" | "intrinsics::unlikely" | "core::intrinsics::unlikely"
                | "std::intrinsics::unlikely" => Some("intrinsic::unlikely"),
                "black_box" | "hint::black_box" | "core::hint::black_box"
                | "std::hint::black_box" | "intrinsics::black_box"
                | "core::intrinsics::black_box" | "std::intrinsics::black_box" => {
                    Some("intrinsic::black_box")
                }
                _ => None,
            };
            if let Some(callee) = unary_op {
                return Some(self.push_intrinsic_call(callee, args, span));
            }
        }
        if args.len() == 2 {
            let rot_op = match full_name {
                "rotate_left"
                | "intrinsics::rotate_left"
                | "core::intrinsics::rotate_left"
                | "std::intrinsics::rotate_left" => Some("intrinsic::rol"),
                "rotate_right"
                | "intrinsics::rotate_right"
                | "core::intrinsics::rotate_right"
                | "std::intrinsics::rotate_right" => Some("intrinsic::ror"),
                _ => None,
            };
            if let Some(callee) = rot_op {
                return Some(self.push_intrinsic_call(callee, args, span));
            }
        }
        if args.is_empty()
            && matches!(
                full_name,
                "abort"
                    | "intrinsics::abort"
                    | "core::intrinsics::abort"
                    | "std::intrinsics::abort"
                    | "unreachable_unchecked"
                    | "hint::unreachable_unchecked"
                    | "core::hint::unreachable_unchecked"
                    | "std::hint::unreachable_unchecked"
            )
        {
            return Some(self.push_intrinsic_call("intrinsic::abort", &[], span));
        }
        None
    }
}
