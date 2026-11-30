//! # DP2 `syntax::parser` — Standard Rust (`.rs`) Recursive-Descent & Pratt Parser Emitting 16B POD Nodes
//!
//! Parses standard Rust modules (`mod`, `use`, `pub`, `const`, `#[derive(Copy)]`), `struct` & `impl` blocks
//! (`Self`, `&self`, `&mut self`), tagged `enum` & `match`, zero-overhead `println!` / `print!` formatting,
//! `for i in a..b` / `loop` / `while` / `break` / `continue`, `as` casts, and automatic non-`Copy` moves.

use crate::core::pod_ast::{ConstDef, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::generics::{build_closure_items, collect_closure_free_vars};
use crate::syntax::lexer::{Token, TokenKind};
use crate::syntax::macros::{emit_formatted_prints, eval_const_expr, unescape_rust_str};
use crate::syntax::state::PodParser;
use crate::syntax::sugar::{
    build_assert_eq_stmt, build_elem_borrow_expr, build_if_let_parts, build_ordered_struct_init,
    build_short_circuit_expr, emit_for_collection_loop, emit_for_range_loop, emit_vec_push_stmt,
    emit_while_let_loop, ensure_builtin_enum, lower_adt_method_sugar, normalize_std_path,
    resolve_prelude_variant, token_binop_prec,
};

impl<'a> PodParser<'a> {
    pub(super) fn parse_const_decl(&mut self) {
        let kw = self.expect(TokenKind::KwConst, "`const`");
        let name_tok = self.expect(TokenKind::Ident, "constant name");
        let name = self.intern_tok(name_tok);
        if self.peek().kind == TokenKind::Colon {
            self.advance();
            let _ = self.parse_type();
        }
        self.expect(TokenKind::Eq, "`=`");
        let expr = self.parse_expr(0);
        let semi = self.expect(TokenKind::Semi, "`;`");
        let val = eval_const_expr(&self.table, &self.const_values, expr);
        self.const_values.insert(name, val);
        self.table.constants.push(ConstDef {
            name,
            value: val,
            span: Span::new(kw.span.start, semi.span.end),
        });
    }

    pub(super) fn expand_print_macro(&mut self, kw: Token, newline: bool, out: &mut Vec<(StmtView, Span)>) {
        if self.peek().kind == TokenKind::Bang {
            self.advance();
        }
        self.expect(TokenKind::LParen, "`(`");

        if self.peek().kind == TokenKind::RParen {
            let rp = self.advance();
            let semi = self.expect(TokenKind::Semi, "`;`");
            let empty_sym = self.table.symbols.intern("");
            let empty_expr = self.table.pod.push_expr(ExprView::StrLit(empty_sym), kw.span);
            out.push((
                StmtView::Print {
                    value: empty_expr,
                    newline,
                },
                Span::new(kw.span.start, semi.span.end.max(rp.span.end)),
            ));
            return;
        }

        // Standard Rust format string expansion: `println!("x = {}, y = {}", x, y);`
        if self.peek().kind == TokenKind::StrLit {
            let fmt_tok = self.advance();
            let fmt_str = unescape_rust_str(fmt_tok.lexeme(self.source));
            let mut fmt_args = Vec::new();
            while self.peek().kind == TokenKind::Comma {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    break;
                }
                fmt_args.push(self.parse_expr(0));
            }
            self.expect(TokenKind::RParen, "`)`");
            let semi = self.expect(TokenKind::Semi, "`;`");
            let full_span = Span::new(kw.span.start, semi.span.end);
            emit_formatted_prints(
                &mut self.table,
                &fmt_str,
                fmt_tok.span,
                full_span,
                fmt_args,
                newline,
                out,
            );
            return;
        }

        let val = self.parse_expr(0);
        self.expect(TokenKind::RParen, "`)`");
        let semi = self.expect(TokenKind::Semi, "`;`");
        out.push((
            StmtView::Print { value: val, newline },
            Span::new(kw.span.start, semi.span.end),
        ));
    }

    fn infer_expr_struct_idx(&self, expr: ExprId) -> Option<usize> {
        match self.table.pod.expr_node(expr).map(|(v, _)| v)? {
            ExprView::StructInit { struct_name, .. } => self.lookup_struct(struct_name).map(|(i, _)| i),
            ExprView::Var(sym) => self.local_structs.get(&sym).copied(),
            ExprView::ArrayIndex { base, .. } => {
                let elem_ty = self.vec_vars.get(&base)?;
                match elem_ty.classify() {
                    TypeKind::Struct(sidx) => Some(sidx),
                    _ => None,
                }
            }
            ExprView::Call { callee, list_start, arg_count } => {
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "HashMap::index" | "HashMap::unwrap") && arg_count >= 1 {
                    let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                    if let Some((ExprView::Var(msym) | ExprView::Borrow { target: msym, .. }, _)) =
                        self.table.pod.expr_node(recv)
                    {
                        if let Some(&(_, vty)) = self.map_vars.get(&msym) {
                            if let TypeKind::Struct(sidx) = vty.classify() {
                                return Some(sidx);
                            }
                        }
                    }
                }
                let f = self.table.functions.iter().find(|f| f.name == callee)?;
                match f.return_ty.classify() {
                    TypeKind::Struct(sidx) => Some(sidx),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn infer_expr_type_hint(&self, expr: ExprId) -> TypeId {
        if let Some(sidx) = self.infer_expr_struct_idx(expr) {
            return TypeId::struct_type(sidx as u32);
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::EnumInit { enum_name, .. }) => self
                .lookup_enum(enum_name)
                .map(|(i, _)| TypeId::enum_type(i as u32))
                .unwrap_or(TypeId::I32),
            Some(e) if self.is_string_expr_view(e) => TypeId::STRING,
            _ => TypeId::I32,
        }
    }

    fn is_string_expr_view(&self, view: ExprView) -> bool {
        match view {
            ExprView::Var(sym) => self.string_vars.contains(&sym),
            ExprView::Borrow { target, .. } => self.string_vars.contains(&target),
            ExprView::Call { callee, .. } => matches!(
                self.table.symbols.resolve(callee),
                "String::new" | "String::from" | "to_string"
            ),
            _ => false,
        }
    }

    fn is_string_expr(&self, expr: ExprId) -> bool {
        self.table
            .pod
            .expr_node(expr)
            .map(|(v, _)| self.is_string_expr_view(v))
            .unwrap_or(false)
    }

    fn infer_vec_pop_elem_ty(&self, expr: ExprId) -> Option<TypeId> {
        if let Some((ExprView::Call { callee, list_start, arg_count }, _)) = self.table.pod.expr_node(expr) {
            let cname = self.table.symbols.resolve(callee);
            if arg_count >= 1 {
                let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                if let Some((ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }, _)) =
                    self.table.pod.expr_node(recv)
                {
                    if cname == "Vec::pop" {
                        return self.vec_vars.get(&sym).copied();
                    }
                    if matches!(cname, "HashMap::get" | "HashMap::remove" | "HashMap::insert") {
                        return self.map_vars.get(&sym).map(|&(_, vty)| vty);
                    }
                }
            }
        }
        None
    }

    fn is_map_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => {
                self.map_vars.contains_key(&sym)
            }
            Some(ExprView::Call { callee, .. }) => matches!(
                self.table.symbols.resolve(callee),
                "HashMap::new" | "HashMap::with_capacity"
            ),
            _ => false,
        }
    }

    fn is_vec_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => self.vec_vars.contains_key(&sym),
            Some(ExprView::Call { callee, .. }) => {
                let cname = self.table.symbols.resolve(callee);
                cname == "Vec::new" || cname == "Vec::with_capacity"
            }
            _ => false,
        }
    }

    fn is_result_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => self.result_vars.contains(&sym),
            Some(ExprView::EnumInit { enum_name, .. }) => {
                self.table.symbols.resolve(enum_name) == "Result"
            }
            Some(ExprView::Call { callee, .. }) => self
                .table
                .functions
                .iter()
                .find(|f| f.name == callee)
                .and_then(|f| match f.return_ty.classify() {
                    TypeKind::Enum(eidx) => self.table.enums.get(eidx),
                    _ => None,
                })
                .map(|e| self.table.symbols.resolve(e.name) == "Result")
                .unwrap_or(false),
            _ => false,
        }
    }

    pub(super) fn parse_stmt_into(&mut self, out: &mut Vec<(StmtView, Span)>) {
        match self.peek().kind {
            TokenKind::Semi => {
                self.advance();
            }
            TokenKind::LBrace => {
                let (items, blk_span) = self.parse_stmt_vec();
                let then_len = items.len() as u16;
                let (then_start, _) = self.table.pod.push_stmts(&items);
                let cond = self.table.pod.push_expr(ExprView::BoolLit(true), blk_span);
                out.push((
                    StmtView::IfStmt {
                        cond,
                        then_start,
                        then_len,
                        else_len: 0,
                    },
                    blk_span,
                ));
            }
            TokenKind::KwPrint | TokenKind::KwPrintln => {
                let kw = self.advance();
                let newline = kw.kind == TokenKind::KwPrintln;
                self.expand_print_macro(kw, newline, out);
            }
            TokenKind::KwLoop => {
                let kw = self.advance();
                let cond = self.table.pod.push_expr(ExprView::BoolLit(true), kw.span);
                let (items, blk_span) = self.parse_stmt_vec();
                let (body_start, body_len) = self.table.pod.push_stmts(&items);
                out.push((
                    StmtView::While {
                        cond,
                        body_start,
                        body_len,
                    },
                    Span::new(kw.span.start, blk_span.end),
                ));
            }
            TokenKind::KwFor => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let var_tok = self.expect(TokenKind::Ident, "loop variable");
                let var_sym = self.intern_tok(var_tok);
                self.expect(TokenKind::KwIn, "`in`");
                let start_or_coll = self.parse_expr(0);

                if self.peek().kind == TokenKind::LBrace {
                    let coll_sym = match self.table.pod.expr_node(start_or_coll).map(|(v, _)| v) {
                        Some(ExprView::Borrow { target, .. } | ExprView::Var(target)) => target,
                        _ => var_sym,
                    };
                    let idx_sym = self.fresh_synth_sym("for_idx");
                    let cur_sym = self.fresh_synth_sym("for_cur");
                    let end_sym = self.fresh_synth_sym("for_end");
                    let is_slice = self.slice_vars.contains(&coll_sym);
                    let elem_ty = if is_slice {
                        TypeId::I32
                    } else {
                        self.vec_vars.get(&coll_sym).copied().unwrap_or(TypeId::I32)
                    };
                    let prev_local_struct = self.local_structs.get(&var_sym).copied();
                    if let TypeKind::Struct(sidx) = elem_ty.classify() {
                        self.local_structs.insert(var_sym, sidx);
                    }
                    let (user_body, blk_span) = self.parse_stmt_vec();
                    if let Some(prev_s) = prev_local_struct {
                        self.local_structs.insert(var_sym, prev_s);
                    } else if matches!(elem_ty.classify(), TypeKind::Struct(_)) {
                        self.local_structs.remove(&var_sym);
                    }
                    emit_for_collection_loop(
                        &mut self.table,
                        coll_sym,
                        is_slice,
                        elem_ty,
                        var_sym,
                        idx_sym,
                        cur_sym,
                        end_sym,
                        user_body,
                        var_tok.span,
                        Span::new(kw.span.start, blk_span.end),
                        out,
                    );
                    return;
                }

                let inclusive = if self.peek().kind == TokenKind::DotDotEq {
                    self.advance();
                    true
                } else {
                    self.expect(TokenKind::DotDot, "`..`");
                    false
                };
                let end_expr = self.parse_expr(0);
                let cur_sym = self.fresh_synth_sym("for_cur");
                let end_sym = self.fresh_synth_sym("for_end");
                let (user_body, blk_span) = self.parse_stmt_vec();
                emit_for_range_loop(
                    &mut self.table,
                    var_sym,
                    cur_sym,
                    end_sym,
                    start_or_coll,
                    end_expr,
                    inclusive,
                    user_body,
                    var_tok.span,
                    Span::new(kw.span.start, blk_span.end),
                    out,
                );
            }
            TokenKind::KwWhile => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::KwLet {
                    self.advance();
                    let (enum_sym, var_sym, binds, b_cnt) = self.parse_enum_pattern();
                    self.expect(TokenKind::Eq, "`=`");
                    let scrut_expr = self.parse_expr(0);
                    let bind_ty = self.infer_vec_pop_elem_ty(scrut_expr).unwrap_or(TypeId::I32);
                    let prev_bind_struct = if binds[0] != SymbolId::NONE {
                        self.local_structs.get(&binds[0]).copied()
                    } else {
                        None
                    };
                    if let TypeKind::Struct(sidx) = bind_ty.classify() {
                        if binds[0] != SymbolId::NONE {
                            self.local_structs.insert(binds[0], sidx);
                        }
                    }
                    let scrut_sym = self.fresh_synth_sym("wlet_scrut");
                    let (user_body, blk_span) = self.parse_stmt_vec();
                    if binds[0] != SymbolId::NONE {
                        if let Some(prev_s) = prev_bind_struct {
                            self.local_structs.insert(binds[0], prev_s);
                        } else if matches!(bind_ty.classify(), TypeKind::Struct(_)) {
                            self.local_structs.remove(&binds[0]);
                        }
                    }
                    emit_while_let_loop(
                        &mut self.table,
                        scrut_sym,
                        scrut_expr,
                        enum_sym,
                        var_sym,
                        binds,
                        b_cnt,
                        bind_ty,
                        user_body,
                        kw.span,
                        Span::new(kw.span.start, blk_span.end),
                        out,
                    );
                    return;
                }
                let cond = self.parse_expr(0);
                let (items, blk_span) = self.parse_stmt_vec();
                let (body_start, body_len) = self.table.pod.push_stmts(&items);
                out.push((StmtView::While { cond, body_start, body_len }, Span::new(kw.span.start, blk_span.end)));
            }
            TokenKind::KwIf => {
                let kw = self.advance();
                let mut if_let_extractors = Vec::new();
                let mut if_let_bind_ty = TypeId::I32;
                let mut if_let_bound_sym = SymbolId::NONE;
                let mut prev_if_bind_struct = None;
                let cond = if self.peek().kind == TokenKind::KwLet {
                    self.advance();
                    let (enum_sym, var_sym, binds, b_cnt) = self.parse_enum_pattern();
                    self.expect(TokenKind::Eq, "`=`");
                    let scrut_expr = self.parse_expr(0);
                    if_let_bind_ty = self.infer_vec_pop_elem_ty(scrut_expr).unwrap_or(TypeId::I32);
                    if_let_bound_sym = binds[0];
                    if if_let_bound_sym != SymbolId::NONE {
                        prev_if_bind_struct = self.local_structs.get(&if_let_bound_sym).copied();
                        if let TypeKind::Struct(sidx) = if_let_bind_ty.classify() {
                            self.local_structs.insert(if_let_bound_sym, sidx);
                        }
                    }
                    let scrut_sym = self.fresh_synth_sym("iflet_scrut");
                    out.push((
                        StmtView::Let {
                            name: scrut_sym,
                            mutable: false,
                            ty: TypeId::UNKNOWN,
                            init: scrut_expr,
                        },
                        kw.span,
                    ));
                    let (bool_cond, exts) = build_if_let_parts(
                        &mut self.table,
                        scrut_sym,
                        enum_sym,
                        var_sym,
                        binds,
                        b_cnt,
                        kw.span,
                    );
                    if_let_extractors = exts;
                    bool_cond
                } else {
                    self.parse_expr(0)
                };
                let (mut then_items, then_span) = self.parse_stmt_vec();
                if if_let_bound_sym != SymbolId::NONE {
                    if let Some(prev_s) = prev_if_bind_struct {
                        self.local_structs.insert(if_let_bound_sym, prev_s);
                    } else if matches!(if_let_bind_ty.classify(), TypeKind::Struct(_)) {
                        self.local_structs.remove(&if_let_bound_sym);
                    }
                }
                if !if_let_extractors.is_empty() {
                    let mut prefix_lets = Vec::with_capacity(if_let_extractors.len());
                    for (bsym, ext_e) in if_let_extractors {
                        prefix_lets.push((
                            StmtView::Let {
                                name: bsym,
                                mutable: true,
                                ty: if_let_bind_ty,
                                init: ext_e,
                            },
                            kw.span,
                        ));
                    }
                    prefix_lets.extend(then_items);
                    then_items = prefix_lets;
                }
                let then_len = then_items.len() as u16;
                let mut else_len = 0u16;
                let mut end_pos = then_span.end;
                if self.peek().kind == TokenKind::KwElse {
                    self.advance();
                    let (else_items, else_span) = if self.peek().kind == TokenKind::KwIf {
                        let mut nested = Vec::new();
                        self.parse_stmt_into(&mut nested);
                        let sp_end = nested.last().map(|x| x.1.end).unwrap_or(then_span.end);
                        (nested, Span::new(kw.span.start, sp_end))
                    } else {
                        self.parse_stmt_vec()
                    };
                    else_len = else_items.len() as u16;
                    end_pos = else_span.end;
                    then_items.extend(else_items);
                }
                let (then_start, _) = self.table.pod.push_stmts(&then_items);
                out.push((
                    StmtView::IfStmt {
                        cond,
                        then_start,
                        then_len,
                        else_len,
                    },
                    Span::new(kw.span.start, end_pos),
                ));
            }
            TokenKind::KwLet => {
                let kw = self.advance();
                let mut mutable = false;
                if self.peek().kind == TokenKind::KwMut {
                    mutable = true;
                    self.advance();
                }
                let name_tok = self.expect(TokenKind::Ident, "variable name");
                let name = self.intern_tok(name_tok);
                let mut ty = TypeId::UNKNOWN;
                if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    ty = self.parse_type();
                }
                self.expect(TokenKind::Eq, "`=`");

                // Expand `let [mut] v = vec![...];` directly into `Vec::new()` + `Vec::push(...)`
                if self.peek().kind == TokenKind::Ident
                    && self.peek().lexeme(self.source) == "vec"
                    && self.peek_n(1).kind == TokenKind::Bang
                    && self.peek_n(2).kind == TokenKind::LBracket
                {
                    let m_tok = self.advance();
                    self.advance();
                    self.advance();
                    let new_callee = self.table.symbols.intern("Vec::new");
                    let init_call = self.table.pod.push_expr(
                        ExprView::Call { callee: new_callee, list_start: 0, arg_count: 0 },
                        m_tok.span,
                    );
                    let mut elems = Vec::new();
                    let mut repeat_spec: Option<(ExprId, ExprId)> = None;
                    if self.peek().kind != TokenKind::RBracket {
                        let first = self.parse_expr(0);
                        if self.peek().kind == TokenKind::Semi {
                            self.advance();
                            repeat_spec = Some((first, self.parse_expr(0)));
                        } else {
                            elems.push(first);
                            while self.peek().kind == TokenKind::Comma {
                                self.advance();
                                if self.peek().kind == TokenKind::RBracket {
                                    break;
                                }
                                elems.push(self.parse_expr(0));
                            }
                        }
                    }
                    self.expect(TokenKind::RBracket, "`]`");
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    let elem_ty = match ty.classify() {
                        TypeKind::Vec(e) => e,
                        _ => repeat_spec
                            .map(|(v, _)| self.infer_expr_type_hint(v))
                            .or_else(|| elems.first().map(|&v| self.infer_expr_type_hint(v)))
                            .unwrap_or(TypeId::I32),
                    };
                    self.vec_vars.insert(name, elem_ty);
                    let vec_ty = TypeId::vec_of(elem_ty);
                    let full_sp = Span::new(kw.span.start, semi.span.end);
                    out.push((StmtView::Let { name, mutable, ty: vec_ty, init: init_call }, full_sp));
                    if let Some((val_e, cnt_e)) = repeat_spec {
                        let (i_s, c_s, e_s) = (self.fresh_synth_sym("vr_i"), self.fresh_synth_sym("vr_c"), self.fresh_synth_sym("vr_e"));
                        let z = self.table.pod.push_expr(ExprView::IntLit(0), m_tok.span);
                        let push_st = emit_vec_push_stmt(&mut self.table, name, val_e, m_tok.span);
                        emit_for_range_loop(&mut self.table, i_s, c_s, e_s, z, cnt_e, false, vec![push_st], m_tok.span, full_sp, out);
                    } else {
                        for el in elems {
                            out.push(emit_vec_push_stmt(&mut self.table, name, el, m_tok.span));
                        }
                    }
                    return;
                }

                if self.peek().kind == TokenKind::KwMove
                    && !matches!(self.peek_n(1).kind, TokenKind::Pipe | TokenKind::PipePipe)
                {
                    self.advance();
                    let src_tok = self.expect(TokenKind::Ident, "moved variable");
                    let source = self.intern_tok(src_tok);
                    if let Some(&sidx) = self.local_structs.get(&source) {
                        self.local_structs.insert(name, sidx);
                    }
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((StmtView::Move { source, dest: name }, Span::new(kw.span.start, semi.span.end)));
                    return;
                }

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
                let init = self.parse_expr(0);
                self.expected_struct_name = prev_expected;

                if ty == TypeId::UNKNOWN {
                    if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(init) {
                        if let Some(ret_ty) = self
                            .table
                            .functions
                            .iter()
                            .find(|f| f.name == callee)
                            .map(|f| f.return_ty)
                        {
                            if ret_ty != TypeId::UNKNOWN && ret_ty != TypeId::UNIT {
                                ty = ret_ty;
                            }
                        }
                    }
                }

                if let Some((c_eid, c_bind)) = self.last_closure_expr.take() {
                    if c_eid == init {
                        self.closure_vars.insert(name, c_bind.clone());
                        if let Some(sidx) = c_bind.env_struct_idx {
                            self.local_structs.insert(name, sidx);
                            if ty == TypeId::UNKNOWN {
                                ty = TypeId::struct_type(sidx as u32);
                            }
                        } else if ty == TypeId::UNKNOWN {
                            ty = TypeId::I32;
                        }
                        let semi = self.expect(TokenKind::Semi, "`;`");
                        out.push((
                            StmtView::Let { name, mutable, ty, init },
                            Span::new(kw.span.start, semi.span.end),
                        ));
                        return;
                    }
                }

                // Standard Rust non-`Copy` struct move semantics: `let p2 = p1;`
                if let Some((ExprView::Var(src_sym), _)) = self.table.pod.expr_node(init) {
                    if let Some(&sidx) = self.local_structs.get(&src_sym) {
                        self.local_structs.insert(name, sidx);
                        if !self.table.structs.get(sidx).map(|d| d.is_copy).unwrap_or(false) {
                            let semi = self.expect(TokenKind::Semi, "`;`");
                            out.push((StmtView::Move { source: src_sym, dest: name }, Span::new(kw.span.start, semi.span.end)));
                            return;
                        }
                    }
                }

                if let TypeKind::Struct(sidx) = ty.classify() {
                    self.local_structs.insert(name, sidx);
                } else if let TypeKind::Enum(eidx) = ty.classify() {
                    self.local_enums.insert(name, eidx);
                } else if let Some(sidx) = self.infer_expr_struct_idx(init) {
                    self.local_structs.insert(name, sidx);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::struct_type(sidx as u32);
                    }
                } else if let Some((ExprView::EnumInit { enum_name, .. }, _)) =
                    self.table.pod.expr_node(init)
                {
                    if let Some((eidx, _)) = self.lookup_enum(enum_name) {
                        self.local_enums.insert(name, eidx);
                        if ty == TypeId::UNKNOWN {
                            ty = TypeId::enum_type(eidx as u32);
                        }
                    }
                }
                if !self.local_structs.contains_key(&name)
                    && !self.vec_vars.contains_key(&name)
                    && !self.map_vars.contains_key(&name)
                    && !self.string_vars.contains(&name)
                    && !self.slice_vars.contains(&name)
                {
                    self.scoped_scalars.insert(name);
                }
                if matches!(ty.classify(), TypeKind::Map(_, _)) || self.is_map_expr(init) {
                    let (k_ty, v_ty) = match ty.classify() {
                        TypeKind::Map(k, v) => (k, v),
                        _ => (TypeId::I32, TypeId::I32),
                    };
                    self.map_vars.insert(name, (k_ty, v_ty));
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::map_of(k_ty, v_ty);
                    }
                }
                if matches!(ty.classify(), TypeKind::Vec(_)) || self.is_vec_expr(init) {
                    let elem_ty = match ty.classify() {
                        TypeKind::Vec(e) => e,
                        _ => TypeId::I32,
                    };
                    self.vec_vars.insert(name, elem_ty);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::vec_of(elem_ty);
                    }
                }
                if ty == TypeId::STRING || self.is_string_expr(init) {
                    self.string_vars.insert(name);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::STRING;
                    }
                }
                if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
                    self.table.pod.expr_node(init)
                {
                    if self.table.symbols.resolve(callee) == "String::as_bytes" && arg_count >= 1 {
                        let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                        if let Some((ExprView::Var(str_sym), _)) = self.table.pod.expr_node(recv) {
                            self.bytes_alias_str.insert(name, str_sym);
                        }
                    }
                }
                if self.is_result_expr(init)
                    || matches!(ty.classify(), TypeKind::Enum(eidx) if self.table.enums.get(eidx).map(|e| self.table.symbols.resolve(e.name) == "Result").unwrap_or(false))
                {
                    self.result_vars.insert(name);
                }
                if ty == TypeId::BYTES
                    || ty == TypeId::STR
                    || matches!(
                        self.table.pod.expr_node(init).map(|(v, _)| v),
                        Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_) | ExprView::SubSlice { .. })
                    )
                {
                    self.slice_vars.insert(name);
                    if ty == TypeId::UNKNOWN {
                        ty = TypeId::BYTES;
                    }
                }
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Let { name, mutable, ty, init }, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwBreak => {
                let kw = self.advance();
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Break, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwContinue => {
                let kw = self.advance();
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((StmtView::Continue, Span::new(kw.span.start, semi.span.end)));
            }
            TokenKind::KwReturn => {
                let kw = self.advance();
                if self.peek().kind == TokenKind::Semi {
                    let semi = self.advance();
                    let zero = self.table.pod.push_expr(ExprView::IntLit(0), kw.span);
                    out.push((
                        StmtView::Return(zero),
                        Span::new(kw.span.start, semi.span.end),
                    ));
                    return;
                }
                let val = self.parse_expr(0);
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((
                    StmtView::Return(val),
                    Span::new(kw.span.start, semi.span.end),
                ));
            }
            TokenKind::Star => {
                let st = self.advance();
                let ptr_tok = self.expect(TokenKind::Ident, "pointer variable");
                let target = self.intern_tok(ptr_tok);
                let assign_op = self.advance();
                let rhs = self.parse_expr(0);
                let value = match assign_op.kind {
                    TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq => {
                        let ptr_var = self.table.pod.push_expr(ExprView::Var(target), ptr_tok.span);
                        let deref_lhs = self.table.pod.push_expr(ExprView::Deref(ptr_var), ptr_tok.span);
                        let bop = match assign_op.kind {
                            TokenKind::PlusEq => BinaryOp::Add,
                            TokenKind::MinusEq => BinaryOp::Sub,
                            _ => BinaryOp::Mul,
                        };
                        self.table.pod.push_expr(
                            ExprView::Binary {
                                op: bop,
                                lhs: deref_lhs,
                                rhs,
                            },
                            Span::new(st.span.start, self.span_of(rhs).end),
                        )
                    }
                    _ => rhs,
                };
                let semi = self.expect(TokenKind::Semi, "`;`");
                out.push((
                    StmtView::DerefAssign { target, value },
                    Span::new(st.span.start, semi.span.end),
                ));
            }
            TokenKind::Ident => {
                if self.peek_n(1).kind == TokenKind::Bang && self.peek().lexeme(self.source) == "assert_eq" {
                    let kw = self.advance();
                    self.advance();
                    self.expect(TokenKind::LParen, "`(`");
                    let lhs = self.parse_expr(0);
                    self.expect(TokenKind::Comma, "`,`");
                    let rhs = self.parse_expr(0);
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                            self.advance();
                        }
                    }
                    self.expect(TokenKind::RParen, "`)`");
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push(build_assert_eq_stmt(
                        &mut self.table,
                        lhs,
                        rhs,
                        kw.span,
                        Span::new(kw.span.start, semi.span.end),
                    ));
                    return;
                }

                let next_k = self.peek_n(1).kind;
                if matches!(
                    next_k,
                    TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                ) {
                    let t_tok = self.advance();
                    let target = self.intern_tok(t_tok);
                    let op_tok = self.advance();
                    let rhs = self.parse_expr(0);
                    let value = self.fold_compound_rhs(op_tok.kind, ExprView::Var(target), t_tok.span, rhs);
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((StmtView::Assign { target, value }, Span::new(t_tok.span.start, semi.span.end)));
                    return;
                }

                if self.peek_n(1).kind == TokenKind::Dot
                    && self.peek_n(2).kind == TokenKind::Ident
                    && matches!(
                        self.peek_n(3).kind,
                        TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                    )
                {
                    let b_tok = self.advance();
                    let base = self.intern_tok(b_tok);
                    self.advance();
                    let f_tok = self.advance();
                    let field = self.intern_tok(f_tok);
                    let op_tok = self.advance();
                    let rhs = self.parse_expr(0);
                    let value = if op_tok.kind == TokenKind::Eq {
                        rhs
                    } else {
                        let base_expr = self.table.pod.push_expr(ExprView::Var(base), b_tok.span);
                        self.fold_compound_rhs(
                            op_tok.kind,
                            ExprView::FieldAccess { base: base_expr, field },
                            Span::new(b_tok.span.start, f_tok.span.end),
                            rhs,
                        )
                    };
                    let semi = self.expect(TokenKind::Semi, "`;`");
                    out.push((StmtView::FieldAssign { base, field, value }, Span::new(b_tok.span.start, semi.span.end)));
                    return;
                }

                if self.peek_n(1).kind == TokenKind::LBracket {
                    let saved = self.cursor;
                    let b_tok = self.advance();
                    let base = self.intern_tok(b_tok);
                    self.advance();
                    let index = self.parse_expr(0);
                    if self.peek().kind == TokenKind::RBracket
                        && matches!(
                            self.peek_n(1).kind,
                            TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq
                        )
                    {
                        self.advance();
                        let op_tok = self.advance();
                        let rhs = self.parse_expr(0);
                        let value = if op_tok.kind == TokenKind::Eq {
                            rhs
                        } else {
                            self.fold_compound_rhs(op_tok.kind, ExprView::ArrayIndex { base, index }, b_tok.span, rhs)
                        };
                        let semi = self.expect(TokenKind::Semi, "`;`");
                        out.push((StmtView::IndexAssign { base, index, value }, Span::new(b_tok.span.start, semi.span.end)));
                        return;
                    }
                    self.cursor = saved;
                }

                self.parse_tail_or_expr_stmt(out);
            }
            _ => {
                self.parse_tail_or_expr_stmt(out);
            }
        }
    }

    fn fold_compound_rhs(
        &mut self,
        op_kind: TokenKind,
        lhs_view: ExprView,
        lhs_span: Span,
        rhs: ExprId,
    ) -> ExprId {
        let bop = match op_kind {
            TokenKind::PlusEq => BinaryOp::Add,
            TokenKind::MinusEq => BinaryOp::Sub,
            TokenKind::StarEq => BinaryOp::Mul,
            _ => return rhs,
        };
        let lhs_id = self.table.pod.push_expr(lhs_view, lhs_span);
        let sp = Span::new(lhs_span.start, self.span_of(rhs).end);
        self.table
            .pod
            .push_expr(ExprView::Binary { op: bop, lhs: lhs_id, rhs }, sp)
    }

    fn parse_tail_or_expr_stmt(&mut self, out: &mut Vec<(StmtView, Span)>) {
        let expr = self.parse_expr(0);
        let sp = self.span_of(expr);
        if self.peek().kind == TokenKind::Semi {
            let semi = self.advance();
            if let Some((ExprView::Call { callee, list_start, arg_count }, _)) =
                self.table.pod.expr_node(expr)
            {
                if self.table.symbols.resolve(callee) == "process_exit" && arg_count >= 1 {
                    let code_expr = self.table.pod.expr_list(list_start, arg_count)[0];
                    out.push((StmtView::Return(code_expr), Span::new(sp.start, semi.span.end)));
                    return;
                }
            }
            out.push((StmtView::Expr(expr), Span::new(sp.start, semi.span.end)));
        } else if self.current_return_ty == TypeId::UNIT {
            out.push((StmtView::Expr(expr), sp));
        } else {
            out.push((StmtView::Return(expr), sp));
        }
    }

    fn parse_expr(&mut self, min_prec: u8) -> ExprId {
        let mut lhs = self.parse_postfix();
        loop {
            let cur = self.peek();
            if cur.kind == TokenKind::PipePipe && 1 >= min_prec {
                self.advance();
                let raw_rhs = self.parse_expr(2);
                let sp = Span::new(self.span_of(lhs).start, self.span_of(raw_rhs).end);
                lhs = build_short_circuit_expr(&mut self.table, true, lhs, raw_rhs, cur.span, sp);
                continue;
            }
            if cur.kind == TokenKind::AmpAmp && 2 >= min_prec {
                self.advance();
                let raw_rhs = self.parse_expr(3);
                let sp = Span::new(self.span_of(lhs).start, self.span_of(raw_rhs).end);
                lhs = build_short_circuit_expr(&mut self.table, false, lhs, raw_rhs, cur.span, sp);
                continue;
            }
            let Some((op, prec)) = token_binop_prec(cur.kind) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.advance();
            let rhs = self.parse_expr(prec + 1);
            let sp = Span::new(self.span_of(lhs).start, self.span_of(rhs).end);
            lhs = self.table.pod.push_expr(ExprView::Binary { op, lhs, rhs }, sp);
        }
        lhs
    }

    fn is_slice_expr(&self, expr: ExprId) -> bool {
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::ByteStrLit(_) | ExprView::StrLit(_) | ExprView::SubSlice { .. }) => true,
            Some(ExprView::Var(sym)) => self.slice_vars.contains(&sym),
            _ => false,
        }
    }

    fn parse_postfix(&mut self) -> ExprId {
        let mut expr = self.parse_prefix();
        loop {
            match self.peek().kind {
                TokenKind::Question => {
                    let q_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, q_tok.span.end);
                    expr = self.table.pod.push_expr(ExprView::Try(expr), sp);
                }
                TokenKind::KwAs => {
                    self.advance();
                    let ty_tok = self.advance();
                    let sp = Span::new(self.span_of(expr).start, ty_tok.span.end);
                    if ty_tok.lexeme(self.source) == "u8" {
                        let mask = self.table.pod.push_expr(ExprView::IntLit(0xFF), ty_tok.span);
                        expr = self
                            .table
                            .pod
                            .push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: expr, rhs: mask }, sp);
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    let f_tok = self.expect(TokenKind::Ident, "field or method name");
                    let mname = f_tok.lexeme(self.source);
                    if self.peek().kind == TokenKind::LParen {
                        let (args, rp_end) = self.parse_paren_args();
                        let sp = Span::new(self.span_of(expr).start, rp_end);

                        if mname == "len" && args.is_empty() && self.is_slice_expr(expr) {
                            expr = self.table.pod.push_expr(ExprView::SliceLen(expr), sp);
                            continue;
                        }
                        if mname == "is_empty" && args.is_empty() && self.is_slice_expr(expr) {
                            let slen = self.table.pod.push_expr(ExprView::SliceLen(expr), sp);
                            let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                            expr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: slen, rhs: z }, sp);
                            continue;
                        }
                        if mname == "as_bytes" && args.is_empty() {
                            if self.is_string_expr(expr) {
                                expr = self.push_recv_call("String::as_bytes", expr, &[], sp);
                            }
                            continue;
                        }

                        if self.is_string_expr(expr)
                            && matches!(mname, "push_str" | "push" | "len" | "is_empty" | "clear")
                        {
                            if mname == "is_empty" {
                                let slen = self.push_recv_call("String::len", expr, &[], sp);
                                let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                expr = self.table.pod.push_expr(
                                    ExprView::Binary { op: BinaryOp::Eq, lhs: slen, rhs: z },
                                    sp,
                                );
                                continue;
                            }
                            let mapped = if mname == "push" {
                                "String::push_byte".to_string()
                            } else {
                                format!("String::{}", mname)
                            };
                            expr = self.push_recv_call(&mapped, expr, &args, sp);
                            continue;
                        }

                        if args.is_empty() && matches!(mname, "len" | "is_empty") {
                            if let Some((ExprView::Var(bs), _)) = self.table.pod.expr_node(expr) {
                                if let Some(&str_sym) = self.bytes_alias_str.get(&bs) {
                                    let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                                    let slen = self.push_recv_call("String::len", s_var, &[], sp);
                                    if mname == "is_empty" {
                                        let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                        expr = self.table.pod.push_expr(
                                            ExprView::Binary { op: BinaryOp::Eq, lhs: slen, rhs: z },
                                            sp,
                                        );
                                    } else {
                                        expr = slen;
                                    }
                                    continue;
                                }
                            }
                        }

                        if self.is_vec_expr(expr) && matches!(mname, "push" | "pop" | "len" | "is_empty" | "clear") {
                            if mname == "pop" {
                                let _ = ensure_builtin_enum(&mut self.table, "Option");
                            }
                            if mname == "is_empty" {
                                let vlen = self.push_recv_call("Vec::len", expr, &[], sp);
                                let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                expr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: vlen, rhs: z }, sp);
                                continue;
                            }
                            expr = self.push_recv_call(&format!("Vec::{}", mname), expr, &args, sp);
                            continue;
                        }

                        if self.is_map_expr(expr)
                            && matches!(mname, "insert" | "get" | "contains_key" | "remove" | "len" | "is_empty" | "clear")
                        {
                            if matches!(mname, "insert" | "get" | "remove") {
                                let _ = ensure_builtin_enum(&mut self.table, "Option");
                            }
                            if mname == "is_empty" {
                                let mlen = self.push_recv_call("HashMap::len", expr, &[], sp);
                                let z = self.table.pod.push_expr(ExprView::IntLit(0), sp);
                                expr = self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: mlen, rhs: z }, sp);
                                continue;
                            }
                            expr = self.push_recv_call(&format!("HashMap::{}", mname), expr, &args, sp);
                            continue;
                        }

                        if matches!(mname, "copied" | "cloned") && args.is_empty() {
                            continue;
                        }

                        if matches!(mname, "is_some" | "is_none" | "is_ok" | "is_err" | "unwrap" | "unwrap_or") {
                            let is_res = self.is_result_expr(expr);
                            let bind_sym = self.fresh_synth_sym("adt_v");
                            if let Some(sugared) = lower_adt_method_sugar(&mut self.table, expr, mname, args.first().copied(), is_res, sp, bind_sym) {
                                expr = sugared;
                                continue;
                            }
                        }

                        let struct_prefix = self
                            .infer_expr_struct_idx(expr)
                            .and_then(|sidx| self.table.structs.get(sidx))
                            .map(|sd| self.table.symbols.resolve(sd.name).to_string())
                            .or_else(|| {
                                let suffix = format!("::{}", mname);
                                self.table.functions.iter().find_map(|f| self.table.symbols.resolve(f.name).strip_suffix(&suffix).map(|s| s.to_string()))
                            })
                            .unwrap_or_else(|| "Self".to_string());

                        expr = self.push_recv_call(&format!("{}::{}", struct_prefix, mname), expr, &args, sp);
                    } else {
                        let field = self.intern_tok(f_tok);
                        let sp = Span::new(self.span_of(expr).start, f_tok.span.end);
                        expr = self.table.pod.push_expr(ExprView::FieldAccess { base: expr, field }, sp);
                    }
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr(0);
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    let sp = Span::new(self.span_of(expr).start, rb.span.end);
                    match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                        Some(ExprView::Call { callee, list_start, arg_count })
                            if self.table.symbols.resolve(callee) == "String::as_bytes"
                                && arg_count >= 1 =>
                        {
                            let recv = self.table.pod.expr_list(list_start, arg_count)[0];
                            expr = self.push_recv_call("String::byte_at", recv, &[index], sp);
                        }
                        Some(ExprView::Var(bs)) if self.bytes_alias_str.contains_key(&bs) => {
                            let str_sym = self.bytes_alias_str[&bs];
                            let s_var = self.table.pod.push_expr(ExprView::Var(str_sym), sp);
                            expr = self.push_recv_call("String::byte_at", s_var, &[index], sp);
                        }
                        Some(ExprView::Var(sym)) if self.map_vars.contains_key(&sym) => {
                            let recv = self.table.pod.push_expr(ExprView::Var(sym), self.span_of(expr));
                            expr = self.push_recv_call("HashMap::index", recv, &[index], sp);
                        }
                        Some(ExprView::Var(sym)) if !self.slice_vars.contains(&sym) => {
                            expr = self.table.pod.push_expr(ExprView::ArrayIndex { base: sym, index }, sp);
                        }
                        _ => {
                            expr = self.table.pod.push_expr(ExprView::SliceIndex { base: expr, index }, sp);
                        }
                    }
                }
                TokenKind::LParen => {
                    if let Some((c_eid, c_bind)) = self.last_closure_expr.clone() {
                        if c_eid == expr {
                            self.last_closure_expr = None;
                            let (args, rp_end) = self.parse_paren_args();
                            let sp = Span::new(self.span_of(expr).start, rp_end);
                            let mut full = Vec::with_capacity(1 + args.len());
                            if c_bind.env_struct_idx.is_some() {
                                full.push(expr);
                            }
                            full.extend_from_slice(&args);
                            let callee_sym = self.table.symbols.intern(&c_bind.fn_name);
                            let (list_start, arg_count) = self.table.pod.push_expr_list(&full);
                            expr = self.table.pod.push_expr(
                                ExprView::Call {
                                    callee: callee_sym,
                                    list_start,
                                    arg_count,
                                },
                                sp,
                            );
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        expr
    }

    fn parse_match_expr(&mut self, kw_tok: Token) -> ExprId {
        let scrutinee = self.parse_expr(0);
        self.expect(TokenKind::LBrace, "`{`");
        let mut arms = Vec::new();

        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            let pat_start = self.peek().span.start;
            let mut enum_name = SymbolId::NONE;
            let mut variant_name = SymbolId::NONE;
            let mut is_wildcard = false;
            let mut bindings = [SymbolId::NONE; 2];
            let mut binding_count = 0u8;

            match self.peek().kind {
                TokenKind::Ident if self.peek().lexeme(self.source) == "_" => {
                    self.advance();
                    is_wildcard = true;
                }
                TokenKind::IntLit(v) => {
                    self.advance();
                    variant_name = self.table.symbols.intern(&v.to_string());
                }
                TokenKind::Minus => {
                    self.advance();
                    if let TokenKind::IntLit(v) = self.peek().kind {
                        self.advance();
                        variant_name = self.table.symbols.intern(&(-v).to_string());
                    }
                }
                TokenKind::Ident => {
                    let (mut en, vn, bds, cnt) = self.parse_enum_pattern();
                    if en != SymbolId::NONE && self.lookup_enum(en).is_none() {
                        if let Some((ExprView::Var(ssym), _)) =
                            self.table.pod.expr_node(scrutinee)
                        {
                            if let Some(&eidx) = self.local_enums.get(&ssym) {
                                if let Some(ed) = self.table.enums.get(eidx) {
                                    en = ed.name;
                                }
                            }
                        }
                    }
                    enum_name = en;
                    variant_name = vn;
                    bindings = bds;
                    binding_count = cnt;
                }
                _ => {
                    self.advance();
                    is_wildcard = true;
                }
            }

            self.expect(TokenKind::FatArrow, "`=>`");
            let body = if self.peek().kind == TokenKind::LBrace {
                self.advance();
                let inner = self.parse_expr(0);
                self.expect(TokenKind::RBrace, "`}`");
                inner
            } else {
                self.parse_expr(0)
            };
            let arm_end = self.span_of(body).end;
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }

            arms.push(MatchArm {
                enum_name,
                variant_name,
                is_wildcard,
                bindings,
                binding_count,
                body,
                span: Span::new(pat_start, arm_end),
            });
        }

        let rb = self.expect(TokenKind::RBrace, "`}`");
        let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
        self.table.pod.push_expr(
            ExprView::Match { scrutinee, arm_start, arm_count },
            Span::new(kw_tok.span.start, rb.span.end),
        )
    }

    fn parse_prefix(&mut self) -> ExprId {
        let tok = self.advance();
        match tok.kind {
            TokenKind::IntLit(v) => self.table.pod.push_expr(ExprView::IntLit(v), tok.span),
            TokenKind::KwTrue => self.table.pod.push_expr(ExprView::BoolLit(true), tok.span),
            TokenKind::KwFalse => self.table.pod.push_expr(ExprView::BoolLit(false), tok.span),
            TokenKind::StrLit => {
                let sym = self.table.symbols.intern(&unescape_rust_str(tok.lexeme(self.source)));
                self.table.pod.push_expr(ExprView::StrLit(sym), tok.span)
            }
            TokenKind::ByteStrLit => {
                let sym = self.table.symbols.intern(&unescape_rust_str(tok.lexeme(self.source)));
                self.table.pod.push_expr(ExprView::ByteStrLit(sym), tok.span)
            }
            TokenKind::KwMatch => self.parse_match_expr(tok),
            TokenKind::LBracket => {
                if self.peek().kind == TokenKind::RBracket {
                    let rb = self.advance();
                    return self.table.pod.push_expr(
                        ExprView::ArrayLit { list_start: 0, list_len: 0 },
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
                let first = self.parse_expr(0);
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                    let n_tok = self.advance();
                    let count = match n_tok.kind {
                        TokenKind::IntLit(n) if n > 0 => n as usize,
                        TokenKind::Ident => {
                            let s = self.intern_tok(n_tok);
                            self.const_values.get(&s).copied().unwrap_or(1).max(1) as usize
                        }
                        _ => 1,
                    };
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    let items = vec![first; count];
                    let (list_start, list_len) = self.table.pod.push_expr_list(&items);
                    return self.table.pod.push_expr(
                        ExprView::ArrayLit { list_start, list_len },
                        Span::new(tok.span.start, rb.span.end),
                    );
                }
                let mut items = vec![first];
                while self.peek().kind == TokenKind::Comma {
                    self.advance();
                    if self.peek().kind == TokenKind::RBracket {
                        break;
                    }
                    items.push(self.parse_expr(0));
                }
                let rb = self.expect(TokenKind::RBracket, "`]`");
                let (list_start, list_len) = self.table.pod.push_expr_list(&items);
                self.table.pod.push_expr(
                    ExprView::ArrayLit { list_start, list_len },
                    Span::new(tok.span.start, rb.span.end),
                )
            }
            TokenKind::Bang => {
                let rhs = self.parse_postfix();
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                let sp = Span::new(tok.span.start, self.span_of(rhs).end);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: rhs, rhs: zero }, sp)
            }
            TokenKind::Minus => {
                let zero = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                let rhs = self.parse_postfix();
                let sp = Span::new(tok.span.start, self.span_of(rhs).end);
                self.table.pod.push_expr(ExprView::Binary { op: BinaryOp::Sub, lhs: zero, rhs }, sp)
            }
            TokenKind::Amp => {
                let kind = if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                    BorrowKind::Mutable
                } else {
                    BorrowKind::Shared
                };
                if kind == BorrowKind::Shared
                    && (self.peek().kind != TokenKind::Ident
                        || matches!(self.peek_n(1).kind, TokenKind::ColonColon | TokenKind::LParen))
                {
                    return self.parse_postfix();
                }
                let t_tok = self.expect(TokenKind::Ident, "borrowed target");
                let target = self.intern_tok(t_tok);
                if self.peek().kind == TokenKind::Dot {
                    self.advance();
                    let f_tok = self.expect(TokenKind::Ident, "struct field");
                    let field = self.intern_tok(f_tok);
                    self.table.pod.push_expr(
                        ExprView::BorrowField { kind, base: target, field },
                        Span::new(tok.span.start, f_tok.span.end),
                    )
                } else if self.peek().kind == TokenKind::LBracket {
                    self.advance();
                    let base_var = self.table.pod.push_expr(ExprView::Var(target), t_tok.span);
                    if self.peek().kind == TokenKind::DotDot {
                        self.advance();
                        let start = self.table.pod.push_expr(ExprView::IntLit(0), tok.span);
                        let end = if self.peek().kind == TokenKind::RBracket {
                            self.table.pod.push_expr(ExprView::SliceLen(base_var), tok.span)
                        } else {
                            self.parse_expr(0)
                        };
                        let rb = self.expect(TokenKind::RBracket, "`]`");
                        return self.table.pod.push_expr(
                            ExprView::SubSlice { base: base_var, start, end },
                            Span::new(tok.span.start, rb.span.end),
                        );
                    }
                    let first = self.parse_expr(0);
                    if self.peek().kind == TokenKind::DotDot {
                        self.advance();
                        let end = if self.peek().kind == TokenKind::RBracket {
                            self.table.pod.push_expr(ExprView::SliceLen(base_var), tok.span)
                        } else {
                            self.parse_expr(0)
                        };
                        let rb = self.expect(TokenKind::RBracket, "`]`");
                        return self.table.pod.push_expr(
                            ExprView::SubSlice { base: base_var, start: first, end },
                            Span::new(tok.span.start, rb.span.end),
                        );
                    }
                    let rb = self.expect(TokenKind::RBracket, "`]`");
                    build_elem_borrow_expr(&mut self.table, kind, target, first, Span::new(tok.span.start, rb.span.end))
                } else {
                    self.table.pod.push_expr(
                        ExprView::Borrow { kind, target },
                        Span::new(tok.span.start, t_tok.span.end),
                    )
                }
            }
            TokenKind::Pipe | TokenKind::PipePipe => self.parse_closure_expr(tok, tok.kind == TokenKind::PipePipe),
            TokenKind::KwMove => {
                let is_or = self.peek().kind == TokenKind::PipePipe;
                let pipe_tok = self.advance();
                self.parse_closure_expr(pipe_tok, is_or)
            }
            TokenKind::Star => {
                let inner = self.parse_postfix();
                let sp = Span::new(tok.span.start, self.span_of(inner).end);
                self.table.pod.push_expr(ExprView::Deref(inner), sp)
            }
            TokenKind::LParen => {
                if self.peek().kind == TokenKind::RParen {
                    let rp = self.advance();
                    return self.table.pod.push_expr(ExprView::IntLit(0), Span::new(tok.span.start, rp.span.end));
                }
                let inner = self.parse_expr(0);
                self.expect(TokenKind::RParen, "`)`");
                inner
            }
            TokenKind::KwIf => self.parse_if_expr(tok),
            TokenKind::Ident => {
                let raw_ident = tok.lexeme(self.source);
                let mut resolved_ident: String = if raw_ident == "Self" {
                    self.current_impl
                        .as_ref()
                        .map(|(_, _, n)| n.clone())
                        .unwrap_or_else(|| "Self".to_string())
                } else {
                    raw_ident.to_string()
                };
                if (resolved_ident == "Option" || resolved_ident == "Result")
                    && self.peek().kind == TokenKind::ColonColon
                {
                    let _ = ensure_builtin_enum(&mut self.table, &resolved_ident);
                }
                if self.generic_templates.contains_key(&resolved_ident)
                    && self.peek().kind == TokenKind::ColonColon
                    && self.peek_n(1).kind == TokenKind::Lt
                {
                    self.advance(); // `::`
                    let targs = self.parse_angle_type_args();
                    if let Some(mangled) = self.ensure_monomorphized(&resolved_ident, &targs) {
                        resolved_ident = mangled;
                    }
                } else if self.generic_templates.contains_key(&resolved_ident) {
                    if let Some(ref exp) = self.expected_struct_name {
                        let pfx = format!("{}__", resolved_ident);
                        if exp.starts_with(&pfx) {
                            resolved_ident = exp.clone();
                        }
                    }
                }
                let mut sym = self.table.symbols.intern(&resolved_ident);

                if self.peek().kind == TokenKind::ColonColon {
                    let mut segs = vec![resolved_ident.clone()];
                    let mut last_end = tok.span.end;
                    while self.peek().kind == TokenKind::ColonColon {
                        self.advance();
                        let sub_tok = self.expect(TokenKind::Ident, "path segment");
                        last_end = sub_tok.span.end;
                        segs.push(sub_tok.lexeme(self.source).to_string());
                    }

                    if segs.len() == 2 && self.lookup_enum(sym).is_some() {
                        let sub_sym = self.table.symbols.intern(&segs[1]);
                        let (payloads, end_p) = if self.peek().kind == TokenKind::LParen {
                            self.parse_paren_args()
                        } else {
                            (Vec::new(), last_end)
                        };
                        let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                        return self.table.pod.push_expr(
                            ExprView::EnumInit { enum_name: sym, variant: sub_sym, list_start, payload_len: len.min(255) as u8 },
                            Span::new(tok.span.start, end_p),
                        );
                    }

                    if matches!(segs.first().map(|s| s.as_str()), Some("crate" | "self")) && segs.len() > 1 {
                        segs.remove(0);
                    }
                    let joined = normalize_std_path(&segs.join("::"), &self.std_fn_aliases);
                    let qual_sym = self.table.symbols.intern(&joined);
                    if self.peek().kind == TokenKind::LParen {
                        let (args, end_p) = self.parse_paren_args();
                        let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                        return self.table.pod.push_expr(
                            ExprView::Call { callee: qual_sym, list_start, arg_count },
                            Span::new(tok.span.start, end_p),
                        );
                    }
                    return self.table.pod.push_expr(ExprView::Var(qual_sym), Span::new(tok.span.start, last_end));
                }

                // Unqualified Rust Prelude constructors (`Some(v)`, `None`, `Ok(v)`, `Err(e)`)
                if let Some((e_str, v_str, takes_payload)) = resolve_prelude_variant(&resolved_ident) {
                    let _ = ensure_builtin_enum(&mut self.table, e_str);
                    let enum_sym = self.table.symbols.intern(e_str);
                    let var_sym = self.table.symbols.intern(v_str);
                    let (payloads, end_pos) = if takes_payload && self.peek().kind == TokenKind::LParen {
                        self.parse_paren_args()
                    } else {
                        (Vec::new(), tok.span.end)
                    };
                    let (list_start, len) = self.table.pod.push_expr_list(&payloads);
                    return self.table.pod.push_expr(
                        ExprView::EnumInit { enum_name: enum_sym, variant: var_sym, list_start, payload_len: len.min(255) as u8 },
                        Span::new(tok.span.start, end_pos),
                    );
                }

                if self.peek().kind == TokenKind::LParen {
                    let (mut args, end_p) = self.parse_paren_args();
                    let callee_sym = if let Some(cbind) = self.closure_vars.get(&sym).cloned() {
                        if cbind.env_struct_idx.is_some() {
                            let recv = self.table.pod.push_expr(ExprView::Var(sym), tok.span);
                            args.insert(0, recv);
                        }
                        self.table.symbols.intern(&cbind.fn_name)
                    } else {
                        let norm_callee = normalize_std_path(&resolved_ident, &self.std_fn_aliases);
                        self.table.symbols.intern(&norm_callee)
                    };
                    let (list_start, arg_count) = self.table.pod.push_expr_list(&args);
                    return self.table.pod.push_expr(
                        ExprView::Call { callee: callee_sym, list_start, arg_count },
                        Span::new(tok.span.start, end_p),
                    );
                }

                if self.peek().kind == TokenKind::LBrace {
                    if self.lookup_struct(sym).is_none()
                        && self.generic_templates.contains_key(&resolved_ident)
                    {
                        self.advance();
                        let mut provided = Vec::new();
                        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                            let f_tok = self.expect(TokenKind::Ident, "field initializer");
                            let f_sym = self.intern_tok(f_tok);
                            let val = if self.peek().kind == TokenKind::Colon {
                                self.advance();
                                self.parse_expr(0)
                            } else {
                                self.table.pod.push_expr(ExprView::Var(f_sym), f_tok.span)
                            };
                            provided.push((f_sym, val));
                            if self.peek().kind == TokenKind::Comma {
                                self.advance();
                            }
                        }
                        let rb = self.expect(TokenKind::RBrace, "`}`");
                        let param_cnt = self
                            .generic_templates
                            .get(&resolved_ident)
                            .map(|t| t.type_params.len())
                            .unwrap_or(1);
                        let mut inferred_args = Vec::with_capacity(param_cnt);
                        for idx in 0..param_cnt {
                            let ty_name = provided
                                .get(idx)
                                .map(|&(_, eid)| self.infer_expr_type_name(eid))
                                .unwrap_or_else(|| "i32".to_string());
                            inferred_args.push(ty_name);
                        }
                        if let Some(mangled) =
                            self.ensure_monomorphized(&resolved_ident, &inferred_args)
                        {
                            sym = self.table.symbols.intern(&mangled);
                        }
                        if let Some((_, def)) = self.lookup_struct(sym) {
                            let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                            return build_ordered_struct_init(&mut self.table, sym, &expected, &provided, tok.span, Span::new(tok.span.start, rb.span.end));
                        }
                    } else if let Some((_, def)) = self.lookup_struct(sym) {
                        let expected: Vec<SymbolId> = def.fields.iter().map(|f| f.name).collect();
                        self.advance();
                        let mut provided = Vec::new();
                        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
                            let f_tok = self.expect(TokenKind::Ident, "field initializer");
                            let f_sym = self.intern_tok(f_tok);
                            let val = if self.peek().kind == TokenKind::Colon {
                                self.advance();
                                self.parse_expr(0)
                            } else {
                                self.table.pod.push_expr(ExprView::Var(f_sym), f_tok.span)
                            };
                            provided.push((f_sym, val));
                            if self.peek().kind == TokenKind::Comma {
                                self.advance();
                            }
                        }
                        let rb = self.expect(TokenKind::RBrace, "`}`");
                        return build_ordered_struct_init(&mut self.table, sym, &expected, &provided, tok.span, Span::new(tok.span.start, rb.span.end));
                    }
                }

                if let Some(&cval) = self.const_values.get(&sym) {
                    return self.table.pod.push_expr(ExprView::IntLit(cval), tok.span);
                }
                self.table.pod.push_expr(ExprView::Var(sym), tok.span)
            }
            _ => self.table.pod.push_expr(ExprView::IntLit(0), tok.span),
        }
    }

    fn push_recv_call(&mut self, callee: &str, recv: ExprId, args: &[ExprId], sp: Span) -> ExprId {
        let callee_sym = self.table.symbols.intern(callee);
        let mut full = Vec::with_capacity(1 + args.len());
        full.push(recv);
        full.extend_from_slice(args);
        let (list_start, arg_count) = self.table.pod.push_expr_list(&full);
        self.table.pod.push_expr(ExprView::Call { callee: callee_sym, list_start, arg_count }, sp)
    }

    fn parse_paren_args(&mut self) -> (Vec<ExprId>, u32) {
        self.advance();
        let mut args = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RParen {
            args.push(self.parse_expr(0));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let rp = self.expect(TokenKind::RParen, "`)`");
        (args, rp.span.end)
    }

    fn parse_if_expr(&mut self, kw_tok: Token) -> ExprId {
        if self.peek().kind == TokenKind::KwLet {
            self.advance();
            let pat_start = self.peek().span.start;
            let (enum_name, variant_name, bindings, binding_count) = self.parse_enum_pattern();
            self.expect(TokenKind::Eq, "`=`");
            let scrutinee = self.parse_expr(0);
            let bind_ty = self.infer_vec_pop_elem_ty(scrutinee).unwrap_or(TypeId::I32);
            let prev_bind = if bindings[0] != SymbolId::NONE {
                self.local_structs.get(&bindings[0]).copied()
            } else {
                None
            };
            if let TypeKind::Struct(sidx) = bind_ty.classify() {
                if bindings[0] != SymbolId::NONE {
                    self.local_structs.insert(bindings[0], sidx);
                }
            }
            self.expect(TokenKind::LBrace, "`{`");
            let then_expr = self.parse_expr(0);
            let rb_then = self.expect(TokenKind::RBrace, "`}`");
            if bindings[0] != SymbolId::NONE {
                if let Some(prev_s) = prev_bind {
                    self.local_structs.insert(bindings[0], prev_s);
                } else if matches!(bind_ty.classify(), TypeKind::Struct(_)) {
                    self.local_structs.remove(&bindings[0]);
                }
            }
            let mut end_pos = rb_then.span.end;
            let else_expr = if self.peek().kind == TokenKind::KwElse {
                self.advance();
                if self.peek().kind == TokenKind::KwIf {
                    let next_kw = self.advance();
                    let ex = self.parse_if_expr(next_kw);
                    end_pos = self.span_of(ex).end;
                    ex
                } else {
                    self.expect(TokenKind::LBrace, "`{`");
                    let ex = self.parse_expr(0);
                    end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
                    ex
                }
            } else {
                self.table.pod.push_expr(ExprView::IntLit(0), rb_then.span)
            };
            let arms = [
                MatchArm {
                    enum_name,
                    variant_name,
                    is_wildcard: false,
                    bindings,
                    binding_count,
                    body: then_expr,
                    span: Span::new(pat_start, rb_then.span.end),
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 2],
                    binding_count: 0,
                    body: else_expr,
                    span: Span::new(rb_then.span.start, end_pos),
                },
            ];
            let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
            return self.table.pod.push_expr(
                ExprView::Match {
                    scrutinee,
                    arm_start,
                    arm_count,
                },
                Span::new(kw_tok.span.start, end_pos),
            );
        }
        let cond = self.parse_expr(0);
        self.expect(TokenKind::LBrace, "`{`");
        let then_expr = self.parse_expr(0);
        let rb_then = self.expect(TokenKind::RBrace, "`}`");
        let mut else_expr = ExprId::NONE;
        let mut has_else = false;
        let mut end_pos = rb_then.span.end;
        if self.peek().kind == TokenKind::KwElse {
            self.advance();
            if self.peek().kind == TokenKind::KwIf {
                let next_kw = self.advance();
                else_expr = self.parse_if_expr(next_kw);
                has_else = true;
                end_pos = self.span_of(else_expr).end;
            } else {
                self.expect(TokenKind::LBrace, "`{`");
                else_expr = self.parse_expr(0);
                has_else = true;
                end_pos = self.expect(TokenKind::RBrace, "`}`").span.end;
            }
        }
        self.table.pod.push_expr(
            ExprView::If { cond, then_expr, else_expr, has_else },
            Span::new(kw_tok.span.start, end_pos),
        )
    }

    pub(super) fn parse_stmt_vec(&mut self) -> (Vec<(StmtView, Span)>, Span) {
        let lb = self.expect(TokenKind::LBrace, "`{`");
        let mut items = Vec::new();
        while !self.is_eof() && self.peek().kind != TokenKind::RBrace {
            self.parse_stmt_into(&mut items);
        }
        let rb = self.expect(TokenKind::RBrace, "`}`");
        (items, Span::new(lb.span.start, rb.span.end))
    }

    fn infer_expr_type_name(&self, expr: ExprId) -> String {
        if let Some(sidx) = self.infer_expr_struct_idx(expr) {
            if let Some(sd) = self.table.structs.get(sidx) {
                return self.table.symbols.resolve(sd.name).to_string();
            }
        }
        match self.table.pod.expr_node(expr).map(|(v, _)| v) {
            Some(ExprView::BoolLit(_)) => "bool".to_string(),
            Some(e) if self.is_string_expr_view(e) => "String".to_string(),
            _ => "i32".to_string(),
        }
    }

    fn parse_closure_expr(&mut self, start_tok: Token, empty_pipes: bool) -> ExprId {
        let mut params = Vec::new();
        let mut newly_added_params = Vec::new();
        if !empty_pipes {
            while !self.is_eof() && self.peek().kind != TokenKind::Pipe {
                if self.peek().kind == TokenKind::KwMut {
                    self.advance();
                }
                let p_tok = self.expect(TokenKind::Ident, "closure parameter");
                let p_sym = self.intern_tok(p_tok);
                let p_ty = if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    self.parse_type()
                } else {
                    TypeId::I32
                };
                if self.scoped_scalars.insert(p_sym) {
                    newly_added_params.push(p_sym);
                }
                params.push((p_sym, p_ty));
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::Pipe, "`|`");
        }
        let return_ty = if self.peek().kind == TokenKind::Arrow {
            self.advance();
            self.parse_type()
        } else {
            TypeId::I32
        };

        let (body_stmts, end_pos) = if self.peek().kind == TokenKind::LBrace {
            let (stmts, sp) = self.parse_stmt_vec();
            (stmts, sp.end)
        } else {
            let body_e = self.parse_expr(0);
            let e_sp = self.span_of(body_e);
            (vec![(StmtView::Return(body_e), e_sp)], e_sp.end)
        };
        for p in newly_added_params {
            self.scoped_scalars.remove(&p);
        }

        let free_vars = collect_closure_free_vars(
            &self.table,
            &body_stmts,
            &params,
            &self.scoped_scalars,
        );
        let cid = self.synth_counter;
        self.synth_counter += 1;
        let full_sp = Span::new(start_tok.span.start, end_pos);
        let (binding, init_expr) = build_closure_items(
            &mut self.table,
            cid,
            params,
            return_ty,
            body_stmts,
            free_vars,
            full_sp,
        );
        self.last_closure_expr = Some((init_expr, binding));
        init_expr
    }
}
