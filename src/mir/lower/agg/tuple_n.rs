//! N-element tuple lowering verification tests (pattern & let-else lowering live in `aux_ext::match_ext`).

#[cfg(test)]
mod tests {
    use crate::core::cold_meta::{Const64Kind, LetElseMeta, MatchArmExtMeta, MatchPatKind, TupleMeta};
    use crate::core::pod_ast::{
        AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView,
    };
    use crate::core::{BinaryOp, ExprId, OptLevel, Span, SymbolId, TypeId};
    use crate::mir::{MirLowerer, MirVm};

    fn sp() -> Span { Span::new(0, 1) }
    fn sp_at(s: u32) -> Span { Span::new(s, s + 1) }
    fn i32_lit(t: &mut AstTable, v: i32) -> ExprId { t.pod.push_expr(ExprView::IntLit(v), sp()) }
    fn i64_lit(t: &mut AstTable, v: i64) -> ExprId {
        let p = t.cold.intern_const64(Const64Kind::Int, v as u64);
        t.pod.push_expr(ExprView::Int64Lit { is_unsigned: false, pool_idx: p }, sp())
    }
    fn var_e(t: &mut AstTable, n: &str) -> ExprId {
        let s = t.symbols.intern(n);
        t.pod.push_expr(ExprView::Var(s), sp())
    }
    fn bin_e(t: &mut AstTable, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        t.pod.push_expr(ExprView::Binary { op, lhs, rhs }, sp())
    }
    fn call_e(t: &mut AstTable, callee: &str, args: &[ExprId]) -> ExprId {
        let sym = t.symbols.intern(callee);
        let (list_start, arg_count) = t.pod.push_expr_list(args);
        t.pod.push_expr(ExprView::Call { callee: sym, list_start, arg_count }, sp())
    }
    fn enum_e(t: &mut AstTable, en: SymbolId, vn: SymbolId, args: &[ExprId]) -> ExprId {
        let (list_start, plen) = t.pod.push_expr_list(args);
        t.pod.push_expr(ExprView::EnumInit { enum_name: en, variant: vn, list_start, payload_len: plen as u8 }, sp())
    }
    fn push_fn(t: &mut AstTable, name: &str, params: Vec<(&str, TypeId)>, ret: TypeId, stmts: Vec<StmtView>) {
        let wrapped: Vec<_> = stmts.into_iter().map(|s| (s, sp())).collect();
        let (stmt_start, stmt_len) = t.pod.push_stmts(&wrapped);
        let ps = params.into_iter().map(|(n, ty)| (t.symbols.intern(n), ty)).collect();
        t.functions.push(FunctionDef {
            name: t.symbols.intern(name),
            name_span: sp(),
            params: ps,
            return_ty: ret,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: sp(),
        });
    }
    fn run_o0_o2(t: &AstTable) -> i32 {
        let m0 = MirLowerer::lower_module(t, OptLevel::O0);
        let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0 failed");
        let m2 = MirLowerer::lower_module(t, OptLevel::O2);
        let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2 failed");
        assert_eq!(r0, r2, "O0/O2 mismatch");
        assert_eq!(a0.live_allocs, 0);
        assert_eq!(a2.live_allocs, 0);
        assert_eq!(a0.double_frees, 0);
        assert_eq!(a2.double_frees, 0);
        r0
    }

    #[test]
    fn test_tuple_n_elements_and_nested_match_destructure() {
        let mut t = AstTable::default();
        let tup_ty = t.cold.intern_tuple(TupleMeta {
            elem_types: vec![TypeId::U8, TypeId::I64, TypeId::U16, TypeId::BOOL, TypeId::I32, TypeId::I32, TypeId::U8, TypeId::I32],
            elem_offsets: vec![], size_bytes: 0, align_bytes: 0, is_copy: true, span: sp(),
        });
        let elems = [i32_lit(&mut t, 7), i64_lit(&mut t, 100), i32_lit(&mut t, 20), t.pod.push_expr(ExprView::BoolLit(true), sp()), i32_lit(&mut t, 3), i32_lit(&mut t, 4), i32_lit(&mut t, 5), i32_lit(&mut t, 6)];
        let (list_start, list_len) = t.pod.push_expr_list(&elems);
        let tup_lit = t.pod.push_expr(ExprView::TupleLit { list_start, list_len }, sp());
        let (tup_sym, a_sym, b_sym, g_sym, h_sym) = (t.symbols.intern("tup"), t.symbols.intern("a"), t.symbols.intern("b"), t.symbols.intern("g"), t.symbols.intern("h"));
        let vb = var_e(&mut t, "b");
        let vb_i32 = t.pod.push_expr(ExprView::Cast { expr: vb, ty: TypeId::I32 }, sp());
        let (va, vg, vh) = (var_e(&mut t, "a"), var_e(&mut t, "g"), var_e(&mut t, "h"));
        let s1 = bin_e(&mut t, BinaryOp::Add, va, vb_i32);
        let s2 = bin_e(&mut t, BinaryOp::Add, vg, vh);
        let sum = bin_e(&mut t, BinaryOp::Add, s1, s2);
        let arm_span = sp_at(10);
        t.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span,
            guard: None,
            pat: MatchPatKind::Tuple(vec![
                MatchPatKind::Binding(a_sym), MatchPatKind::Binding(b_sym), MatchPatKind::IntLit(20),
                MatchPatKind::BoolLit(true), MatchPatKind::Range { start: 1, end: 5, inclusive: false },
                MatchPatKind::Wildcard, MatchPatKind::Binding(g_sym), MatchPatKind::Binding(h_sym),
            ]),
        });
        let (arm_start, arm_count) = t.pod.push_match_arms(&[MatchArm {
            enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: false, body: sum, span: arm_span,
        }]);
        let vtup = var_e(&mut t, "tup");
        let match_e = t.pod.push_expr(ExprView::Match { scrutinee: vtup, arm_start, arm_count }, sp());
        push_fn(&mut t, "main", vec![], TypeId::I32, vec![
            StmtView::Let { name: tup_sym, mutable: false, ty: tup_ty, init: tup_lit },
            StmtView::Return(match_e),
        ]);
        assert_eq!(run_o0_o2(&t), 7 + 100 + 5 + 6);
    }

    #[test]
    fn test_match_guard_or_pattern_and_range() {
        let mut t = AstTable::default();
        let (opt_sym, left_sym, right_sym, none_sym) = (t.symbols.intern("MyChoice"), t.symbols.intern("Left"), t.symbols.intern("Right"), t.symbols.intern("Empty"));
        let eidx = t.enums.len();
        t.enums.push(EnumDef {
            name: opt_sym, name_span: sp(), max_payload_slots: 1, total_slots: 2, span: sp(),
            variants: vec![
                EnumVariantDef { name: none_sym, name_span: sp(), discriminant: 0, payload_types: vec![], span: sp() },
                EnumVariantDef { name: left_sym, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
                EnumVariantDef { name: right_sym, name_span: sp(), discriminant: 2, payload_types: vec![TypeId::I32], span: sp() },
            ],
        });
        let enum_ty = TypeId::enum_type(eidx as u32);
        let x_sym = t.symbols.intern("x");
        let (vx1, i10, vx2, i100) = (var_e(&mut t, "x"), i32_lit(&mut t, 10), var_e(&mut t, "x"), i32_lit(&mut t, 100));
        let guard_e = bin_e(&mut t, BinaryOp::Gt, vx1, i10);
        let body0 = bin_e(&mut t, BinaryOp::Add, vx2, i100);
        let (sp0, sp1, sp2) = (sp_at(100), sp_at(101), sp_at(102));
        t.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: sp0, guard: Some(guard_e),
            pat: MatchPatKind::Or(vec![
                MatchPatKind::Variant { enum_name: opt_sym, variant_name: left_sym, subpats: vec![MatchPatKind::Binding(x_sym)] },
                MatchPatKind::Variant { enum_name: opt_sym, variant_name: right_sym, subpats: vec![MatchPatKind::Binding(x_sym)] },
            ]),
        });
        t.cold.push_match_arm_ext(MatchArmExtMeta {
            arm_span: sp1, guard: None,
            pat: MatchPatKind::Variant { enum_name: opt_sym, variant_name: right_sym, subpats: vec![MatchPatKind::Range { start: 1, end: 10, inclusive: true }] },
        });
        t.cold.push_match_arm_ext(MatchArmExtMeta { arm_span: sp2, guard: None, pat: MatchPatKind::Wildcard });
        let (b1, b2) = (i32_lit(&mut t, 42), i32_lit(&mut t, 0));
        let (arm_start, arm_count) = t.pod.push_match_arms(&[
            MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: false, body: body0, span: sp0 },
            MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: false, body: b1, span: sp1 },
            MatchArm { enum_name: SymbolId::NONE, variant_name: SymbolId::NONE, bindings: [SymbolId::NONE; 8], binding_count: 0, is_wildcard: false, body: b2, span: sp2 },
        ]);
        let vp = var_e(&mut t, "p");
        let match_e = t.pod.push_expr(ExprView::Match { scrutinee: vp, arm_start, arm_count }, sp());
        push_fn(&mut t, "eval_choice", vec![("p", enum_ty)], TypeId::I32, vec![StmtView::Return(match_e)]);

        let l15 = i32_lit(&mut t, 15);
        let init1 = enum_e(&mut t, opt_sym, left_sym, &[l15]);
        let r5 = i32_lit(&mut t, 5);
        let init2 = enum_e(&mut t, opt_sym, right_sym, &[r5]);
        let (vc1, vc2) = (var_e(&mut t, "c1"), var_e(&mut t, "c2"));
        let call1 = call_e(&mut t, "eval_choice", &[vc1]);
        let call2 = call_e(&mut t, "eval_choice", &[vc2]);
        let total = bin_e(&mut t, BinaryOp::Add, call1, call2);
        let (c1_sym, c2_sym) = (t.symbols.intern("c1"), t.symbols.intern("c2"));
        push_fn(&mut t, "main", vec![], TypeId::I32, vec![
            StmtView::Let { name: c1_sym, mutable: false, ty: enum_ty, init: init1 },
            StmtView::Let { name: c2_sym, mutable: false, ty: enum_ty, init: init2 },
            StmtView::Return(total),
        ]);
        assert_eq!(run_o0_o2(&t), 115 + 42);
    }

    #[test]
    fn test_let_else_success_and_diverging_else() {
        let mut t = AstTable::default();
        let (opt_sym, none_sym, some_sym) = (t.symbols.intern("MaybeI32"), t.symbols.intern("Nothing"), t.symbols.intern("Just"));
        let eidx = t.enums.len();
        t.enums.push(EnumDef {
            name: opt_sym, name_span: sp(), max_payload_slots: 1, total_slots: 2, span: sp(),
            variants: vec![
                EnumVariantDef { name: none_sym, name_span: sp(), discriminant: 0, payload_types: vec![], span: sp() },
                EnumVariantDef { name: some_sym, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
            ],
        });
        let enum_ty = TypeId::enum_type(eidx as u32);
        let else_ret = i32_lit(&mut t, -10);
        let (else_start, else_len) = t.pod.push_stmts(&[(StmtView::Return(else_ret), sp())]);
        let out_sym = t.symbols.intern("out");
        let varg = var_e(&mut t, "arg");
        let le_idx = t.cold.push_let_else(LetElseMeta {
            pat: MatchPatKind::Variant { enum_name: opt_sym, variant_name: some_sym, subpats: vec![MatchPatKind::Binding(out_sym)] },
            init: varg,
            else_start,
            else_len,
            span: sp(),
        });
        let (vout, i5) = (var_e(&mut t, "out"), i32_lit(&mut t, 5));
        let plus5 = bin_e(&mut t, BinaryOp::Add, vout, i5);
        push_fn(&mut t, "unwrap_plus5", vec![("arg", enum_ty)], TypeId::I32, vec![StmtView::LetElse(le_idx), StmtView::Return(plus5)]);

        let twenty = i32_lit(&mut t, 20);
        let just20 = enum_e(&mut t, opt_sym, some_sym, &[twenty]);
        let nothing = enum_e(&mut t, opt_sym, none_sym, &[]);
        let (vj, vn) = (var_e(&mut t, "j"), var_e(&mut t, "n"));
        let call1 = call_e(&mut t, "unwrap_plus5", &[vj]);
        let call2 = call_e(&mut t, "unwrap_plus5", &[vn]);
        let res = bin_e(&mut t, BinaryOp::Add, call1, call2);
        let (j_sym, n_sym) = (t.symbols.intern("j"), t.symbols.intern("n"));
        push_fn(&mut t, "main", vec![], TypeId::I32, vec![
            StmtView::Let { name: j_sym, mutable: false, ty: enum_ty, init: just20 },
            StmtView::Let { name: n_sym, mutable: false, ty: enum_ty, init: nothing },
            StmtView::Return(res),
        ]);
        assert_eq!(run_o0_o2(&t), 25 - 10);
    }
}
