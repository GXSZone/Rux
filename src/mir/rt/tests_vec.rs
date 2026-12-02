    use crate::core::pod_ast::{
        AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
        StructFieldDef,
    };
    use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, SymbolId, TypeId};
    use crate::mir::{MirLowerer, MirVm};

    fn sp() -> Span {
        Span::new(0, 1)
    }

    fn call(table: &mut AstTable, name: &str, args: &[ExprId]) -> ExprId {
        let sym = table.symbols.intern(name);
        let (ls, ll) = table.pod.push_expr_list(args);
        table.pod.push_expr(
            ExprView::Call {
                callee: sym,
                list_start: ls,
                arg_count: ll,
            },
            sp(),
        )
    }

    fn add_result_enum(table: &mut AstTable) -> TypeId {
        let r_sym = table.symbols.intern("Result");
        let err_sym = table.symbols.intern("Err");
        let ok_sym = table.symbols.intern("Ok");
        let idx = table.enums.len();
        table.enums.push(EnumDef {
            name: r_sym,
            name_span: sp(),
            variants: vec![
                EnumVariantDef {
                    name: err_sym,
                    name_span: sp(),
                    discriminant: 0,
                    payload_types: vec![TypeId::I32],
                    span: sp(),
                },
                EnumVariantDef {
                    name: ok_sym,
                    name_span: sp(),
                    discriminant: 1,
                    payload_types: vec![TypeId::I32],
                    span: sp(),
                },
            ],
            max_payload_slots: 1,
            total_slots: 2,
            span: sp(),
        });
        TypeId::enum_type(idx as u32)
    }

    fn assert_o0_eq_o2(table: &AstTable, args: &[i32]) -> (i32, String, crate::mir::HeapAudit) {
        let m0 = MirLowerer::lower_module(table, OptLevel::O0);
        let m2 = MirLowerer::lower_module(table, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, args).unwrap();
        let r2 = MirVm::execute_audited(&m2, args).unwrap();
        assert_eq!(r0.0, r2.0, "O0 vs O2 return value mismatch");
        assert_eq!(r0.1, r2.1, "O0 vs O2 stdout mismatch");
        assert_eq!(r0.2.live_allocs, r2.2.live_allocs, "O0 vs O2 live_allocs mismatch");
        assert_eq!(r0.2.live_bytes, r2.2.live_bytes, "O0 vs O2 live_bytes mismatch");
        r2
    }

    #[test]
    fn test_builtin_push_int_handles_zero_pos_neg_and_i32_min() {
        let mut t = AstTable::default();
        let s_sym = t.symbols.intern("s");
        let s_new = call(&mut t, "String::new", &[]);
        let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
        let s_ref = t.pod.push_expr(
            ExprView::Borrow {
                target: s_sym,
                kind: BorrowKind::Mutable,
            },
            sp(),
        );
        let pipe = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("|")), sp());

        let vals = [0i32, 7, 123456, -42, i32::MAX, i32::MIN];
        let mut stmts = vec![(
            StmtView::Let {
                name: s_sym,
                mutable: true,
                ty: TypeId::STRING,
                init: s_new,
            },
            sp(),
        )];
        for (i, &v) in vals.iter().enumerate() {
            if i > 0 {
                let ps = call(&mut t, "String::push_str", &[s_var, pipe]);
                stmts.push((StmtView::Expr(ps), sp()));
            }
            let lit = t.pod.push_expr(ExprView::IntLit(v), sp());
            let pi = call(&mut t, "__rux_push_int", &[s_ref, lit]);
            stmts.push((StmtView::Expr(pi), sp()));
        }
        stmts.push((StmtView::Print { value: s_var, newline: false }, sp()));
        let len_e = call(&mut t, "String::len", &[s_var]);
        stmts.push((StmtView::Return(len_e), sp()));

        let (ms, ml) = t.pod.push_stmts(&stmts);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
        let expected = "0|7|123456|-42|2147483647|-2147483648";
        assert_eq!(out, expected);
        assert_eq!(ret, expected.len() as i32);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }

    #[test]
    fn test_builtin_str_trim_starts_with_and_parse_i32_o0_eq_o2() {
        let mut t = AstTable::default();
        let res_ty = add_result_enum(&mut t);

        // Slice tests:
        // trimmed = __rux_str_trim(" \t\r\n 42 \n ")
        // sw = __rux_str_starts_with(trimmed, "42") -> 1
        // dyn_s = String::from("  -2147483648  ")
        // dyn_trim = __rux_str_trim(dyn_s)
        // p_min = __rux_str_parse_i32(dyn_trim) -> Ok(i32::MIN)
        // p_max = __rux_str_parse_i32("2147483647") -> Ok(i32::MAX)
        // p_ovf = __rux_str_parse_i32("2147483648") -> Err(0)
        // p_neg_ovf = __rux_str_parse_i32("-2147483649") -> Err(0)
        // p_bad = __rux_str_parse_i32("12a") -> Err(0)
        let lit_ws = t
            .pod
            .push_expr(ExprView::StrLit(t.symbols.intern(" \t\r\n 42 \n ")), sp());
        let trimmed_sym = t.symbols.intern("trimmed");
        let trim_call = call(&mut t, "__rux_str_trim", &[lit_ws]);
        let trimmed_var = t.pod.push_expr(ExprView::Var(trimmed_sym), sp());
        let pfx_42 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("42")), sp());
        let sw_call = call(&mut t, "__rux_str_starts_with", &[trimmed_var, pfx_42]);

        let ds_sym = t.symbols.intern("ds");
        let lit_min = t
            .pod
            .push_expr(ExprView::StrLit(t.symbols.intern("  -2147483648  ")), sp());
        let ds_init = call(&mut t, "String::from", &[lit_min]);
        let ds_var = t.pod.push_expr(ExprView::Var(ds_sym), sp());
        let dt_sym = t.symbols.intern("dt");
        let dt_init = call(&mut t, "__rux_str_trim", &[ds_var]);
        let dt_var = t.pod.push_expr(ExprView::Var(dt_sym), sp());
        let parse_min = call(&mut t, "__rux_str_parse_i32", &[dt_var]);

        let ok_sym = t.symbols.intern("Ok");
        let err_sym = t.symbols.intern("Err");
        let val_sym = t.symbols.intern("v");
        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let val_var = t.pod.push_expr(ExprView::Var(val_sym), sp());
        let ok_arms = vec![
            MatchArm {
                enum_name: t.symbols.intern("Result"),
                variant_name: ok_sym,
                is_wildcard: false,
                bindings: [
                    val_sym,
                    SymbolId::NONE,
                    SymbolId::NONE,
                    SymbolId::NONE,
                    SymbolId::NONE,
                    SymbolId::NONE,
                    SymbolId::NONE,
                    SymbolId::NONE,
                ],
                binding_count: 1,
                body: val_var,
                span: sp(),
            },
            MatchArm {
                enum_name: t.symbols.intern("Result"),
                variant_name: err_sym,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: c0,
                span: sp(),
            },
        ];
        let (ma_s, ma_c) = t.pod.push_match_arms(&ok_arms);
        let min_val_expr = t.pod.push_expr(
            ExprView::Match {
                scrutinee: parse_min,
                arm_start: ma_s,
                arm_count: ma_c,
            },
            sp(),
        );
        let min_rhs = t.pod.push_expr(ExprView::IntLit(i32::MIN), sp());
        let min_ok_eq = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Eq,
                lhs: min_val_expr,
                rhs: min_rhs,
            },
            sp(),
        );

        let lit_max = t
            .pod
            .push_expr(ExprView::StrLit(t.symbols.intern("2147483647")), sp());
        let parse_max = call(&mut t, "__rux_str_parse_i32", &[lit_max]);
        let (ma2_s, ma2_c) = t.pod.push_match_arms(&ok_arms);
        let max_val_expr = t.pod.push_expr(
            ExprView::Match {
                scrutinee: parse_max,
                arm_start: ma2_s,
                arm_count: ma2_c,
            },
            sp(),
        );
        let max_rhs = t.pod.push_expr(ExprView::IntLit(i32::MAX), sp());
        let max_ok_eq = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Eq,
                lhs: max_val_expr,
                rhs: max_rhs,
            },
            sp(),
        );

        let lit_ovf = t
            .pod
            .push_expr(ExprView::StrLit(t.symbols.intern("2147483648")), sp());
        let tag_ovf = call(&mut t, "__rux_str_parse_i32", &[lit_ovf]);
        let lit_novf = t
            .pod
            .push_expr(ExprView::StrLit(t.symbols.intern("-2147483649")), sp());
        let tag_novf = call(&mut t, "__rux_str_parse_i32", &[lit_novf]);
        let lit_bad = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("12a")), sp());
        let tag_bad = call(&mut t, "__rux_str_parse_i32", &[lit_bad]);
        let parse_42 = call(&mut t, "__rux_str_parse_i32", &[trimmed_var]);
        let (ma3_s, ma3_c) = t.pod.push_match_arms(&ok_arms);
        let val_42 = t.pod.push_expr(
            ExprView::Match {
                scrutinee: parse_42,
                arm_start: ma3_s,
                arm_count: ma3_c,
            },
            sp(),
        );

        // Score = sw*1000 + min_ok*100 + max_ok*10 + val_42 - (tag_ovf + tag_novf + tag_bad)*10000
        let _ = res_ty;
        let c1000 = t.pod.push_expr(ExprView::IntLit(1000), sp());
        let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());
        let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
        let c10000 = t.pod.push_expr(ExprView::IntLit(10000), sp());
        let t1 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Mul,
                lhs: sw_call,
                rhs: c1000,
            },
            sp(),
        );
        let t2 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Mul,
                lhs: min_ok_eq,
                rhs: c100,
            },
            sp(),
        );
        let t3 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Mul,
                lhs: max_ok_eq,
                rhs: c10,
            },
            sp(),
        );
        let err_sum1 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Add,
                lhs: tag_ovf,
                rhs: tag_novf,
            },
            sp(),
        );
        let err_sum = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Add,
                lhs: err_sum1,
                rhs: tag_bad,
            },
            sp(),
        );
        let err_pen = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Mul,
                lhs: err_sum,
                rhs: c10000,
            },
            sp(),
        );
        let s1 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Add,
                lhs: t1,
                rhs: t2,
            },
            sp(),
        );
        let s2 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Add,
                lhs: s1,
                rhs: t3,
            },
            sp(),
        );
        let s3 = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Add,
                lhs: s2,
                rhs: val_42,
            },
            sp(),
        );
        let final_score = t.pod.push_expr(
            ExprView::Binary {
                op: crate::core::BinaryOp::Sub,
                lhs: s3,
                rhs: err_pen,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (
                StmtView::Let {
                    name: trimmed_sym,
                    mutable: false,
                    ty: TypeId::STR,
                    init: trim_call,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: ds_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: ds_init,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: dt_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: dt_init,
                },
                sp(),
            ),
            (StmtView::Return(final_score), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        let (ret, _, audit) = assert_o0_eq_o2(&t, &[]);
        // 1*1000 + 1*100 + 1*10 + 42 - 0 = 1152
        assert_eq!(ret, 1152);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }

    fn setup_drop_probe_for_vec(t: &mut AstTable) -> TypeId {
        let p_sym = t.symbols.intern("DropProbe");
        let f_id = t.symbols.intern("id");
        let f_buf = t.symbols.intern("buf");
        let sidx = t.structs.len();
        t.structs.push(StructDef {
            name: p_sym,
            name_span: sp(),
            fields: vec![
                StructFieldDef { name: f_id, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp() },
                StructFieldDef { name: f_buf, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp() },
            ],
            size_bytes: 20,
            align_bytes: 4,
            total_slots: 5,
            is_copy: false,
            span: sp(),
        });
        t.set_struct_has_drop(sidx, true);
        let probe_ty = TypeId::struct_type(sidx as u32);

        let self_sym = t.symbols.intern("self");
        let pfx = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("D:")), sp());
        let sv = t.pod.push_expr(ExprView::Var(self_sym), sp());
        let acc = t.pod.push_expr(ExprView::FieldAccess { base: sv, field: f_id }, sp());
        let (ds, dl) = t.pod.push_stmts(&[
            (StmtView::Print { value: pfx, newline: false }, sp()),
            (StmtView::Print { value: acc, newline: true }, sp()),
        ]);
        let drop_name = t.symbols.intern("DropProbe::drop");
        t.functions.push(FunctionDef {
            name: drop_name,
            name_span: sp(),
            params: vec![(self_sym, probe_ty)],
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: Some(sidx),
            receiver_borrow: Some(BorrowKind::Mutable),
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ds,
            stmt_len: dl,
            span: sp(),
        });

        let pid = t.symbols.intern("id");
        let v_sym = t.symbols.intern("v");
        let v_new = call(t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let pid_var = t.pod.push_expr(ExprView::Var(pid), sp());
        let v_push = call(t, "Vec::push", &[v_var, pid_var]);
        let (pl, pll) = t.pod.push_expr_list(&[pid_var, v_var]);
        let p_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: p_sym, list_start: pl, list_len: pll },
            sp(),
        );
        let (pms, pml) = t.pod.push_stmts(&[
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::VEC_I32, init: v_new }, sp()),
            (StmtView::Expr(v_push), sp()),
            (StmtView::Return(p_init), sp()),
        ]);
        let mk_name = t.symbols.intern("make_probe");
        t.functions.push(FunctionDef {
            name: mk_name,
            name_span: sp(),
            params: vec![(pid, TypeId::I32)],
            return_ty: probe_ty,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: pms,
            stmt_len: pml,
            span: sp(),
        });
        probe_ty
    }

    #[test]
    fn test_r4_vec_index_assign_drops_old_user_drop_and_string_zero_leak() {
        let mut t = AstTable::default();
        let probe_ty = setup_drop_probe_for_vec(&mut t);
        let pair_name = t.symbols.intern("__Tuple2_DropProbe_String");
        let f0 = t.symbols.intern("_0");
        let f1 = t.symbols.intern("_1");
        let pair_sidx = t.structs.len();
        t.structs.push(StructDef {
            name: pair_name,
            name_span: sp(),
            fields: vec![
                StructFieldDef { name: f0, ty: probe_ty, offset_bytes: 0, slot_index: 0, span: sp() },
                StructFieldDef { name: f1, ty: TypeId::STRING, offset_bytes: 20, slot_index: 5, span: sp() },
            ],
            size_bytes: 36,
            align_bytes: 4,
            total_slots: 9,
            is_copy: false,
            span: sp(),
        });
        let pair_ty = TypeId::struct_type(pair_sidx as u32);
        let str_from = |tbl: &mut AstTable, lit_s: &str| {
            let l = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit_s)), sp());
            call(tbl, "String::from", &[l])
        };

        let vs_sym = t.symbols.intern("vs");
        let vp_sym = t.symbols.intern("vp");
        let vt_sym = t.symbols.intern("vt");
        let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
        let vp_var = t.pod.push_expr(ExprView::Var(vp_sym), sp());
        let vt_var = t.pod.push_expr(ExprView::Var(vt_sym), sp());

        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
        let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
        let c8 = t.pod.push_expr(ExprView::IntLit(8), sp());
        let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());

        let vs_new = call(&mut t, "Vec::new", &[]);
        let vp_new = call(&mut t, "Vec::new", &[]);
        let vt_new = call(&mut t, "Vec::new", &[]);
        let s_old1 = str_from(&mut t, "old_one");
        let s_old2 = str_from(&mut t, "old_two");
        let s_new1 = str_from(&mut t, "replaced_string_value");
        let vs_p1 = call(&mut t, "Vec::push", &[vs_var, s_old1]);
        let vs_p2 = call(&mut t, "Vec::push", &[vs_var, s_old2]);

        let vp_1 = call(&mut t, "make_probe", &[c1]);
        let vp_2 = call(&mut t, "make_probe", &[c2]);
        let vp_10 = call(&mut t, "make_probe", &[c10]);
        let vp_p1 = call(&mut t, "Vec::push", &[vp_var, vp_1]);
        let vp_p2 = call(&mut t, "Vec::push", &[vp_var, vp_2]);

        let tp7 = call(&mut t, "make_probe", &[c7]);
        let ts7 = str_from(&mut t, "tuple_s7");
        let (t7l, t7ll) = t.pod.push_expr_list(&[tp7, ts7]);
        let tuple7 = t.pod.push_expr(ExprView::StructInit { struct_name: pair_name, list_start: t7l, list_len: t7ll }, sp());
        let tp8 = call(&mut t, "make_probe", &[c8]);
        let ts8 = str_from(&mut t, "tuple_s8");
        let (t8l, t8ll) = t.pod.push_expr_list(&[tp8, ts8]);
        let tuple8 = t.pod.push_expr(ExprView::StructInit { struct_name: pair_name, list_start: t8l, list_len: t8ll }, sp());
        let vt_p = call(&mut t, "Vec::push", &[vt_var, tuple7]);

        let vs_elem0 = t.pod.push_expr(ExprView::SliceIndex { base: vs_var, index: c0 }, sp());
        let vs0_len = call(&mut t, "String::len", &[vs_elem0]);
        let vp_elem0 = t.pod.push_expr(ExprView::SliceIndex { base: vp_var, index: c0 }, sp());
        let f_id = t.symbols.intern("id");
        let vp0_id = t.pod.push_expr(ExprView::FieldAccess { base: vp_elem0, field: f_id }, sp());
        let ret_sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: vs0_len, rhs: vp0_id }, sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: vs_sym, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vs_new }, sp()),
            (StmtView::Expr(vs_p1), sp()),
            (StmtView::Expr(vs_p2), sp()),
            (StmtView::IndexAssign { base: vs_sym, index: c0, value: s_new1 }, sp()),
            (StmtView::Let { name: vp_sym, mutable: true, ty: TypeId::vec_of(probe_ty), init: vp_new }, sp()),
            (StmtView::Expr(vp_p1), sp()),
            (StmtView::Expr(vp_p2), sp()),
            (StmtView::IndexAssign { base: vp_sym, index: c0, value: vp_10 }, sp()),
            (StmtView::Let { name: vt_sym, mutable: true, ty: TypeId::vec_of(pair_ty), init: vt_new }, sp()),
            (StmtView::Expr(vt_p), sp()),
            (StmtView::IndexAssign { base: vt_sym, index: c0, value: tuple8 }, sp()),
            (StmtView::Return(ret_sum), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
        assert_eq!(ret, 31);
        assert!(out.starts_with("D:1\nD:7\n"));
        assert_eq!(out.matches("D:").count(), 5);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }

    #[test]
    fn test_r4_vec_clear_drops_user_drop_structs_and_strings_then_allows_reuse() {
        let mut t = AstTable::default();
        let probe_ty = setup_drop_probe_for_vec(&mut t);
        let str_from = |tbl: &mut AstTable, lit_s: &str| {
            let l = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit_s)), sp());
            call(tbl, "String::from", &[l])
        };

        let vp_sym = t.symbols.intern("vp");
        let vs_sym = t.symbols.intern("vs");
        let ve_sym = t.symbols.intern("ve");
        let vp_ty = TypeId::vec_of(probe_ty);
        let vs_ty = TypeId::vec_of(TypeId::STRING);

        let vp_var = t.pod.push_expr(ExprView::Var(vp_sym), sp());
        let vs_var = t.pod.push_expr(ExprView::Var(vs_sym), sp());
        let ve_var = t.pod.push_expr(ExprView::Var(ve_sym), sp());
        let vp_new = call(&mut t, "Vec::new", &[]);
        let vs_new = call(&mut t, "Vec::new", &[]);
        let ve_new = call(&mut t, "Vec::new", &[]);

        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
        let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
        let mp1 = call(&mut t, "make_probe", &[c1]);
        let mp2 = call(&mut t, "make_probe", &[c2]);
        let mp3 = call(&mut t, "make_probe", &[c3]);
        let push_p1 = call(&mut t, "Vec::push", &[vp_var, mp1]);
        let push_p2 = call(&mut t, "Vec::push", &[vp_var, mp2]);
        let clear_vp = call(&mut t, "Vec::clear", &[vp_var]);
        let push_p3 = call(&mut t, "Vec::push", &[vp_var, mp3]);
        let clear_ve = call(&mut t, "Vec::clear", &[ve_var]);

        let s1 = str_from(&mut t, "one");
        let s2 = str_from(&mut t, "two");
        let s3 = str_from(&mut t, "three");
        let push_s1 = call(&mut t, "Vec::push", &[vs_var, s1]);
        let push_s2 = call(&mut t, "Vec::push", &[vs_var, s2]);
        let clear_vs = call(&mut t, "Vec::clear", &[vs_var]);
        let push_s3 = call(&mut t, "Vec::push", &[vs_var, s3]);

        let vp_len = call(&mut t, "Vec::len", &[vp_var]);
        let vs_len = call(&mut t, "Vec::len", &[vs_var]);
        let sum_len = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: vp_len, rhs: vs_len }, sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: ve_sym, mutable: true, ty: vp_ty, init: ve_new }, sp()),
            (StmtView::Expr(clear_ve), sp()),
            (StmtView::Let { name: vp_sym, mutable: true, ty: vp_ty, init: vp_new }, sp()),
            (StmtView::Expr(push_p1), sp()),
            (StmtView::Expr(push_p2), sp()),
            (StmtView::Expr(clear_vp), sp()),
            (StmtView::Expr(push_p3), sp()),
            (StmtView::Let { name: vs_sym, mutable: true, ty: vs_ty, init: vs_new }, sp()),
            (StmtView::Expr(push_s1), sp()),
            (StmtView::Expr(push_s2), sp()),
            (StmtView::Expr(clear_vs), sp()),
            (StmtView::Expr(push_s3), sp()),
            (StmtView::Return(sum_len), sp()),
        ]);
        let main_sym = t.symbols.intern("main");
        t.functions.push(FunctionDef {
            name: main_sym,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ms,
            stmt_len: ml,
            span: sp(),
        });

        let (ret, out, audit) = assert_o0_eq_o2(&t, &[]);
        assert_eq!(ret, 2);
        assert_eq!(out, "D:1\nD:2\nD:3\n");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
