    use crate::core::pod_ast::{
        AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
    };
    use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, TypeId};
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

    #[test]
    fn test_builtin_hashmap_bucket_scan_iterates_live_entries_and_zero_leak() {
        let mut t = AstTable::default();
        let map_ty = TypeId::map_of(TypeId::STRING, TypeId::I32);
        let m_sym = t.symbols.intern("m");
        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let m_ref = t.pod.push_expr(
            ExprView::Borrow {
                target: m_sym,
                kind: BorrowKind::Shared,
            },
            sp(),
        );

        let k_alpha = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
        let k_beta = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("beta")), sp());
        let k_gamma = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("gamma")), sp());
        let v10 = t.pod.push_expr(ExprView::IntLit(10), sp());
        let v20 = t.pod.push_expr(ExprView::IntLit(20), sp());
        let v30 = t.pod.push_expr(ExprView::IntLit(30), sp());

        let ins1 = call(&mut t, "HashMap::insert", &[m_var, k_alpha, v10]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, k_beta, v20]);
        let ins3 = call(&mut t, "HashMap::insert", &[m_var, k_gamma, v30]);
        // Remove "beta" to verify tombstones are skipped by `__rux_hashmap_slot_occupied`.
        let rem2 = call(&mut t, "HashMap::remove", &[m_var, k_beta]);

        let i_sym = t.symbols.intern("i");
        let sum_sym = t.symbols.intern("sum");
        let k_len_sum_sym = t.symbols.intern("k_len_sum");
        let k_sym = t.symbols.intern("k");
        let v_sym = t.symbols.intern("v");

        let i_var = t.pod.push_expr(ExprView::Var(i_sym), sp());
        let sum_var = t.pod.push_expr(ExprView::Var(sum_sym), sp());
        let k_len_sum_var = t.pod.push_expr(ExprView::Var(k_len_sum_sym), sp());
        let k_var = t.pod.push_expr(ExprView::Var(k_sym), sp());
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());

        let cap_call = call(&mut t, "__rux_hashmap_cap", &[m_ref]);
        let cond_while = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Lt,
                lhs: i_var,
                rhs: cap_call,
            },
            sp(),
        );
        let occ_call = call(&mut t, "__rux_hashmap_slot_occupied", &[m_ref, i_var]);
        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let cond_occ = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: occ_call,
                rhs: c0,
            },
            sp(),
        );

        let key_call = call(&mut t, "__rux_hashmap_slot_key", &[m_ref, i_var]);
        let val_call = call(&mut t, "__rux_hashmap_slot_val", &[m_ref, i_var]);
        let k_len = call(&mut t, "String::len", &[k_var]);
        let new_sum = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: sum_var,
                rhs: v_var,
            },
            sp(),
        );
        let new_k_len_sum = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: k_len_sum_var,
                rhs: k_len,
            },
            sp(),
        );
        let (ts, tl) = t.pod.push_stmts(&[
            (
                StmtView::Let {
                    name: k_sym,
                    mutable: false,
                    ty: TypeId::STRING,
                    init: key_call,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: v_sym,
                    mutable: false,
                    ty: TypeId::I32,
                    init: val_call,
                },
                sp(),
            ),
            (StmtView::Assign { target: sum_sym, value: new_sum }, sp()),
            (
                StmtView::Assign {
                    target: k_len_sum_sym,
                    value: new_k_len_sum,
                },
                sp(),
            ),
        ]);
        let next_i = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: i_var,
                rhs: c1,
            },
            sp(),
        );
        let (ws, wl) = t.pod.push_stmts(&[
            (
                StmtView::IfStmt {
                    cond: cond_occ,
                    then_start: ts,
                    then_len: tl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Assign { target: i_sym, value: next_i }, sp()),
        ]);

        let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());
        let scaled_sum = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Mul,
                lhs: sum_var,
                rhs: c100,
            },
            sp(),
        );
        let final_ret = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: scaled_sum,
                rhs: k_len_sum_var,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (
                StmtView::Let {
                    name: m_sym,
                    mutable: true,
                    ty: map_ty,
                    init: m_new,
                },
                sp(),
            ),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(ins3), sp()),
            (StmtView::Expr(rem2), sp()),
            (
                StmtView::Let {
                    name: i_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: sum_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: k_len_sum_sym,
                    mutable: true,
                    ty: TypeId::I32,
                    init: c0,
                },
                sp(),
            ),
            (
                StmtView::While {
                    cond: cond_while,
                    body_start: ws,
                    body_len: wl,
                },
                sp(),
            ),
            (StmtView::Return(final_ret), sp()),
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

        let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
        let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, &[]).unwrap();
        let r2 = MirVm::execute_audited(&m2, &[]).unwrap();
        assert_eq!(r0.0, r2.0);
        assert_eq!(r0.1, r2.1);
        // Live entries: "alpha"(len 5)->10, "gamma"(len 5)->30 => sum=40, k_len_sum=10 => 4010
        assert_eq!(r2.0, 4010);
        assert_eq!(r2.2.live_allocs, 0);
        assert_eq!(r2.2.live_bytes, 0);
        assert_eq!(r0.2.live_allocs, 0);
    }

    #[test]
    fn test_r4_hashmap_insert_overwrite_user_drop_and_nested_vec_zero_leak() {
        let mut t = AstTable::default();
        let p_sym = t.symbols.intern("DropProbe");
        let f_id = t.symbols.intern("id");
        let f_buf = t.symbols.intern("buf");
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
        t.set_struct_has_drop(0, true);
        let probe_ty = TypeId::struct_type(0);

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
            receiver_struct: Some(0),
            receiver_borrow: Some(BorrowKind::Mutable),
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: ds,
            stmt_len: dl,
            span: sp(),
        });

        let pid = t.symbols.intern("id");
        let v_sym = t.symbols.intern("v");
        let v_new = call(&mut t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let pid_var = t.pod.push_expr(ExprView::Var(pid), sp());
        let v_push = call(&mut t, "Vec::push", &[v_var, pid_var]);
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

        let str_from_fn = |tbl: &mut AstTable, lit_s: &str| {
            let l = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit_s)), sp());
            call(tbl, "String::from", &[l])
        };

        let m_sym = t.symbols.intern("m");
        let m_ty = TypeId::map_of(TypeId::STRING, probe_ty);
        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let ka1 = str_from_fn(&mut t, "a");
        let ka2 = str_from_fn(&mut t, "a");
        let kb1 = str_from_fn(&mut t, "b");
        let kb2 = str_from_fn(&mut t, "b");
        let ka3 = str_from_fn(&mut t, "a");
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
        let c3 = t.pod.push_expr(ExprView::IntLit(3), sp());
        let c4 = t.pod.push_expr(ExprView::IntLit(4), sp());
        let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
        let p1 = call(&mut t, "make_probe", &[c1]);
        let p2 = call(&mut t, "make_probe", &[c2]);
        let p3 = call(&mut t, "make_probe", &[c3]);
        let p4 = call(&mut t, "make_probe", &[c4]);
        let p5 = call(&mut t, "make_probe", &[c5]);
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, ka1, p1]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, ka2, p2]);
        let ins3 = call(&mut t, "HashMap::insert", &[m_var, kb1, p3]);
        let ins4 = call(&mut t, "HashMap::insert", &[m_var, kb2, p4]);
        let ins5 = call(&mut t, "HashMap::insert", &[m_var, ka3, p5]);
        let old_sym = t.symbols.intern("old_opt");

        let mv_sym = t.symbols.intern("mv");
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);
        let mv_ty = TypeId::map_of(TypeId::STRING, vec_str_ty);
        let mv_new = call(&mut t, "HashMap::new", &[]);
        let mv_var = t.pod.push_expr(ExprView::Var(mv_sym), sp());
        let vs1_sym = t.symbols.intern("vs1");
        let vs2_sym = t.symbols.intern("vs2");
        let vs1_new = call(&mut t, "Vec::new", &[]);
        let vs2_new = call(&mut t, "Vec::new", &[]);
        let vs1_var = t.pod.push_expr(ExprView::Var(vs1_sym), sp());
        let vs2_var = t.pod.push_expr(ExprView::Var(vs2_sym), sp());
        let s_hello = str_from_fn(&mut t, "hello");
        let s_world = str_from_fn(&mut t, "world");
        let push_vs1 = call(&mut t, "Vec::push", &[vs1_var, s_hello]);
        let push_vs2 = call(&mut t, "Vec::push", &[vs2_var, s_world]);
        let kv1 = str_from_fn(&mut t, "k");
        let kv2 = str_from_fn(&mut t, "k");
        let insv1 = call(&mut t, "HashMap::insert", &[mv_var, kv1, vs1_var]);
        let insv2 = call(&mut t, "HashMap::insert", &[mv_var, kv2, vs2_var]);
        let m_len = call(&mut t, "HashMap::len", &[m_var]);

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: m_sym, mutable: true, ty: m_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Expr(ins3), sp()),
            (StmtView::Expr(ins4), sp()),
            (StmtView::Let { name: old_sym, mutable: false, ty: TypeId::enum_type(0), init: ins5 }, sp()),
            (StmtView::Let { name: mv_sym, mutable: true, ty: mv_ty, init: mv_new }, sp()),
            (StmtView::Let { name: vs1_sym, mutable: true, ty: vec_str_ty, init: vs1_new }, sp()),
            (StmtView::Expr(push_vs1), sp()),
            (StmtView::Let { name: vs2_sym, mutable: true, ty: vec_str_ty, init: vs2_new }, sp()),
            (StmtView::Expr(push_vs2), sp()),
            (StmtView::Expr(insv1), sp()),
            (StmtView::Expr(insv2), sp()),
            (StmtView::Return(m_len), sp()),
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

        let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
        let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, &[]).unwrap();
        let r2 = MirVm::execute_audited(&m2, &[]).unwrap();
        assert_eq!(r0.0, r2.0);
        assert_eq!(r0.1, r2.1);
        assert_eq!(r2.0, 2);
        assert!(r2.1.starts_with("D:1\nD:3\n"));
        assert_eq!(r2.1.matches("D:").count(), 5);
        assert_eq!(r0.2.live_allocs, 0);
        assert_eq!(r0.2.live_bytes, 0);
        assert_eq!(r2.2.live_allocs, 0);
        assert_eq!(r2.2.live_bytes, 0);
        assert_eq!(r2.2.double_frees, 0);
        assert_eq!(r2.2.use_after_frees, 0);
    }

    #[test]
    fn test_r21_bug2_hashmap_borrowed_string_key_overwrite_no_double_free() {
        use crate::core::pod_ast::{EnumDef, EnumVariantDef};
        let mut t = AstTable::default();
        let none_s = t.symbols.intern("None");
        let some_s = t.symbols.intern("Some");
        let opt_s = t.symbols.intern("Option");
        t.enums.push(EnumDef {
            name: opt_s,
            name_span: sp(),
            variants: vec![
                EnumVariantDef { name: none_s, name_span: sp(), discriminant: 0, payload_types: Vec::new(), span: sp() },
                EnumVariantDef { name: some_s, name_span: sp(), discriminant: 1, payload_types: vec![TypeId::I32], span: sp() },
            ],
            max_payload_slots: 1,
            total_slots: 2,
            span: sp(),
        });

        let str_from_fn = |tbl: &mut AstTable, lit_s: &str| {
            let l = tbl.pod.push_expr(ExprView::StrLit(tbl.symbols.intern(lit_s)), sp());
            call(tbl, "String::from", &[l])
        };

        let k1_sym = t.symbols.intern("k1");
        let v1_sym = t.symbols.intern("v1");
        let v2_sym = t.symbols.intern("v2");
        let m_sym = t.symbols.intern("m");

        let k1_init = str_from_fn(&mut t, "alpha_key_heap");
        let v1_new = call(&mut t, "Vec::new", &[]);
        let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
        let s_one = str_from_fn(&mut t, "one");
        let push_v1 = call(&mut t, "Vec::push", &[v1_var, s_one]);

        let v2_new = call(&mut t, "Vec::new", &[]);
        let v2_var = t.pod.push_expr(ExprView::Var(v2_sym), sp());
        let s_two = str_from_fn(&mut t, "two");
        let s_three = str_from_fn(&mut t, "three");
        let push_v2_a = call(&mut t, "Vec::push", &[v2_var, s_two]);
        let push_v2_b = call(&mut t, "Vec::push", &[v2_var, s_three]);

        let ref_str_ty = TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Shared);
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);
        let ref_vec_ty = TypeId::ref_of_elem(vec_str_ty, BorrowKind::Shared);
        let map_ty = TypeId::map_of(ref_str_ty, ref_vec_ty);

        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let rk1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: k1_sym }, sp());
        let rv1 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v1_sym }, sp());
        let rv2 = t.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v2_sym }, sp());
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, rk1, rv1]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, rk1, rv2]);
        let k1_var = t.pod.push_expr(ExprView::Var(k1_sym), sp());
        let got = call(&mut t, "HashMap::index", &[m_var, rk1]);
        let got_len = call(&mut t, "Vec::len", &[got]);
        let k1_len = call(&mut t, "String::len", &[k1_var]);
        let v1_len = call(&mut t, "Vec::len", &[v1_var]);
        let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: got_len, rhs: k1_len }, sp());
        let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: v1_len }, sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: k1_sym, mutable: false, ty: TypeId::STRING, init: k1_init }, sp()),
            (StmtView::Let { name: v1_sym, mutable: true, ty: vec_str_ty, init: v1_new }, sp()),
            (StmtView::Expr(push_v1), sp()),
            (StmtView::Let { name: v2_sym, mutable: true, ty: vec_str_ty, init: v2_new }, sp()),
            (StmtView::Expr(push_v2_a), sp()),
            (StmtView::Expr(push_v2_b), sp()),
            (StmtView::Let { name: m_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Return(s2), sp()),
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

        for opt in [OptLevel::O0, OptLevel::O2] {
            let mir = MirLowerer::lower_module(&t, opt);
            let (ret, _, audit) = MirVm::execute_audited(&mir, &[]).unwrap();
            assert_eq!(ret, 17, "opt={opt:?}");
            assert_eq!(audit.live_allocs, 0, "opt={opt:?} leak: {audit:?}");
            assert_eq!(audit.live_bytes, 0, "opt={opt:?} byte leak: {audit:?}");
            assert_eq!(audit.double_frees, 0, "opt={opt:?} df: {audit:?}");
            assert_eq!(audit.use_after_frees, 0, "opt={opt:?} uaf: {audit:?}");
        }
    }
