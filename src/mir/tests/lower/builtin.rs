    use crate::core::pod_ast::{
        AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
        StructFieldDef,
    };
    use crate::core::{BinaryOp, ExprId, OptLevel, Span, SymbolId, TypeId};
    use crate::mir::{MirLowerer, MirVm};

    fn sp() -> Span {
        Span::new(0, 1)
    }

    fn bind1(a: SymbolId) -> [SymbolId; 8] {
        [
            a,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
        ]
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

    fn str_from(table: &mut AstTable, s: &str) -> ExprId {
        let sym = table.symbols.intern(s);
        let lit = table.pod.push_expr(ExprView::StrLit(sym), sp());
        call(table, "String::from", &[lit])
    }

    fn register_option_enum(t: &mut AstTable) -> TypeId {
        let opt_sym = t.symbols.intern("Option");
        if let Some(idx) = t.enums.iter().position(|e| e.name == opt_sym) {
            return TypeId::enum_type(idx as u32);
        }
        let none_s = t.symbols.intern("None");
        let some_s = t.symbols.intern("Some");
        let idx = t.enums.len();
        t.enums.push(EnumDef {
            name: opt_sym,
            name_span: sp(),
            variants: vec![
                EnumVariantDef {
                    name: none_s,
                    name_span: sp(),
                    discriminant: 0,
                    payload_types: Vec::new(),
                    span: sp(),
                },
                EnumVariantDef {
                    name: some_s,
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

    fn assert_audited_zero_leak(t: &AstTable, expected_ret: i32) {
        let m0 = MirLowerer::lower_module(t, OptLevel::O0);
        let m2 = MirLowerer::lower_module(t, OptLevel::O2);
        let r0 = MirVm::execute_audited(&m0, &[]).expect("O0 execution failed");
        let r2 = MirVm::execute_audited(&m2, &[]).expect("O2 execution failed");
        assert_eq!(r0.0, expected_ret, "O0 unexpected return");
        assert_eq!(r2.0, expected_ret, "O2 unexpected return");
        assert_eq!(r0.2.live_allocs, 0);
        assert_eq!(r0.2.live_bytes, 0);
        assert_eq!(r0.2.double_frees, 0);
        assert_eq!(r0.2.use_after_frees, 0);
        assert_eq!(r2.2.live_allocs, 0);
        assert_eq!(r2.2.live_bytes, 0);
        assert_eq!(r2.2.double_frees, 0);
        assert_eq!(r2.2.use_after_frees, 0);
    }

    #[test]
    fn test_borrowed_nested_field_and_slice_index_len_starts_with_trim_zero_double_free() {
        let mut t = AstTable::default();
        let item_name = t.symbols.intern("Item");
        let box_name = t.symbols.intern("Boxed");
        let outer_name = t.symbols.intern("Outer");
        let f_id = t.symbols.intern("id");
        let f_name = t.symbols.intern("name");
        let f_items = t.symbols.intern("items");
        let f_boxes = t.symbols.intern("boxes");

        t.structs.push(StructDef {
            name: item_name,
            name_span: sp(),
            fields: vec![
                StructFieldDef {
                    name: f_id,
                    ty: TypeId::I32,
                    offset_bytes: 0,
                    slot_index: 0,
                    span: sp(),
                },
                StructFieldDef {
                    name: f_name,
                    ty: TypeId::STRING,
                    offset_bytes: 4,
                    slot_index: 1,
                    span: sp(),
                },
            ],
            size_bytes: 20,
            align_bytes: 4,
            total_slots: 5,
            is_copy: false,
            span: sp(),
        });
        let item_ty = TypeId::struct_type(0);
        let vec_item_ty = TypeId::vec_of(item_ty);

        t.structs.push(StructDef {
            name: box_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_items,
                ty: vec_item_ty,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let box_ty = TypeId::struct_type(1);
        let vec_box_ty = TypeId::vec_of(box_ty);

        t.structs.push(StructDef {
            name: outer_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_boxes,
                ty: vec_box_ty,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let outer_ty = TypeId::struct_type(2);

        let v1_sym = t.symbols.intern("v1");
        let vv_sym = t.symbols.intern("vv");
        let items_sym = t.symbols.intern("items");
        let b_sym = t.symbols.intern("b");
        let boxes_sym = t.symbols.intern("boxes");
        let o_sym = t.symbols.intern("o");

        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
        let c20 = t.pod.push_expr(ExprView::IntLit(20), sp());

        let v1_new = call(&mut t, "Vec::new", &[]);
        let v1_var = t.pod.push_expr(ExprView::Var(v1_sym), sp());
        let push_v1_a = call(&mut t, "Vec::push", &[v1_var, c10]);
        let push_v1_b = call(&mut t, "Vec::push", &[v1_var, c20]);
        let vv_new = call(&mut t, "Vec::new", &[]);
        let vv_var = t.pod.push_expr(ExprView::Var(vv_sym), sp());
        let push_vv = call(&mut t, "Vec::push", &[vv_var, v1_var]);

        let vv_0 = t.pod.push_expr(ExprView::ArrayIndex { base: vv_sym, index: c0 }, sp());
        let vv_0_len = call(&mut t, "Vec::len", &[vv_0]);
        let vv_0_1 = t.pod.push_expr(ExprView::SliceIndex { base: vv_0, index: c1 }, sp());

        let lit_hello = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("  hello ")), sp());
        let lit_he = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("  he")), sp());
        let lit_s2 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hello")), sp());
        let s1 = call(&mut t, "String::from", &[lit_hello]);
        let s2 = call(&mut t, "String::from", &[lit_s2]);

        let (il1, ill1) = t.pod.push_expr_list(&[c10, s1]);
        let item1 = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: item_name,
                list_start: il1,
                list_len: ill1,
            },
            sp(),
        );
        let (il2, ill2) = t.pod.push_expr_list(&[c20, s2]);
        let item2 = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: item_name,
                list_start: il2,
                list_len: ill2,
            },
            sp(),
        );

        let items_new = call(&mut t, "Vec::new", &[]);
        let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
        let push_i1 = call(&mut t, "Vec::push", &[items_var, item1]);
        let push_i2 = call(&mut t, "Vec::push", &[items_var, item2]);
        let items_0 = t.pod.push_expr(ExprView::ArrayIndex { base: items_sym, index: c0 }, sp());
        let items_0_name = t.pod.push_expr(ExprView::FieldAccess { base: items_0, field: f_name }, sp());
        let l_direct = call(&mut t, "String::len", &[items_0_name]);

        let (bl, bll) = t.pod.push_expr_list(&[items_var]);
        let b_init = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: box_name,
                list_start: bl,
                list_len: bll,
            },
            sp(),
        );
        let b_var = t.pod.push_expr(ExprView::Var(b_sym), sp());
        let b_items = t.pod.push_expr(ExprView::FieldAccess { base: b_var, field: f_items }, sp());
        let b_items_0 = t.pod.push_expr(ExprView::SliceIndex { base: b_items, index: c0 }, sp());
        let b_items_0_name =
            t.pod.push_expr(ExprView::FieldAccess { base: b_items_0, field: f_name }, sp());
        let l_boxed = call(&mut t, "String::len", &[b_items_0_name]);
        let sw_boxed = call(&mut t, "__rux_str_starts_with", &[b_items_0_name, lit_he]);
        let trimmed = call(&mut t, "__rux_str_trim", &[b_items_0_name]);
        let l_trimmed = call(&mut t, "String::len", &[trimmed]);

        let boxes_new = call(&mut t, "Vec::new", &[]);
        let boxes_var = t.pod.push_expr(ExprView::Var(boxes_sym), sp());
        let push_b = call(&mut t, "Vec::push", &[boxes_var, b_var]);
        let (ol, oll) = t.pod.push_expr_list(&[boxes_var]);
        let o_init = t.pod.push_expr(
            ExprView::StructInit {
                struct_name: outer_name,
                list_start: ol,
                list_len: oll,
            },
            sp(),
        );
        let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
        let o_boxes = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_boxes }, sp());
        let o_b0 = t.pod.push_expr(ExprView::SliceIndex { base: o_boxes, index: c0 }, sp());
        let o_b0_items = t.pod.push_expr(ExprView::FieldAccess { base: o_b0, field: f_items }, sp());
        let o_b0_items_len = call(&mut t, "Vec::len", &[o_b0_items]);

        let acc_sym = t.symbols.intern("acc");
        let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let mut sum_pre = acc_var;
        for term in [vv_0_len, vv_0_1, l_boxed, sw_boxed, l_trimmed] {
            sum_pre = t.pod.push_expr(
                ExprView::Binary {
                    op: BinaryOp::Add,
                    lhs: sum_pre,
                    rhs: term,
                },
                sp(),
            );
        }
        let sum_post = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc_var,
                rhs: o_b0_items_len,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: v1_sym, mutable: true, ty: TypeId::VEC_I32, init: v1_new }, sp()),
            (StmtView::Expr(push_v1_a), sp()),
            (StmtView::Expr(push_v1_b), sp()),
            (StmtView::Let { name: vv_sym, mutable: true, ty: TypeId::vec_of(TypeId::VEC_I32), init: vv_new }, sp()),
            (StmtView::Expr(push_vv), sp()),
            (StmtView::Let { name: items_sym, mutable: true, ty: vec_item_ty, init: items_new }, sp()),
            (StmtView::Expr(push_i1), sp()),
            (StmtView::Expr(push_i2), sp()),
            (StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: l_direct }, sp()),
            (StmtView::Let { name: b_sym, mutable: false, ty: box_ty, init: b_init }, sp()),
            (StmtView::Assign { target: acc_sym, value: sum_pre }, sp()),
            (StmtView::Let { name: boxes_sym, mutable: true, ty: vec_box_ty, init: boxes_new }, sp()),
            (StmtView::Expr(push_b), sp()),
            (StmtView::Let { name: o_sym, mutable: false, ty: outer_ty, init: o_init }, sp()),
            (StmtView::Assign { target: acc_sym, value: sum_post }, sp()),
            (StmtView::Return(acc_var), sp()),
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

        // 8 (l_direct) + 2 (vv[0].len) + 20 (vv[0][1]) + 8 (l_boxed) + 1 (sw) + 5 (l_trimmed) + 2 (o.boxes[0].items.len) = 46
        assert_audited_zero_leak(&t, 46);
    }

    #[test]
    fn test_hashmap_remove_and_vec_pop_option_bindings_zero_leak_and_no_double_free() {
        let mut t = AstTable::default();
        let opt_ty = register_option_enum(&mut t);
        let map_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);

        let m_sym = t.symbols.intern("m");
        let v_sym = t.symbols.intern("v");
        let empty_v_sym = t.symbols.intern("ev");
        let old_sym = t.symbols.intern("_old");
        let miss_sym = t.symbols.intern("_miss");
        let p_sym = t.symbols.intern("_p");
        let p_empty_sym = t.symbols.intern("_pe");
        let get_sc_sym = t.symbols.intern("get_sc");
        let gv_sym = t.symbols.intern("gv");
        let total_sym = t.symbols.intern("total");

        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let ka = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("a")), sp());
        let kb = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("b")), sp());
        let km = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("missing")), sp());
        let va = str_from(&mut t, "hello");
        let vb = str_from(&mut t, "stay");
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, ka, va]);
        let ins2 = call(&mut t, "HashMap::insert", &[m_var, kb, vb]);
        let rem_a = call(&mut t, "HashMap::remove", &[m_var, ka]);
        let rem_miss = call(&mut t, "HashMap::remove", &[m_var, km]);
        let get_b = call(&mut t, "HashMap::get", &[m_var, kb]);

        let v_new = call(&mut t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let s_alpha = str_from(&mut t, "alpha");
        let s_beta = str_from(&mut t, "beta");
        let push_va = call(&mut t, "Vec::push", &[v_var, s_alpha]);
        let push_vb = call(&mut t, "Vec::push", &[v_var, s_beta]);
        let pop_v = call(&mut t, "Vec::pop", &[v_var]);

        let ev_new = call(&mut t, "Vec::new", &[]);
        let ev_var = t.pod.push_expr(ExprView::Var(empty_v_sym), sp());
        let pop_ev = call(&mut t, "Vec::pop", &[ev_var]);

        let opt_sym = t.symbols.intern("Option");
        let some_sym = t.symbols.intern("Some");
        let get_sc_var = t.pod.push_expr(ExprView::Var(get_sc_sym), sp());
        let one_e = t.pod.push_expr(ExprView::IntLit(1), sp());
        let zero_e = t.pod.push_expr(ExprView::IntLit(0), sp());
        let (ca_s, ca_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(gv_sym),
                binding_count: 1,
                body: one_e,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let cond_raw = t.pod.push_expr(
            ExprView::Match {
                scrutinee: get_sc_var,
                arm_start: ca_s,
                arm_count: ca_c,
            },
            sp(),
        );
        let cond_get = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: cond_raw,
                rhs: zero_e,
            },
            sp(),
        );
        let gv_var = t.pod.push_expr(ExprView::Var(gv_sym), sp());
        let (ea_s, ea_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(gv_sym),
                binding_count: 1,
                body: gv_var,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let ext_match = t.pod.push_expr(
            ExprView::Match {
                scrutinee: get_sc_var,
                arm_start: ea_s,
                arm_count: ea_c,
            },
            sp(),
        );
        let gv_borrow = call(&mut t, "__elem_borrow", &[ext_match]);
        let gv_len = call(&mut t, "String::len", &[gv_var]);
        let total_var = t.pod.push_expr(ExprView::Var(total_sym), sp());
        let new_total = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: total_var,
                rhs: gv_len,
            },
            sp(),
        );
        let (ts, tl) = t.pod.push_stmts(&[
            (StmtView::Let { name: gv_sym, mutable: false, ty: TypeId::STRING, init: gv_borrow }, sp()),
            (StmtView::Assign { target: total_sym, value: new_total }, sp()),
        ]);

        let m_len = call(&mut t, "HashMap::len", &[m_var]);
        let v_len = call(&mut t, "Vec::len", &[v_var]);
        let mv_len = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: m_len,
                rhs: v_len,
            },
            sp(),
        );
        let ret_e = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: total_var,
                rhs: mv_len,
            },
            sp(),
        );

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: m_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Expr(ins2), sp()),
            (StmtView::Let { name: old_sym, mutable: false, ty: opt_ty, init: rem_a }, sp()),
            (StmtView::Let { name: miss_sym, mutable: false, ty: opt_ty, init: rem_miss }, sp()),
            (StmtView::Let { name: v_sym, mutable: true, ty: vec_str_ty, init: v_new }, sp()),
            (StmtView::Expr(push_va), sp()),
            (StmtView::Expr(push_vb), sp()),
            (StmtView::Let { name: p_sym, mutable: false, ty: opt_ty, init: pop_v }, sp()),
            (StmtView::Let { name: empty_v_sym, mutable: true, ty: vec_str_ty, init: ev_new }, sp()),
            (StmtView::Let { name: p_empty_sym, mutable: false, ty: opt_ty, init: pop_ev }, sp()),
            (StmtView::Let { name: total_sym, mutable: true, ty: TypeId::I32, init: zero_e }, sp()),
            (StmtView::Let { name: get_sc_sym, mutable: false, ty: TypeId::UNKNOWN, init: get_b }, sp()),
            (
                StmtView::IfStmt {
                    cond: cond_get,
                    then_start: ts,
                    then_len: tl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(ret_e), sp()),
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

        // "stay".len() = 4, m.len() = 1, v.len() = 1 => 6
        assert_audited_zero_leak(&t, 6);
    }

    #[test]
    fn test_if_let_remove_and_while_let_pop_transfer_ownership_without_double_free() {
        let mut t = AstTable::default();
        let _opt_ty = register_option_enum(&mut t);
        let map_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);
        let vec_str_ty = TypeId::vec_of(TypeId::STRING);

        let m_sym = t.symbols.intern("m");
        let v_sym = t.symbols.intern("v");
        let acc_sym = t.symbols.intern("acc");
        let sc_rem_sym = t.symbols.intern("sc_rem");
        let rm_sym = t.symbols.intern("rm");
        let sc_pop_sym = t.symbols.intern("sc_pop");
        let p_sym = t.symbols.intern("p");

        let m_new = call(&mut t, "HashMap::new", &[]);
        let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp());
        let ka = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("k1")), sp());
        let va = str_from(&mut t, "hello");
        let ins1 = call(&mut t, "HashMap::insert", &[m_var, ka, va]);
        let rem1 = call(&mut t, "HashMap::remove", &[m_var, ka]);

        let v_new = call(&mut t, "Vec::new", &[]);
        let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
        let s1 = str_from(&mut t, "ab");
        let s2 = str_from(&mut t, "cde");
        let push1 = call(&mut t, "Vec::push", &[v_var, s1]);
        let push2 = call(&mut t, "Vec::push", &[v_var, s2]);
        let pop_e = call(&mut t, "Vec::pop", &[v_var]);

        let opt_sym = t.symbols.intern("Option");
        let some_sym = t.symbols.intern("Some");
        let zero_e = t.pod.push_expr(ExprView::IntLit(0), sp());
        let one_e = t.pod.push_expr(ExprView::IntLit(1), sp());

        // `if let Some(rm) = m.remove("k1") { acc = acc + rm.len(); }`
        let sc_rem_var = t.pod.push_expr(ExprView::Var(sc_rem_sym), sp());
        let rm_var = t.pod.push_expr(ExprView::Var(rm_sym), sp());
        let (rc_s, rc_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(rm_sym),
                binding_count: 1,
                body: one_e,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let rc_match = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_rem_var,
                arm_start: rc_s,
                arm_count: rc_c,
            },
            sp(),
        );
        let rem_cond = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: rc_match,
                rhs: zero_e,
            },
            sp(),
        );
        let (re_s, re_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(rm_sym),
                binding_count: 1,
                body: rm_var,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let rem_ext = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_rem_var,
                arm_start: re_s,
                arm_count: re_c,
            },
            sp(),
        );
        let rm_len = call(&mut t, "String::len", &[rm_var]);
        let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let acc_plus_rm = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc_var,
                rhs: rm_len,
            },
            sp(),
        );
        let (rts, rtl) = t.pod.push_stmts(&[
            (StmtView::Let { name: rm_sym, mutable: true, ty: TypeId::STRING, init: rem_ext }, sp()),
            (StmtView::Assign { target: acc_sym, value: acc_plus_rm }, sp()),
        ]);

        // `while let Some(p) = v.pop() { acc = acc + p.len(); }`
        let sc_pop_var = t.pod.push_expr(ExprView::Var(sc_pop_sym), sp());
        let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());
        let (pc_s, pc_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(p_sym),
                binding_count: 1,
                body: one_e,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let pc_match = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_pop_var,
                arm_start: pc_s,
                arm_count: pc_c,
            },
            sp(),
        );
        let pop_cond = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Ne,
                lhs: pc_match,
                rhs: zero_e,
            },
            sp(),
        );
        let pop_not_ok = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Eq,
                lhs: pop_cond,
                rhs: zero_e,
            },
            sp(),
        );
        let (pe_s, pe_c) = t.pod.push_match_arms(&[
            MatchArm {
                enum_name: opt_sym,
                variant_name: some_sym,
                is_wildcard: false,
                bindings: bind1(p_sym),
                binding_count: 1,
                body: p_var,
                span: sp(),
            },
            MatchArm {
                enum_name: SymbolId::NONE,
                variant_name: SymbolId::NONE,
                is_wildcard: true,
                bindings: [SymbolId::NONE; 8],
                binding_count: 0,
                body: zero_e,
                span: sp(),
            },
        ]);
        let pop_ext = t.pod.push_expr(
            ExprView::Match {
                scrutinee: sc_pop_var,
                arm_start: pe_s,
                arm_count: pe_c,
            },
            sp(),
        );
        let p_len = call(&mut t, "String::len", &[p_var]);
        let acc_plus_p = t.pod.push_expr(
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: acc_var,
                rhs: p_len,
            },
            sp(),
        );
        let (brk_s, _) = t.pod.push_stmts(&[(StmtView::Break, sp())]);
        let (ws, wl) = t.pod.push_stmts(&[
            (StmtView::Let { name: sc_pop_sym, mutable: false, ty: TypeId::UNKNOWN, init: pop_e }, sp()),
            (
                StmtView::IfStmt {
                    cond: pop_not_ok,
                    then_start: brk_s,
                    then_len: 1,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Let { name: p_sym, mutable: true, ty: TypeId::STRING, init: pop_ext }, sp()),
            (StmtView::Assign { target: acc_sym, value: acc_plus_p }, sp()),
        ]);
        let true_e = t.pod.push_expr(ExprView::BoolLit(true), sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: m_sym, mutable: true, ty: map_ty, init: m_new }, sp()),
            (StmtView::Expr(ins1), sp()),
            (StmtView::Let { name: v_sym, mutable: true, ty: vec_str_ty, init: v_new }, sp()),
            (StmtView::Expr(push1), sp()),
            (StmtView::Expr(push2), sp()),
            (StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: zero_e }, sp()),
            (StmtView::Let { name: sc_rem_sym, mutable: false, ty: TypeId::UNKNOWN, init: rem1 }, sp()),
            (
                StmtView::IfStmt {
                    cond: rem_cond,
                    then_start: rts,
                    then_len: rtl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (
                StmtView::While {
                    cond: true_e,
                    body_start: ws,
                    body_len: wl,
                },
                sp(),
            ),
            (StmtView::Return(acc_var), sp()),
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

        // "hello" (5) + "ab" (2) + "cde" (3) = 10
        assert_audited_zero_leak(&t, 10);
    }

    #[test]
    fn test_r4_string_push_str_shared_borrow_var_field_and_elem_borrow_no_double_free() {
        let mut t = AstTable::default();
        let item_name = t.symbols.intern("Item");
        let holder_name = t.symbols.intern("Holder");
        let f_tag = t.symbols.intern("tag");
        let f_name = t.symbols.intern("name");

        t.structs.push(StructDef {
            name: item_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_name,
                ty: TypeId::STRING,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let item_ty = TypeId::struct_type(0);

        t.structs.push(StructDef {
            name: holder_name,
            name_span: sp(),
            fields: vec![StructFieldDef {
                name: f_tag,
                ty: TypeId::STRING,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            }],
            size_bytes: 16,
            align_bytes: 4,
            total_slots: 4,
            is_copy: false,
            span: sp(),
        });
        let holder_ty = TypeId::struct_type(1);

        let s_tmp_lit = str_from(&mut t, "!");
        let (fms, fml) = t.pod.push_stmts(&[(StmtView::Return(s_tmp_lit), sp())]);
        let mk_bang = t.symbols.intern("make_bang");
        t.functions.push(FunctionDef {
            name: mk_bang,
            name_span: sp(),
            params: Vec::new(),
            return_ty: TypeId::STRING,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: fms,
            stmt_len: fml,
            span: sp(),
        });

        let s_sym = t.symbols.intern("s");
        let o_sym = t.symbols.intern("o");
        let items_sym = t.symbols.intern("items");
        let k_sym = t.symbols.intern("k");
        let acc_sym = t.symbols.intern("acc");
        let fmt_sym = t.symbols.intern("fmt");
        let r_field_sym = t.symbols.intern("r_field");

        let s_init = str_from(&mut t, "var");
        let tag_init = str_from(&mut t, "outer");
        let (hl, hll) = t.pod.push_expr_list(&[tag_init]);
        let o_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: holder_name, list_start: hl, list_len: hll },
            sp(),
        );
        let items_ty = TypeId::vec_of(item_ty);
        let items_new = call(&mut t, "Vec::new", &[]);
        let items_var = t.pod.push_expr(ExprView::Var(items_sym), sp());
        let name_init = str_from(&mut t, "elem");
        let (il, ill) = t.pod.push_expr_list(&[name_init]);
        let item_init = t.pod.push_expr(
            ExprView::StructInit { struct_name: item_name, list_start: il, list_len: ill },
            sp(),
        );
        let push_item = call(&mut t, "Vec::push", &[items_var, item_init]);

        let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
        let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
        let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
        let k_var = t.pod.push_expr(ExprView::Var(k_sym), sp());
        let acc_var = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let fmt_var = t.pod.push_expr(ExprView::Var(fmt_sym), sp());
        let fmt_new = call(&mut t, "String::new", &[]);

        let s_borrow = t.pod.push_expr(
            ExprView::Borrow { kind: crate::core::BorrowKind::Shared, target: s_sym },
            sp(),
        );
        let o_borrow_tag = t.pod.push_expr(
            ExprView::BorrowField { kind: crate::core::BorrowKind::Shared, base: o_sym, field: f_tag },
            sp(),
        );
        let r_field_var = t.pod.push_expr(ExprView::Var(r_field_sym), sp());
        let items_borrow = t.pod.push_expr(
            ExprView::Borrow { kind: crate::core::BorrowKind::Shared, target: items_sym },
            sp(),
        );
        let item0_idx = t.pod.push_expr(
            ExprView::ArrayIndex { base: items_sym, index: c0 },
            sp(),
        );
        let elem0_borrow = call(&mut t, "__elem_borrow", &[items_borrow, item0_idx]);
        let elem0_name = t.pod.push_expr(
            ExprView::FieldAccess { base: elem0_borrow, field: f_name },
            sp(),
        );
        let bang_call = call(&mut t, "make_bang", &[]);

        let push1 = call(&mut t, "String::push_str", &[fmt_var, s_borrow]);
        let push2 = call(&mut t, "String::push_str", &[fmt_var, o_borrow_tag]);
        let push3 = call(&mut t, "String::push_str", &[fmt_var, r_field_var]);
        let push4 = call(&mut t, "String::push_str", &[fmt_var, elem0_name]);
        let push5 = call(&mut t, "String::push_str", &[fmt_var, bang_call]);
        let fmt_len = call(&mut t, "String::len", &[fmt_var]);
        let acc_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: fmt_len }, sp());
        let k_next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: k_var, rhs: c1 }, sp());

        let (ws, wl) = t.pod.push_stmts(&[
            (StmtView::Let { name: fmt_sym, mutable: true, ty: TypeId::STRING, init: fmt_new }, sp()),
            (StmtView::Let { name: r_field_sym, mutable: false, ty: TypeId::STRING, init: o_borrow_tag }, sp()),
            (StmtView::Expr(push1), sp()),
            (StmtView::Expr(push2), sp()),
            (StmtView::Expr(push3), sp()),
            (StmtView::Expr(push4), sp()),
            (StmtView::Expr(push5), sp()),
            (StmtView::Assign { target: acc_sym, value: acc_next }, sp()),
            (StmtView::Assign { target: k_sym, value: k_next }, sp()),
        ]);
        let w_cond = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: k_var, rhs: c5 }, sp());

        let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
        let o_var = t.pod.push_expr(ExprView::Var(o_sym), sp());
        let o_tag = t.pod.push_expr(ExprView::FieldAccess { base: o_var, field: f_tag }, sp());
        let s_len_after = call(&mut t, "String::len", &[s_var]);
        let o_tag_len_after = call(&mut t, "String::len", &[o_tag]);
        let ret_a = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: acc_var, rhs: s_len_after }, sp());
        let ret_total = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: ret_a, rhs: o_tag_len_after }, sp());

        let (ms, ml) = t.pod.push_stmts(&[
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: o_sym, mutable: false, ty: holder_ty, init: o_init }, sp()),
            (StmtView::Let { name: items_sym, mutable: true, ty: items_ty, init: items_new }, sp()),
            (StmtView::Expr(push_item), sp()),
            (StmtView::Let { name: k_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: c0 }, sp()),
            (StmtView::While { cond: w_cond, body_start: ws, body_len: wl }, sp()),
            (StmtView::Return(ret_total), sp()),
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

        // Each iter: "var"(3) + "outer"(5) + "outer"(5) + "elem"(4) + "!"(1) = 18; 5 * 18 = 90 + 3 + 5 = 98
        assert_audited_zero_leak(&t, 98);
    }
