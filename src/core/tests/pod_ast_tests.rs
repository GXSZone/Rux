use super::*;
use crate::core::cold_meta::{
    ColdReprTarget, Const64Kind, CrateAttrOp, FnColdAttr, TraitExtEntry,
};
use crate::core::StmtId;

#[test]
fn test_pod_strict_sizes_and_ruxast_validation() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(std::mem::size_of::<Span>(), 8);
    assert_eq!(std::mem::size_of::<FunctionSignature>(), 64);

    let mut pool = PodPool::default();
    let e = pool.push_expr(ExprView::IntLit(7), Span::new(0, 1));
    pool.push_stmts(&[(StmtView::Return(e), Span::new(0, 8))]);
    let valid = pool.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&valid).is_ok());

    let mut bad_non_mono = valid.clone();
    bad_non_mono[24..32].copy_from_slice(&16u64.to_le_bytes());
    assert!(validate_ruxast_bytes(&bad_non_mono).is_err());

    let mut bad_oob = valid.clone();
    bad_oob[8..12].copy_from_slice(&9999u32.to_le_bytes());
    assert!(validate_ruxast_bytes(&bad_oob).is_err());
}

#[test]
fn test_path_field_assign_pod_roundtrip_and_hash() {
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);

    let target_expr = ExprId(17);
    let value = ExprId(42);
    let view = StmtView::PathFieldAssign { target_expr, value };
    let pod = PodStmt::encode(view);
    assert_eq!(pod.tag, 14);
    assert_eq!(pod.flags, 0);
    assert_eq!(pod.aux, 0);
    assert_eq!(pod.a, target_expr.0);
    assert_eq!(pod.b, value.0);
    assert_eq!(pod.c, 0);
    assert_eq!(pod.decode(), view);

    let mut table = AstTable::default();
    let fn_name = table.symbols.intern("mutate_nested");
    let obj_sym = table.symbols.intern("obj");
    let inner_sym = table.symbols.intern("inner");
    let count_sym = table.symbols.intern("count");

    let base_var = table.pod.push_expr(ExprView::Var(obj_sym), Span::new(0, 3));
    let inner_acc = table.pod.push_expr(
        ExprView::FieldAccess {
            base: base_var,
            field: inner_sym,
        },
        Span::new(0, 9),
    );
    let leaf_acc = table.pod.push_expr(
        ExprView::FieldAccess {
            base: inner_acc,
            field: count_sym,
        },
        Span::new(0, 15),
    );
    let rhs1 = table.pod.push_expr(ExprView::IntLit(10), Span::new(18, 20));
    let (s1, l1) = table.pod.push_stmts(&[(
        StmtView::PathFieldAssign {
            target_expr: leaf_acc,
            value: rhs1,
        },
        Span::new(0, 21),
    )]);

    assert_eq!(
        table.pod.stmt_node(StmtId(s1)),
        Some((
            StmtView::PathFieldAssign {
                target_expr: leaf_acc,
                value: rhs1,
            },
            Span::new(0, 21),
        ))
    );

    let snapshot = table.pod.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&snapshot).is_ok());
    assert_eq!(
        read_mapped_stmt(&snapshot, StmtId(s1)),
        Some(StmtView::PathFieldAssign {
            target_expr: leaf_acc,
            value: rhs1,
        })
    );

    table.functions.push(FunctionDef {
        name: fn_name,
        name_span: Span::new(0, 13),
        params: vec![],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: s1,
        stmt_len: l1,
        span: Span::new(0, 22),
    });

    let sig1 = table.signature("m", Some(&table.functions[0]));
    assert_eq!(sig1.stmt_count, 1);
    assert_eq!(sig1.expr_count, 4);

    // Changing the assigned value must change the function's semantic hash.
    let rhs2 = table.pod.push_expr(ExprView::IntLit(99), Span::new(18, 20));
    let (s2, l2) = table.pod.push_stmts(&[(
        StmtView::PathFieldAssign {
            target_expr: leaf_acc,
            value: rhs2,
        },
        Span::new(0, 21),
    )]);
    table.functions[0].stmt_start = s2;
    table.functions[0].stmt_len = l2;
    let sig2 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig1.semantic_hash, sig2.semantic_hash);

    // Changing the target path field must also change the semantic hash.
    let other_sym = table.symbols.intern("other");
    let other_acc = table.pod.push_expr(
        ExprView::FieldAccess {
            base: inner_acc,
            field: other_sym,
        },
        Span::new(0, 15),
    );
    let (s3, l3) = table.pod.push_stmts(&[(
        StmtView::PathFieldAssign {
            target_expr: other_acc,
            value: rhs2,
        },
        Span::new(0, 21),
    )]);
    table.functions[0].stmt_start = s3;
    table.functions[0].stmt_len = l3;
    let sig3 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig2.semantic_hash, sig3.semantic_hash);
}

#[test]
fn test_interface_hash_and_single_fn_signature_isolation() {
    let mut table = AstTable::default();
    let f1_name = table.symbols.intern("alpha");
    let f2_name = table.symbols.intern("beta");

    let e1 = table.pod.push_expr(ExprView::IntLit(1), Span::new(0, 1));
    let (s1, l1) = table.pod.push_stmts(&[(StmtView::Return(e1), Span::new(0, 2))]);
    let e2 = table.pod.push_expr(ExprView::IntLit(2), Span::new(3, 4));
    let (s2, l2) = table.pod.push_stmts(&[(StmtView::Return(e2), Span::new(3, 5))]);

    table.functions.push(FunctionDef {
        name: f1_name,
        name_span: Span::new(0, 5),
        params: vec![],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: s1,
        stmt_len: l1,
        span: Span::new(0, 5),
    });
    table.functions.push(FunctionDef {
        name: f2_name,
        name_span: Span::new(6, 10),
        params: vec![],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: s2,
        stmt_len: l2,
        span: Span::new(6, 10),
    });

    let sig1_before = table.signature("mod", Some(&table.functions[0]));
    let mod_sig_before = table.signature("mod", None);
    let iface_before = table.interface_hash();

    // Mutate beta's body without touching alpha:
    // - alpha's single-fn signature must remain identical.
    // - whole-module signature(None) MUST change so IncrementalDatabase does not falsely early-cutoff.
    let e2_new = table.pod.push_expr(ExprView::IntLit(999), Span::new(3, 6));
    let (s2_new, l2_new) = table.pod.push_stmts(&[(StmtView::Return(e2_new), Span::new(3, 7))]);
    table.functions[1].stmt_start = s2_new;
    table.functions[1].stmt_len = l2_new;
    let sig1_after = table.signature("mod", Some(&table.functions[0]));
    let mod_sig_after = table.signature("mod", None);
    assert_eq!(sig1_before.semantic_hash, sig1_after.semantic_hash);
    assert_eq!(sig1_before.expr_count, 1);
    assert_eq!(sig1_before.stmt_count, 1);
    assert_ne!(mod_sig_before.semantic_hash, mod_sig_after.semantic_hash);
    assert_eq!(mod_sig_after.expr_count, 2);
    assert_eq!(mod_sig_after.stmt_count, 2);

    // Mutate receiver_struct and receiver_borrow: interface_hash and fn signature must reflect them.
    table.functions[0].receiver_struct = Some(0);
    table.functions[0].receiver_borrow = Some(BorrowKind::Shared);
    let iface_recv_shared = table.interface_hash();
    let sig1_recv_shared = table.signature("mod", Some(&table.functions[0]));
    assert_ne!(iface_before, iface_recv_shared);
    assert_ne!(sig1_after.semantic_hash, sig1_recv_shared.semantic_hash);

    table.functions[0].receiver_borrow = Some(BorrowKind::Mutable);
    let iface_recv_mut = table.interface_hash();
    let sig1_recv_mut = table.signature("mod", Some(&table.functions[0]));
    assert_ne!(iface_recv_shared, iface_recv_mut);
    assert_ne!(sig1_recv_shared.semantic_hash, sig1_recv_mut.semantic_hash);

    // Mutate constants, trait_impls, and fn_attrs: interface_hash must change.
    let cname = table.symbols.intern("MAX");
    table.constants.push(ConstDef { name: cname, value: 10, span: Span::new(0, 1) });
    let iface_const = table.interface_hash();
    assert_ne!(iface_before, iface_const);

    let drop_sym = table.symbols.intern("Drop");
    let st_sym = table.symbols.intern("Boxed");
    table.trait_impls.push(TraitImplDef {
        trait_name: drop_sym,
        struct_name: st_sym,
        implemented_methods: vec![],
        span: Span::new(0, 1),
    });
    let iface_impl = table.interface_hash();
    assert_ne!(iface_const, iface_impl);

    table.set_fn_attrs(0, FnAttrFlags { is_test: true, is_cfg_test: true });
    let iface_test = table.interface_hash();
    assert_ne!(iface_impl, iface_test);
    let sig1_test = table.signature("mod", Some(&table.functions[0]));
    assert!(sig1_test.is_test_fn());
    assert!(sig1_test.is_cfg_test_fn());

    // Deep expression chain (>150 levels) must be hashed iteratively without truncation.
    let p0 = table.symbols.intern("p");
    table.functions[0].params.push((p0, TypeId::I32));
    let iface_param = table.interface_hash();
    table.set_fn_param_borrows(0, vec![Some(BorrowKind::Shared)]);
    assert_ne!(iface_param, table.interface_hash());

    let mut deep_e = table.pod.push_expr(ExprView::IntLit(1), Span::new(0, 1));
    for _ in 0..160 {
        let one = table.pod.push_expr(ExprView::IntLit(1), Span::new(0, 1));
        deep_e = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Add, lhs: deep_e, rhs: one },
            Span::new(0, 1),
        );
    }
    let (ds, dl) = table.pod.push_stmts(&[(StmtView::Return(deep_e), Span::new(0, 1))]);
    table.functions[0].stmt_start = ds;
    table.functions[0].stmt_len = dl;
    let sig_deep = table.signature("mod", Some(&table.functions[0]));
    assert!(sig_deep.expr_count >= 321);

    // Deep statement nesting (>140 nested IfStmt blocks) must not truncate at depth 128.
    let build_nested_ifs = |tbl: &mut AstTable, depth_count: usize, leaf_val: i32| -> (u32, u32) {
        let cond = tbl.pod.push_expr(ExprView::BoolLit(true), Span::new(0, 1));
        let leaf_e = tbl.pod.push_expr(ExprView::IntLit(leaf_val), Span::new(0, 1));
        let (mut s, mut l) = tbl.pod.push_stmts(&[(StmtView::Return(leaf_e), Span::new(0, 1))]);
        for _ in 0..depth_count {
            (s, l) = tbl.pod.push_stmts(&[(
                StmtView::IfStmt { cond, then_start: s, then_len: l as u16, else_len: 0 },
                Span::new(0, 1),
            )]);
        }
        (s, l)
    };
    let (ns1, nl1) = build_nested_ifs(&mut table, 145, 11);
    table.functions[0].stmt_start = ns1;
    table.functions[0].stmt_len = nl1;
    let sig_if_11 = table.signature("mod", Some(&table.functions[0]));
    assert!(sig_if_11.stmt_count >= 146);

    let (ns2, nl2) = build_nested_ifs(&mut table, 145, 22);
    table.functions[0].stmt_start = ns2;
    table.functions[0].stmt_len = nl2;
    let sig_if_22 = table.signature("mod", Some(&table.functions[0]));
    assert_ne!(sig_if_11.semantic_hash, sig_if_22.semantic_hash);
}

#[test]
fn test_expr_block_pod_roundtrip_and_hash() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);

    let blk_with_tail = ExprView::Block {
        stmt_start: 10,
        stmt_len: 3,
        tail: ExprId(25),
    };
    let pod = PodExpr::encode(blk_with_tail);
    assert_eq!(pod.tag, 22);
    assert_eq!(pod.sub, 0);
    assert_eq!(pod.aux, 3);
    assert_eq!(pod.a, 10);
    assert_eq!(pod.b, 25);
    assert_eq!(pod.c, 0);
    assert_eq!(pod.decode(), blk_with_tail);

    let blk_unit = ExprView::Block {
        stmt_start: 4,
        stmt_len: 1,
        tail: ExprId::NONE,
    };
    assert_eq!(PodExpr::encode(blk_unit).decode(), blk_unit);

    let mut table = AstTable::default();
    let fn_name = table.symbols.intern("eval_block");
    let x_sym = table.symbols.intern("x");
    let lit10 = table.pod.push_expr(ExprView::IntLit(10), Span::new(0, 2));
    let (bs1, bl1) = table.pod.push_stmts(&[(
        StmtView::Let {
            name: x_sym,
            mutable: false,
            ty: TypeId::I32,
            init: lit10,
        },
        Span::new(0, 12),
    )]);
    let x_var = table.pod.push_expr(ExprView::Var(x_sym), Span::new(13, 14));
    let blk1 = table.pod.push_expr(
        ExprView::Block {
            stmt_start: bs1,
            stmt_len: bl1 as u16,
            tail: x_var,
        },
        Span::new(0, 16),
    );
    let (fs1, fl1) = table.pod.push_stmts(&[(StmtView::Return(blk1), Span::new(0, 16))]);

    let snapshot = table.pod.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&snapshot).is_ok());
    assert_eq!(
        read_mapped_expr(&snapshot, blk1),
        Some((
            ExprView::Block {
                stmt_start: bs1,
                stmt_len: bl1 as u16,
                tail: x_var,
            },
            Span::new(0, 16),
        ))
    );

    table.functions.push(FunctionDef {
        name: fn_name,
        name_span: Span::new(0, 10),
        params: vec![],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs1,
        stmt_len: fl1,
        span: Span::new(0, 16),
    });

    let sig1 = table.signature("m", Some(&table.functions[0]));
    assert_eq!(sig1.stmt_count, 2);
    assert_eq!(sig1.expr_count, 3);

    // Mutating an inner statement inside Block must change semantic_hash.
    let lit99 = table.pod.push_expr(ExprView::IntLit(99), Span::new(0, 2));
    let (bs2, bl2) = table.pod.push_stmts(&[(
        StmtView::Let {
            name: x_sym,
            mutable: false,
            ty: TypeId::I32,
            init: lit99,
        },
        Span::new(0, 12),
    )]);
    let blk2 = table.pod.push_expr(
        ExprView::Block {
            stmt_start: bs2,
            stmt_len: bl2 as u16,
            tail: x_var,
        },
        Span::new(0, 16),
    );
    let (fs2, fl2) = table.pod.push_stmts(&[(StmtView::Return(blk2), Span::new(0, 16))]);
    table.functions[0].stmt_start = fs2;
    table.functions[0].stmt_len = fl2;
    let sig2 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig1.semantic_hash, sig2.semantic_hash);

    // Mutating Block tail to ExprId::NONE must also change semantic_hash.
    let blk3 = table.pod.push_expr(
        ExprView::Block {
            stmt_start: bs2,
            stmt_len: bl2 as u16,
            tail: ExprId::NONE,
        },
        Span::new(0, 16),
    );
    let (fs3, fl3) = table.pod.push_stmts(&[(StmtView::Return(blk3), Span::new(0, 16))]);
    table.functions[0].stmt_start = fs3;
    table.functions[0].stmt_len = fl3;
    let sig3 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig2.semantic_hash, sig3.semantic_hash);
}

#[test]
fn test_match_arm_8_bindings_and_hash() {
    assert_eq!(MAX_MATCH_BINDINGS, 8);

    let mut table = AstTable::default();
    let fn_name = table.symbols.intern("match_oct");
    let enum_name = table.symbols.intern("Octet");
    let var_name = table.symbols.intern("All");
    let scrut = table.pod.push_expr(ExprView::IntLit(0), Span::new(0, 1));
    let body = table.pod.push_expr(ExprView::IntLit(1), Span::new(2, 3));

    let b0 = table.symbols.intern("b0");
    let b2 = table.symbols.intern("b2");
    let b3 = table.symbols.intern("b3");
    let b4 = table.symbols.intern("b4");
    let b5 = table.symbols.intern("b5");
    let b6 = table.symbols.intern("b6");
    let b7 = table.symbols.intern("b7");
    let empty_sym = table.symbols.intern("");

    let bindings1 = [b0, SymbolId::NONE, b2, b3, b4, b5, SymbolId::NONE, b7];
    let (a1, c1) = table.pod.push_match_arms(&[MatchArm {
        enum_name,
        variant_name: var_name,
        is_wildcard: false,
        bindings: bindings1,
        binding_count: 8,
        body,
        span: Span::new(0, 5),
    }]);
    assert_eq!(table.pod.match_arms(a1, c1)[0].bindings, bindings1);

    let m1 = table.pod.push_expr(
        ExprView::Match {
            scrutinee: scrut,
            arm_start: a1,
            arm_count: c1,
        },
        Span::new(0, 5),
    );
    let (s1, l1) = table.pod.push_stmts(&[(StmtView::Return(m1), Span::new(0, 5))]);
    table.functions.push(FunctionDef {
        name: fn_name,
        name_span: Span::new(0, 9),
        params: vec![],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: s1,
        stmt_len: l1,
        span: Span::new(0, 5),
    });
    let sig1 = table.signature("m", Some(&table.functions[0]));

    // Changing the 8th binding slot (index 7) must alter semantic_hash.
    let bindings2 = [b0, SymbolId::NONE, b2, b3, b4, b5, SymbolId::NONE, b6];
    let (a2, c2) = table.pod.push_match_arms(&[MatchArm {
        enum_name,
        variant_name: var_name,
        is_wildcard: false,
        bindings: bindings2,
        binding_count: 8,
        body,
        span: Span::new(0, 5),
    }]);
    let m2 = table.pod.push_expr(
        ExprView::Match {
            scrutinee: scrut,
            arm_start: a2,
            arm_count: c2,
        },
        Span::new(0, 5),
    );
    let (s2, l2) = table.pod.push_stmts(&[(StmtView::Return(m2), Span::new(0, 5))]);
    table.functions[0].stmt_start = s2;
    table.functions[0].stmt_len = l2;
    let sig2 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig1.semantic_hash, sig2.semantic_hash);

    // Replacing SymbolId::NONE with an interned empty symbol must also produce a distinct hash.
    let bindings3 = [b0, empty_sym, b2, b3, b4, b5, SymbolId::NONE, b6];
    let (a3, c3) = table.pod.push_match_arms(&[MatchArm {
        enum_name,
        variant_name: var_name,
        is_wildcard: false,
        bindings: bindings3,
        binding_count: 8,
        body,
        span: Span::new(0, 5),
    }]);
    let m3 = table.pod.push_expr(
        ExprView::Match {
            scrutinee: scrut,
            arm_start: a3,
            arm_count: c3,
        },
        Span::new(0, 5),
    );
    let (s3, l3) = table.pod.push_stmts(&[(StmtView::Return(m3), Span::new(0, 5))]);
    table.functions[0].stmt_start = s3;
    table.functions[0].stmt_len = l3;
    let sig3 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig2.semantic_hash, sig3.semantic_hash);
}

#[test]
fn test_cast_and_unsigned_binop_roundtrip_and_hash() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(std::mem::size_of::<Span>(), 8);
    assert!(std::mem::size_of::<FunctionSignature>() <= 64);

    let mut table = AstTable::default();
    let fn_name = table.symbols.intern("uops");
    let lit = table.pod.push_expr(ExprView::IntLit(255), Span::new(0, 3));
    let cast_u8 = table
        .pod
        .push_expr(ExprView::Cast { expr: lit, ty: TypeId::U8 }, Span::new(0, 8));
    let cast_u32 = table
        .pod
        .push_expr(ExprView::Cast { expr: lit, ty: TypeId::U32 }, Span::new(0, 9));
    assert_eq!(table.pod.expr_node(cast_u8).map(|(v, _)| v), Some(ExprView::Cast { expr: lit, ty: TypeId::U8 }));
    assert_eq!(table.pod.expr_node(cast_u32).map(|(v, _)| v), Some(ExprView::Cast { expr: lit, ty: TypeId::U32 }));

    let ops = [
        BinaryOp::UDiv,
        BinaryOp::URem,
        BinaryOp::ULt,
        BinaryOp::ULe,
        BinaryOp::UGt,
        BinaryOp::UGe,
        BinaryOp::UShr,
    ];
    let mut prev_hash = 0u64;
    for (idx, &op) in ops.iter().enumerate() {
        let bin = table.pod.push_expr(
            ExprView::Binary { op, lhs: cast_u32, rhs: lit },
            Span::new(0, 12),
        );
        assert_eq!(table.pod.expr_node(bin).map(|(v, _)| v), Some(ExprView::Binary { op, lhs: cast_u32, rhs: lit }));
        let (fs, fl) = table.pod.push_stmts(&[(StmtView::Return(bin), Span::new(0, 12))]);
        if idx == 0 {
            table.functions.push(FunctionDef {
                name: fn_name,
                name_span: Span::new(0, 4),
                params: vec![],
                return_ty: TypeId::U32,
                is_generic: false,
                receiver_struct: None,
                receiver_borrow: None,
                self_read_mask: 0,
                self_write_mask: 0,
                stmt_start: fs,
                stmt_len: fl,
                span: Span::new(0, 12),
            });
        } else {
            table.functions[0].stmt_start = fs;
            table.functions[0].stmt_len = fl;
        }
        let sig = table.signature("m", Some(&table.functions[0]));
        if idx > 0 {
            assert_ne!(sig.semantic_hash, prev_hash);
        }
        prev_hash = sig.semantic_hash;
    }

    // Mutating Cast target type must change semantic_hash.
    let (fs_u8, fl_u8) = table.pod.push_stmts(&[(StmtView::Return(cast_u8), Span::new(0, 8))]);
    table.functions[0].stmt_start = fs_u8;
    table.functions[0].stmt_len = fl_u8;
    let sig_u8 = table.signature("m", Some(&table.functions[0]));

    let (fs_u32, fl_u32) = table.pod.push_stmts(&[(StmtView::Return(cast_u32), Span::new(0, 9))]);
    table.functions[0].stmt_start = fs_u32;
    table.functions[0].stmt_len = fl_u32;
    let sig_u32 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig_u8.semantic_hash, sig_u32.semantic_hash);
}

#[test]
fn test_float_lit_unary_neg_and_cold_meta_contract() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);

    let mut table = AstTable::default();
    assert_eq!(table.cold.heap_bytes(), 0);

    let pos_zero_idx = table.cold.intern_const64(Const64Kind::Float, 0.0f64.to_bits());
    let neg_zero_idx = table.cold.intern_const64(Const64Kind::Float, (-0.0f64).to_bits());
    assert_ne!(pos_zero_idx, neg_zero_idx);
    assert_eq!(table.cold.intern_const64(Const64Kind::Float, 0.0f64.to_bits()), pos_zero_idx);

    let f32_bits = 3.5f32.to_bits() as u64;
    let f32_idx = table.cold.intern_const64(Const64Kind::Float, f32_bits);
    assert_eq!(table.cold.const64_bits(Const64Kind::Float, f32_idx), Some(f32_bits));

    let e_f64 = table.pod.push_expr(
        ExprView::FloatLit {
            is_f64: true,
            pool_idx: pos_zero_idx,
        },
        Span::new(0, 3),
    );
    let e_neg = table.pod.push_expr(ExprView::UnaryNeg(e_f64), Span::new(0, 4));
    let e_f32 = table.pod.push_expr(
        ExprView::FloatLit {
            is_f64: false,
            pool_idx: f32_idx,
        },
        Span::new(5, 8),
    );

    assert_eq!(
        table.pod.expr_node(e_f64).map(|(v, _)| v),
        Some(ExprView::FloatLit {
            is_f64: true,
            pool_idx: pos_zero_idx,
        })
    );
    assert_eq!(
        table.pod.expr_node(e_neg).map(|(v, _)| v),
        Some(ExprView::UnaryNeg(e_f64))
    );
    assert_eq!(
        table.pod.expr_node(e_f32).map(|(v, _)| v),
        Some(ExprView::FloatLit {
            is_f64: false,
            pool_idx: f32_idx,
        })
    );

    let fn_name = table.symbols.intern("fneg");
    let (fs1, fl1) = table.pod.push_stmts(&[(StmtView::Return(e_f64), Span::new(0, 3))]);
    table.functions.push(FunctionDef {
        name: fn_name,
        name_span: Span::new(0, 4),
        params: vec![],
        return_ty: TypeId::F64,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs1,
        stmt_len: fl1,
        span: Span::new(0, 4),
    });
    let sig_pos = table.signature("m", Some(&table.functions[0]));

    let (fs2, fl2) = table.pod.push_stmts(&[(StmtView::Return(e_neg), Span::new(0, 4))]);
    table.functions[0].stmt_start = fs2;
    table.functions[0].stmt_len = fl2;
    let sig_neg = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig_pos.semantic_hash, sig_neg.semantic_hash);
}

#[test]
fn test_wave_a2_pod_expr_stmt_and_cold_meta_contracts() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(std::mem::size_of::<FunctionSignature>(), 64);

    let mut table = AstTable::default();
    let u_sym = table.symbols.intern("Bits");
    let f_sym = table.symbols.intern("raw");
    let v_expr = table.pod.push_expr(ExprView::IntLit(7), Span::new(0, 1));
    let ptr_expr = table.pod.push_expr(
        ExprView::RawAddrOf {
            is_mut: true,
            target: v_expr,
        },
        Span::new(2, 8),
    );
    let blk_expr = table.pod.push_expr(ExprView::UnsafeBlock(v_expr), Span::new(9, 15));
    let sz_expr = table.pod.push_expr(ExprView::SizeOf(TypeId::U64), Span::new(16, 20));
    let al_expr = table.pod.push_expr(ExprView::AlignOf(TypeId::U64), Span::new(21, 25));
    let uinit_expr = table.pod.push_expr(
        ExprView::UnionInit {
            union_name: u_sym,
            field: f_sym,
            value: v_expr,
        },
        Span::new(26, 35),
    );

    assert_eq!(
        table.pod.expr_node(ptr_expr).map(|(v, _)| v),
        Some(ExprView::RawAddrOf {
            is_mut: true,
            target: v_expr
        })
    );
    assert_eq!(
        table.pod.expr_node(blk_expr).map(|(v, _)| v),
        Some(ExprView::UnsafeBlock(v_expr))
    );
    assert_eq!(
        table.pod.expr_node(sz_expr).map(|(v, _)| v),
        Some(ExprView::SizeOf(TypeId::U64))
    );
    assert_eq!(
        table.pod.expr_node(al_expr).map(|(v, _)| v),
        Some(ExprView::AlignOf(TypeId::U64))
    );
    assert_eq!(
        table.pod.expr_node(uinit_expr).map(|(v, _)| v),
        Some(ExprView::UnionInit {
            union_name: u_sym,
            field: f_sym,
            value: v_expr,
        })
    );

    let (st_idx, st_len) = table.pod.push_stmts(&[(
        StmtView::RawDerefAssign {
            ptr_expr,
            value: v_expr,
        },
        Span::new(36, 42),
    )]);
    assert_eq!(
        table.pod.stmt_node(StmtId(st_idx)).map(|(s, _)| s),
        Some(StmtView::RawDerefAssign {
            ptr_expr,
            value: v_expr,
        })
    );

    let snapshot = table.pod.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&snapshot).is_ok());
    assert_eq!(
        read_mapped_stmt(&snapshot, StmtId(st_idx)),
        Some(StmtView::RawDerefAssign {
            ptr_expr,
            value: v_expr,
        })
    );

    let fn_sym = table.symbols.intern("unsafe_fn");
    table.functions.push(FunctionDef {
        name: fn_sym,
        name_span: Span::new(0, 9),
        params: vec![],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: st_idx,
        stmt_len: st_len,
        span: Span::new(0, 45),
    });
    let sig_safe = table.signature("m", Some(&table.functions[0]));
    let iface_safe = table.interface_hash();
    assert!(!sig_safe.is_unsafe_fn());

    table.cold.set_fn_attr(0, FnColdAttr::Unsafe(true));
    let sig_unsafe = table.signature("m", Some(&table.functions[0]));
    let iface_unsafe = table.interface_hash();
    assert!(sig_unsafe.is_unsafe_fn());
    assert_eq!(sig_unsafe.fn_flags() & FunctionSignature::FN_FLAG_UNSAFE, FunctionSignature::FN_FLAG_UNSAFE);
    assert_ne!(sig_safe.semantic_hash, sig_unsafe.semantic_hash);
    assert_ne!(iface_safe, iface_unsafe);

    let st_sym = table.symbols.intern("BoxPair");
    table.structs.push(StructDef {
        name: st_sym,
        name_span: Span::new(0, 7),
        fields: vec![],
        size_bytes: 0,
        align_bytes: 1,
        total_slots: 0,
        is_copy: true,
        span: Span::new(0, 12),
    });
    let iface_with_struct = table.interface_hash();
    table.cold.set_repr(
        ColdReprTarget::Struct(0),
        crate::core::layout::ReprSpec::of(crate::core::layout::ReprKind::C),
    );
    assert_ne!(iface_with_struct, table.interface_hash());
    let u_ty = TypeId::union_type(table.cold.push_union(UnionDef {
        name: u_sym,
        name_span: Span::new(0, 4),
        fields: vec![],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        repr: crate::core::layout::ReprSpec::of(crate::core::layout::ReprKind::C),
        span: Span::new(0, 10),
    }) as u32);
    assert_eq!(table.format_type(u_ty), "Bits");
    assert_eq!(table.format_type(TypeId::raw_ptr_of(u_ty, true)), "*mut Bits");
    assert_eq!(table.format_type(TypeId::raw_ptr_of(u_ty, false)), "*const Bits");
}

#[test]
fn test_a3_inline_asm_pod_16b_roundtrip_and_semantic_hash() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);

    let mut table = AstTable::default();
    let x_sym = table.symbols.intern("x");
    let out_sym = table.symbols.intern("y");
    let x_expr = table.pod.push_expr(ExprView::Var(x_sym), Span::new(0, 1));
    let asm_idx = table.cold.push_inline_asm(crate::core::cold_meta::InlineAsmSpec {
        template: "add {0}, 1".to_string(),
        operands: vec![crate::core::cold_meta::AsmOperand {
            dir: crate::core::cold_meta::AsmDir::InOut,
            fixed_reg: None,
            expr: x_expr,
            out_target: Some(out_sym),
        }],
        options: crate::core::cold_meta::AsmOptions {
            nomem: true,
            nostack: true,
            preserves_flags: false,
            readonly: false,
            pure: false,
        },
    });
    let asm_expr = table
        .pod
        .push_expr(ExprView::InlineAsm(asm_idx), Span::new(2, 20));
    assert_eq!(
        table.pod.expr_node(asm_expr).map(|(v, _)| v),
        Some(ExprView::InlineAsm(asm_idx))
    );

    let (st_idx, st_len) = table
        .pod
        .push_stmts(&[(StmtView::Expr(asm_expr), Span::new(2, 20))]);
    let fn_sym = table.symbols.intern("asm_fn");
    table.functions.push(FunctionDef {
        name: fn_sym,
        name_span: Span::new(0, 6),
        params: vec![],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: st_idx,
        stmt_len: st_len,
        span: Span::new(0, 22),
    });
    let sig1 = table.signature("m", Some(&table.functions[0]));
    table.cold.inline_asms[asm_idx as usize].options.pure = true;
    let sig2 = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig1.semantic_hash, sig2.semantic_hash);
}

#[test]
fn test_a5_transmute_pod_and_function_signature_flags() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<FunctionSignature>(), 64);

    let view = ExprView::Transmute {
        expr: ExprId(11),
        target_ty: TypeId::U64,
    };
    let pod = PodExpr::encode(view);
    assert_eq!(pod.tag, 29);
    assert_eq!(pod.sub, 0);
    assert_eq!(pod.aux, 0);
    assert_eq!(pod.a, 11);
    assert_eq!(pod.b, TypeId::U64.0);
    assert_eq!(pod.c, 0);
    assert_eq!(pod.decode(), view);

    let mut table = AstTable::default();
    let fn_sym = table.symbols.intern("fast_panic_helper");
    let x_sym = table.symbols.intern("x");
    let x_expr = table.pod.push_expr(ExprView::Var(x_sym), Span::new(0, 1));
    let t_expr = table.pod.push_expr(
        ExprView::Transmute {
            expr: x_expr,
            target_ty: TypeId::U32,
        },
        Span::new(0, 10),
    );
    let (st_start, st_len) = table
        .pod
        .push_stmts(&[(StmtView::Return(t_expr), Span::new(0, 11))]);

    let snapshot = table.pod.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&snapshot).is_ok());
    assert_eq!(
        read_mapped_expr(&snapshot, t_expr),
        Some((
            ExprView::Transmute {
                expr: x_expr,
                target_ty: TypeId::U32,
            },
            Span::new(0, 10)
        ))
    );

    table.functions.push(FunctionDef {
        name: fn_sym,
        name_span: Span::new(0, 17),
        params: vec![(x_sym, TypeId::F32)],
        return_ty: TypeId::U32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: st_start,
        stmt_len: st_len,
        span: Span::new(0, 20),
    });

    let ih_before = table.interface_hash();
    let sig_base = table.signature("m", Some(&table.functions[0]));
    assert!(!sig_base.is_inline_always());
    assert!(!sig_base.is_inline_never());
    assert!(!sig_base.is_cold_fn());
    assert!(!sig_base.is_lang_or_intrinsic());

    table.cold.apply_crate_attr(CrateAttrOp::NoStd(true));
    table.cold.apply_crate_attr(CrateAttrOp::NoMain(true));
    table.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Panic, fn_sym));
    table.cold.set_fn_attr(0, FnColdAttr::Inline(InlineHint::Always));
    table.cold.set_fn_attr(0, FnColdAttr::Cold(true));
    table.cold.set_fn_attr(0, FnColdAttr::Intrinsic(true));

    let ih_after = table.interface_hash();
    assert_ne!(ih_before, ih_after);

    let sig_flagged = table.signature("m", Some(&table.functions[0]));
    assert_ne!(sig_base.semantic_hash, sig_flagged.semantic_hash);
    assert!(sig_flagged.is_inline_always());
    assert!(!sig_flagged.is_inline_never());
    assert!(sig_flagged.is_cold_fn());
    assert!(sig_flagged.is_lang_or_intrinsic());
    assert_eq!(
        sig_flagged.fn_flags(),
        FunctionSignature::FN_FLAG_INLINE_ALWAYS
            | FunctionSignature::FN_FLAG_COLD
            | FunctionSignature::FN_FLAG_LANG_OR_INTRINSIC
    );

    table.cold.set_fn_attr(0, FnColdAttr::Inline(InlineHint::Never));
    let sig_never = table.signature("m", Some(&table.functions[0]));
    assert!(!sig_never.is_inline_always());
    assert!(sig_never.is_inline_never());
    assert!(!sig_never.has_trait_bounds());

    let mut sig_mut = sig_never;
    sig_mut.set_has_trait_bounds(true);
    assert!(sig_mut.has_trait_bounds());
    sig_mut.set_has_trait_bounds(false);
    assert!(!sig_mut.has_trait_bounds());
    assert!(sig_mut.with_trait_bounds(true).has_trait_bounds());

    let t_sym = table.symbols.intern("T");
    let clone_sym = table.symbols.intern("Clone");
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 0,
        generic_params: vec![GenericParamSpec {
            name: t_sym,
            kind: GenericParamKind::Type,
            is_maybe_unsized: false,
            bounds: vec![TraitBoundSpec {
                trait_name: clone_sym,
                type_args: vec![],
                assoc_bindings: vec![],
                higher_ranked_lifetimes: vec![],
                is_negative: false,
                is_maybe: false,
                span: Span::new(0, 5),
            }],
            default_ty: None,
            span: Span::new(0, 5),
        }],
        where_clauses: vec![],
        span: Span::new(0, 10),
    }));
    let sig_bounded = table.signature("m", Some(&table.functions[0]));
    assert!(sig_bounded.has_trait_bounds());
    assert_ne!(sig_bounded.semantic_hash, sig_never.semantic_hash);
    assert_ne!(table.interface_hash(), ih_after);
}

#[test]
fn test_b2_closure_tuple_fn_ptr_call_pod_roundtrip() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);

    let clo = ExprView::Closure {
        closure_idx: 5,
        env_init: ExprId(12),
        is_move: true,
    };
    let clo_pod = PodExpr::encode(clo);
    assert_eq!(clo_pod.tag, 33);
    assert_eq!(clo_pod.sub, 1);
    assert_eq!(clo_pod.aux, 0);
    assert_eq!(clo_pod.a, 5);
    assert_eq!(clo_pod.b, 12);
    assert_eq!(clo_pod.c, 0);
    assert_eq!(clo_pod.decode(), clo);

    let tup = ExprView::TupleLit {
        list_start: 100,
        list_len: 3,
    };
    let tup_pod = PodExpr::encode(tup);
    assert_eq!(tup_pod.tag, 38);
    assert_eq!(tup_pod.sub, 0);
    assert_eq!(tup_pod.aux, 3);
    assert_eq!(tup_pod.a, 100);
    assert_eq!(tup_pod.b, 0);
    assert_eq!(tup_pod.c, 0);
    assert_eq!(tup_pod.decode(), tup);

    let fpc = ExprView::FnPtrCall {
        fn_expr: ExprId(7),
        list_start: 200,
        arg_count: 2,
    };
    let fpc_pod = PodExpr::encode(fpc);
    assert_eq!(fpc_pod.tag, 39);
    assert_eq!(fpc_pod.sub, 0);
    assert_eq!(fpc_pod.aux, 2);
    assert_eq!(fpc_pod.a, 7);
    assert_eq!(fpc_pod.b, 200);
    assert_eq!(fpc_pod.c, 0);
    assert_eq!(fpc_pod.decode(), fpc);

    let mut pool = PodPool::default();
    let e0 = pool.push_expr(ExprView::IntLit(1), Span::new(0, 1));
    let e1 = pool.push_expr(ExprView::BoolLit(true), Span::new(3, 7));
    let (ls, ll) = pool.push_expr_list(&[e0, e1]);
    let tup_id = pool.push_expr(ExprView::TupleLit { list_start: ls, list_len: ll }, Span::new(0, 8));
    let clo_id = pool.push_expr(ExprView::Closure { closure_idx: 0, env_init: tup_id, is_move: false }, Span::new(9, 20));
    let fpc_id = pool.push_expr(ExprView::FnPtrCall { fn_expr: clo_id, list_start: ls, arg_count: ll }, Span::new(21, 30));
    let dc_id = pool.push_expr(ExprView::DynCoerce { expr: e0, vtable_spec_idx: 2, is_mut: true }, Span::new(31, 40));
    let dcall_id = pool.push_expr(ExprView::DynCall { dyn_call_idx: 3, receiver: dc_id, list_start: ls, arg_count: ll }, Span::new(41, 50));
    let snap = pool.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&snap).is_ok());
    assert_eq!(read_mapped_expr(&snap, tup_id).map(|(v, _)| v), Some(ExprView::TupleLit { list_start: ls, list_len: ll }));
    assert_eq!(read_mapped_expr(&snap, clo_id).map(|(v, _)| v), Some(ExprView::Closure { closure_idx: 0, env_init: tup_id, is_move: false }));
    assert_eq!(read_mapped_expr(&snap, fpc_id).map(|(v, _)| v), Some(ExprView::FnPtrCall { fn_expr: clo_id, list_start: ls, arg_count: ll }));
    assert_eq!(read_mapped_expr(&snap, dc_id).map(|(v, _)| v), Some(ExprView::DynCoerce { expr: e0, vtable_spec_idx: 2, is_mut: true }));
    assert_eq!(read_mapped_expr(&snap, dcall_id).map(|(v, _)| v), Some(ExprView::DynCall { dyn_call_idx: 3, receiver: dc_id, list_start: ls, arg_count: ll }));

    let dc_pod = PodExpr::encode(ExprView::DynCoerce { expr: ExprId(5), vtable_spec_idx: 9, is_mut: true });
    assert_eq!((dc_pod.tag, dc_pod.sub, dc_pod.a, dc_pod.b), (34, 1, 5, 9));
    let dcall_pod = PodExpr::encode(ExprView::DynCall { dyn_call_idx: 4, receiver: ExprId(6), list_start: 12, arg_count: 2 });
    assert_eq!((dcall_pod.tag, dcall_pod.aux, dcall_pod.a, dcall_pod.b, dcall_pod.c), (35, 2, 4, 6, 12));
    let mut sig = FunctionSignature { name_hash: 0, semantic_hash: 0, return_ty: 1, param_types: [0; 4], expr_count: 0, stmt_count: 0, span_start: 0, span_end: 0, extra_param_digest: 0, self_read_mask: 0, self_write_mask: 0, param_count: 0, is_generic: 0, _reserved: 0 };
    assert!(!sig.is_vtable_thunk());
    sig.set_vtable_thunk(true);
    assert!(sig.is_vtable_thunk());
    assert!(!sig.with_vtable_thunk(false).is_vtable_thunk());
    assert!(!sig.is_async());
    sig.set_async(true);
    assert!(sig.is_async());
    assert!(!sig.with_async(false).is_async());

    let ab = ExprView::AsyncBlock { machine_idx: 4, env_init: e0, is_move: true };
    let aw = ExprView::Await { future_expr: e1, suspend_id: 7 };
    let ab_pod = PodExpr::encode(ab);
    let aw_pod = PodExpr::encode(aw);
    assert_eq!((ab_pod.tag, ab_pod.sub, ab_pod.a, ab_pod.b, ab_pod.decode()), (36, 1, 4, e0.0, ab));
    assert_eq!((aw_pod.tag, aw_pod.aux, aw_pod.a, aw_pod.decode()), (37, 7, e1.0, aw));
    let ab_id = pool.push_expr(ab, Span::new(51, 60));
    let aw_id = pool.push_expr(aw, Span::new(61, 70));
    let snap2 = pool.encode_ruxast_snapshot();
    assert!(validate_ruxast_bytes(&snap2).is_ok());
    assert_eq!(read_mapped_expr(&snap2, ab_id).map(|(v, _)| v), Some(ab));
    assert_eq!(read_mapped_expr(&snap2, aw_id).map(|(v, _)| v), Some(aw));
}
