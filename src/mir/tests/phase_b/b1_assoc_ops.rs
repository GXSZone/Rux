use crate::core::cold_meta::{CrateAttrOp};
use crate::core::cold_meta::{
    AssocProjMeta, ImplTraitBoundsMeta, LangItem, TraitBoundSpec,
};
use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef, TraitImplDef,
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

fn register_simple_pair_struct(t: &mut AstTable, name: &str, f0: &str, f1: &str) -> (usize, TypeId) {
    let s_sym = t.symbols.intern(name);
    let f0_sym = t.symbols.intern(f0);
    let f1_sym = t.symbols.intern(f1);
    let idx = t.structs.len();
    t.structs.push(StructDef {
        name: s_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f0_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f1_sym,
                ty: TypeId::I32,
                offset_bytes: 4,
                slot_index: 1,
                span: sp(),
            },
        ],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    (idx, TypeId::struct_type(idx as u32))
}

#[test]
fn test_b1_assoc_proj_scalar_transitive_self_and_wrapped_o0_o2_parity() {
    let mut t = AstTable::default();
    let tr_sym = t.symbols.intern("ScalarMap");
    let assoc_item = t.symbols.intern("Item");
    let assoc_def = t.symbols.intern("Def");

    // proj_direct: resolved_ty = Some(i64)
    let proj_direct = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::I32,
        trait_name: Some(tr_sym),
        trait_args: vec![],
        assoc_name: assoc_item,
        gat_args: vec![],
        resolved_ty: Some(TypeId::I64),
        span: sp(),
    });
    // proj_transitive: resolved_ty = Some(proj_direct)
    let proj_transitive = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::U32,
        trait_name: Some(tr_sym),
        trait_args: vec![],
        assoc_name: assoc_item,
        gat_args: vec![],
        resolved_ty: Some(proj_direct),
        span: sp(),
    });
    // proj_self: self_ty = U64, resolved_ty = Some(Self)
    let proj_self = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::U64,
        trait_name: None,
        trait_args: vec![],
        assoc_name: assoc_item,
        gat_args: vec![],
        resolved_ty: Some(TypeId::SELF_TYPE),
        span: sp(),
    });
    // proj_wrapped_ret: resolved_ty = Some(i64)
    let proj_wrapped_ret = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::I32,
        trait_name: Some(tr_sym),
        trait_args: vec![],
        assoc_name: assoc_def,
        gat_args: vec![],
        resolved_ty: Some(TypeId::I64),
        span: sp(),
    });

    // fn widen_and_add(x: proj_transitive, y: proj_self) -> proj_wrapped_ret
    let p_x = t.symbols.intern("x");
    let p_y = t.symbols.intern("y");
    let vx = t.pod.push_expr(ExprView::Var(p_x), sp());
    let vy = t.pod.push_expr(ExprView::Var(p_y), sp());
    let vy_i64 = t.pod.push_expr(
        ExprView::Cast {
            expr: vy,
            ty: proj_direct,
        },
        sp(),
    );
    let sum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: vx,
            rhs: vy_i64,
        },
        sp(),
    );
    let (fs, fl) = t.pod.push_stmts(&[(StmtView::Return(sum), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("widen_and_add"),
        name_span: sp(),
        params: vec![(p_x, proj_transitive), (p_y, proj_self)],
        return_ty: proj_wrapped_ret,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp(),
    });

    // fn main() -> i32
    let lit1 = t.pod.push_expr(ExprView::IntLit(30), sp());
    let c1 = t.pod.push_expr(
        ExprView::Cast {
            expr: lit1,
            ty: proj_transitive,
        },
        sp(),
    );
    let lit2 = t.pod.push_expr(ExprView::IntLit(12), sp());
    let c2 = t.pod.push_expr(
        ExprView::Cast {
            expr: lit2,
            ty: proj_self,
        },
        sp(),
    );
    let sz = t.pod.push_expr(ExprView::SizeOf(proj_wrapped_ret), sp());
    let res_sym = t.symbols.intern("res");
    let call_e = call(&mut t, "widen_and_add", &[c1, c2]);
    let res_var = t.pod.push_expr(ExprView::Var(res_sym), sp());
    let res_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: res_var,
            ty: TypeId::I32,
        },
        sp(),
    );
    let total = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: res_i32,
            rhs: sz,
        },
        sp(),
    );
    let (ms, ml) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: res_sym,
                mutable: false,
                ty: proj_wrapped_ret,
                init: call_e,
            },
            sp(),
        ),
        (StmtView::Return(total), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: vec![],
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
        assert_eq!(ret, 50, "expected 30 + 12 + sizeof(i64)=8 == 50 at {opt:?}");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }
}

#[test]
fn test_b1_assoc_proj_and_impl_trait_aggregate_sret_vec_and_drop_zero_leak() {
    let mut t = AstTable::default();
    let (_, pair_ty) = register_simple_pair_struct(&mut t, "Pair", "a", "b");
    let tr_sym = t.symbols.intern("Producer");
    let item_sym = t.symbols.intern("Item");

    let proj_pair = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: pair_ty,
        trait_name: Some(tr_sym),
        trait_args: vec![],
        assoc_name: item_sym,
        gat_args: vec![],
        resolved_ty: Some(pair_ty),
        span: sp(),
    });
    let proj_str = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::STRING,
        trait_name: Some(tr_sym),
        trait_args: vec![],
        assoc_name: item_sym,
        gat_args: vec![],
        resolved_ty: Some(TypeId::STRING),
        span: sp(),
    });
    let impl_pair = t.cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
        bounds: vec![TraitBoundSpec {
            trait_name: tr_sym,
            type_args: vec![],
            assoc_bindings: vec![],
            higher_ranked_lifetimes: vec![],
            is_negative: false,
            is_maybe: false,
            span: sp(),
        }],
        lifetime_bounds: vec![],
        resolved_ty: Some(pair_ty),
        is_return_position: true,
        span: sp(),
    });

    // fn make_pair(x: i32, y: i32) -> impl Producer (resolved to Pair)
    let px = t.symbols.intern("x");
    let py = t.symbols.intern("y");
    let vx = t.pod.push_expr(ExprView::Var(px), sp());
    let vy = t.pod.push_expr(ExprView::Var(py), sp());
    let (ls, ll) = t.pod.push_expr_list(&[vx, vy]);
    let sinit = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Pair"),
            list_start: ls,
            list_len: ll,
        },
        sp(),
    );
    let (fs, fl) = t.pod.push_stmts(&[(StmtView::Return(sinit), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("make_pair"),
        name_span: sp(),
        params: vec![(px, TypeId::I32), (py, TypeId::I32)],
        return_ty: impl_pair,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp(),
    });

    // fn sum_pair(p: proj_pair) -> i32
    let pp = t.symbols.intern("p");
    let vp = t.pod.push_expr(ExprView::Var(pp), sp());
    let fa = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vp,
            field: t.symbols.intern("a"),
        },
        sp(),
    );
    let fb = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vp,
            field: t.symbols.intern("b"),
        },
        sp(),
    );
    let psum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: fa,
            rhs: fb,
        },
        sp(),
    );
    let (ss, sl) = t.pod.push_stmts(&[(StmtView::Return(psum), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("sum_pair"),
        name_span: sp(),
        params: vec![(pp, proj_pair)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });

    // fn main(): exercise impl_pair, Vec<proj_pair>, and proj_str (String drop cleanup)
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c15 = t.pod.push_expr(ExprView::IntLit(15), sp());
    let mk = call(&mut t, "make_pair", &[c10, c15]);
    let p_sym = t.symbols.intern("pair_val");
    let p_var = t.pod.push_expr(ExprView::Var(p_sym), sp());

    let vec_proj_ty = TypeId::vec_of(proj_pair);
    let v_sym = t.symbols.intern("vec_p");
    let v_init = call(&mut t, "Vec::new", &[]);
    let v_var = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let push_e = call(&mut t, "Vec::push", &[v_var, p_var]);
    let idx0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let elem0 = t.pod.push_expr(
        ExprView::ArrayIndex {
            base: v_sym,
            index: idx0,
        },
        sp(),
    );
    let call_sum = call(&mut t, "sum_pair", &[elem0]);

    let s_sym = t.symbols.intern("dyn_s");
    let lit_s = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("hello")), sp());
    let s_init = call(&mut t, "String::from", &[lit_s]);
    let s_var = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_len = call(&mut t, "String::len", &[s_var]);
    let final_sum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: call_sum,
            rhs: s_len,
        },
        sp(),
    );

    let (ms, ml) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: p_sym,
                mutable: false,
                ty: impl_pair,
                init: mk,
            },
            sp(),
        ),
        (
            StmtView::Let {
                name: v_sym,
                mutable: true,
                ty: vec_proj_ty,
                init: v_init,
            },
            sp(),
        ),
        (StmtView::Expr(push_e), sp()),
        (
            StmtView::Let {
                name: s_sym,
                mutable: false,
                ty: proj_str,
                init: s_init,
            },
            sp(),
        ),
        (StmtView::Return(final_sum), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: vec![],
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
        assert_eq!(ret, 30, "expected (10 + 15) + len(\"hello\")=5 == 30 at {opt:?}");
        assert_eq!(audit.live_allocs, 0, "leak detected at {opt:?}: {audit:?}");
        assert_eq!(audit.live_bytes, 0, "byte leak detected at {opt:?}: {audit:?}");
    }
}

#[test]
fn test_b1_synthesized_default_method_and_lang_operator_trait_calls() {
    let mut t = AstTable::default();
    let (alpha_idx, alpha_ty) = register_simple_pair_struct(&mut t, "Alpha", "x", "y");
    let (vec2_idx, vec2_ty) = register_simple_pair_struct(&mut t, "Vec2", "x", "y");

    let add_tr = t.symbols.intern("Add");
    let eq_tr = t.symbols.intern("PartialEq");
    let ord_tr = t.symbols.intern("PartialOrd");
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Add, add_tr));
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Eq, eq_tr));
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::PartialOrd, ord_tr));

    let out_sym = t.symbols.intern("Output");
    let proj_vec2_out = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: vec2_ty,
        trait_name: Some(add_tr),
        trait_args: vec![vec2_ty],
        assoc_name: out_sym,
        gat_args: vec![],
        resolved_ty: Some(vec2_ty),
        span: sp(),
    });

    // Alpha::base(&self) -> i32 (returns 100)
    let self_sym = t.symbols.intern("self");
    let c100 = t.pod.push_expr(ExprView::IntLit(100), sp());
    let (as1, al1) = t.pod.push_stmts(&[(StmtView::Return(c100), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("Alpha::base"),
        name_span: sp(),
        params: vec![(self_sym, alpha_ty)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: Some(alpha_idx),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: as1,
        stmt_len: al1,
        span: sp(),
    });

    // Vec2::base(&self) -> i32 (returns self.x + self.y)
    let vself = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let fx = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vself,
            field: t.symbols.intern("x"),
        },
        sp(),
    );
    let fy = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vself,
            field: t.symbols.intern("y"),
        },
        sp(),
    );
    let vbase = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: fx,
            rhs: fy,
        },
        sp(),
    );
    let (vs1, vl1) = t.pod.push_stmts(&[(StmtView::Return(vbase), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("Vec2::base"),
        name_span: sp(),
        params: vec![(self_sym, vec2_ty)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: Some(vec2_idx),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: vs1,
        stmt_len: vl1,
        span: sp(),
    });

    // Synthesized default method Vec2::doubled(&self) -> i32 calling Self::base(self)
    let call_self_base = call(&mut t, "Self::base", &[vself]);
    let c2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let doubled_e = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Mul,
            lhs: call_self_base,
            rhs: c2,
        },
        sp(),
    );
    let (vs2, vl2) = t.pod.push_stmts(&[(StmtView::Return(doubled_e), sp())]);
    let vec2_doubled_sym = t.symbols.intern("Vec2::doubled");
    t.functions.push(FunctionDef {
        name: vec2_doubled_sym,
        name_span: sp(),
        params: vec![(self_sym, vec2_ty)],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: Some(vec2_idx),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: vs2,
        stmt_len: vl2,
        span: sp(),
    });

    // #[lang = "add"] Vec2::add(self, rhs: Vec2) -> Self::Output (proj_vec2_out)
    let rhs_sym = t.symbols.intern("rhs");
    let vrhs = t.pod.push_expr(ExprView::Var(rhs_sym), sp());
    let rx = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vrhs,
            field: t.symbols.intern("x"),
        },
        sp(),
    );
    let ry = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vrhs,
            field: t.symbols.intern("y"),
        },
        sp(),
    );
    let nx = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: fx,
            rhs: rx,
        },
        sp(),
    );
    let ny = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: fy,
            rhs: ry,
        },
        sp(),
    );
    let (als, all) = t.pod.push_expr_list(&[nx, ny]);
    let vec2_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Vec2"),
            list_start: als,
            list_len: all,
        },
        sp(),
    );
    let (as_add, al_add) = t.pod.push_stmts(&[(StmtView::Return(vec2_init), sp())]);
    let vec2_add_sym = t.symbols.intern("Vec2::add");
    t.functions.push(FunctionDef {
        name: vec2_add_sym,
        name_span: sp(),
        params: vec![(self_sym, vec2_ty), (rhs_sym, vec2_ty)],
        return_ty: proj_vec2_out,
        is_generic: false,
        receiver_struct: Some(vec2_idx),
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: as_add,
        stmt_len: al_add,
        span: sp(),
    });

    // #[lang = "eq"] Vec2::eq(&self, other: &Vec2) -> bool
    let other_sym = t.symbols.intern("other");
    let vother = t.pod.push_expr(ExprView::Var(other_sym), sp());
    let ox = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vother,
            field: t.symbols.intern("x"),
        },
        sp(),
    );
    let oy = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vother,
            field: t.symbols.intern("y"),
        },
        sp(),
    );
    let eq_x = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: fx,
            rhs: ox,
        },
        sp(),
    );
    let eq_y = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: fy,
            rhs: oy,
        },
        sp(),
    );
    let eq_both = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::BitAnd,
            lhs: eq_x,
            rhs: eq_y,
        },
        sp(),
    );
    let (as_eq, al_eq) = t.pod.push_stmts(&[(StmtView::Return(eq_both), sp())]);
    let vec2_eq_sym = t.symbols.intern("Vec2::eq");
    t.functions.push(FunctionDef {
        name: vec2_eq_sym,
        name_span: sp(),
        params: vec![(self_sym, vec2_ty), (other_sym, vec2_ty)],
        return_ty: TypeId::BOOL,
        is_generic: false,
        receiver_struct: Some(vec2_idx),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: as_eq,
        stmt_len: al_eq,
        span: sp(),
    });
    t.set_fn_param_borrows(
        t.functions.len() - 1,
        vec![Some(BorrowKind::Shared), Some(BorrowKind::Shared)],
    );

    t.trait_impls.push(TraitImplDef {
        trait_name: add_tr,
        struct_name: t.symbols.intern("Vec2"),
        implemented_methods: vec![vec2_add_sym],
        span: sp(),
    });
    t.trait_impls.push(TraitImplDef {
        trait_name: eq_tr,
        struct_name: t.symbols.intern("Vec2"),
        implemented_methods: vec![vec2_eq_sym],
        span: sp(),
    });

    // fn main(): let a = Vec2(2, 3); let b = Vec2(4, 5); let c = Vec2::add(a, b);
    // check Vec2::eq(&c, &Vec2(6, 8)) == true and Vec2::doubled(&c) == 28 (not Alpha's 200!)
    let lit2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let lit3 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let (l1, n1) = t.pod.push_expr_list(&[lit2, lit3]);
    let init_a = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Vec2"),
            list_start: l1,
            list_len: n1,
        },
        sp(),
    );
    let lit4 = t.pod.push_expr(ExprView::IntLit(4), sp());
    let lit5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let (l2, n2) = t.pod.push_expr_list(&[lit4, lit5]);
    let init_b = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Vec2"),
            list_start: l2,
            list_len: n2,
        },
        sp(),
    );
    let lit6 = t.pod.push_expr(ExprView::IntLit(6), sp());
    let lit8 = t.pod.push_expr(ExprView::IntLit(8), sp());
    let (l3, n3) = t.pod.push_expr_list(&[lit6, lit8]);
    let init_exp = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Vec2"),
            list_start: l3,
            list_len: n3,
        },
        sp(),
    );

    let sym_a = t.symbols.intern("a");
    let sym_b = t.symbols.intern("b");
    let sym_c = t.symbols.intern("c");
    let sym_exp = t.symbols.intern("exp");
    let va = t.pod.push_expr(ExprView::Var(sym_a), sp());
    let vb = t.pod.push_expr(ExprView::Var(sym_b), sp());
    let vc = t.pod.push_expr(ExprView::Var(sym_c), sp());
    let ba = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: sym_c,
        },
        sp(),
    );
    let bexp = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: sym_exp,
        },
        sp(),
    );
    let add_call = call(&mut t, "Vec2::add", &[va, vb]);
    let eq_call = call(&mut t, "Vec2::eq", &[ba, bexp]);
    let doubled_call = call(&mut t, "<Vec2 as Metric>::doubled", &[vc]);
    let eq_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: eq_call,
            ty: TypeId::I32,
        },
        sp(),
    );
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let eq_scaled = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Mul,
            lhs: eq_i32,
            rhs: c10,
        },
        sp(),
    );
    let out = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: doubled_call,
            rhs: eq_scaled,
        },
        sp(),
    );

    let (ms, ml) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: sym_a,
                mutable: false,
                ty: vec2_ty,
                init: init_a,
            },
            sp(),
        ),
        (
            StmtView::Let {
                name: sym_b,
                mutable: false,
                ty: vec2_ty,
                init: init_b,
            },
            sp(),
        ),
        (
            StmtView::Let {
                name: sym_c,
                mutable: false,
                ty: proj_vec2_out,
                init: add_call,
            },
            sp(),
        ),
        (
            StmtView::Let {
                name: sym_exp,
                mutable: false,
                ty: vec2_ty,
                init: init_exp,
            },
            sp(),
        ),
        (StmtView::Return(out), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: vec![],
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
        assert_eq!(ret, 38, "expected (6+8)*2 + 1*10 == 38 at {opt:?}");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }
}

#[test]
fn test_b1_noninline_sret_assoc_proj_and_partial_ord_lang_call_o0_o2_parity() {
    let mut t = AstTable::default();
    let (vec2_idx, vec2_ty) = register_simple_pair_struct(&mut t, "Vec2", "x", "y");
    let ord_tr = t.symbols.intern("PartialOrd");
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::PartialOrd, ord_tr));

    let out_sym = t.symbols.intern("Item");
    let proj_vec2 = t.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: vec2_ty,
        trait_name: Some(ord_tr),
        trait_args: vec![],
        assoc_name: out_sym,
        gat_args: vec![],
        resolved_ty: Some(vec2_ty),
        span: sp(),
    });
    let impl_vec2 = t.cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
        bounds: vec![],
        lifetime_bounds: vec![],
        resolved_ty: Some(vec2_ty),
        is_return_position: true,
        span: sp(),
    });

    // Recursive countdown returning proj_vec2 (triggers noninline SRET path at depth >= 8)
    let n_sym = t.symbols.intern("n");
    let vn = t.pod.push_expr(ExprView::Var(n_sym), sp());
    let c0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let c1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let cond = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Le,
            lhs: vn,
            rhs: c0,
        },
        sp(),
    );
    let (bls, bll) = t.pod.push_expr_list(&[c1, c7]);
    let base_vec = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Vec2"),
            list_start: bls,
            list_len: bll,
        },
        sp(),
    );
    let n_minus_1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Sub,
            lhs: vn,
            rhs: c1,
        },
        sp(),
    );
    let rec_call = call(&mut t, "build_rec", &[n_minus_1]);
    let (ts, tl) = t.pod.push_stmts(&[(StmtView::Return(base_vec), sp())]);
    let (fs, fl) = t.pod.push_stmts(&[
        (
            StmtView::IfStmt {
                cond,
                then_start: ts,
                then_len: tl as u16,
                else_len: 0,
            },
            sp(),
        ),
        (StmtView::Return(rec_call), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("build_rec"),
        name_span: sp(),
        params: vec![(n_sym, TypeId::I32)],
        return_ty: proj_vec2,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: fs,
        stmt_len: fl,
        span: sp(),
    });

    // #[lang = "partial_ord"] Vec2::lt(&self, other: &Vec2) -> bool
    let self_sym = t.symbols.intern("self");
    let other_sym = t.symbols.intern("other");
    let vself = t.pod.push_expr(ExprView::Var(self_sym), sp());
    let vother = t.pod.push_expr(ExprView::Var(other_sym), sp());
    let sx = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vself,
            field: t.symbols.intern("x"),
        },
        sp(),
    );
    let ox = t.pod.push_expr(
        ExprView::FieldAccess {
            base: vother,
            field: t.symbols.intern("x"),
        },
        sp(),
    );
    let cmp_lt = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: sx,
            rhs: ox,
        },
        sp(),
    );
    let (ls_lt, ll_lt) = t.pod.push_stmts(&[(StmtView::Return(cmp_lt), sp())]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("Vec2::lt"),
        name_span: sp(),
        params: vec![(self_sym, vec2_ty), (other_sym, vec2_ty)],
        return_ty: TypeId::BOOL,
        is_generic: false,
        receiver_struct: Some(vec2_idx),
        receiver_borrow: Some(BorrowKind::Shared),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ls_lt,
        stmt_len: ll_lt,
        span: sp(),
    });
    t.set_fn_param_borrows(
        t.functions.len() - 1,
        vec![Some(BorrowKind::Shared), Some(BorrowKind::Shared)],
    );

    // fn main(): let v1 = build_rec(9); let v2: impl_vec2 = Vec2(5, 7); Vec2::lt(&v1, &v2)
    let c9 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let call_rec = call(&mut t, "build_rec", &[c9]);
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let c7b = t.pod.push_expr(ExprView::IntLit(7), sp());
    let (ls2, ll2) = t.pod.push_expr_list(&[c5, c7b]);
    let init_v2 = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: t.symbols.intern("Vec2"),
            list_start: ls2,
            list_len: ll2,
        },
        sp(),
    );
    let s_v1 = t.symbols.intern("v1");
    let s_v2 = t.symbols.intern("v2");
    let b1 = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_v1,
        },
        sp(),
    );
    let b2 = t.pod.push_expr(
        ExprView::Borrow {
            kind: BorrowKind::Shared,
            target: s_v2,
        },
        sp(),
    );
    let lt_e = call(&mut t, "Vec2::lt", &[b1, b2]);
    let lt_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: lt_e,
            ty: TypeId::I32,
        },
        sp(),
    );
    let (ms, ml) = t.pod.push_stmts(&[
        (
            StmtView::Let {
                name: s_v1,
                mutable: false,
                ty: proj_vec2,
                init: call_rec,
            },
            sp(),
        ),
        (
            StmtView::Let {
                name: s_v2,
                mutable: false,
                ty: impl_vec2,
                init: init_v2,
            },
            sp(),
        ),
        (StmtView::Return(lt_i32), sp()),
    ]);
    t.functions.push(FunctionDef {
        name: t.symbols.intern("main"),
        name_span: sp(),
        params: vec![],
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
        assert_eq!(ret, 1, "expected Vec2(1, 7) < Vec2(5, 7) == true at {opt:?}");
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }
}

