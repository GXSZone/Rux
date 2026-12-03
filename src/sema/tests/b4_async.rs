//! Wave B4 semantic analysis tests for `async fn`, `async {}`, `.await`,
//! across-`.await` self-referential borrow safety (`E0597`), `FutureStateMachine` `Send`
//! auto-trait lattice (`E0277`), outer capture loans (`E0382`/`E0499`/`E0502`/`E0506`),
//! and transparent `Pin<P>` compatibility (`E0133`/`E0308`/`E0382`).

use super::*;
use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, AssocTypeSpec, AsyncMachineMeta, AsyncSuspendVarSpec,
    DynTraitSpec, FnTraitBoundsMeta, GenericParamKind, GenericParamSpec, ImplTraitBoundsMeta,
    TraitBoundSpec, TraitDefExt, TraitExtEntry, TraitImplExt, TraitMethodSig,
};
use crate::core::pod_ast::TraitDef;
use crate::sema::trait_sys::auto_traits::{satisfies_marker, AutoTraitKind, AutoTraitOutcome};
use crate::sema::trait_sys::projection::normalize_type;
use crate::sema::trait_sys::ParamEnv;

fn sp() -> Span {
    Span::new(10, 40)
}

fn has_code(diags: &[crate::sema::SemaDiagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

fn push_expr(table: &mut AstTable, view: ExprView) -> ExprId {
    table.pod.push_expr(view, sp())
}

fn push_struct_init(table: &mut AstTable, struct_name: &str, args: &[ExprId]) -> ExprId {
    let ssym = table.symbols.intern(struct_name);
    let (ls, ll) = table.pod.push_expr_list(args);
    push_expr(
        table,
        ExprView::StructInit {
            struct_name: ssym,
            list_start: ls,
            list_len: ll,
        },
    )
}

fn add_struct(
    table: &mut AstTable,
    name: &str,
    fields: Vec<(&str, TypeId)>,
    is_copy: bool,
) -> (usize, TypeId) {
    let sname = table.symbols.intern(name);
    let mut sfields = Vec::new();
    let mut off = 0u32;
    let mut slot = 0u32;
    for (fnm, fty) in fields {
        sfields.push(StructFieldDef {
            name: table.symbols.intern(fnm),
            ty: fty,
            offset_bytes: off,
            slot_index: slot,
            span: sp(),
        });
        off += 8;
        slot += 2;
    }
    let idx = table.structs.len();
    table.structs.push(StructDef {
        name: sname,
        name_span: sp(),
        fields: sfields,
        size_bytes: off.max(4),
        align_bytes: 8,
        total_slots: slot.max(1),
        is_copy,
        span: sp(),
    });
    (idx, TypeId::struct_type(idx as u32))
}

fn make_bound(trait_name: SymbolId) -> TraitBoundSpec {
    TraitBoundSpec {
        trait_name,
        type_args: Vec::new(),
        assoc_bindings: Vec::new(),
        higher_ranked_lifetimes: Vec::new(),
        is_negative: false,
        is_maybe: false,
        span: sp(),
    }
}

fn register_future_trait(table: &mut AstTable) -> SymbolId {
    let fut_sym = table.symbols.intern("Future");
    let out_sym = table.symbols.intern("Output");
    let poll_sym = table.symbols.intern("poll");
    let self_sym = table.symbols.intern("self");
    let cx_sym = table.symbols.intern("cx");
    let trait_idx = table.traits.len() as u32;
    table.traits.push(TraitDef {
        name: fut_sym,
        name_span: sp(),
        required_methods: vec![poll_sym],
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
        trait_idx,
        name: fut_sym,
        generic_params: Vec::new(),
        super_traits: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types: vec![AssocTypeSpec {
            name: out_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
        methods: vec![TraitMethodSig {
            name: poll_sym,
            generic_params: Vec::new(),
            receiver_borrow: None,
            takes_self_value: true,
            param_names: vec![self_sym, cx_sym],
            param_types: vec![
                TypeId::pin_ty(TypeId::ref_of_elem(TypeId::SELF_TYPE, BorrowKind::Mutable)),
                TypeId::UNKNOWN,
            ],
            return_ty: TypeId::UNKNOWN,
            where_clauses: Vec::new(),
            default_body_tokens: None,
            is_unsafe: false,
            span: sp(),
        }],
        is_unsafe: false,
        is_auto: false,
        span: sp(),
    }));
    fut_sym
}

fn register_future_impl(
    table: &mut AstTable,
    fut_sym: SymbolId,
    target_ty: TypeId,
    target_name: &str,
    output_ty: TypeId,
) {
    let tsym = table.symbols.intern(target_name);
    let out_sym = table.symbols.intern("Output");
    let poll_sym = table.symbols.intern("poll");
    let impl_idx = table.trait_impls.len() as u32;
    table.trait_impls.push(TraitImplDef {
        trait_name: fut_sym,
        struct_name: tsym,
        implemented_methods: vec![poll_sym],
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
        impl_idx,
        trait_name: fut_sym,
        trait_args: Vec::new(),
        target_ty,
        target_name: tsym,
        generic_params: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types: vec![AssocTypeSpec {
            name: out_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: Some(output_ty),
            span: sp(),
        }],
        is_negative: false,
        is_unsafe: false,
        span: sp(),
    }));
}

#[allow(clippy::too_many_arguments)]
fn register_async_machine(
    table: &mut AstTable,
    fn_idx: Option<u32>,
    poll_fn_idx: Option<u32>,
    poll_fn_name: &str,
    state_struct_idx: Option<usize>,
    state_struct_name: &str,
    output_ty: TypeId,
    is_move: bool,
    suspend_vars: Vec<AsyncSuspendVarSpec>,
) -> (u32, TypeId) {
    let m_idx = table.cold.pools().async_machines.len() as u32;
    let poll_sym = table.symbols.intern(poll_fn_name);
    let st_sym = if state_struct_name.is_empty() {
        SymbolId::NONE
    } else {
        table.symbols.intern(state_struct_name)
    };
    table.cold.push_async_machine(AsyncMachineMeta {
        machine_idx: m_idx,
        fn_idx,
        state_struct_idx,
        state_struct_name: st_sym,
        poll_fn_name: poll_sym,
        poll_fn_idx,
        output_ty,
        suspend_count: 1,
        is_move,
        is_send: true,
        suspend_vars,
        span: sp(),
    })
}

#[test]
fn test_b4_await_context_e0728_and_future_operand_e0277_output() {
    // 1. `.await` outside async fn / async block -> E0728.
    let mut t1 = AstTable::default();
    let fut_trait = register_future_trait(&mut t1);
    let (_, ready_ty) = add_struct(&mut t1, "ReadyFut", vec![("val", TypeId::I32)], true);
    register_future_impl(&mut t1, fut_trait, ready_ty, "ReadyFut", TypeId::I32);

    let f_sym = t1.symbols.intern("f");
    let f_init = push_struct_init(&mut t1, "ReadyFut", &[]);
    let f_var = push_expr(&mut t1, ExprView::Var(f_sym));
    let aw_bad = push_expr(&mut t1, ExprView::Await { future_expr: f_var, suspend_id: 0 });
    add_fn_ret(
        &mut t1,
        "sync_fn",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: f_sym, mutable: false, ty: ready_ty, init: f_init }, sp()),
            (StmtView::Return(aw_bad), sp()),
        ],
    );
    let rep1 = SemaAnalyzer::analyze(&t1);
    assert!(
        has_code(&rep1.diagnostics, "E0728"),
        "expected E0728 for `.await` outside async, got {:?}",
        rep1.diagnostics
    );

    // 2. `.await` on non-Future operand inside async fn -> E0277.
    let mut t2 = AstTable::default();
    let _ = register_future_trait(&mut t2);
    let (_, not_fut_ty) = add_struct(&mut t2, "NotAFut", vec![("x", TypeId::I32)], true);
    let nf_sym = t2.symbols.intern("nf");
    let nf_init = push_expr(&mut t2, ExprView::IntLit(1));
    let nf_var = push_expr(&mut t2, ExprView::Var(nf_sym));
    let aw_nf = push_expr(&mut t2, ExprView::Await { future_expr: nf_var, suspend_id: 0 });
    let fn_idx2 = add_fn_ret(
        &mut t2,
        "async_bad_op",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: nf_sym, mutable: false, ty: not_fut_ty, init: nf_init }, sp()),
            (StmtView::Expr(aw_nf), sp()),
        ],
    );
    register_async_machine(&mut t2, Some(fn_idx2 as u32), None, "__async_poll_0", None, "", TypeId::UNIT, false, vec![]);
    let rep2 = SemaAnalyzer::analyze(&t2);
    assert!(
        has_code(&rep2.diagnostics, "E0277"),
        "expected E0277 for awaiting non-Future, got {:?}",
        rep2.diagnostics
    );

    // 3. `.await` inside async fn on concrete Future, FutureStateMachine, and impl Future<Output = T>.
    let mut t3 = AstTable::default();
    let fut_trait3 = register_future_trait(&mut t3);
    let (_, my_fut_ty) = add_struct(&mut t3, "MyFut", vec![("v", TypeId::I64)], true);
    register_future_impl(&mut t3, fut_trait3, my_fut_ty, "MyFut", TypeId::I64);

    let out_sym = t3.symbols.intern("Output");
    let impl_fut_ty = t3.cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
        bounds: vec![TraitBoundSpec {
            trait_name: fut_trait3,
            type_args: Vec::new(),
            assoc_bindings: vec![AssocBindingSpec { name: out_sym, ty: TypeId::BOOL, span: sp() }],
            higher_ranked_lifetimes: Vec::new(),
            is_negative: false,
            is_maybe: false,
            span: sp(),
        }],
        lifetime_bounds: Vec::new(),
        resolved_ty: None,
        is_return_position: true,
        span: sp(),
    });
    let (_, sub_sm_ty) = register_async_machine(&mut t3, None, None, "__async_poll_sub", None, "__AsyncState_0", TypeId::F64, false, vec![]);

    let a_sym = t3.symbols.intern("a");
    let b_sym = t3.symbols.intern("b");
    let c_sym = t3.symbols.intern("c");
    let out1_sym = t3.symbols.intern("out1");
    let out2_sym = t3.symbols.intern("out2");
    let out3_sym = t3.symbols.intern("out3");

    let va = push_expr(&mut t3, ExprView::Var(a_sym));
    let vb = push_expr(&mut t3, ExprView::Var(b_sym));
    let vc = push_expr(&mut t3, ExprView::Var(c_sym));
    let aw1 = push_expr(&mut t3, ExprView::Await { future_expr: va, suspend_id: 0 });
    let aw2 = push_expr(&mut t3, ExprView::Await { future_expr: vb, suspend_id: 1 });
    let aw3 = push_expr(&mut t3, ExprView::Await { future_expr: vc, suspend_id: 2 });
    let e_out1 = push_expr(&mut t3, ExprView::Var(out1_sym));
    let e_out2 = push_expr(&mut t3, ExprView::Var(out2_sym));
    let e_out3 = push_expr(&mut t3, ExprView::Var(out3_sym));
    let r_cast = push_expr(&mut t3, ExprView::Cast { expr: e_out3, ty: TypeId::F64 });

    let main_idx = add_fn_ret(
        &mut t3,
        "async_ok",
        vec![(a_sym, my_fut_ty), (b_sym, impl_fut_ty), (c_sym, sub_sm_ty)],
        TypeId::F64,
        vec![
            (StmtView::Let { name: out1_sym, mutable: false, ty: TypeId::I64, init: aw1 }, sp()),
            (StmtView::Let { name: out2_sym, mutable: false, ty: TypeId::BOOL, init: aw2 }, sp()),
            (StmtView::Let { name: out3_sym, mutable: false, ty: TypeId::UNKNOWN, init: aw3 }, sp()),
            (StmtView::Expr(e_out1), sp()),
            (StmtView::Expr(e_out2), sp()),
            (StmtView::Return(r_cast), sp()),
        ],
    );
    register_async_machine(&mut t3, Some(main_idx as u32), None, "async_ok__poll", None, "__AsyncState_1", TypeId::F64, false, vec![]);
    let rep3 = SemaAnalyzer::analyze(&t3);
    assert!(
        rep3.diagnostics.is_empty(),
        "expected clean async await Output resolution, got {:?}",
        rep3.diagnostics
    );
}

#[test]
fn test_b4_across_await_self_referential_borrow_negative_e0597() {
    // Case A: local `let r = &x;` held across `.await` and used afterwards -> E0597.
    let mut t1 = AstTable::default();
    let fut_tr = register_future_trait(&mut t1);
    let (_, fut_ty) = add_struct(&mut t1, "YieldFut", vec![], true);
    register_future_impl(&mut t1, fut_tr, fut_ty, "YieldFut", TypeId::UNIT);

    let x_sym = t1.symbols.intern("x");
    let r_sym = t1.symbols.intern("r");
    let f_sym = t1.symbols.intern("f");
    let e_one = push_expr(&mut t1, ExprView::IntLit(42));
    let e_borrow = push_expr(&mut t1, ExprView::Borrow { kind: BorrowKind::Shared, target: x_sym });
    let e_f_init = push_struct_init(&mut t1, "YieldFut", &[]);
    let e_f = push_expr(&mut t1, ExprView::Var(f_sym));
    let e_aw = push_expr(&mut t1, ExprView::Await { future_expr: e_f, suspend_id: 0 });
    let e_r = push_expr(&mut t1, ExprView::Var(r_sym));
    let e_deref_r = push_expr(&mut t1, ExprView::Deref(e_r));

    let fn_idx1 = add_fn_ret(
        &mut t1,
        "self_ref_bad",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: e_one }, sp()),
            (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::REF_I32, init: e_borrow }, sp()),
            (StmtView::Let { name: f_sym, mutable: false, ty: fut_ty, init: e_f_init }, sp()),
            (StmtView::Expr(e_aw), sp()),
            (StmtView::Return(e_deref_r), sp()),
        ],
    );
    register_async_machine(&mut t1, Some(fn_idx1 as u32), None, "self_ref_bad__poll", None, "__AsyncState_0", TypeId::I32, false, vec![]);
    let rep1 = SemaAnalyzer::analyze(&t1);
    assert!(
        has_code(&rep1.diagnostics, "E0597"),
        "expected E0597 for borrow of local held across `.await`, got {:?}",
        rep1.diagnostics
    );

    // Case B: field borrow inside a block expression used in the block tail after `.await` -> E0597.
    let mut t2 = AstTable::default();
    let fut_tr2 = register_future_trait(&mut t2);
    let (_, fut_ty2) = add_struct(&mut t2, "YieldFut", vec![], true);
    register_future_impl(&mut t2, fut_tr2, fut_ty2, "YieldFut", TypeId::UNIT);
    let (_, pair_ty) = add_struct(&mut t2, "Pair", vec![("a", TypeId::I32), ("b", TypeId::I32)], true);

    let s_sym = t2.symbols.intern("s");
    let a_field = t2.symbols.intern("a");
    let rf_sym = t2.symbols.intern("rf");
    let f2_sym = t2.symbols.intern("f2");
    let e_pair_init = push_struct_init(&mut t2, "Pair", &[]);
    let e_borrow_field = push_expr(&mut t2, ExprView::BorrowField { kind: BorrowKind::Mutable, base: s_sym, field: a_field });
    let e_f2_init = push_struct_init(&mut t2, "YieldFut", &[]);
    let e_f2 = push_expr(&mut t2, ExprView::Var(f2_sym));
    let e_aw2 = push_expr(&mut t2, ExprView::Await { future_expr: e_f2, suspend_id: 0 });
    let e_rf = push_expr(&mut t2, ExprView::Var(rf_sym));
    let e_deref_rf = push_expr(&mut t2, ExprView::Deref(e_rf));

    let (blk_start, blk_len) = t2.pod.push_stmts(&[
        (StmtView::Let { name: s_sym, mutable: true, ty: pair_ty, init: e_pair_init }, sp()),
        (StmtView::Let { name: rf_sym, mutable: false, ty: TypeId::MUT_REF_I32, init: e_borrow_field }, sp()),
        (StmtView::Let { name: f2_sym, mutable: false, ty: fut_ty2, init: e_f2_init }, sp()),
        (StmtView::Expr(e_aw2), sp()),
    ]);
    let blk_expr = push_expr(&mut t2, ExprView::Block { stmt_start: blk_start, stmt_len: blk_len as u16, tail: e_deref_rf });
    let poll_idx2 = add_fn_ret(&mut t2, "block_tail_poll", vec![], TypeId::I32, vec![(StmtView::Return(blk_expr), sp())]);
    register_async_machine(&mut t2, None, Some(poll_idx2 as u32), "block_tail_poll", None, "__AsyncState_0", TypeId::I32, false, vec![]);
    let rep2 = SemaAnalyzer::analyze(&t2);
    assert!(
        has_code(&rep2.diagnostics, "E0597"),
        "expected E0597 for field borrow live into block tail across `.await`, got {:?}",
        rep2.diagnostics
    );

    // Case C: by-value async fn parameter borrowed across `.await` + alias propagation -> E0597.
    let mut t3 = AstTable::default();
    let fut_tr3 = register_future_trait(&mut t3);
    let (_, fut_ty3) = add_struct(&mut t3, "YieldFut", vec![], true);
    register_future_impl(&mut t3, fut_tr3, fut_ty3, "YieldFut", TypeId::UNIT);

    let p_sym = t3.symbols.intern("p");
    let r1_sym = t3.symbols.intern("r1");
    let r2_sym = t3.symbols.intern("r2");
    let f3_sym = t3.symbols.intern("f3");
    let e_bp = push_expr(&mut t3, ExprView::Borrow { kind: BorrowKind::Shared, target: p_sym });
    let e_r1 = push_expr(&mut t3, ExprView::Var(r1_sym));
    let e_f3_init = push_struct_init(&mut t3, "YieldFut", &[]);
    let e_f3 = push_expr(&mut t3, ExprView::Var(f3_sym));
    let e_aw3 = push_expr(&mut t3, ExprView::Await { future_expr: e_f3, suspend_id: 0 });
    let e_r2 = push_expr(&mut t3, ExprView::Var(r2_sym));
    let e_dr2 = push_expr(&mut t3, ExprView::Deref(e_r2));

    let orig_idx3 = add_fn_ret(&mut t3, "by_val_param", vec![(p_sym, TypeId::I32)], TypeId::I32, vec![]);
    let poll_idx3 = add_fn_ret(
        &mut t3,
        "by_val_param__poll",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: r1_sym, mutable: false, ty: TypeId::UNKNOWN, init: e_bp }, sp()),
            (StmtView::Let { name: r2_sym, mutable: false, ty: TypeId::UNKNOWN, init: e_r1 }, sp()),
            (StmtView::Let { name: f3_sym, mutable: false, ty: fut_ty3, init: e_f3_init }, sp()),
            (StmtView::Expr(e_aw3), sp()),
            (StmtView::Return(e_dr2), sp()),
        ],
    );
    register_async_machine(&mut t3, Some(orig_idx3 as u32), Some(poll_idx3 as u32), "by_val_param__poll", None, "__AsyncState_0", TypeId::I32, false, vec![]);
    let rep3 = SemaAnalyzer::analyze(&t3);
    assert!(
        has_code(&rep3.diagnostics, "E0597"),
        "expected E0597 for aliased borrow of by-value param across `.await`, got {:?}",
        rep3.diagnostics
    );
}

#[test]
fn test_b4_across_await_borrow_positive_nll_and_external_refs() {
    // Case A: local borrow dropped/last-used strictly BEFORE `.await` -> allowed (0 diagnostics).
    let mut t1 = AstTable::default();
    let fut_tr = register_future_trait(&mut t1);
    let (_, fut_ty) = add_struct(&mut t1, "YieldFut", vec![], true);
    register_future_impl(&mut t1, fut_tr, fut_ty, "YieldFut", TypeId::UNIT);

    let x_sym = t1.symbols.intern("x");
    let r_sym = t1.symbols.intern("r");
    let copy_v_sym = t1.symbols.intern("v");
    let f_sym = t1.symbols.intern("f");
    let e_42 = push_expr(&mut t1, ExprView::IntLit(42));
    let e_bx = push_expr(&mut t1, ExprView::Borrow { kind: BorrowKind::Shared, target: x_sym });
    let e_r = push_expr(&mut t1, ExprView::Var(r_sym));
    let e_dr = push_expr(&mut t1, ExprView::Deref(e_r));
    let e_f_init = push_struct_init(&mut t1, "YieldFut", &[]);
    let e_f = push_expr(&mut t1, ExprView::Var(f_sym));
    let e_aw = push_expr(&mut t1, ExprView::Await { future_expr: e_f, suspend_id: 0 });
    let e_v = push_expr(&mut t1, ExprView::Var(copy_v_sym));

    let fn_idx1 = add_fn_ret(
        &mut t1,
        "nll_released_before_await",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: e_42 }, sp()),
            (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::REF_I32, init: e_bx }, sp()),
            (StmtView::Let { name: copy_v_sym, mutable: false, ty: TypeId::I32, init: e_dr }, sp()),
            (StmtView::Let { name: f_sym, mutable: false, ty: fut_ty, init: e_f_init }, sp()),
            (StmtView::Expr(e_aw), sp()),
            (StmtView::Return(e_v), sp()),
        ],
    );
    register_async_machine(&mut t1, Some(fn_idx1 as u32), None, "nll_released_before_await__poll", None, "__AsyncState_0", TypeId::I32, false, vec![]);
    let rep1 = SemaAnalyzer::analyze(&t1);
    assert!(
        rep1.diagnostics.is_empty(),
        "expected NLL-released borrow before `.await` to succeed, got {:?}",
        rep1.diagnostics
    );

    // Case B: external `&Pair` param reborrowed across `.await` + temporary `&x` directly inside `sub_fut(&x).await` -> allowed.
    let mut t2 = AstTable::default();
    let fut_tr2 = register_future_trait(&mut t2);
    let (_, fut_ty2) = add_struct(&mut t2, "YieldFut", vec![], true);
    register_future_impl(&mut t2, fut_tr2, fut_ty2, "YieldFut", TypeId::UNIT);
    let (_, pair_ty) = add_struct(&mut t2, "Pair", vec![("a", TypeId::I32)], true);

    let ext_sym = t2.symbols.intern("ext");
    let a_fld = t2.symbols.intern("a");
    let ext_ref_sym = t2.symbols.intern("ext_a");
    let local_sym = t2.symbols.intern("loc");
    let f2_sym = t2.symbols.intern("f2");
    let p_param_sym = t2.symbols.intern("p");
    let take_ref_sym = t2.symbols.intern("make_sub_fut");

    let e_1 = push_expr(&mut t2, ExprView::IntLit(1));
    let e_b_ext = push_expr(&mut t2, ExprView::BorrowField { kind: BorrowKind::Shared, base: ext_sym, field: a_fld });
    let e_f2_init = push_struct_init(&mut t2, "YieldFut", &[]);
    let e_f2 = push_expr(&mut t2, ExprView::Var(f2_sym));
    let e_aw_ext = push_expr(&mut t2, ExprView::Await { future_expr: e_f2, suspend_id: 0 });
    let e_b_loc = push_expr(&mut t2, ExprView::Borrow { kind: BorrowKind::Shared, target: local_sym });
    add_fn_ret(&mut t2, "make_sub_fut", vec![(p_param_sym, TypeId::REF_I32)], fut_ty2, vec![]);
    let (ls, ac) = t2.pod.push_expr_list(&[e_b_loc]);
    let e_call_sub = push_expr(&mut t2, ExprView::Call { callee: take_ref_sym, list_start: ls, arg_count: ac });
    let e_aw_sub = push_expr(&mut t2, ExprView::Await { future_expr: e_call_sub, suspend_id: 1 });
    let e_ext_ref = push_expr(&mut t2, ExprView::Var(ext_ref_sym));
    let e_d_ext = push_expr(&mut t2, ExprView::Deref(e_ext_ref));

    let fn_idx2 = add_fn_ret(
        &mut t2,
        "external_ref_ok",
        vec![(ext_sym, TypeId::ref_of_elem(pair_ty, BorrowKind::Shared))],
        TypeId::I32,
        vec![
            (StmtView::Let { name: local_sym, mutable: false, ty: TypeId::I32, init: e_1 }, sp()),
            (StmtView::Let { name: ext_ref_sym, mutable: false, ty: TypeId::REF_I32, init: e_b_ext }, sp()),
            (StmtView::Let { name: f2_sym, mutable: false, ty: fut_ty2, init: e_f2_init }, sp()),
            (StmtView::Expr(e_aw_ext), sp()),
            (StmtView::Expr(e_aw_sub), sp()),
            (StmtView::Return(e_d_ext), sp()),
        ],
    );
    register_async_machine(&mut t2, Some(fn_idx2 as u32), None, "external_ref_ok__poll", None, "__AsyncState_0", TypeId::I32, false, vec![]);
    let rep2 = SemaAnalyzer::analyze(&t2);
    assert!(
        rep2.diagnostics.is_empty(),
        "expected external borrow across `.await` and sub_fut(&loc).await to succeed, got {:?}",
        rep2.diagnostics
    );
}

#[test]
fn test_b4_future_state_machine_send_lattice_and_drop_before_await() {
    let mut table = AstTable::default();
    let fut_tr = register_future_trait(&mut table);
    let send_sym = table.symbols.intern("Send");
    let non_sync_sym = table.symbols.intern("Sync");
    let (_, non_sync_ty) = add_struct(&mut table, "RcLike", vec![("cnt", TypeId::I32)], false);
    let rc_name = table.symbols.intern("RcLike");
    let rc_impl_idx = table.trait_impls.len() as u32;
    table.trait_impls.push(TraitImplDef {
        trait_name: non_sync_sym,
        struct_name: rc_name,
        implemented_methods: vec![],
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
        impl_idx: rc_impl_idx,
        trait_name: non_sync_sym,
        trait_args: Vec::new(),
        target_ty: non_sync_ty,
        target_name: rc_name,
        generic_params: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types: Vec::new(),
        is_negative: true,
        is_unsafe: false,
        span: sp(),
    }));

    let ptr_sym = table.symbols.intern("raw_p");
    let rc_ref_sym = table.symbols.intern("rc_ref");
    let val_sym = table.symbols.intern("val");

    let (_, bad_raw_sm) = register_async_machine(
        &mut table,
        None,
        None,
        "bad_raw__poll",
        None,
        "__AsyncState_0",
        TypeId::I32,
        false,
        vec![AsyncSuspendVarSpec {
            name: ptr_sym,
            ty: TypeId::raw_ptr_of(TypeId::U8, false),
            def_stage: 0,
            last_use_stage: 1,
            slot_offset: 8,
            field_idx: 1,
            span: sp(),
        }],
    );

    let (_, bad_ref_sm) = register_async_machine(
        &mut table,
        None,
        None,
        "bad_ref__poll",
        None,
        "__AsyncState_1",
        TypeId::I32,
        false,
        vec![AsyncSuspendVarSpec {
            name: rc_ref_sym,
            ty: TypeId::ref_of_elem(non_sync_ty, BorrowKind::Shared),
            def_stage: 0,
            last_use_stage: 1,
            slot_offset: 8,
            field_idx: 1,
            span: sp(),
        }],
    );

    // `*const u8` dropped BEFORE `.await`, so `suspend_vars` holds only `i32` -> `Send`!
    let (_, good_sm) = register_async_machine(
        &mut table,
        None,
        None,
        "good__poll",
        None,
        "__AsyncState_2",
        TypeId::I32,
        false,
        vec![AsyncSuspendVarSpec {
            name: val_sym,
            ty: TypeId::I32,
            def_stage: 0,
            last_use_stage: 1,
            slot_offset: 8,
            field_idx: 1,
            span: sp(),
        }],
    );

    let env = ParamEnv::empty();
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, bad_raw_sm), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, bad_ref_sm), AutoTraitOutcome::Unsatisfied(_)));
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, good_sm), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sized, good_sm), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Copy, good_sm), AutoTraitOutcome::Unsatisfied(_)));

    let out_sym = table.symbols.intern("Output");
    let proj = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: good_sm,
        trait_name: Some(fut_tr),
        trait_args: Vec::new(),
        assoc_name: out_sym,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });
    assert_eq!(normalize_type(&table, &env, proj), TypeId::I32);

    let f_param = table.symbols.intern("f");
    let spawn_idx = add_fn_ret(&mut table, "spawn_send", vec![(f_param, TypeId::GENERIC_T)], TypeId::UNIT, vec![]);
    let t_sym = table.symbols.intern("F");
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: spawn_idx as u32,
        generic_params: vec![GenericParamSpec {
            name: t_sym,
            kind: GenericParamKind::Type,
            is_maybe_unsized: false,
            bounds: vec![make_bound(fut_tr), make_bound(send_sym)],
            default_ty: None,
            span: sp(),
        }],
        where_clauses: Vec::new(),
        span: sp(),
    }));

    let good_var = table.symbols.intern("gf");
    let bad_var = table.symbols.intern("bf");
    let e_g_init = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: 2, env_init: ExprId::NONE, is_move: false });
    let e_b_init = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: 0, env_init: ExprId::NONE, is_move: false });
    let v_g = push_expr(&mut table, ExprView::Var(good_var));
    let v_b = push_expr(&mut table, ExprView::Var(bad_var));
    let call_good = push_call(&mut table, "spawn_send", &[v_g], sp());
    let call_bad = push_call(&mut table, "spawn_send", &[v_b], sp());
    add_fn_ret(
        &mut table,
        "driver",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: good_var, mutable: false, ty: good_sm, init: e_g_init }, sp()),
            (StmtView::Expr(call_good), sp()),
            (StmtView::Let { name: bad_var, mutable: false, ty: bad_raw_sm, init: e_b_init }, sp()),
            (StmtView::Expr(call_bad), sp()),
        ],
    );

    let report = SemaAnalyzer::analyze(&table);
    assert_eq!(
        report.diagnostics.iter().filter(|d| d.code == "E0277").count(),
        1,
        "expected exactly one E0277 for non-Send future, got {:?}",
        report.diagnostics
    );
}

#[test]
fn test_b4_async_block_outer_capture_loans_and_move_rules() {
    let mut table = AstTable::default();
    let _ = register_future_trait(&mut table);

    let x_sym = table.symbols.intern("x");
    let fut1_sym = table.symbols.intern("f_ref");
    let (sidx0, _) = add_struct(&mut table, "__AsyncState_0", vec![("__state", TypeId::I32), ("x", TypeId::REF_I32)], false);
    let (m0, sm0) = register_async_machine(&mut table, None, None, "__async_blk_0__poll", Some(sidx0), "__AsyncState_0", TypeId::I32, false, vec![]);
    let st0 = push_expr(&mut table, ExprView::IntLit(0));
    let bx = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Shared, target: x_sym });
    let env0 = push_struct_init(&mut table, "__AsyncState_0", &[st0, bx]);
    let ab0 = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: m0, env_init: env0, is_move: false });
    let e_fut1 = push_expr(&mut table, ExprView::Var(fut1_sym));
    let e_aw1 = push_expr(&mut table, ExprView::Await { future_expr: e_fut1, suspend_id: 0 });
    let e_10 = push_expr(&mut table, ExprView::IntLit(10));
    let e_20 = push_expr(&mut table, ExprView::IntLit(20));

    let fn_ref_conflict = add_fn_ret(
        &mut table,
        "outer_ref_conflict",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: x_sym, mutable: true, ty: TypeId::I32, init: e_10 }, sp()),
            (StmtView::Let { name: fut1_sym, mutable: false, ty: sm0, init: ab0 }, sp()),
            (StmtView::Assign { target: x_sym, value: e_20 }, sp()),
            (StmtView::Expr(e_aw1), sp()),
        ],
    );
    register_async_machine(&mut table, Some(fn_ref_conflict as u32), None, "outer_ref_conflict__poll", None, "__AsyncState_outer0", TypeId::UNIT, false, vec![]);

    // Overlapping `ByMutRef` async blocks -> E0499.
    let y_sym = table.symbols.intern("y");
    let f2a_sym = table.symbols.intern("f2a");
    let f2b_sym = table.symbols.intern("f2b");
    let (sidx1, _) = add_struct(&mut table, "__AsyncState_1", vec![("__state", TypeId::I32), ("y", TypeId::MUT_REF_I32)], false);
    let (m1, sm1) = register_async_machine(&mut table, None, None, "__async_blk_1__poll", Some(sidx1), "__AsyncState_1", TypeId::UNIT, false, vec![]);
    let by1 = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Mutable, target: y_sym });
    let env1a = push_struct_init(&mut table, "__AsyncState_1", &[st0, by1]);
    let by2 = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Mutable, target: y_sym });
    let env1b = push_struct_init(&mut table, "__AsyncState_1", &[st0, by2]);
    let ab1a = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: m1, env_init: env1a, is_move: false });
    let ab1b = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: m1, env_init: env1b, is_move: false });
    let vf2a = push_expr(&mut table, ExprView::Var(f2a_sym));
    let vf2b = push_expr(&mut table, ExprView::Var(f2b_sym));
    let aw2a = push_expr(&mut table, ExprView::Await { future_expr: vf2a, suspend_id: 0 });
    let aw2b = push_expr(&mut table, ExprView::Await { future_expr: vf2b, suspend_id: 1 });
    let fn_mut_conflict = add_fn_ret(
        &mut table,
        "outer_mut_conflict",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: y_sym, mutable: true, ty: TypeId::I32, init: e_10 }, sp()),
            (StmtView::Let { name: f2a_sym, mutable: false, ty: sm1, init: ab1a }, sp()),
            (StmtView::Let { name: f2b_sym, mutable: false, ty: sm1, init: ab1b }, sp()),
            (StmtView::Expr(aw2a), sp()),
            (StmtView::Expr(aw2b), sp()),
        ],
    );
    register_async_machine(&mut table, Some(fn_mut_conflict as u32), None, "outer_mut_conflict__poll", None, "__AsyncState_outer1", TypeId::UNIT, false, vec![]);

    // `ByMove` capture of non-Copy `String` followed by use -> E0382.
    let s_sym = table.symbols.intern("s");
    let f3_sym = table.symbols.intern("f3");
    let (sidx2, _) = add_struct(&mut table, "__AsyncState_2", vec![("__state", TypeId::I32), ("s", TypeId::STRING)], false);
    let (m2, sm2) = register_async_machine(&mut table, None, None, "__async_blk_2__poll", Some(sidx2), "__AsyncState_2", TypeId::UNIT, true, vec![]);
    let s_init = push_call(&mut table, "String::new", &[], sp());
    let e_s_cap = push_expr(&mut table, ExprView::Var(s_sym));
    let env2 = push_struct_init(&mut table, "__AsyncState_2", &[st0, e_s_cap]);
    let ab2 = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: m2, env_init: env2, is_move: true });
    let e_s_use = push_expr(&mut table, ExprView::Var(s_sym));
    add_fn_ret(
        &mut table,
        "outer_move_use_after",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: s_sym, mutable: false, ty: TypeId::STRING, init: s_init }, sp()),
            (StmtView::Let { name: f3_sym, mutable: false, ty: sm2, init: ab2 }, sp()),
            (StmtView::Expr(e_s_use), sp()),
        ],
    );

    // Positive: `ByRef` capture used via `await`, then mutated strictly AFTER `await`.
    let z_sym = table.symbols.intern("z");
    let f4_sym = table.symbols.intern("f4");
    let bz = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Shared, target: z_sym });
    let env4 = push_struct_init(&mut table, "__AsyncState_0", &[st0, bz]);
    let ab4 = push_expr(&mut table, ExprView::AsyncBlock { machine_idx: m0, env_init: env4, is_move: false });
    let vf4 = push_expr(&mut table, ExprView::Var(f4_sym));
    let aw4 = push_expr(&mut table, ExprView::Await { future_expr: vf4, suspend_id: 0 });
    let fn_ok = add_fn_ret(
        &mut table,
        "outer_ref_released_after_await",
        vec![],
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: z_sym, mutable: true, ty: TypeId::I32, init: e_10 }, sp()),
            (StmtView::Let { name: f4_sym, mutable: false, ty: sm0, init: ab4 }, sp()),
            (StmtView::Expr(aw4), sp()),
            (StmtView::Assign { target: z_sym, value: e_20 }, sp()),
        ],
    );
    register_async_machine(&mut table, Some(fn_ok as u32), None, "outer_ref_released_after_await__poll", None, "__AsyncState_outer4", TypeId::UNIT, false, vec![]);

    let report = SemaAnalyzer::analyze(&table);
    assert!(has_code(&report.diagnostics, "E0506"), "expected E0506: {:?}", report.diagnostics);
    assert!(has_code(&report.diagnostics, "E0499"), "expected E0499: {:?}", report.diagnostics);
    assert!(has_code(&report.diagnostics, "E0382"), "expected E0382: {:?}", report.diagnostics);
    assert!(!has_code(&report.diagnostics, "E0502"), "unexpected E0502: {:?}", report.diagnostics);
}

#[test]
fn test_b4_pin_transparency_deref_forwarding_and_unsafe_boundary() {
    let mut table = AstTable::default();
    let fut_tr = register_future_trait(&mut table);
    let (_, data_ty) = add_struct(&mut table, "Data", vec![("count", TypeId::I32)], false);
    register_future_impl(&mut table, fut_tr, data_ty, "Data", TypeId::I32);

    let pin_mut_data = TypeId::pin_ty(TypeId::ref_of_elem(data_ty, BorrowKind::Mutable));
    let pin_ref_data = TypeId::pin_ty(TypeId::ref_of_elem(data_ty, BorrowKind::Shared));
    let out_sym = table.symbols.intern("Output");
    let dyn_fut = table.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: fut_tr,
        trait_args: Vec::new(),
        assoc_bindings: vec![AssocBindingSpec { name: out_sym, ty: TypeId::I32, span: sp() }],
        auto_bounds: Vec::new(),
        lifetime_bound: None,
        span: sp(),
    });
    let pin_mut_dyn_fut = TypeId::pin_ty(TypeId::ref_of_elem(dyn_fut, BorrowKind::Mutable));

    let env = ParamEnv::empty();
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, pin_mut_data), AutoTraitOutcome::Satisfied);
    assert!(matches!(
        satisfies_marker(&table, &env, AutoTraitKind::Send, TypeId::pin_ty(TypeId::raw_ptr_of(TypeId::U8, false))),
        AutoTraitOutcome::Unsatisfied(_)
    ));

    let d_sym = table.symbols.intern("d");
    let p_uninit_sym = table.symbols.intern("p_bad_unsafe");
    let p_mut_sym = table.symbols.intern("p_mut");
    let p_shr_sym = table.symbols.intern("p_shr");
    let count_fld = table.symbols.intern("count");
    let pm_param = table.symbols.intern("pm");
    let ps_param = table.symbols.intern("ps");
    let pd_param = table.symbols.intern("pd");

    let e_d_init = push_struct_init(&mut table, "Data", &[]);
    let e_bmut_d = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Mutable, target: d_sym });
    let e_pin_new_unck = push_call(&mut table, "Pin::new_unchecked", &[e_bmut_d], sp());
    let e_p_mut = push_expr(&mut table, ExprView::Var(p_mut_sym));
    let e_p_mut_2 = push_expr(&mut table, ExprView::Var(p_mut_sym));
    let e_p_shr = push_expr(&mut table, ExprView::Var(p_shr_sym));
    let e_p_shr_2 = push_expr(&mut table, ExprView::Var(p_shr_sym));
    let e_p_shr_3 = push_expr(&mut table, ExprView::Var(p_shr_sym));
    let e_p_shr_4 = push_expr(&mut table, ExprView::Var(p_shr_sym));
    let e_fld_read = push_expr(&mut table, ExprView::FieldAccess { base: e_p_shr_3, field: count_fld });

    add_fn_ret(&mut table, "take_pin_mut", vec![(pm_param, pin_mut_data)], TypeId::UNIT, vec![]);
    add_fn_ret(&mut table, "take_pin_shr", vec![(ps_param, pin_ref_data)], TypeId::UNIT, vec![]);
    add_fn_ret(&mut table, "take_pin_dyn", vec![(pd_param, pin_mut_dyn_fut)], TypeId::UNIT, vec![]);

    let c_shr_ok_1 = push_call(&mut table, "take_pin_shr", &[e_p_shr], sp());
    let c_shr_ok_2 = push_call(&mut table, "take_pin_shr", &[e_p_shr_2], sp());
    let c_mut_1 = push_call(&mut table, "take_pin_mut", &[e_p_mut], sp());
    let c_mut_2 = push_call(&mut table, "take_pin_mut", &[e_p_mut_2], sp());
    let c_shr_to_mut = push_call(&mut table, "take_pin_mut", &[e_p_shr_4], sp());

    add_fn_ret(
        &mut table,
        "pin_checks",
        vec![(p_mut_sym, pin_mut_data), (p_shr_sym, pin_ref_data)],
        TypeId::I32,
        vec![
            (StmtView::Let { name: d_sym, mutable: true, ty: data_ty, init: e_d_init }, sp()),
            (StmtView::Let { name: p_uninit_sym, mutable: false, ty: pin_mut_data, init: e_pin_new_unck }, sp()),
            (StmtView::Expr(c_shr_ok_1), sp()),
            (StmtView::Expr(c_shr_ok_2), sp()),
            (StmtView::Expr(c_mut_1), sp()),
            (StmtView::Expr(c_mut_2), sp()),
            (StmtView::Expr(e_fld_read), sp()),
            (StmtView::Expr(c_shr_to_mut), sp()),
        ],
    );

    // Positive: `unsafe { Pin::new_unchecked(&mut d2) }` -> `Pin::get_ref` -> field access.
    let d2_sym = table.symbols.intern("d2");
    let p_ok_sym = table.symbols.intern("p_ok");
    let e_d2_init = push_struct_init(&mut table, "Data", &[]);
    let e_bmut_d2 = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Mutable, target: d2_sym });
    let e_pin_new_inner = push_call(&mut table, "Pin::new_unchecked", &[e_bmut_d2], sp());
    let e_pin_unsafe = push_expr(&mut table, ExprView::UnsafeBlock(e_pin_new_inner));
    let e_p_ok = push_expr(&mut table, ExprView::Var(p_ok_sym));
    let e_get_ref = push_call(&mut table, "Pin::get_ref", &[e_p_ok], sp());
    let e_fld_ok = push_expr(&mut table, ExprView::FieldAccess { base: e_get_ref, field: count_fld });

    add_fn_ret(
        &mut table,
        "pin_positive",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Let { name: d2_sym, mutable: true, ty: data_ty, init: e_d2_init }, sp()),
            (StmtView::Let { name: p_ok_sym, mutable: false, ty: pin_mut_data, init: e_pin_unsafe }, sp()),
            (StmtView::Return(e_fld_ok), sp()),
        ],
    );

    let report = SemaAnalyzer::analyze(&table);
    assert!(has_code(&report.diagnostics, "E0133"), "expected E0133: {:?}", report.diagnostics);
    assert!(has_code(&report.diagnostics, "E0382"), "expected E0382: {:?}", report.diagnostics);
    assert!(has_code(&report.diagnostics, "E0308"), "expected E0308: {:?}", report.diagnostics);
    assert_eq!(report.diagnostics.len(), 3, "expected exactly 3 diagnostics, got {:?}", report.diagnostics);
}
