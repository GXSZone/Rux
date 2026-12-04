//! Wave D4 semantic analysis tests:
//! - N-tuples: arbitrary N-element tuple typing, `.0..N` field indexing, partial moves, `E0609`, `E0308`.
//! - Extended patterns & `let-else`: `MatchPatKind` (`Tuple`, `Or`, `Range`, `Variant`, `Binding`),
//!   match guards (`bool`), `E0408`/`E0030`/`E0004`, and `StmtView::LetElse` divergence + outer bindings.
//! - `FnMut` mutable captures: `Fn`/`FnMut`/`FnOnce` capture loans, Polonius NLL release,
//!   and `dyn FnMut(...)` / `Box<dyn FnMut(...)>` / `impl FnMut(...)` calls.
//! - `Box<dyn Trait>` unsized coercion, `where` clauses, and Wave D4 real-world `std` methods/traits.

use super::*;
use crate::core::cold_meta::{
    AssocBindingSpec, CaptureMode, ClosureCaptureSpec, ClosureFnKind, ClosureMeta, DynTraitSpec,
    FnTraitBoundsMeta, GenericParamKind, GenericParamSpec, ImplTraitBoundsMeta, LetElseMeta,
    MatchArmExtMeta, MatchPatKind, TraitBoundSpec, TraitDefExt, TraitExtEntry, TraitImplExt,
    TraitMethodSig, TupleMeta, VTableMeta, WherePredicateSpec,
};
use crate::core::pod_ast::TraitDef;
use crate::sema::borrow::fn_mut::is_any_callable_type;
use crate::sema::trait_sys::auto_traits::{satisfies_marker, AutoTraitKind, AutoTraitOutcome};
use crate::sema::trait_sys::{is_std_builtin_callee, verify_call_trait_bounds, ParamEnv};
use crate::sema::types::tuple_pat::{check_extended_match, infer_tuple_lit_type};

fn sp() -> Span {
    Span::new(10, 40)
}

fn push_expr(table: &mut AstTable, view: ExprView) -> ExprId {
    table.pod.push_expr(view, sp())
}

fn has_code(diags: &[crate::sema::SemaDiagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

fn add_struct(
    table: &mut AstTable,
    name: &str,
    fields: Vec<(&str, TypeId)>,
    is_copy: bool,
) -> TypeId {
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
    TypeId::struct_type(idx as u32)
}

fn add_box_struct(table: &mut AstTable, suffix: &str, inner_ty: TypeId) -> TypeId {
    let name = format!("Box__{}", suffix);
    add_struct(
        table,
        &name,
        vec![("ptr", TypeId::raw_ptr_of(inner_ty, true))],
        false,
    )
}

fn push_option_enum(table: &mut AstTable, payload_ty: TypeId) -> TypeId {
    let sp0 = Span::new(0, 1);
    let esym = table.symbols.intern("Option");
    let none_s = table.symbols.intern("None");
    let some_s = table.symbols.intern("Some");
    let idx = table.enums.len();
    table.enums.push(EnumDef {
        name: esym,
        name_span: sp0,
        variants: vec![
            EnumVariantDef {
                name: none_s,
                name_span: sp0,
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp0,
            },
            EnumVariantDef {
                name: some_s,
                name_span: sp0,
                discriminant: 1,
                payload_types: vec![payload_ty],
                span: sp0,
            },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp0,
    });
    TypeId::enum_type(idx as u32)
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

fn register_simple_trait(
    table: &mut AstTable,
    name: &str,
    method_name: &str,
    receiver_borrow: Option<BorrowKind>,
    ret_ty: TypeId,
) -> (SymbolId, SymbolId) {
    let tsym = table.symbols.intern(name);
    let msym = table.symbols.intern(method_name);
    let trait_idx = table.traits.len() as u32;
    table.traits.push(TraitDef {
        name: tsym,
        name_span: sp(),
        required_methods: vec![msym],
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
        trait_idx,
        name: tsym,
        generic_params: Vec::new(),
        super_traits: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types: Vec::new(),
        methods: vec![TraitMethodSig {
            name: msym,
            generic_params: Vec::new(),
            receiver_borrow,
            takes_self_value: false,
            param_names: Vec::new(),
            param_types: Vec::new(),
            return_ty: ret_ty,
            where_clauses: Vec::new(),
            default_body_tokens: None,
            is_unsafe: false,
            span: sp(),
        }],
        is_unsafe: false,
        is_auto: false,
        span: sp(),
    }));
    (tsym, msym)
}

fn register_impl_for(
    table: &mut AstTable,
    trait_sym: SymbolId,
    target_ty: TypeId,
    target_name: SymbolId,
    methods: Vec<SymbolId>,
) {
    let impl_idx = table.trait_impls.len() as u32;
    table.trait_impls.push(TraitImplDef {
        trait_name: trait_sym,
        struct_name: target_name,
        implemented_methods: methods,
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
        impl_idx,
        trait_name: trait_sym,
        trait_args: Vec::new(),
        target_ty,
        target_name,
        generic_params: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types: Vec::new(),
        is_negative: false,
        is_unsafe: false,
        span: sp(),
    }));
}

fn push_test_closure(
    table: &mut AstTable,
    idx: u32,
    fn_kind: ClosureFnKind,
    param_types: Vec<TypeId>,
    return_ty: TypeId,
    captures: Vec<ClosureCaptureSpec>,
) -> (u32, TypeId) {
    let env_name = table.symbols.intern(&format!("__ClosureEnv_{}", idx));
    let param_names = (0..param_types.len())
        .map(|i| table.symbols.intern(&format!("_p{}", i)))
        .collect();
    table.cold.push_closure(ClosureMeta {
        closure_idx: idx,
        env_struct_idx: None,
        env_struct_name: env_name,
        fn_kind,
        is_move: false,
        is_copy: captures.is_empty(),
        param_names,
        param_types,
        return_ty,
        captures,
        call_fn_name: table.symbols.intern(&format!("__closure_{}_call", idx)),
        call_mut_fn_name: table.symbols.intern(&format!("__closure_{}_call_mut", idx)),
        call_once_fn_name: table.symbols.intern(&format!("__closure_{}_call_once", idx)),
        fn_ptr_adapter_name: SymbolId::NONE,
        span: sp(),
    })
}

#[test]
fn test_d4_n_tuples_typing_indexing_and_partial_moves() {
    let mut table = AstTable::default();
    let res_ty = add_struct(&mut table, "Handle", vec![("fd", TypeId::I32)], false);
    let res_sym = table.symbols.intern("Handle");
    let tup4_ty = table.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32, TypeId::BOOL, res_ty, TypeId::U8],
        elem_offsets: vec![0, 4, 8, 16],
        size_bytes: 24,
        align_bytes: 8,
        is_copy: false,
        span: sp(),
    });

    let i1 = push_expr(&mut table, ExprView::IntLit(10));
    let b1 = push_expr(&mut table, ExprView::BoolLit(true));
    let fd_lit = push_expr(&mut table, ExprView::IntLit(3));
    let (h_ls, h_ll) = table.pod.push_expr_list(&[fd_lit]);
    let h_init = push_expr(
        &mut table,
        ExprView::StructInit {
            struct_name: res_sym,
            list_start: h_ls,
            list_len: h_ll,
        },
    );
    let u1 = push_expr(&mut table, ExprView::IntLit(7));
    let (t_ls, t_ll) = table.pod.push_expr_list(&[i1, b1, h_init, u1]);
    let tup_lit = push_expr(
        &mut table,
        ExprView::TupleLit {
            list_start: t_ls,
            list_len: t_ll,
        },
    );

    let inf = infer_tuple_lit_type(&table, &[i1, b1, h_init, u1], &mut |eid| {
        if eid == i1 {
            Some(TypeId::I32)
        } else if eid == b1 {
            Some(TypeId::BOOL)
        } else if eid == h_init {
            Some(res_ty)
        } else {
            Some(TypeId::U8)
        }
    });
    assert_eq!(inf, Some(tup4_ty));
    assert_eq!(infer_tuple_lit_type(&table, &[], &mut |_| None), Some(TypeId::UNIT));

    let t_sym = table.symbols.intern("t");
    let f0 = table.symbols.intern("0");
    let f2 = table.symbols.intern("2");
    let f3 = table.symbols.intern("3");
    let f4 = table.symbols.intern("4");
    let tv1 = push_expr(&mut table, ExprView::Var(t_sym));
    let get2_a = push_expr(&mut table, ExprView::FieldAccess { base: tv1, field: f2 });
    let tv2 = push_expr(&mut table, ExprView::Var(t_sym));
    let get0 = push_expr(&mut table, ExprView::FieldAccess { base: tv2, field: f0 });
    let tv3 = push_expr(&mut table, ExprView::Var(t_sym));
    let get3 = push_expr(&mut table, ExprView::FieldAccess { base: tv3, field: f3 });
    let tv4 = push_expr(&mut table, ExprView::Var(t_sym));
    let get2_b = push_expr(&mut table, ExprView::FieldAccess { base: tv4, field: f2 });
    let tv5 = push_expr(&mut table, ExprView::Var(t_sym));
    let get_oob = push_expr(&mut table, ExprView::FieldAccess { base: tv5, field: f4 });

    let a_sym = table.symbols.intern("a");
    let b_sym = table.symbols.intern("b");
    let c_sym = table.symbols.intern("c");
    let d_sym = table.symbols.intern("d");
    let e_sym = table.symbols.intern("e");

    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: t_sym, mutable: true, ty: tup4_ty, init: tup_lit }, sp()),
            (StmtView::Let { name: a_sym, mutable: false, ty: res_ty, init: get2_a }, sp()),
            (StmtView::Let { name: b_sym, mutable: false, ty: TypeId::I32, init: get0 }, sp()),
            (StmtView::Let { name: c_sym, mutable: false, ty: TypeId::U8, init: get3 }, sp()),
            (StmtView::Let { name: d_sym, mutable: false, ty: res_ty, init: get2_b }, sp()),
            (StmtView::Let { name: e_sym, mutable: false, ty: TypeId::I32, init: get_oob }, sp()),
        ],
    );
    let rep = SemaAnalyzer::analyze(&table);
    assert!(has_code(&rep.diagnostics, "E0382"), "expected E0382 on moved tuple element .2: {:?}", rep.diagnostics);
    assert!(has_code(&rep.diagnostics, "E0609"), "expected E0609 on out-of-bounds tuple field .4: {:?}", rep.diagnostics);
}

#[test]
fn test_d4_extended_match_patterns_guards_and_exhaustiveness() {
    let mut table = AstTable::default();
    let tup2_ty = table.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::BOOL, TypeId::I32],
        elem_offsets: vec![0, 4],
        size_bytes: 8,
        align_bytes: 4,
        is_copy: true,
        span: sp(),
    });
    let x_sym = table.symbols.intern("x");
    let y_sym = table.symbols.intern("y");
    let pair_sym = table.symbols.intern("pair");

    let sp1 = Span::new(100, 120);
    let sp2 = Span::new(121, 140);
    let sp3 = Span::new(141, 160);

    let x_ref = push_expr(&mut table, ExprView::Var(x_sym));
    let zero = push_expr(&mut table, ExprView::IntLit(0));
    let guard_ok = push_expr(&mut table, ExprView::Binary { op: BinaryOp::Gt, lhs: x_ref, rhs: zero });
    let arm_body1 = push_expr(&mut table, ExprView::Var(x_sym));
    let arm_body2 = push_expr(&mut table, ExprView::IntLit(1));
    let arm_body3 = push_expr(&mut table, ExprView::IntLit(2));

    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp1,
        guard: Some(guard_ok),
        pat: MatchPatKind::Tuple(vec![
            MatchPatKind::BoolLit(true),
            MatchPatKind::Binding(x_sym),
        ]),
    });
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp2,
        guard: None,
        pat: MatchPatKind::Tuple(vec![
            MatchPatKind::BoolLit(true),
            MatchPatKind::Range { start: 0, end: 10, inclusive: true },
        ]),
    });
    let sp2b = Span::new(161, 180);
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp2b,
        guard: None,
        pat: MatchPatKind::Tuple(vec![
            MatchPatKind::BoolLit(true),
            MatchPatKind::Wildcard,
        ]),
    });
    table.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp3,
        guard: None,
        pat: MatchPatKind::Or(vec![
            MatchPatKind::Tuple(vec![MatchPatKind::BoolLit(false), MatchPatKind::IntLit(0)]),
            MatchPatKind::Tuple(vec![MatchPatKind::BoolLit(false), MatchPatKind::Wildcard]),
        ]),
    });

    let arms_ok = vec![
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: arm_body1,
            span: sp1,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: arm_body2,
            span: sp2,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: arm_body2,
            span: sp2b,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: arm_body3,
            span: sp3,
        },
    ];
    let (arm_start, arm_count) = table.pod.push_match_arms(&arms_ok);
    let scrut = push_expr(&mut table, ExprView::Var(pair_sym));
    let m_ok = push_expr(
        &mut table,
        ExprView::Match {
            scrutinee: scrut,
            arm_start,
            arm_count,
        },
    );

    let mut t_good = table.clone();
    add_test_fn(
        &mut t_good,
        "good_match",
        vec![(pair_sym, tup2_ty)],
        TypeId::I32,
        false,
        vec![(StmtView::Return(m_ok), sp())],
    );
    let rep_ok = SemaAnalyzer::analyze(&t_good);
    assert!(rep_ok.is_ok(), "valid extended tuple+guard+or match failed: {:?}", rep_ok.diagnostics);

    // Negative: non-bool guard (E0308), mismatched or-pattern bindings (E0408), inverted range (E0030),
    // and non-exhaustive match when only guarded arm exists for `true` (E0004).
    let mut t_bad = AstTable::default();
    let p_bad = t_bad.symbols.intern("p");
    let bad_guard = push_expr(&mut t_bad, ExprView::IntLit(42));
    let b_sp1 = Span::new(200, 220);
    let b_sp2 = Span::new(221, 240);
    let b_body = push_expr(&mut t_bad, ExprView::IntLit(0));
    t_bad.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: b_sp1,
        guard: Some(bad_guard),
        pat: MatchPatKind::Or(vec![
            MatchPatKind::Binding(y_sym),
            MatchPatKind::Range { start: 10, end: 2, inclusive: true },
        ]),
    });
    t_bad.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: b_sp2,
        guard: None,
        pat: MatchPatKind::IntLit(1),
    });
    let bad_arms = vec![
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: b_body,
            span: b_sp1,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            is_wildcard: false,
            body: b_body,
            span: b_sp2,
        },
    ];
    let (bas, bac) = t_bad.pod.push_match_arms(&bad_arms);
    let scrut_bad = push_expr(&mut t_bad, ExprView::Var(p_bad));
    let m_bad = push_expr(
        &mut t_bad,
        ExprView::Match {
            scrutinee: scrut_bad,
            arm_start: bas,
            arm_count: bac,
        },
    );
    add_test_fn(
        &mut t_bad,
        "bad_match",
        vec![(p_bad, TypeId::I32)],
        TypeId::I32,
        false,
        vec![(StmtView::Return(m_bad), sp())],
    );
    let rep_bad = SemaAnalyzer::analyze(&t_bad);
    assert!(has_code(&rep_bad.diagnostics, "E0308"), "expected E0308 for non-bool guard: {:?}", rep_bad.diagnostics);
    assert!(has_code(&rep_bad.diagnostics, "E0408"), "expected E0408 for inconsistent `|` bindings: {:?}", rep_bad.diagnostics);
    assert!(has_code(&rep_bad.diagnostics, "E0030"), "expected E0030 for inverted range: {:?}", rep_bad.diagnostics);
    assert!(has_code(&rep_bad.diagnostics, "E0004"), "expected E0004 for non-exhaustive integer match: {:?}", rep_bad.diagnostics);
    let _ = check_extended_match;
}

#[test]
fn test_d4_let_else_divergence_and_outer_bindings() {
    let mut table = AstTable::default();
    let opt_ty = push_option_enum(&mut table, TypeId::I32);
    let opt_sym = table.symbols.intern("Option");
    let some_sym = table.symbols.intern("Some");
    let val_sym = table.symbols.intern("val");
    let opt_var = table.symbols.intern("opt");

    let ret_zero = push_expr(&mut table, ExprView::IntLit(0));
    let (es, el) = table.pod.push_stmts(&[(StmtView::Return(ret_zero), sp())]);
    let opt_init = push_expr(&mut table, ExprView::Var(opt_var));
    let le_ok = table.cold.push_let_else(LetElseMeta {
        pat: MatchPatKind::Variant {
            enum_name: opt_sym,
            variant_name: some_sym,
            subpats: vec![MatchPatKind::Binding(val_sym)],
        },
        init: opt_init,
        else_start: es,
        else_len: el,
        span: sp(),
    });
    let val_use = push_expr(&mut table, ExprView::Var(val_sym));
    add_test_fn(
        &mut table,
        "good_let_else",
        vec![(opt_var, opt_ty)],
        TypeId::I32,
        false,
        vec![
            (StmtView::LetElse(le_ok), sp()),
            (StmtView::Return(val_use), sp()),
        ],
    );
    let rep_ok = SemaAnalyzer::analyze(&table);
    assert!(rep_ok.is_ok(), "diverging let-else must bind `val` in outer scope: {:?}", rep_ok.diagnostics);

    // Non-diverging `else` block -> E0308.
    let mut t_bad = AstTable::default();
    let opt_ty_b = push_option_enum(&mut t_bad, TypeId::I32);
    let opt_sym_b = t_bad.symbols.intern("Option");
    let some_sym_b = t_bad.symbols.intern("Some");
    let val_b = t_bad.symbols.intern("val");
    let opt_b = t_bad.symbols.intern("opt");
    let dummy_sym = t_bad.symbols.intern("tmp");
    let one = push_expr(&mut t_bad, ExprView::IntLit(1));
    let (bes, bel) = t_bad.pod.push_stmts(&[(
        StmtView::Let {
            name: dummy_sym,
            mutable: false,
            ty: TypeId::I32,
            init: one,
        },
        sp(),
    )]);
    let opt_init_b = push_expr(&mut t_bad, ExprView::Var(opt_b));
    let le_bad = t_bad.cold.push_let_else(LetElseMeta {
        pat: MatchPatKind::Variant {
            enum_name: opt_sym_b,
            variant_name: some_sym_b,
            subpats: vec![MatchPatKind::Binding(val_b)],
        },
        init: opt_init_b,
        else_start: bes,
        else_len: bel,
        span: sp(),
    });
    add_test_fn(
        &mut t_bad,
        "bad_let_else",
        vec![(opt_b, opt_ty_b)],
        TypeId::UNIT,
        false,
        vec![(StmtView::LetElse(le_bad), sp())],
    );
    let rep_bad = SemaAnalyzer::analyze(&t_bad);
    assert!(has_code(&rep_bad.diagnostics, "E0308"), "non-diverging else in let-else must emit E0308: {:?}", rep_bad.diagnostics);
}

#[test]
fn test_d4_fn_mut_captures_nll_and_dyn_impl_calls() {
    // 1. Box<dyn FnMut(i32) -> i32> mutable capture with Polonius NLL release + E0596 on immutable Box.
    let mut table = AstTable::default();
    let fnmut_sym = table.symbols.intern("FnMut");
    let output_sym = table.symbols.intern("Output");
    let tup1_i32 = table.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32],
        elem_offsets: vec![0],
        size_bytes: 4,
        align_bytes: 4,
        is_copy: true,
        span: sp(),
    });
    let dyn_fnmut = table.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: fnmut_sym,
        trait_args: vec![tup1_i32],
        assoc_bindings: vec![AssocBindingSpec {
            name: output_sym,
            ty: TypeId::I32,
            span: sp(),
        }],
        auto_bounds: Vec::new(),
        lifetime_bound: None,
        span: sp(),
    });
    let box_dyn_fnmut = add_box_struct(&mut table, "dyn_FnMut", dyn_fnmut);
    assert!(is_any_callable_type(&table, box_dyn_fnmut));

    let count_sym = table.symbols.intern("count");
    let cb_sym = table.symbols.intern("cb");
    let (cidx, cl_ty) = push_test_closure(
        &mut table,
        0,
        ClosureFnKind::FnMut,
        vec![TypeId::I32],
        TypeId::I32,
        vec![ClosureCaptureSpec {
            name: count_sym,
            ty: TypeId::I32,
            mode: CaptureMode::ByMutRef,
            field_idx: 0,
            span: sp(),
        }],
    );
    let cl_expr = push_expr(
        &mut table,
        ExprView::Closure {
            closure_idx: cidx,
            env_init: ExprId::NONE,
            is_move: false,
        },
    );
    let _box_cl = add_box_struct(&mut table, "cl", cl_ty);
    let box_new_raw = push_call(&mut table, "Box::new", &[cl_expr], sp());
    let vt_idx = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_cl_FnMut".to_string(),
        concrete_ty: cl_ty,
        dyn_ty: box_dyn_fnmut,
        trait_name: fnmut_sym,
        drop_fn_name: None,
        method_fn_names: Vec::new(),
        concrete_size: 8,
        concrete_align: 8,
        span: sp(),
    });
    let box_new_call = push_expr(
        &mut table,
        ExprView::DynCoerce {
            expr: box_new_raw,
            vtable_spec_idx: vt_idx,
            is_mut: true,
        },
    );
    let zero = push_expr(&mut table, ExprView::IntLit(0));
    let one = push_expr(&mut table, ExprView::IntLit(1));
    let two = push_expr(&mut table, ExprView::IntLit(2));
    let cb_var1 = push_expr(&mut table, ExprView::Var(cb_sym));
    let (ls1, ac1) = table.pod.push_expr_list(&[one]);
    let invoke1 = push_expr(
        &mut table,
        ExprView::FnPtrCall {
            fn_expr: cb_var1,
            list_start: ls1,
            arg_count: ac1,
        },
    );
    let cb_var2 = push_expr(&mut table, ExprView::Var(cb_sym));
    let (ls2, ac2) = table.pod.push_expr_list(&[two]);
    let invoke2 = push_expr(
        &mut table,
        ExprView::FnPtrCall {
            fn_expr: cb_var2,
            list_start: ls2,
            arg_count: ac2,
        },
    );
    let count_read = push_expr(&mut table, ExprView::Var(count_sym));

    // Valid: `let mut cb = Box::new(|| ...); cb(1); cb(2); let r = count;` -> NLL releases after last call.
    let mut t_ok = table.clone();
    let r_sym = t_ok.symbols.intern("r");
    add_test_fn(
        &mut t_ok,
        "box_fnmut_nll_ok",
        vec![],
        TypeId::I32,
        false,
        vec![
            (StmtView::Let { name: count_sym, mutable: true, ty: TypeId::I32, init: zero }, sp()),
            (StmtView::Let { name: cb_sym, mutable: true, ty: box_dyn_fnmut, init: box_new_call }, sp()),
            (StmtView::Expr(invoke1), sp()),
            (StmtView::Expr(invoke2), sp()),
            (StmtView::Let { name: r_sym, mutable: false, ty: TypeId::I32, init: count_read }, sp()),
            (StmtView::Return(count_read), sp()),
        ],
    );
    let rep_ok = SemaAnalyzer::analyze(&t_ok);
    assert!(rep_ok.is_ok(), "Box<dyn FnMut> NLL capture should release after last use: {:?}", rep_ok.diagnostics);

    // Invalid: reading `count` between `cb(1)` and `cb(2)` -> E0503, and immutable `let cb` -> E0596.
    let mut t_err = table.clone();
    add_test_fn(
        &mut t_err,
        "box_fnmut_conflict_and_immut",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: count_sym, mutable: true, ty: TypeId::I32, init: zero }, sp()),
            (StmtView::Let { name: cb_sym, mutable: false, ty: box_dyn_fnmut, init: box_new_call }, sp()),
            (StmtView::Expr(invoke1), sp()),
            (StmtView::Expr(count_read), sp()),
            (StmtView::Expr(invoke2), sp()),
        ],
    );
    let rep_err = SemaAnalyzer::analyze(&t_err);
    assert!(has_code(&rep_err.diagnostics, "E0596"), "expected E0596 on immutable Box<dyn FnMut>: {:?}", rep_err.diagnostics);
    assert!(has_code(&rep_err.diagnostics, "E0503"), "expected E0503 reading mutably captured `count` while cb is live: {:?}", rep_err.diagnostics);

    // 2. `impl FnMut(i32) -> i32` parameter invocation.
    let mut t_impl = AstTable::default();
    let impl_fnmut = t_impl.cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
        bounds: vec![TraitBoundSpec {
            trait_name: t_impl.symbols.intern("FnMut"),
            type_args: vec![TypeId::I32],
            assoc_bindings: vec![AssocBindingSpec {
                name: t_impl.symbols.intern("Output"),
                ty: TypeId::I32,
                span: sp(),
            }],
            higher_ranked_lifetimes: Vec::new(),
            is_negative: false,
            is_maybe: false,
            span: sp(),
        }],
        lifetime_bounds: Vec::new(),
        resolved_ty: None,
        is_return_position: false,
        span: sp(),
    });
    let f_p = t_impl.symbols.intern("f");
    let f_v = push_expr(&mut t_impl, ExprView::Var(f_p));
    let arg_e = push_expr(&mut t_impl, ExprView::IntLit(5));
    let (ils, iac) = t_impl.pod.push_expr_list(&[arg_e]);
    let impl_call = push_expr(
        &mut t_impl,
        ExprView::FnPtrCall {
            fn_expr: f_v,
            list_start: ils,
            arg_count: iac,
        },
    );
    add_test_fn(
        &mut t_impl,
        "call_impl_fnmut",
        vec![(f_p, impl_fnmut)],
        TypeId::I32,
        false,
        vec![(StmtView::Return(impl_call), sp())],
    );
    t_impl.set_fn_param_muts(0, vec![true]);
    let rep_impl = SemaAnalyzer::analyze(&t_impl);
    assert!(rep_impl.is_ok(), "mutable impl FnMut call should pass: {:?}", rep_impl.diagnostics);
    let _ = cl_ty;
}

#[test]
fn test_d4_box_dyn_coerce_and_where_clauses() {
    let mut table = AstTable::default();
    let (tr_draw, m_draw) = register_simple_trait(&mut table, "Draw", "draw", Some(BorrowKind::Shared), TypeId::I32);
    let (tr_other, _) = register_simple_trait(&mut table, "Other", "other", Some(BorrowKind::Mutable), TypeId::UNIT);

    let good_ty = add_struct(&mut table, "Widget", vec![("w", TypeId::I32)], true);
    let good_name = table.symbols.intern("Widget");
    register_impl_for(&mut table, tr_draw, good_ty, good_name, vec![m_draw]);

    let bad_ty = add_struct(&mut table, "Plain", vec![("v", TypeId::I32)], true);
    let box_good = add_box_struct(&mut table, "Widget", good_ty);
    let box_bad = add_box_struct(&mut table, "Plain", bad_ty);

    let dyn_draw = table.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: tr_draw,
        trait_args: Vec::new(),
        assoc_bindings: Vec::new(),
        auto_bounds: Vec::new(),
        lifetime_bound: None,
        span: sp(),
    });
    let dyn_other = table.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: tr_other,
        trait_args: Vec::new(),
        assoc_bindings: Vec::new(),
        auto_bounds: Vec::new(),
        lifetime_bound: None,
        span: sp(),
    });
    let box_dyn_draw = add_box_struct(&mut table, "dyn_Draw", dyn_draw);
    let box_dyn_other = add_box_struct(&mut table, "dyn_Other", dyn_other);

    let bg_sym = table.symbols.intern("bg");
    let bb_sym = table.symbols.intern("bb");
    let o1_sym = table.symbols.intern("o1");
    let o2_sym = table.symbols.intern("o2");
    let o3_sym = table.symbols.intern("o3");
    let e_bg = push_expr(&mut table, ExprView::Var(bg_sym));
    let e_bb = push_expr(&mut table, ExprView::Var(bb_sym));

    add_test_fn(
        &mut table,
        "box_dyn_assigns",
        vec![(bg_sym, box_good), (bb_sym, box_bad)],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: o1_sym, mutable: false, ty: box_dyn_draw, init: e_bg }, sp()),
            (StmtView::Let { name: o2_sym, mutable: false, ty: box_dyn_draw, init: e_bb }, sp()),
            (StmtView::Let { name: o3_sym, mutable: false, ty: box_dyn_other, init: e_bg }, sp()),
        ],
    );
    let rep = SemaAnalyzer::analyze(&table);
    let e0277_cnt = rep.diagnostics.iter().filter(|d| d.code == "E0277").count();
    assert!(e0277_cnt >= 2, "expected E0277 for Box<Plain> -> Box<dyn Draw> and Box<Widget> -> Box<dyn Other>: {:?}", rep.diagnostics);

    // Test `where Box<T>: Send` resolution via `verify_call_trait_bounds`.
    let mut t_where = AstTable::default();
    let send_sym = t_where.symbols.intern("Send");
    let t_sym = t_where.symbols.intern("T");
    let rc_ty = add_struct(&mut t_where, "Rc__i32", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, false))], false);
    let box_t_ty = add_box_struct(&mut t_where, "T", TypeId::GENERIC_T);
    let box_i32_ty = add_box_struct(&mut t_where, "i32", TypeId::I32);
    let box_rc_ty = add_box_struct(&mut t_where, "Rc_i32", rc_ty);
    let p_sym = t_where.symbols.intern("b");
    let fn_idx = add_fn_ret(&mut t_where, "send_box", vec![(p_sym, box_t_ty)], TypeId::UNIT, vec![]);
    t_where.functions[fn_idx].is_generic = true;
    t_where.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: fn_idx as u32,
        generic_params: vec![GenericParamSpec {
            name: t_sym,
            kind: GenericParamKind::Type,
            is_maybe_unsized: false,
            bounds: Vec::new(),
            default_ty: None,
            span: sp(),
        }],
        where_clauses: vec![WherePredicateSpec {
            target_ty: box_t_ty,
            target_name: SymbolId::NONE,
            bounds: vec![make_bound(send_sym)],
            lifetime_bounds: Vec::new(),
            hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));
    let mut rep_w_ok = SemaReport::default();
    verify_call_trait_bounds(&t_where, fn_idx, &[Some(box_i32_ty)], sp(), &mut rep_w_ok);
    assert!(rep_w_ok.is_ok(), "Box<i32> must satisfy Send: {:?}", rep_w_ok.diagnostics);

    let mut rep_w_bad = SemaReport::default();
    verify_call_trait_bounds(&t_where, fn_idx, &[Some(box_rc_ty)], sp(), &mut rep_w_bad);
    assert!(has_code(&rep_w_bad.diagnostics, "E0277"), "Box<Rc<i32>> must fail Send: {:?}", rep_w_bad.diagnostics);
    let _ = VTableMeta {
        symbol_name: String::new(),
        concrete_ty: TypeId::UNIT,
        dyn_ty: TypeId::UNIT,
        trait_name: SymbolId::NONE,
        drop_fn_name: None,
        method_fn_names: Vec::new(),
        concrete_size: 0,
        concrete_align: 0,
        span: sp(),
    };
}

#[test]
fn test_d4_real_world_std_methods_and_traits() {
    for callee in [
        "BTreeMap::new",
        "BTreeMap::insert",
        "BTreeMap::get",
        "BTreeSet::new",
        "BTreeSet::insert",
        "VecDeque::new",
        "VecDeque::push_back",
        "VecDeque::pop_front",
        "Path::new",
        "Path::join",
        "PathBuf::from",
        "PathBuf::push",
        "fs::read_dir",
        "env::var",
        "Command::new",
        "Command::arg",
        "slice::sort",
        "slice::sort_by_key",
        "slice::split",
        "slice::windows",
        "slice::chunks",
        "slice::binary_search",
        "str::lines",
        "str::split",
        "str::strip_prefix",
        "str::contains",
        "str::replace",
        "str::chars",
        "Iterator::enumerate",
        "Iterator::zip",
        "Iterator::any",
        "Iterator::all",
        "Iterator::filter_map",
        "Iterator::collect",
    ] {
        assert!(is_std_builtin_callee(callee), "missing D4 std callee `{}`", callee);
    }

    let mut table = AstTable::default();
    let btree_ty = add_struct(
        &mut table,
        "BTreeMap__String__i32",
        vec![("key_marker", TypeId::raw_ptr_of(TypeId::STRING, false))],
        false,
    );
    let bset_ty = add_struct(
        &mut table,
        "BTreeSet__i32",
        vec![("elem_marker", TypeId::raw_ptr_of(TypeId::I32, false))],
        false,
    );
    let deq_ty = add_struct(
        &mut table,
        "VecDeque__i32",
        vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))],
        false,
    );
    let path_ty = add_struct(&mut table, "Path", vec![], false);
    let pathbuf_ty = add_struct(&mut table, "PathBuf", vec![], false);
    let res_ok_ty = push_result_enum(&mut table, "__Result_Vec_i32_i32", TypeId::VEC_I32, TypeId::I32);

    let env = ParamEnv::empty();
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, btree_ty), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Clone, bset_ty), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sync, deq_ty), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sized, path_ty), AutoTraitOutcome::Unsatisfied(_)));
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Clone, pathbuf_ty), AutoTraitOutcome::Satisfied);

    let from_iter_sym = table.symbols.intern("FromIterator");
    let ord_sym = table.symbols.intern("Ord");
    let t_gp = table.symbols.intern("T");
    let check_bound = |tbl: &mut AstTable, name: &str, ty: TypeId, tr_sym: SymbolId| {
        let p = tbl.symbols.intern("x");
        let fi = add_fn_ret(tbl, name, vec![(p, TypeId::GENERIC_T)], TypeId::UNIT, vec![]);
        tbl.functions[fi].is_generic = true;
        tbl.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
            fn_idx: fi as u32,
            generic_params: vec![GenericParamSpec {
                name: t_gp,
                kind: GenericParamKind::Type,
                is_maybe_unsized: false,
                bounds: vec![make_bound(tr_sym)],
                default_ty: None,
                span: sp(),
            }],
            where_clauses: Vec::new(),
            span: sp(),
        }));
        let mut r = SemaReport::default();
        verify_call_trait_bounds(tbl, fi, &[Some(ty)], sp(), &mut r);
        r
    };
    assert!(check_bound(&mut table, "fi_res", res_ok_ty, from_iter_sym).is_ok());
    assert!(check_bound(&mut table, "fi_bset", bset_ty, from_iter_sym).is_ok());
    assert!(check_bound(&mut table, "ord_pb", pathbuf_ty, ord_sym).is_ok());

    // Higher-order std checks: `sort_by_key` with `f64` key -> E0277 (!Ord), `Iterator::any` with `i32` return -> E0308.
    let (bad_key_cidx, _) = push_test_closure(
        &mut table,
        0,
        ClosureFnKind::FnMut,
        vec![TypeId::I32],
        TypeId::F64,
        Vec::new(),
    );
    let (bad_pred_cidx, _) = push_test_closure(
        &mut table,
        1,
        ClosureFnKind::FnMut,
        vec![TypeId::I32],
        TypeId::I32,
        Vec::new(),
    );
    let v_sym = table.symbols.intern("v");
    let v_var = push_expr(&mut table, ExprView::Var(v_sym));
    let c_key = push_expr(&mut table, ExprView::Closure { closure_idx: bad_key_cidx, env_init: ExprId::NONE, is_move: false });
    let c_pred = push_expr(&mut table, ExprView::Closure { closure_idx: bad_pred_cidx, env_init: ExprId::NONE, is_move: false });
    let sort_call = push_call(&mut table, "slice::sort_by_key", &[v_var, c_key], sp());
    let any_call = push_call(&mut table, "Iterator::any", &[v_var, c_pred], sp());
    add_test_fn(
        &mut table,
        "std_higher_order_checks",
        vec![(v_sym, TypeId::VEC_I32)],
        TypeId::UNIT,
        false,
        vec![(StmtView::Expr(sort_call), sp()), (StmtView::Expr(any_call), sp())],
    );
    let fn_idx_ho = table.functions.len() - 1;
    table.set_fn_param_muts(fn_idx_ho, vec![true]);
    let rep_ho = SemaAnalyzer::analyze(&table);
    assert!(has_code(&rep_ho.diagnostics, "E0277"), "sort_by_key returning f64 must fail Ord bound (E0277): {:?}", rep_ho.diagnostics);
    assert!(has_code(&rep_ho.diagnostics, "E0308"), "Iterator::any returning i32 must emit E0308: {:?}", rep_ho.diagnostics);
}
