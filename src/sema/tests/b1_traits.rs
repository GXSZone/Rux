use crate::core::cold_meta::{TraitExtEntry};
use super::{
    add_fn_ret, AstTable, BorrowKind, ExprView, FunctionDef, Span, StmtView, StructDef,
    StructFieldDef, SymbolId, TraitImplDef, TypeId, SemaAnalyzer,
};
use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, AssocTypeSpec, FnTraitBoundsMeta, GenericParamKind,
    GenericParamSpec, TraitBoundSpec, TraitDefExt, TraitImplExt, TraitMethodSig,
    WherePredicateSpec,
};
use crate::core::pod_ast::TraitDef;
use crate::sema::trait_sys::auto_traits::{satisfies_marker, AutoTraitKind, AutoTraitOutcome};
use crate::sema::trait_sys::projection::normalize_type;
use crate::sema::trait_sys::solver::{SolveResult, TraitSolver};
use crate::sema::trait_sys::{normalize_and_record_projections, verify_trait_impls, ParamEnv};

fn sp() -> Span {
    Span::new(10, 30)
}

fn make_struct(table: &mut AstTable, name: &str, fields: Vec<(&str, TypeId)>, is_copy: bool) -> TypeId {
    let sname = table.symbols.intern(name);
    let mut struct_fields = Vec::new();
    let mut off = 0u32;
    let mut slot = 0u32;
    for (fname, fty) in fields {
        let fsym = table.symbols.intern(fname);
        struct_fields.push(StructFieldDef {
            name: fsym,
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
        fields: struct_fields,
        size_bytes: off.max(4),
        align_bytes: 8,
        total_slots: slot.max(1),
        is_copy,
        span: sp(),
    });
    TypeId::struct_type(idx as u32)
}

fn simple_bound(table: &mut AstTable, name: &str) -> TraitBoundSpec {
    TraitBoundSpec {
        trait_name: table.symbols.intern(name),
        type_args: Vec::new(),
        assoc_bindings: Vec::new(),
        higher_ranked_lifetimes: Vec::new(),
        is_negative: false,
        is_maybe: false,
        span: sp(),
    }
}

fn generic_param_t(table: &mut AstTable, bounds: Vec<TraitBoundSpec>, is_maybe_unsized: bool) -> GenericParamSpec {
    GenericParamSpec {
        name: table.symbols.intern("T"),
        kind: GenericParamKind::Type,
        is_maybe_unsized,
        bounds,
        default_ty: None,
        span: sp(),
    }
}

fn add_local_trait(
    table: &mut AstTable,
    name: &str,
    required_methods: Vec<&str>,
    default_methods: Vec<&str>,
    assoc_types: Vec<AssocTypeSpec>,
    super_traits: Vec<TraitBoundSpec>,
) -> SymbolId {
    let tsym = table.symbols.intern(name);
    let req_syms: Vec<SymbolId> = required_methods
        .iter()
        .map(|m| table.symbols.intern(m))
        .collect();
    let trait_idx = table.traits.len() as u32;
    table.traits.push(TraitDef {
        name: tsym,
        name_span: sp(),
        required_methods: req_syms.clone(),
        span: sp(),
    });
    let mut methods = Vec::new();
    for m in req_syms {
        methods.push(TraitMethodSig {
            name: m,
            generic_params: Vec::new(),
            receiver_borrow: Some(BorrowKind::Shared),
            takes_self_value: false,
            param_names: Vec::new(),
            param_types: Vec::new(),
            return_ty: TypeId::UNIT,
            where_clauses: Vec::new(),
            default_body_tokens: None,
            is_unsafe: false,
            span: sp(),
        });
    }
    for dm in default_methods {
        methods.push(TraitMethodSig {
            name: table.symbols.intern(dm),
            generic_params: Vec::new(),
            receiver_borrow: Some(BorrowKind::Shared),
            takes_self_value: false,
            param_names: Vec::new(),
            param_types: Vec::new(),
            return_ty: TypeId::UNIT,
            where_clauses: Vec::new(),
            default_body_tokens: Some("{ }".to_string()),
            is_unsafe: false,
            span: sp(),
        });
    }
    table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
        trait_idx,
        name: tsym,
        generic_params: Vec::new(),
        super_traits,
        where_clauses: Vec::new(),
        assoc_types,
        methods,
        is_unsafe: false,
        is_auto: false,
        span: sp(),
    }));
    tsym
}

fn add_trait_impl_ext_entry(
    table: &mut AstTable,
    trait_name: SymbolId,
    target_ty: TypeId,
    target_name: SymbolId,
    trait_args: Vec<TypeId>,
    generic_params: Vec<GenericParamSpec>,
    where_clauses: Vec<WherePredicateSpec>,
    assoc_types: Vec<AssocTypeSpec>,
    implemented_methods: Vec<SymbolId>,
    is_negative: bool,
) -> u32 {
    let impl_idx = table.trait_impls.len() as u32;
    table.trait_impls.push(TraitImplDef {
        trait_name,
        struct_name: target_name,
        implemented_methods,
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
        impl_idx,
        trait_name,
        trait_args,
        target_ty,
        target_name,
        generic_params,
        where_clauses,
        assoc_types,
        is_negative,
        is_unsafe: false,
        span: sp(),
    }));
    impl_idx
}

#[test]
fn test_b1_e0046_missing_required_methods_and_assoc_types_with_default_fallback() {
    let mut table = AstTable::default();
    let item_sym = table.symbols.intern("Item");
    let def_assoc_sym = table.symbols.intern("DefaultOut");
    let foo_ty = make_struct(&mut table, "Foo", vec![("x", TypeId::I32)], true);
    let foo_sym = table.symbols.intern("Foo");
    let bar_ty = make_struct(&mut table, "Bar", vec![("y", TypeId::I32)], true);
    let bar_sym = table.symbols.intern("Bar");

    let tr_sym = add_local_trait(
        &mut table,
        "Worker",
        vec!["run"],
        vec!["helper"],
        vec![
            AssocTypeSpec {
                name: item_sym,
                generic_params: Vec::new(),
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: None,
                span: sp(),
            },
            AssocTypeSpec {
                name: def_assoc_sym,
                generic_params: Vec::new(),
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: Some(TypeId::BOOL),
                assigned_ty: None,
                span: sp(),
            },
        ],
        Vec::new(),
    );

    // Valid impl for Foo: provides `run` and `type Item = i64`; omits defaulted `helper` and `DefaultOut`.
    let run_sym = table.symbols.intern("run");
    add_trait_impl_ext_entry(
        &mut table,
        tr_sym,
        foo_ty,
        foo_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: item_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: Some(TypeId::I64),
            span: sp(),
        }],
        vec![run_sym],
        false,
    );
    let ok_diags = verify_trait_impls(&table);
    assert!(ok_diags.is_empty(), "Expected no diagnostics for valid impl, got: {:?}", ok_diags);

    // Invalid impl for Bar: missing both `run` and `type Item`.
    add_trait_impl_ext_entry(
        &mut table,
        tr_sym,
        bar_ty,
        bar_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    let err_diags = verify_trait_impls(&table);
    let e0046 = err_diags
        .iter()
        .find(|d| d.code == "E0046")
        .expect("Expected E0046 for missing method and associated type");
    assert!(e0046.message.contains("run") && e0046.message.contains("type Item"));
}

#[test]
fn test_b1_coherence_orphan_rules_e0117_and_e0210() {
    // 1. E0117: Foreign trait `Clone` implemented for foreign type `i32`.
    let mut t1 = AstTable::default();
    let clone_sym = t1.symbols.intern("Clone");
    let i32_sym = t1.symbols.intern("i32");
    add_trait_impl_ext_entry(
        &mut t1,
        clone_sym,
        TypeId::I32,
        i32_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    let d1 = verify_trait_impls(&t1);
    assert!(d1.iter().any(|d| d.code == "E0117"), "Expected E0117 for impl Clone for i32, got: {:?}", d1);

    // 2. E0210: Foreign trait `Clone` implemented for uncovered generic `T` and `Vec<T>`.
    let mut t2 = AstTable::default();
    let clone2 = t2.symbols.intern("Clone");
    let t_sym = t2.symbols.intern("T");
    let gp2 = generic_param_t(&mut t2, Vec::new(), false);
    add_trait_impl_ext_entry(
        &mut t2,
        clone2,
        TypeId::GENERIC_T,
        t_sym,
        Vec::new(),
        vec![gp2],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    let d2 = verify_trait_impls(&t2);
    assert!(d2.iter().any(|d| d.code == "E0210"), "Expected E0210 for impl<T> Clone for T, got: {:?}", d2);

    // 3. E0210: `impl<T> From<LocalStruct> for T` (uncovered `T` precedes local arg).
    let mut t3 = AstTable::default();
    let local_ty = make_struct(&mut t3, "Local", vec![("a", TypeId::I32)], true);
    let from_sym = t3.symbols.intern("From");
    let t3_sym = t3.symbols.intern("T");
    let gp3 = generic_param_t(&mut t3, Vec::new(), false);
    add_trait_impl_ext_entry(
        &mut t3,
        from_sym,
        TypeId::GENERIC_T,
        t3_sym,
        vec![local_ty],
        vec![gp3],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    let d3 = verify_trait_impls(&t3);
    assert!(d3.iter().any(|d| d.code == "E0210"), "Expected E0210 for impl<T> From<Local> for T, got: {:?}", d3);

    // 4. Positive cases: local trait on i32, foreign trait on Local, &Local, Vec<Local>, From<T> for Local.
    let mut t_ok = AstTable::default();
    let loc_ty = make_struct(&mut t_ok, "LocalBox", vec![("v", TypeId::I32)], false);
    let loc_sym = t_ok.symbols.intern("LocalBox");
    let local_tr = add_local_trait(&mut t_ok, "MyLocal", Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let clone_ok = t_ok.symbols.intern("Clone");
    let partial_eq_ok = t_ok.symbols.intern("PartialEq");
    let debug_ok = t_ok.symbols.intern("Debug");
    let from_ok = t_ok.symbols.intern("From");
    let i32_ok = t_ok.symbols.intern("i32");

    // Local trait on primitive
    add_trait_impl_ext_entry(&mut t_ok, local_tr, TypeId::I32, i32_ok, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);
    // Foreign trait on `&LocalBox`
    add_trait_impl_ext_entry(&mut t_ok, clone_ok, TypeId::ref_of_elem(loc_ty, BorrowKind::Shared), SymbolId::NONE, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);
    // Foreign trait on `Vec<LocalBox>`
    add_trait_impl_ext_entry(&mut t_ok, partial_eq_ok, TypeId::vec_of(loc_ty), SymbolId::NONE, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);
    // Foreign trait `From<T> for LocalBox`
    let gp_ok = generic_param_t(&mut t_ok, Vec::new(), false);
    add_trait_impl_ext_entry(
        &mut t_ok,
        from_ok,
        loc_ty,
        loc_sym,
        vec![TypeId::GENERIC_T],
        vec![gp_ok],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    // Foreign trait `Debug<LocalBox> for i32`
    add_trait_impl_ext_entry(&mut t_ok, debug_ok, TypeId::I32, i32_ok, vec![loc_ty], Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);

    let d_ok = verify_trait_impls(&t_ok);
    assert!(d_ok.is_empty(), "Valid local/covered impls must pass coherence, got: {:?}", d_ok);
}

#[test]
fn test_b1_coherence_overlapping_impls_e0119() {
    // 1. Blanket impl `impl<T> LocalTr for T` conflicts with `impl LocalTr for Point`.
    let mut table = AstTable::default();
    let pt = make_struct(&mut table, "Point", vec![("x", TypeId::I32)], true);
    let pt_sym = table.symbols.intern("Point");
    let t_sym = table.symbols.intern("T");
    let tr = add_local_trait(&mut table, "LocalTr", Vec::new(), Vec::new(), Vec::new(), Vec::new());

    let gp_ov = generic_param_t(&mut table, Vec::new(), false);
    add_trait_impl_ext_entry(
        &mut table,
        tr,
        TypeId::GENERIC_T,
        t_sym,
        Vec::new(),
        vec![gp_ov],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    add_trait_impl_ext_entry(
        &mut table,
        tr,
        pt,
        pt_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        false,
    );
    let diags = verify_trait_impls(&table);
    let e0119 = diags
        .iter()
        .find(|d| d.code == "E0119")
        .expect("Expected E0119 for overlapping blanket and concrete impl");
    assert!(!e0119.labels.is_empty(), "E0119 should include causal label to first impl");

    // 2. Disjoint container/pointer/array impls must NOT trigger E0119.
    let mut disjoint = AstTable::default();
    let dtr = add_local_trait(&mut disjoint, "DisjointTr", Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for target in [
        TypeId::I32,
        TypeId::I64,
        TypeId::ref_of_elem(TypeId::I32, BorrowKind::Shared),
        TypeId::ref_of_elem(TypeId::I32, BorrowKind::Mutable),
        TypeId::raw_ptr_of(TypeId::I32, false),
        TypeId::raw_ptr_of(TypeId::I32, true),
        TypeId::array_of(TypeId::I32, 2),
        TypeId::array_of(TypeId::I32, 3),
    ] {
        add_trait_impl_ext_entry(
            &mut disjoint,
            dtr,
            target,
            SymbolId::NONE,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
        );
    }
    let d_ok = verify_trait_impls(&disjoint);
    assert!(d_ok.is_empty(), "Disjoint types must not conflict, got: {:?}", d_ok);
}

#[test]
fn test_b1_e0184_drop_forbids_copy() {
    // 1. Struct with `is_copy: true` + explicit `impl Drop` -> E0184.
    let mut t1 = AstTable::default();
    let s1 = make_struct(&mut t1, "BadCopyDrop", vec![("fd", TypeId::I32)], true);
    let s1_sym = t1.symbols.intern("BadCopyDrop");
    let drop_sym = t1.symbols.intern("Drop");
    add_trait_impl_ext_entry(&mut t1, drop_sym, s1, s1_sym, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);
    let d1 = verify_trait_impls(&t1);
    assert!(d1.iter().any(|d| d.code == "E0184"), "Expected E0184 when is_copy struct implements Drop, got: {:?}", d1);

    // 2. Struct with `set_struct_has_drop(0, true)` + explicit `impl Copy` -> E0184.
    let mut t2 = AstTable::default();
    let s2 = make_struct(&mut t2, "Guard", vec![("fd", TypeId::I32)], false);
    let s2_sym = t2.symbols.intern("Guard");
    t2.set_struct_has_drop(0, true);
    let copy_sym = t2.symbols.intern("Copy");
    add_trait_impl_ext_entry(&mut t2, copy_sym, s2, s2_sym, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), false);
    let d2 = verify_trait_impls(&t2);
    assert!(d2.iter().any(|d| d.code == "E0184"), "Expected E0184 when Drop struct has impl Copy, got: {:?}", d2);
}

#[test]
fn test_b1_auto_traits_lattice_negative_rules_and_builtin_markers() {
    let mut table = AstTable::default();
    let copy_struct = make_struct(&mut table, "CopyPair", vec![("a", TypeId::I32), ("b", TypeId::BOOL)], true);
    let ptr_struct = make_struct(
        &mut table,
        "RawHolder",
        vec![("p", TypeId::raw_ptr_of(TypeId::U8, true))],
        false,
    );
    let unsync_struct = make_struct(&mut table, "ManualUnsync", vec![("v", TypeId::I32)], false);
    let unsync_sym = table.symbols.intern("ManualUnsync");
    let sync_sym = table.symbols.intern("Sync");
    add_trait_impl_ext_entry(&mut table, sync_sym, unsync_struct, unsync_sym, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), true);

    let env = ParamEnv::empty();

    // Builtin primitive & container markers
    for ty in [TypeId::I32, TypeId::U64, TypeId::F64, TypeId::BOOL, TypeId::CHAR] {
        for k in [
            AutoTraitKind::Sized,
            AutoTraitKind::Copy,
            AutoTraitKind::Clone,
            AutoTraitKind::Send,
            AutoTraitKind::Sync,
        ] {
            assert_eq!(satisfies_marker(&table, &env, k, ty), AutoTraitOutcome::Satisfied);
        }
    }

    // String & Vec<i32>: Sized + Clone + Send + Sync, but !Copy
    for ty in [TypeId::STRING, TypeId::VEC_I32] {
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sized, ty), AutoTraitOutcome::Satisfied);
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Clone, ty), AutoTraitOutcome::Satisfied);
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, ty), AutoTraitOutcome::Satisfied);
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sync, ty), AutoTraitOutcome::Satisfied);
        assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Copy, ty), AutoTraitOutcome::Unsatisfied(_)));
    }

    // Raw pointers `*const T` / `*mut T` default `!Send + !Sync`, while `Copy + Clone + Sized`
    let raw_const = TypeId::raw_ptr_of(TypeId::I32, false);
    let raw_mut = TypeId::raw_ptr_of(TypeId::I32, true);
    for rp in [raw_const, raw_mut] {
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sized, rp), AutoTraitOutcome::Satisfied);
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Copy, rp), AutoTraitOutcome::Satisfied);
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Clone, rp), AutoTraitOutcome::Satisfied);
        assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, rp), AutoTraitOutcome::Unsatisfied(_)));
        assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sync, rp), AutoTraitOutcome::Unsatisfied(_)));
    }

    // Atomic* always Send + Sync, never Copy/Clone
    for at in [TypeId::ATOMIC_I32, TypeId::ATOMIC_BOOL, TypeId::atomic_ptr_of(TypeId::U8)] {
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, at), AutoTraitOutcome::Satisfied);
        assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sync, at), AutoTraitOutcome::Satisfied);
        assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Copy, at), AutoTraitOutcome::Unsatisfied(_)));
    }

    // Reference rules: `&T` requires `T: Sync`, `&mut T` requires `T: Send`
    let ref_unsync = TypeId::ref_of_elem(unsync_struct, BorrowKind::Shared);
    let mut_ref_unsync = TypeId::ref_of_elem(unsync_struct, BorrowKind::Mutable);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, ref_unsync), AutoTraitOutcome::Unsatisfied(_)));
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, mut_ref_unsync), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sync, mut_ref_unsync), AutoTraitOutcome::Unsatisfied(_)));

    // Struct lattice derivation
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Copy, copy_struct), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, copy_struct), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, ptr_struct), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sync, ptr_struct), AutoTraitOutcome::Unsatisfied(_)));

    // `?Sized` relaxation vs default `Sized`
    let gp_sized = generic_param_t(&mut table, Vec::new(), false);
    let sized_env = ParamEnv::from_fn_bounds(
        &table,
        &FnTraitBoundsMeta {
            fn_idx: 0,
            generic_params: vec![gp_sized],
            where_clauses: Vec::new(),
            span: sp(),
        },
    );
    let gp_unsized = generic_param_t(&mut table, Vec::new(), true);
    let unsized_env = ParamEnv::from_fn_bounds(
        &table,
        &FnTraitBoundsMeta {
            fn_idx: 1,
            generic_params: vec![gp_unsized],
            where_clauses: Vec::new(),
            span: sp(),
        },
    );
    assert_eq!(satisfies_marker(&table, &sized_env, AutoTraitKind::Sized, TypeId::GENERIC_T), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &unsized_env, AutoTraitKind::Sized, TypeId::GENERIC_T), AutoTraitOutcome::Unsatisfied(_)));
}

#[test]
fn test_b1_solver_call_bounds_e0277_supertraits_and_recursion_limit_e0275() {
    let mut table = AstTable::default();
    let send_bound = simple_bound(&mut table, "Send");
    let gp = generic_param_t(&mut table, vec![send_bound.clone()], false);

    // Generic function `fn spawn_task<T: Send>(v: T)` at fn_idx 0
    let v_sym = table.symbols.intern("v");
    let spawn_sym = table.symbols.intern("spawn_task");
    let (s0, l0) = table.pod.push_stmts(&[]);
    table.functions.push(FunctionDef {
        name: spawn_sym,
        name_span: sp(),
        params: vec![(v_sym, TypeId::GENERIC_T)],
        return_ty: TypeId::UNIT,
        is_generic: true,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: s0,
        stmt_len: l0,
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 0,
        generic_params: vec![gp],
        where_clauses: vec![WherePredicateSpec {
            target_ty: TypeId::GENERIC_T,
            target_name: table.symbols.intern("T"),
            bounds: vec![send_bound],
            lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));

    // Caller `bad_caller(p: *const i32)` calls `spawn_task(p)` -> E0277!
    let p_sym = table.symbols.intern("p");
    let vp = table.pod.push_expr(ExprView::Var(p_sym), sp());
    let (ls, lc) = table.pod.push_expr_list(&[vp]);
    let bad_call = table.pod.push_expr(
        ExprView::Call {
            callee: spawn_sym,
            list_start: ls,
            arg_count: lc,
        },
        sp(),
    );
    add_fn_ret(
        &mut table,
        "bad_caller",
        vec![(p_sym, TypeId::raw_ptr_of(TypeId::I32, false))],
        TypeId::UNIT,
        vec![(StmtView::Expr(bad_call), sp())],
    );
    let rep_bad = SemaAnalyzer::analyze(&table);
    assert!(
        rep_bad.diagnostics.iter().any(|d| d.code == "E0277"),
        "Expected E0277 when passing `*const i32` to `T: Send`, got: {:?}",
        rep_bad.diagnostics
    );

    // Valid caller passing `AtomicI32` & `Vec<String>` -> no E0277!
    let mut ok_table = table.clone();
    ok_table.functions.pop();
    let ok_p = ok_table.symbols.intern("ok_v");
    let v_ok = ok_table.pod.push_expr(ExprView::Var(ok_p), sp());
    let (ls2, lc2) = ok_table.pod.push_expr_list(&[v_ok]);
    let good_call = ok_table.pod.push_expr(
        ExprView::Call {
            callee: spawn_sym,
            list_start: ls2,
            arg_count: lc2,
        },
        sp(),
    );
    add_fn_ret(
        &mut ok_table,
        "good_caller",
        vec![(ok_p, TypeId::vec_of(TypeId::STRING))],
        TypeId::UNIT,
        vec![(StmtView::Expr(good_call), sp())],
    );
    let rep_ok = SemaAnalyzer::analyze(&ok_table);
    assert!(rep_ok.is_ok(), "Expected Vec<String>: Send to pass, got: {:?}", rep_ok.diagnostics);

    // Supertrait entailment: `Ord` entails `Eq`, `PartialOrd`, `PartialEq`, and custom chain `Grand -> Parent -> Base`.
    let mut sup_table = AstTable::default();
    let ord_b = simple_bound(&mut sup_table, "Ord");
    let eq_b = simple_bound(&mut sup_table, "Eq");
    let pord_b = simple_bound(&mut sup_table, "PartialOrd");
    let peq_b = simple_bound(&mut sup_table, "PartialEq");
    let base_sym = add_local_trait(&mut sup_table, "Base", Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let base_b = TraitBoundSpec { trait_name: base_sym, ..simple_bound(&mut sup_table, "Base") };
    let parent_sym = add_local_trait(&mut sup_table, "Parent", Vec::new(), Vec::new(), Vec::new(), vec![base_b.clone()]);
    let parent_b = TraitBoundSpec { trait_name: parent_sym, ..simple_bound(&mut sup_table, "Parent") };
    let grand_sym = add_local_trait(&mut sup_table, "Grand", Vec::new(), Vec::new(), Vec::new(), vec![parent_b]);
    let grand_b = TraitBoundSpec { trait_name: grand_sym, ..simple_bound(&mut sup_table, "Grand") };

    let sup_gp = generic_param_t(&mut sup_table, vec![ord_b, grand_b], false);
    let sup_env = ParamEnv::from_fn_bounds(
        &sup_table,
        &FnTraitBoundsMeta {
            fn_idx: 0,
            generic_params: vec![sup_gp],
            where_clauses: Vec::new(),
            span: sp(),
        },
    );
    // Verify `T: Eq + PartialOrd + PartialEq + Base` via solver and `f64` rejects `Eq`.
    sup_table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 1,
        generic_params: Vec::new(),
        where_clauses: vec![WherePredicateSpec {
            target_ty: TypeId::F64,
            target_name: SymbolId::NONE,
            bounds: vec![eq_b.clone()],
            lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));
    let sup_diags = verify_trait_impls(&sup_table);
    assert!(sup_diags.iter().any(|d| d.code == "E0277"), "Expected f64: Eq to fail with E0277, got: {:?}", sup_diags);

    // Direct solver test for supertrait entailment under `sup_env`
    let mut rec_table = sup_table;
    let rec_tr = add_local_trait(&mut rec_table, "CycleTr", Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let cycle_b = TraitBoundSpec { trait_name: rec_tr, ..simple_bound(&mut rec_table, "CycleTr") };
    let foo_ty = make_struct(&mut rec_table, "CycleFoo", vec![("x", TypeId::I32)], true);
    let foo_sym = rec_table.symbols.intern("CycleFoo");
    add_trait_impl_ext_entry(
        &mut rec_table,
        rec_tr,
        foo_ty,
        foo_sym,
        Vec::new(),
        Vec::new(),
        vec![WherePredicateSpec {
            target_ty: foo_ty,
            target_name: foo_sym,
            bounds: vec![cycle_b.clone()],
            lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        Vec::new(),
        Vec::new(),
        false,
    );
    // Force evaluation of `CycleFoo: CycleTr` via a function `where` predicate -> must hit depth limit 64 (`E0275`).
    rec_table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 2,
        generic_params: Vec::new(),
        where_clauses: vec![WherePredicateSpec {
            target_ty: foo_ty,
            target_name: foo_sym,
            bounds: vec![cycle_b],
            lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));
    let rec_diags = verify_trait_impls(&rec_table);
    assert!(
        rec_diags.iter().any(|d| d.code == "E0275"),
        "Expected E0275 recursion depth limit 64 for cyclic bound, got: {:?}",
        rec_diags
    );

    // Check `sup_env` satisfies supertraits using `TraitSolver` directly via `verify_trait_impls`-equivalent check:
    let mut env_table = AstTable::default();
    let _ = (pord_b, peq_b, base_b);
    let b_sym = add_local_trait(&mut env_table, "Base", Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let b_bound = TraitBoundSpec { trait_name: b_sym, ..simple_bound(&mut env_table, "Base") };
    let d_sym = add_local_trait(&mut env_table, "Derived", Vec::new(), Vec::new(), Vec::new(), vec![b_bound.clone()]);
    let d_bound = TraitBoundSpec { trait_name: d_sym, ..simple_bound(&mut env_table, "Derived") };
    let ord_bound = simple_bound(&mut env_table, "Ord");
    let eq_bound = simple_bound(&mut env_table, "Eq");
    let peq_bound = simple_bound(&mut env_table, "PartialEq");
    let pord_bound = simple_bound(&mut env_table, "PartialOrd");
    let t_gp = generic_param_t(&mut env_table, vec![ord_bound, d_bound], false);
    let t_env = ParamEnv::from_fn_bounds(
        &env_table,
        &FnTraitBoundsMeta {
            fn_idx: 0,
            generic_params: vec![t_gp],
            where_clauses: Vec::new(),
            span: sp(),
        },
    );
    for expected_b in [eq_bound, peq_bound, pord_bound, b_bound] {
        // Build a concrete wrapper test using `implTrait` opaque handle with `sup_env` bounds.
        let b_ord = simple_bound(&mut env_table, "Ord");
        let b_drv = simple_bound(&mut env_table, "Derived");
        let it_ty = env_table.cold.intern_impl_trait_bounds(crate::core::cold_meta::ImplTraitBoundsMeta {
            bounds: vec![b_ord, b_drv],
            lifetime_bounds: Vec::new(),
            resolved_ty: None,
            is_return_position: true,
            span: sp(),
        });
        env_table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
            fn_idx: 1,
            generic_params: Vec::new(),
            where_clauses: vec![WherePredicateSpec {
                target_ty: it_ty,
                target_name: SymbolId::NONE,
                bounds: vec![expected_b],
                lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
                span: sp(),
            }],
            span: sp(),
        }));
        let diags = verify_trait_impls(&env_table);
        assert!(diags.is_empty(), "Supertrait entailment failed: {:?}", diags);
    }
    let _ = (sup_env, t_env);
}

#[test]
fn test_b1_projections_normalization_defaults_bounds_and_cycles() {
    let mut table = AstTable::default();
    let item_sym = table.symbols.intern("Item");
    let out_sym = table.symbols.intern("Out");
    let send_b = simple_bound(&mut table, "Send");

    let iter_sym = add_local_trait(
        &mut table,
        "MyIter",
        Vec::new(),
        Vec::new(),
        vec![
            AssocTypeSpec {
                name: item_sym,
                generic_params: Vec::new(),
                bounds: vec![send_b],
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: None,
                span: sp(),
            },
            AssocTypeSpec {
                name: out_sym,
                generic_params: Vec::new(),
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: Some(TypeId::BOOL),
                assigned_ty: None,
                span: sp(),
            },
        ],
        Vec::new(),
    );

    let good_ty = make_struct(&mut table, "GoodIter", vec![("n", TypeId::I32)], true);
    let good_sym = table.symbols.intern("GoodIter");
    add_trait_impl_ext_entry(
        &mut table,
        iter_sym,
        good_ty,
        good_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: item_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: Some(TypeId::U64),
            span: sp(),
        }],
        Vec::new(),
        false,
    );

    let proj_item = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: good_ty,
        trait_name: Some(iter_sym),
        trait_args: Vec::new(),
        assoc_name: item_sym,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });
    let proj_default = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: good_ty,
        trait_name: Some(iter_sym),
        trait_args: Vec::new(),
        assoc_name: out_sym,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });

    assert_eq!(normalize_type(&table, &ParamEnv::empty(), proj_item), TypeId::U64);
    assert_eq!(normalize_type(&table, &ParamEnv::empty(), proj_default), TypeId::BOOL);

    let norm_diags = normalize_and_record_projections(&mut table);
    assert!(norm_diags.is_empty(), "Expected clean projection recording, got: {:?}", norm_diags);
    assert_eq!(
        table.cold.find_assoc_proj_by_type(proj_item).and_then(|m| m.resolved_ty),
        Some(TypeId::U64)
    );
    assert_eq!(
        table.cold.find_assoc_proj_by_type(proj_default).and_then(|m| m.resolved_ty),
        Some(TypeId::BOOL)
    );

    // Generic `ParamEnv` binding `<T as MyIter>::Item` when `where T: MyIter<Item = i64>`
    let t_proj = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::GENERIC_T,
        trait_name: Some(iter_sym),
        trait_args: Vec::new(),
        assoc_name: item_sym,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });
    let bind_gp = generic_param_t(
        &mut table,
        vec![TraitBoundSpec {
            trait_name: iter_sym,
            type_args: Vec::new(),
            assoc_bindings: vec![AssocBindingSpec {
                name: item_sym,
                ty: TypeId::I64,
                span: sp(),
            }],
            higher_ranked_lifetimes: Vec::new(),
            is_negative: false,
            is_maybe: false,
            span: sp(),
        }],
        false,
    );
    let env_with_binding = ParamEnv::from_fn_bounds(
        &table,
        &FnTraitBoundsMeta {
            fn_idx: 0,
            generic_params: vec![bind_gp],
            where_clauses: Vec::new(),
            span: sp(),
        },
    );
    assert_eq!(normalize_type(&table, &env_with_binding, t_proj), TypeId::I64);

    // Negative: impl assigns `*const i32` to `type Item: Send` -> E0277!
    let bad_ty = make_struct(&mut table, "BadIter", vec![("n", TypeId::I32)], true);
    let bad_sym = table.symbols.intern("BadIter");
    add_trait_impl_ext_entry(
        &mut table,
        iter_sym,
        bad_ty,
        bad_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: item_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: Some(TypeId::raw_ptr_of(TypeId::I32, false)),
            span: sp(),
        }],
        Vec::new(),
        false,
    );
    let diags = verify_trait_impls(&table);
    assert!(
        diags.iter().any(|d| d.code == "E0277"),
        "Expected E0277 when assoc type violates `Item: Send` bound, got: {:?}",
        diags
    );

    // Negative: cyclic associated type projection `type Cycle = <Self as CycTr>::Cycle` -> E0275!
    let mut cyc_table = AstTable::default();
    let c_item = cyc_table.symbols.intern("C");
    let cyc_tr = add_local_trait(
        &mut cyc_table,
        "CycTr",
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: c_item,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
        Vec::new(),
    );
    let cyc_s = make_struct(&mut cyc_table, "CycS", vec![("x", TypeId::I32)], true);
    let cyc_s_sym = cyc_table.symbols.intern("CycS");
    let self_proj = cyc_table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: cyc_s,
        trait_name: Some(cyc_tr),
        trait_args: Vec::new(),
        assoc_name: c_item,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });
    add_trait_impl_ext_entry(
        &mut cyc_table,
        cyc_tr,
        cyc_s,
        cyc_s_sym,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: c_item,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: Some(self_proj),
            span: sp(),
        }],
        Vec::new(),
        false,
    );
    let cyc_diags = verify_trait_impls(&cyc_table);
    assert!(
        cyc_diags.iter().any(|d| d.code == "E0275"),
        "Expected E0275 on cyclic associated type projection, got: {:?}",
        cyc_diags
    );

    // Keep `TraitSolver` and `SolveResult` referenced cleanly in unit test scope.
    let _solver_type: Option<(&TraitSolver<'_>, SolveResult)> = None;
}

#[test]
fn test_b1_depth_64_nested_vec_e0275_and_ref_copy_call_check_e0277() {
    // 1. 30-level nested `Vec<...>` satisfies `Clone`, while 65-level hits depth limit 64 (`E0275`).
    let mut depth_tbl = AstTable::default();
    let clone_b = simple_bound(&mut depth_tbl, "Clone");
    let mut ty_30 = TypeId::I32;
    for _ in 0..30 {
        ty_30 = TypeId::vec_of(ty_30);
    }
    depth_tbl.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 0,
        generic_params: Vec::new(),
        where_clauses: vec![WherePredicateSpec {
            target_ty: ty_30,
            target_name: SymbolId::NONE,
            bounds: vec![clone_b.clone()],
            lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));
    assert!(verify_trait_impls(&depth_tbl).is_empty());

    let mut ty_65 = TypeId::I32;
    for _ in 0..65 {
        ty_65 = TypeId::vec_of(ty_65);
    }
    depth_tbl.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 1,
        generic_params: Vec::new(),
        where_clauses: vec![WherePredicateSpec {
            target_ty: ty_65,
            target_name: SymbolId::NONE,
            bounds: vec![clone_b],
            lifetime_bounds: Vec::new(), hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));
    let diags_65 = verify_trait_impls(&depth_tbl);
    assert!(
        diags_65.iter().any(|d| d.code == "E0275"),
        "Expected E0275 for 65-level nested Vec: Clone, got: {:?}",
        diags_65
    );

    // 2. Call-site `T: Copy`: `&i32` passes, `&mut i32` fails with `E0277`.
    let mut call_tbl = AstTable::default();
    let copy_b = simple_bound(&mut call_tbl, "Copy");
    let gp_copy = generic_param_t(&mut call_tbl, vec![copy_b], false);
    let req_sym = call_tbl.symbols.intern("require_copy");
    let arg_sym = call_tbl.symbols.intern("x");
    let (s0, l0) = call_tbl.pod.push_stmts(&[]);
    call_tbl.functions.push(FunctionDef {
        name: req_sym,
        name_span: sp(),
        params: vec![(arg_sym, TypeId::GENERIC_T)],
        return_ty: TypeId::UNIT,
        is_generic: true,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: s0,
        stmt_len: l0,
        span: sp(),
    });
    call_tbl.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 0,
        generic_params: vec![gp_copy],
        where_clauses: Vec::new(),
        span: sp(),
    }));

    let n_sym = call_tbl.symbols.intern("n");
    let lit = call_tbl.pod.push_expr(ExprView::IntLit(42), sp());
    let shared_b = call_tbl.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: n_sym }, sp());
    let (ls_ok, lc_ok) = call_tbl.pod.push_expr_list(&[shared_b]);
    let c_ok = call_tbl.pod.push_expr(ExprView::Call { callee: req_sym, list_start: ls_ok, arg_count: lc_ok }, sp());
    add_fn_ret(
        &mut call_tbl,
        "call_shared_ok",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: n_sym, mutable: true, ty: TypeId::I32, init: lit }, sp()),
            (StmtView::Expr(c_ok), sp()),
        ],
    );
    assert!(SemaAnalyzer::analyze(&call_tbl).is_ok());

    let mut_b = call_tbl.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: n_sym }, sp());
    let (ls_bad, lc_bad) = call_tbl.pod.push_expr_list(&[mut_b]);
    let c_bad = call_tbl.pod.push_expr(ExprView::Call { callee: req_sym, list_start: ls_bad, arg_count: lc_bad }, sp());
    add_fn_ret(
        &mut call_tbl,
        "call_mut_err",
        Vec::new(),
        TypeId::UNIT,
        vec![
            (StmtView::Let { name: n_sym, mutable: true, ty: TypeId::I32, init: lit }, sp()),
            (StmtView::Expr(c_bad), sp()),
        ],
    );
    let bad_rep = SemaAnalyzer::analyze(&call_tbl);
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0277"),
        "Expected E0277 when passing `&mut i32` to `T: Copy`, got: {:?}",
        bad_rep.diagnostics
    );
}
