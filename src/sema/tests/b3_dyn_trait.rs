//! Wave B3 semantic analysis tests for `dyn Trait` object safety (`E0038`),
//! `DynCoerce` & `DynCall` validation (`E0277`, `E0596`, `E0308`, `E0599`, `E0401`),
//! and `auto_traits` marker propagation (`Sized`, `Copy`, `Clone`, `Send`, `Sync`).

use super::*;
use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, AssocTypeSpec, DynCallMeta, DynTraitSpec, GenericParamKind,
    GenericParamSpec, TraitBoundSpec, TraitDefExt, TraitExtEntry, TraitImplExt, TraitMethodSig,
    VTableMeta, WherePredicateSpec,
};
use crate::core::pod_ast::TraitDef;
use crate::sema::trait_sys::auto_traits::{satisfies_marker, AutoTraitKind, AutoTraitOutcome};
use crate::sema::trait_sys::object_safety::check_dyn_trait_object_safety;
use crate::sema::trait_sys::solver::SolveResult;
use crate::sema::trait_sys::{verify_trait_impls, ParamEnv};

fn sp() -> Span {
    Span::new(10, 40)
}

fn has_code(diags: &[crate::sema::SemaDiagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

fn push_expr(table: &mut AstTable, view: ExprView) -> ExprId {
    table.pod.push_expr(view, sp())
}

fn add_struct(table: &mut AstTable, name: &str, fields: Vec<(&str, TypeId)>, is_copy: bool) -> TypeId {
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

fn make_gp(name: SymbolId, kind: GenericParamKind) -> GenericParamSpec {
    GenericParamSpec {
        name,
        kind,
        is_maybe_unsized: false,
        bounds: Vec::new(),
        default_ty: None,
        span: sp(),
    }
}

fn make_method(
    name: SymbolId,
    receiver_borrow: Option<BorrowKind>,
    takes_self_value: bool,
    param_names: Vec<SymbolId>,
    param_types: Vec<TypeId>,
    return_ty: TypeId,
) -> TraitMethodSig {
    TraitMethodSig {
        name,
        generic_params: Vec::new(),
        receiver_borrow,
        takes_self_value,
        param_names,
        param_types,
        return_ty,
        where_clauses: Vec::new(),
        default_body_tokens: None,
        is_unsafe: false,
        span: sp(),
    }
}

fn register_trait_ext(
    table: &mut AstTable,
    name: &str,
    super_traits: Vec<TraitBoundSpec>,
    assoc_types: Vec<AssocTypeSpec>,
    methods: Vec<TraitMethodSig>,
) -> SymbolId {
    let tsym = table.symbols.intern(name);
    let trait_idx = table.traits.len() as u32;
    let req_methods: Vec<SymbolId> = methods.iter().map(|m| m.name).collect();
    table.traits.push(TraitDef {
        name: tsym,
        name_span: sp(),
        required_methods: req_methods,
        span: sp(),
    });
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

fn register_impl_ext(
    table: &mut AstTable,
    trait_name: SymbolId,
    target_ty: TypeId,
    target_name: SymbolId,
    implemented_methods: Vec<SymbolId>,
    assoc_types: Vec<AssocTypeSpec>,
) {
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
        trait_args: Vec::new(),
        target_ty,
        target_name,
        generic_params: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types,
        is_negative: false,
        is_unsafe: false,
        span: sp(),
    }));
}

fn intern_dyn(
    table: &mut AstTable,
    trait_name: SymbolId,
    assoc_bindings: Vec<AssocBindingSpec>,
    auto_bounds: Vec<SymbolId>,
) -> TypeId {
    table.cold.intern_dyn_trait(DynTraitSpec {
        trait_name,
        trait_args: Vec::new(),
        assoc_bindings,
        auto_bounds,
        lifetime_bound: None,
        span: sp(),
    })
}

#[test]
fn test_b3_object_safety_e0038_rules() {
    // 1. Trait requiring `Self: Sized` supertrait -> E0038.
    let mut t1 = AstTable::default();
    let sized_sym = t1.symbols.intern("Sized");
    let bad_sup = register_trait_ext(&mut t1, "BadSizedSuper", vec![make_bound(sized_sym)], vec![], vec![]);
    intern_dyn(&mut t1, bad_sup, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t1), "E0038"));

    // 2. Method with generic type parameter -> E0038.
    let mut t2 = AstTable::default();
    let m_gen = t2.symbols.intern("generic_m");
    let t_gp = t2.symbols.intern("T");
    let mut sig_gen = make_method(m_gen, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::UNIT);
    sig_gen.generic_params.push(make_gp(t_gp, GenericParamKind::Type));
    let tr_gen = register_trait_ext(&mut t2, "HasGenericMethod", vec![], vec![], vec![sig_gen]);
    intern_dyn(&mut t2, tr_gen, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t2), "E0038"));

    // 3. Method taking bare `self` by value (without `where Self: Sized`) -> E0038.
    let mut t3 = AstTable::default();
    let m_val = t3.symbols.intern("consume");
    let sig_val = make_method(m_val, None, true, vec![], vec![], TypeId::I32);
    let tr_val = register_trait_ext(&mut t3, "ByValueSelf", vec![], vec![], vec![sig_val]);
    intern_dyn(&mut t3, tr_val, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t3), "E0038"));

    // 4. Associated function without `self` receiver -> E0038.
    let mut t4 = AstTable::default();
    let m_static = t4.symbols.intern("create");
    let sig_static = make_method(m_static, None, false, vec![], vec![], TypeId::I32);
    let tr_static = register_trait_ext(&mut t4, "HasStatic", vec![], vec![], vec![sig_static]);
    intern_dyn(&mut t4, tr_static, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t4), "E0038"));

    // 5. Method mentioning bare `Self` in parameter or return type -> E0038.
    let mut t5 = AstTable::default();
    let m_arg = t5.symbols.intern("combine");
    let other_sym = t5.symbols.intern("other");
    let sig_arg = make_method(
        m_arg,
        Some(BorrowKind::Shared),
        false,
        vec![other_sym],
        vec![TypeId::ref_of_elem(TypeId::SELF_TYPE, BorrowKind::Shared)],
        TypeId::BOOL,
    );
    let tr_arg = register_trait_ext(&mut t5, "MentionsSelfParam", vec![], vec![], vec![sig_arg]);
    intern_dyn(&mut t5, tr_arg, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t5), "E0038"));

    let mut t6 = AstTable::default();
    let m_ret = t6.symbols.intern("dup");
    let sig_ret = make_method(m_ret, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::SELF_TYPE);
    let tr_ret = register_trait_ext(&mut t6, "ReturnsSelf", vec![], vec![], vec![sig_ret]);
    intern_dyn(&mut t6, tr_ret, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t6), "E0038"));

    // 6. Unbound associated type & unbound GAT -> E0038.
    let mut t7 = AstTable::default();
    let item_sym = t7.symbols.intern("Item");
    let a_lt = t7.symbols.intern("'a");
    let tr_assoc = register_trait_ext(
        &mut t7,
        "HasAssoc",
        vec![],
        vec![AssocTypeSpec {
            name: item_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
        vec![],
    );
    intern_dyn(&mut t7, tr_assoc, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t7), "E0038"));

    let mut t8 = AstTable::default();
    let gat_item = t8.symbols.intern("Item");
    let tr_gat = register_trait_ext(
        &mut t8,
        "HasGat",
        vec![],
        vec![AssocTypeSpec {
            name: gat_item,
            generic_params: vec![make_gp(a_lt, GenericParamKind::Lifetime)],
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
        vec![],
    );
    intern_dyn(&mut t8, tr_gat, vec![], vec![]);
    assert!(has_code(&verify_trait_impls(&t8), "E0038"));
}

#[test]
fn test_b3_object_safety_positive_dispatchable_receivers_and_exemptions() {
    let mut table = AstTable::default();
    let sized_sym = table.symbols.intern("Sized");
    let self_sym = table.symbols.intern("self");
    let item_sym = table.symbols.intern("Item");
    let x_sym = table.symbols.intern("x");
    let t_sym = table.symbols.intern("T");

    let box_self_ty = add_struct(&mut table, "Box<Self>", vec![("ptr", TypeId::SELF_TYPE)], false);
    let pin_self_ty = add_struct(
        &mut table,
        "Pin<&mut Self>",
        vec![("pointer", TypeId::ref_of_elem(TypeId::SELF_TYPE, BorrowKind::Mutable))],
        false,
    );

    let self_item_proj = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::SELF_TYPE,
        trait_name: None,
        trait_args: Vec::new(),
        assoc_name: item_sym,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });

    let m1 = make_method(
        table.symbols.intern("read_val"),
        Some(BorrowKind::Shared),
        false,
        vec![x_sym],
        vec![TypeId::I32],
        self_item_proj,
    );
    let m2 = make_method(
        table.symbols.intern("poll_pin"),
        None,
        true,
        vec![self_sym],
        vec![pin_self_ty],
        TypeId::I32,
    );
    let m3 = make_method(
        table.symbols.intern("call_box"),
        None,
        true,
        vec![self_sym],
        vec![box_self_ty],
        TypeId::UNIT,
    );

    // Exempted generic/by-value/Self-returning method with `where Self: Sized`.
    let mut m_exempt = make_method(
        table.symbols.intern("helper"),
        None,
        true,
        vec![x_sym],
        vec![TypeId::GENERIC_T],
        TypeId::SELF_TYPE,
    );
    m_exempt.generic_params.push(make_gp(t_sym, GenericParamKind::Type));
    m_exempt.where_clauses.push(WherePredicateSpec {
        target_ty: TypeId::SELF_TYPE,
        target_name: table.symbols.intern("Self"),
        bounds: vec![make_bound(sized_sym)],
        lifetime_bounds: Vec::new(),
        hrtb_lifetimes: Vec::new(),
        span: sp(),
    });

    let tr = register_trait_ext(
        &mut table,
        "ObjectSafeTrait",
        vec![],
        vec![AssocTypeSpec {
            name: item_sym,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
        vec![m1, m2, m3, m_exempt],
    );

    let dt = intern_dyn(
        &mut table,
        tr,
        vec![AssocBindingSpec {
            name: item_sym,
            ty: TypeId::I64,
            span: sp(),
        }],
        vec![],
    );
    let spec = &table.cold.pools().dyn_traits[dt.dyn_trait_idx().unwrap() as usize];
    assert_eq!(check_dyn_trait_object_safety(&table, spec), None);
    assert!(verify_trait_impls(&table).is_empty());
}

#[test]
fn test_b3_dyn_coerce_validation_e0277_e0596_e0308() {
    let mut table = AstTable::default();
    let send_sym = table.symbols.intern("Send");
    let sync_sym = table.symbols.intern("Sync");
    let speak_sym = table.symbols.intern("speak");

    let sig = make_method(speak_sym, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::I32);
    let tr = register_trait_ext(&mut table, "Speaker", vec![], vec![], vec![sig]);

    let dog_ty = add_struct(&mut table, "Dog", vec![("age", TypeId::I32)], true);
    let dog_name = table.symbols.intern("Dog");
    register_impl_ext(&mut table, tr, dog_ty, dog_name, vec![speak_sym], vec![]);

    let cat_ty = add_struct(&mut table, "Cat", vec![("age", TypeId::I32)], true);
    let not_send_ty = add_struct(
        &mut table,
        "UnsafePtrHolder",
        vec![("raw", TypeId::raw_ptr_of(TypeId::I32, false))],
        true,
    );
    let not_send_name = table.symbols.intern("UnsafePtrHolder");
    register_impl_ext(&mut table, tr, not_send_ty, not_send_name, vec![speak_sym], vec![]);

    let dyn_plain = intern_dyn(&mut table, tr, vec![], vec![]);
    let dyn_send = intern_dyn(&mut table, tr, vec![], vec![send_sym, sync_sym]);

    // VTables:
    // 0: Dog -> dyn Speaker (valid)
    let vt_dog = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vt_dog".to_string(),
        concrete_ty: dog_ty,
        dyn_ty: dyn_plain,
        trait_name: tr,
        drop_fn_name: None,
        method_fn_names: vec![speak_sym],
        concrete_size: 8,
        concrete_align: 8,
        span: sp(),
    });
    // 1: Dog -> dyn Speaker + Send + Sync (valid)
    let vt_dog_send = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vt_dog_send".to_string(),
        concrete_ty: dog_ty,
        dyn_ty: dyn_send,
        trait_name: tr,
        drop_fn_name: None,
        method_fn_names: vec![speak_sym],
        concrete_size: 8,
        concrete_align: 8,
        span: sp(),
    });
    // 2: Cat -> dyn Speaker (Cat does NOT impl Speaker -> E0277)
    let vt_cat = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vt_cat".to_string(),
        concrete_ty: cat_ty,
        dyn_ty: dyn_plain,
        trait_name: tr,
        drop_fn_name: None,
        method_fn_names: Vec::new(),
        concrete_size: 8,
        concrete_align: 8,
        span: sp(),
    });
    // 3: UnsafePtrHolder -> dyn Speaker + Send + Sync (impl Speaker, but !Send -> E0277)
    let vt_not_send = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vt_ns".to_string(),
        concrete_ty: not_send_ty,
        dyn_ty: dyn_send,
        trait_name: tr,
        drop_fn_name: None,
        method_fn_names: vec![speak_sym],
        concrete_size: 8,
        concrete_align: 8,
        span: sp(),
    });

    // Positive function: `&Dog` -> `&dyn Speaker` and `&mut Dog` -> `&mut dyn Speaker` & `&dyn Speaker + Send + Sync`.
    let d_sym = table.symbols.intern("d");
    let d_mut_sym = table.symbols.intern("d_mut");
    let ok_ref = table.symbols.intern("ok_ref");
    let ok_mut = table.symbols.intern("ok_mut");
    let ok_send = table.symbols.intern("ok_send");
    let b_d = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Shared, target: d_sym });
    let c_ok = push_expr(&mut table, ExprView::DynCoerce { expr: b_d, vtable_spec_idx: vt_dog, is_mut: false });
    let b_d_send = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Shared, target: d_sym });
    let c_send = push_expr(&mut table, ExprView::DynCoerce { expr: b_d_send, vtable_spec_idx: vt_dog_send, is_mut: false });
    let bm_d = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Mutable, target: d_mut_sym });
    let cm_ok = push_expr(&mut table, ExprView::DynCoerce { expr: bm_d, vtable_spec_idx: vt_dog, is_mut: true });
    add_fn_borrows(
        &mut table,
        "positive_coerce",
        vec![(d_sym, dog_ty), (d_mut_sym, dog_ty)],
        vec![None, None],
        vec![false, true],
        vec![
            (StmtView::Let { name: ok_ref, mutable: false, ty: TypeId::ref_of_elem(dyn_plain, BorrowKind::Shared), init: c_ok }, sp()),
            (StmtView::Let { name: ok_send, mutable: false, ty: TypeId::ref_of_elem(dyn_send, BorrowKind::Shared), init: c_send }, sp()),
            (StmtView::Let { name: ok_mut, mutable: false, ty: TypeId::ref_of_elem(dyn_plain, BorrowKind::Mutable), init: cm_ok }, sp()),
        ],
    );
    let rep_ok = SemaAnalyzer::analyze(&table);
    assert!(rep_ok.is_ok(), "expected positive DynCoerce to pass, got: {:?}", rep_ok.diagnostics);

    // Negative 1: Cat does not implement Speaker -> E0277.
    let mut t_e0277 = table.clone();
    let c_sym = t_e0277.symbols.intern("c");
    let bc = push_expr(&mut t_e0277, ExprView::Borrow { kind: BorrowKind::Shared, target: c_sym });
    let coerce_cat = push_expr(&mut t_e0277, ExprView::DynCoerce { expr: bc, vtable_spec_idx: vt_cat, is_mut: false });
    add_test_fn(&mut t_e0277, "bad_impl", vec![(c_sym, cat_ty)], TypeId::UNIT, false, vec![(StmtView::Expr(coerce_cat), sp())]);
    let rep_277 = SemaAnalyzer::analyze(&t_e0277);
    assert!(has_code(&rep_277.diagnostics, "E0277"), "expected E0277, got: {:?}", rep_277.diagnostics);

    // Negative 2: UnsafePtrHolder does not satisfy Send/Sync auto_bounds -> E0277.
    let mut t_ns = table.clone();
    let u_sym = t_ns.symbols.intern("u");
    let bu = push_expr(&mut t_ns, ExprView::Borrow { kind: BorrowKind::Shared, target: u_sym });
    let coerce_ns = push_expr(&mut t_ns, ExprView::DynCoerce { expr: bu, vtable_spec_idx: vt_not_send, is_mut: false });
    add_test_fn(&mut t_ns, "bad_auto_bound", vec![(u_sym, not_send_ty)], TypeId::UNIT, false, vec![(StmtView::Expr(coerce_ns), sp())]);
    let rep_ns = SemaAnalyzer::analyze(&t_ns);
    assert!(has_code(&rep_ns.diagnostics, "E0277"), "expected E0277 for !Send, got: {:?}", rep_ns.diagnostics);

    // Negative 3: `&Dog` coerced to `&mut dyn Speaker` -> E0596.
    let mut t_mut = table.clone();
    let d2 = t_mut.symbols.intern("d2");
    let b_shared = push_expr(&mut t_mut, ExprView::Borrow { kind: BorrowKind::Shared, target: d2 });
    let coerce_mut = push_expr(&mut t_mut, ExprView::DynCoerce { expr: b_shared, vtable_spec_idx: vt_dog, is_mut: true });
    add_test_fn(&mut t_mut, "bad_mut_coerce", vec![(d2, dog_ty)], TypeId::UNIT, false, vec![(StmtView::Expr(coerce_mut), sp())]);
    let rep_mut = SemaAnalyzer::analyze(&t_mut);
    assert!(has_code(&rep_mut.diagnostics, "E0596"), "expected E0596, got: {:?}", rep_mut.diagnostics);

    // Negative 4: concrete value `Dog` (not `&Dog`) coerced -> E0308; `*const Dog` -> `*mut dyn` -> E0308.
    let mut t_val = table.clone();
    let dv = t_val.symbols.intern("dv");
    let dv_expr = push_expr(&mut t_val, ExprView::Var(dv));
    let coerce_val = push_expr(&mut t_val, ExprView::DynCoerce { expr: dv_expr, vtable_spec_idx: vt_dog, is_mut: false });
    let raw_p = t_val.symbols.intern("raw_p");
    let raw_expr = push_expr(&mut t_val, ExprView::Var(raw_p));
    let coerce_raw = push_expr(&mut t_val, ExprView::DynCoerce { expr: raw_expr, vtable_spec_idx: vt_dog, is_mut: true });
    add_test_fn(
        &mut t_val,
        "bad_val_and_raw",
        vec![(dv, dog_ty), (raw_p, TypeId::raw_ptr_of(dog_ty, false))],
        TypeId::UNIT,
        false,
        vec![(StmtView::Expr(coerce_val), sp()), (StmtView::Expr(coerce_raw), sp())],
    );
    let rep_val = SemaAnalyzer::analyze(&t_val);
    assert!(
        rep_val.diagnostics.iter().filter(|d| d.code == "E0308").count() >= 2,
        "expected E0308 for value & *const->*mut coerce, got: {:?}",
        rep_val.diagnostics
    );
}

#[test]
fn test_b3_dyn_call_validation_and_mutability_e0596_e0038_e0308_e0401_e0599() {
    let mut table = AstTable::default();
    let sized_sym = table.symbols.intern("Sized");
    let get_sym = table.symbols.intern("get");
    let bump_sym = table.symbols.intern("bump");
    let sized_only_sym = table.symbols.intern("sized_only");
    let delta_sym = table.symbols.intern("delta");

    let sig_get = make_method(get_sym, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::I32);
    let sig_bump = make_method(
        bump_sym,
        Some(BorrowKind::Mutable),
        false,
        vec![delta_sym],
        vec![TypeId::I32],
        TypeId::I32,
    );
    let mut sig_sized = make_method(sized_only_sym, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::UNIT);
    sig_sized.where_clauses.push(WherePredicateSpec {
        target_ty: TypeId::SELF_TYPE,
        target_name: table.symbols.intern("Self"),
        bounds: vec![make_bound(sized_sym)],
        lifetime_bounds: Vec::new(),
        hrtb_lifetimes: Vec::new(),
        span: sp(),
    });

    let tr = register_trait_ext(&mut table, "Counter", vec![], vec![], vec![sig_get, sig_bump, sig_sized]);
    let dyn_counter = intern_dyn(&mut table, tr, vec![], vec![]);

    let dc_get = table.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_counter,
        trait_name: tr,
        method_name: get_sym,
        method_slot: 0,
        receiver_borrow: BorrowKind::Shared,
        param_types: Vec::new(),
        return_ty: TypeId::I32,
        span: sp(),
    });
    let dc_bump = table.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_counter,
        trait_name: tr,
        method_name: bump_sym,
        method_slot: 1,
        receiver_borrow: BorrowKind::Mutable,
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        span: sp(),
    });

    // Positive: `&dyn Counter` calls `get()`, `&mut dyn Counter` calls `bump(5)`.
    let r_shared = table.symbols.intern("r_shared");
    let r_mut = table.symbols.intern("r_mut");
    let e_rshared = push_expr(&mut table, ExprView::Var(r_shared));
    let e_rmut = push_expr(&mut table, ExprView::Var(r_mut));
    let lit5 = push_expr(&mut table, ExprView::IntLit(5));
    let (ls1, ac1) = table.pod.push_expr_list(&[lit5]);
    let (ls0, ac0) = table.pod.push_expr_list(&[]);

    let call_get = push_expr(&mut table, ExprView::DynCall { dyn_call_idx: dc_get, receiver: e_rshared, list_start: ls0, arg_count: ac0 });
    let call_bump = push_expr(&mut table, ExprView::DynCall { dyn_call_idx: dc_bump, receiver: e_rmut, list_start: ls1, arg_count: ac1 });
    let res_sym = table.symbols.intern("res");
    let ret_res = push_expr(&mut table, ExprView::Var(res_sym));
    add_test_fn(
        &mut table,
        "dyn_call_ok",
        vec![
            (r_shared, TypeId::ref_of_elem(dyn_counter, BorrowKind::Shared)),
            (r_mut, TypeId::ref_of_elem(dyn_counter, BorrowKind::Mutable)),
        ],
        TypeId::I32,
        false,
        vec![
            (StmtView::Expr(call_get), sp()),
            (StmtView::Let { name: res_sym, mutable: false, ty: TypeId::I32, init: call_bump }, sp()),
            (StmtView::Return(ret_res), sp()),
        ],
    );
    let rep_ok = SemaAnalyzer::analyze(&table);
    assert!(rep_ok.is_ok(), "expected positive DynCall to pass, got: {:?}", rep_ok.diagnostics);

    // Negative 1: `&dyn Counter` calling `&mut self` method `bump` -> E0596.
    let mut t_mut = table.clone();
    let rs2 = t_mut.symbols.intern("rs2");
    let ers2 = push_expr(&mut t_mut, ExprView::Var(rs2));
    let lit1 = push_expr(&mut t_mut, ExprView::IntLit(1));
    let (ls_m, ac_m) = t_mut.pod.push_expr_list(&[lit1]);
    let bad_bump = push_expr(&mut t_mut, ExprView::DynCall { dyn_call_idx: dc_bump, receiver: ers2, list_start: ls_m, arg_count: ac_m });
    add_test_fn(&mut t_mut, "call_mut_on_shared", vec![(rs2, TypeId::ref_of_elem(dyn_counter, BorrowKind::Shared))], TypeId::UNIT, false, vec![(StmtView::Expr(bad_bump), sp())]);
    let rep_mut = SemaAnalyzer::analyze(&t_mut);
    assert!(has_code(&rep_mut.diagnostics, "E0596"), "expected E0596, got: {:?}", rep_mut.diagnostics);

    // Negative 2: Wrong argument type (`bool` for `i32`) -> E0308; wrong arg count -> E0401.
    let mut t_args = table.clone();
    let rm2 = t_args.symbols.intern("rm2");
    let erm2 = push_expr(&mut t_args, ExprView::Var(rm2));
    let b_lit = push_expr(&mut t_args, ExprView::BoolLit(true));
    let (ls_bad_ty, ac_bad_ty) = t_args.pod.push_expr_list(&[b_lit]);
    let bad_ty_call = push_expr(&mut t_args, ExprView::DynCall { dyn_call_idx: dc_bump, receiver: erm2, list_start: ls_bad_ty, arg_count: ac_bad_ty });
    let bad_cnt_call = push_expr(&mut t_args, ExprView::DynCall { dyn_call_idx: dc_bump, receiver: erm2, list_start: ls0, arg_count: 0 });
    add_test_fn(
        &mut t_args,
        "bad_args",
        vec![(rm2, TypeId::ref_of_elem(dyn_counter, BorrowKind::Mutable))],
        TypeId::UNIT,
        false,
        vec![(StmtView::Expr(bad_ty_call), sp()), (StmtView::Expr(bad_cnt_call), sp())],
    );
    let rep_args = SemaAnalyzer::analyze(&t_args);
    assert!(has_code(&rep_args.diagnostics, "E0308"), "expected E0308, got: {:?}", rep_args.diagnostics);
    assert!(has_code(&rep_args.diagnostics, "E0401"), "expected E0401, got: {:?}", rep_args.diagnostics);

    // Negative 3: Calling `where Self: Sized` method on `dyn Counter` -> E0038; nonexistent method -> E0599.
    let mut t_disp = table.clone();
    let dc_sized = t_disp.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_counter,
        trait_name: tr,
        method_name: sized_only_sym,
        method_slot: 2,
        receiver_borrow: BorrowKind::Shared,
        param_types: Vec::new(),
        return_ty: TypeId::UNIT,
        span: sp(),
    });
    let missing_sym = t_disp.symbols.intern("missing_method");
    let dc_missing = t_disp.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_counter,
        trait_name: tr,
        method_name: missing_sym,
        method_slot: 3,
        receiver_borrow: BorrowKind::Shared,
        param_types: Vec::new(),
        return_ty: TypeId::UNIT,
        span: sp(),
    });
    let rs3 = t_disp.symbols.intern("rs3");
    let ers3 = push_expr(&mut t_disp, ExprView::Var(rs3));
    let call_sized = push_expr(&mut t_disp, ExprView::DynCall { dyn_call_idx: dc_sized, receiver: ers3, list_start: ls0, arg_count: 0 });
    let call_miss = push_expr(&mut t_disp, ExprView::DynCall { dyn_call_idx: dc_missing, receiver: ers3, list_start: ls0, arg_count: 0 });
    add_test_fn(
        &mut t_disp,
        "bad_dispatch",
        vec![(rs3, TypeId::ref_of_elem(dyn_counter, BorrowKind::Shared))],
        TypeId::UNIT,
        false,
        vec![(StmtView::Expr(call_sized), sp()), (StmtView::Expr(call_miss), sp())],
    );
    let rep_disp = SemaAnalyzer::analyze(&t_disp);
    assert!(has_code(&rep_disp.diagnostics, "E0038"), "expected E0038 for Self: Sized method, got: {:?}", rep_disp.diagnostics);
    assert!(has_code(&rep_disp.diagnostics, "E0599"), "expected E0599 for missing method, got: {:?}", rep_disp.diagnostics);
}

#[test]
fn test_b3_auto_traits_and_solver_for_dyn_trait() {
    let mut table = AstTable::default();
    let send_sym = table.symbols.intern("Send");
    let sync_sym = table.symbols.intern("Sync");
    let sized_sym = table.symbols.intern("Sized");
    let work_sym = table.symbols.intern("work");
    let sig = make_method(work_sym, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::UNIT);
    let tr = register_trait_ext(&mut table, "Worker", vec![], vec![], vec![sig]);

    let dyn_plain = intern_dyn(&mut table, tr, vec![], vec![]);
    let dyn_send = intern_dyn(&mut table, tr, vec![], vec![send_sym]);
    let dyn_sync = intern_dyn(&mut table, tr, vec![], vec![sync_sym]);
    let dyn_send_sync = intern_dyn(&mut table, tr, vec![], vec![send_sym, sync_sym]);

    let env = ParamEnv::empty();

    // Plain `dyn Trait`: !Sized, !Copy, !Clone, !Send, !Sync.
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sized, dyn_plain), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Copy, dyn_plain), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Clone, dyn_plain), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, dyn_plain), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sync, dyn_plain), AutoTraitOutcome::Unsatisfied(_)));

    // `dyn Trait + Send` and `dyn Trait + Sync` respect explicit `auto_bounds`.
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, dyn_send), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Sync, dyn_send), AutoTraitOutcome::Unsatisfied(_)));
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, dyn_sync), AutoTraitOutcome::Unsatisfied(_)));
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sync, dyn_sync), AutoTraitOutcome::Satisfied);

    // Fat pointer propagation:
    // `&dyn Trait + Send` is NOT Send (since `&T: Send` requires `T: Sync`), while `&dyn Trait + Sync` IS Send + Sync!
    let ref_dyn_send = TypeId::ref_of_elem(dyn_send, BorrowKind::Shared);
    let ref_dyn_sync = TypeId::ref_of_elem(dyn_sync, BorrowKind::Shared);
    let mut_ref_dyn_send = TypeId::ref_of_elem(dyn_send, BorrowKind::Mutable);
    let ref_dyn_send_sync = TypeId::ref_of_elem(dyn_send_sync, BorrowKind::Shared);

    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sized, ref_dyn_send), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Copy, ref_dyn_send), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Send, ref_dyn_send), AutoTraitOutcome::Unsatisfied(_)));
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, ref_dyn_sync), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sync, ref_dyn_sync), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, mut_ref_dyn_send), AutoTraitOutcome::Satisfied);
    assert!(matches!(satisfies_marker(&table, &env, AutoTraitKind::Copy, mut_ref_dyn_send), AutoTraitOutcome::Unsatisfied(_)));
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Send, ref_dyn_send_sync), AutoTraitOutcome::Satisfied);
    assert_eq!(satisfies_marker(&table, &env, AutoTraitKind::Sync, ref_dyn_send_sync), AutoTraitOutcome::Satisfied);

    // Generic function bound check (`fn spawn<T: Worker + Send>(x: &T)`) rejects `&dyn Worker` and accepts `&dyn Worker + Send + Sync`.
    let t_gp = table.symbols.intern("T");
    let x_param = table.symbols.intern("x");
    let fn_idx = add_fn_ret(
        &mut table,
        "spawn_worker",
        vec![(x_param, TypeId::ref_of_elem(TypeId::GENERIC_T, BorrowKind::Shared))],
        TypeId::UNIT,
        vec![],
    );
    let mut gp = make_gp(t_gp, GenericParamKind::Type);
    gp.is_maybe_unsized = true;
    gp.bounds.push(make_bound(tr));
    gp.bounds.push(make_bound(send_sym));
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(
        crate::core::cold_meta::FnTraitBoundsMeta {
            fn_idx: fn_idx as u32,
            generic_params: vec![gp],
            where_clauses: Vec::new(),
            span: sp(),
        },
    ));

    let mut rep_ok = SemaReport::default();
    crate::sema::trait_sys::verify_call_trait_bounds(
        &table,
        fn_idx,
        &[Some(TypeId::ref_of_elem(dyn_send, BorrowKind::Shared))],
        sp(),
        &mut rep_ok,
    );
    assert!(rep_ok.is_ok(), "dyn Worker + Send should satisfy T: Worker + Send + ?Sized, got {:?}", rep_ok.diagnostics);

    let mut rep_bad = SemaReport::default();
    crate::sema::trait_sys::verify_call_trait_bounds(
        &table,
        fn_idx,
        &[Some(TypeId::ref_of_elem(dyn_plain, BorrowKind::Shared))],
        sp(),
        &mut rep_bad,
    );
    assert!(has_code(&rep_bad.diagnostics, "E0277"), "plain dyn Worker should fail Send bound with E0277, got {:?}", rep_bad.diagnostics);

    // Direct solver check for Sized on `dyn_plain` returns Failed.
    let mut rep_sized = SemaReport::default();
    let fn_sized = add_fn_ret(
        &mut table,
        "need_sized",
        vec![(x_param, TypeId::GENERIC_T)],
        TypeId::UNIT,
        vec![],
    );
    let mut gp_sized = make_gp(t_gp, GenericParamKind::Type);
    gp_sized.bounds.push(make_bound(sized_sym));
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(
        crate::core::cold_meta::FnTraitBoundsMeta {
            fn_idx: fn_sized as u32,
            generic_params: vec![gp_sized],
            where_clauses: Vec::new(),
            span: sp(),
        },
    ));
    crate::sema::trait_sys::verify_call_trait_bounds(
        &table,
        fn_sized,
        &[Some(dyn_plain)],
        sp(),
        &mut rep_sized,
    );
    assert!(has_code(&rep_sized.diagnostics, "E0277"));
    let _ = SolveResult::Proven;
}

#[test]
fn test_b3_dyn_fat_ptr_assignment_mismatch_and_nll_loans() {
    let mut table = AstTable::default();
    let m1 = table.symbols.intern("m1");
    let m2 = table.symbols.intern("m2");
    let sig1 = make_method(m1, Some(BorrowKind::Shared), false, vec![], vec![], TypeId::I32);
    let sig2 = make_method(m2, Some(BorrowKind::Mutable), false, vec![], vec![], TypeId::UNIT);
    let tr_a = register_trait_ext(&mut table, "TraitA", vec![], vec![], vec![sig1]);
    let tr_b = register_trait_ext(&mut table, "TraitB", vec![], vec![], vec![sig2]);

    let s_ty = add_struct(&mut table, "MyVal", vec![("v", TypeId::I32)], true);
    let s_name = table.symbols.intern("MyVal");
    register_impl_ext(&mut table, tr_a, s_ty, s_name, vec![m1], vec![]);

    let dyn_a = intern_dyn(&mut table, tr_a, vec![], vec![]);
    let dyn_b = intern_dyn(&mut table, tr_b, vec![], vec![]);
    let vt_a = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vt_a".to_string(),
        concrete_ty: s_ty,
        dyn_ty: dyn_a,
        trait_name: tr_a,
        drop_fn_name: None,
        method_fn_names: vec![m1],
        concrete_size: 4,
        concrete_align: 4,
        span: sp(),
    });
    let dc_a = table.cold.push_dyn_call(DynCallMeta {
        dyn_ty: dyn_a,
        trait_name: tr_a,
        method_name: m1,
        method_slot: 0,
        receiver_borrow: BorrowKind::Shared,
        param_types: Vec::new(),
        return_ty: TypeId::I32,
        span: sp(),
    });

    // 1. Assigning `&dyn TraitA` to `let x: &dyn TraitB` -> E0308.
    let mut t1 = table.clone();
    let v_sym = t1.symbols.intern("v");
    let x_sym = t1.symbols.intern("x");
    let bv = push_expr(&mut t1, ExprView::Borrow { kind: BorrowKind::Shared, target: v_sym });
    let coerce_a = push_expr(&mut t1, ExprView::DynCoerce { expr: bv, vtable_spec_idx: vt_a, is_mut: false });
    add_test_fn(
        &mut t1,
        "mismatch_trait_obj",
        vec![(v_sym, s_ty)],
        TypeId::UNIT,
        false,
        vec![(
            StmtView::Let {
                name: x_sym,
                mutable: false,
                ty: TypeId::ref_of_elem(dyn_b, BorrowKind::Shared),
                init: coerce_a,
            },
            sp(),
        )],
    );
    assert!(has_code(&SemaAnalyzer::analyze(&t1).diagnostics, "E0308"));

    // 2. Assigning `&dyn TraitA` to `let y: &mut dyn TraitA` -> E0596.
    let mut t2 = table.clone();
    let v2 = t2.symbols.intern("v2");
    let y_sym = t2.symbols.intern("y");
    let bv2 = push_expr(&mut t2, ExprView::Borrow { kind: BorrowKind::Shared, target: v2 });
    let coerce_shared = push_expr(&mut t2, ExprView::DynCoerce { expr: bv2, vtable_spec_idx: vt_a, is_mut: false });
    add_test_fn(
        &mut t2,
        "shared_to_mut_dyn_let",
        vec![(v2, s_ty)],
        TypeId::UNIT,
        false,
        vec![(
            StmtView::Let {
                name: y_sym,
                mutable: false,
                ty: TypeId::ref_of_elem(dyn_a, BorrowKind::Mutable),
                init: coerce_shared,
            },
            sp(),
        )],
    );
    assert!(has_code(&SemaAnalyzer::analyze(&t2).diagnostics, "E0596"));

    // 3. NLL loan held by `&mut dyn TraitA`: mutating `v3` while `d` is still live fails (E0503/E0499),
    //    and mutating `v3` after `d`'s last use passes.
    let mut t3 = table.clone();
    let v3 = t3.symbols.intern("v3");
    let d_sym = t3.symbols.intern("d");
    let tmp_sym = t3.symbols.intern("tmp");
    let bm3 = push_expr(&mut t3, ExprView::Borrow { kind: BorrowKind::Mutable, target: v3 });
    let coerce_mut = push_expr(&mut t3, ExprView::DynCoerce { expr: bm3, vtable_spec_idx: vt_a, is_mut: true });
    let d_var = push_expr(&mut t3, ExprView::Var(d_sym));
    let call_d = push_expr(&mut t3, ExprView::DynCall { dyn_call_idx: dc_a, receiver: d_var, list_start: 0, arg_count: 0 });
    let new_val = push_expr(&mut t3, ExprView::StructInit { struct_name: s_name, list_start: 0, list_len: 0 });
    let d_var_2 = push_expr(&mut t3, ExprView::Var(d_sym));
    let call_d2 = push_expr(&mut t3, ExprView::DynCall { dyn_call_idx: dc_a, receiver: d_var_2, list_start: 0, arg_count: 0 });
    add_test_fn(
        &mut t3,
        "nll_conflict_while_dyn_live",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: v3, mutable: true, ty: s_ty, init: new_val }, sp()),
            (StmtView::Let { name: d_sym, mutable: false, ty: TypeId::ref_of_elem(dyn_a, BorrowKind::Mutable), init: coerce_mut }, sp()),
            (StmtView::Let { name: tmp_sym, mutable: false, ty: TypeId::I32, init: call_d }, sp()),
            (StmtView::Assign { target: v3, value: new_val }, sp()),
            (StmtView::Expr(call_d2), sp()),
        ],
    );
    let rep_nll_err = SemaAnalyzer::analyze(&t3);
    assert!(!rep_nll_err.is_ok(), "expected borrow conflict while &mut dyn is still live");

    let mut t4 = table.clone();
    let v4 = t4.symbols.intern("v4");
    let d4 = t4.symbols.intern("d4");
    let tmp4 = t4.symbols.intern("tmp4");
    let bm4 = push_expr(&mut t4, ExprView::Borrow { kind: BorrowKind::Mutable, target: v4 });
    let coerce_mut4 = push_expr(&mut t4, ExprView::DynCoerce { expr: bm4, vtable_spec_idx: vt_a, is_mut: true });
    let d4_var = push_expr(&mut t4, ExprView::Var(d4));
    let call_d4 = push_expr(&mut t4, ExprView::DynCall { dyn_call_idx: dc_a, receiver: d4_var, list_start: 0, arg_count: 0 });
    let new_val4 = push_expr(&mut t4, ExprView::StructInit { struct_name: s_name, list_start: 0, list_len: 0 });
    add_test_fn(
        &mut t4,
        "nll_release_after_dyn_last_use",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: v4, mutable: true, ty: s_ty, init: new_val4 }, sp()),
            (StmtView::Let { name: d4, mutable: false, ty: TypeId::ref_of_elem(dyn_a, BorrowKind::Mutable), init: coerce_mut4 }, sp()),
            (StmtView::Let { name: tmp4, mutable: false, ty: TypeId::I32, init: call_d4 }, sp()),
            (StmtView::Assign { target: v4, value: new_val4 }, sp()),
        ],
    );
    let rep_nll_ok = SemaAnalyzer::analyze(&t4);
    assert!(rep_nll_ok.is_ok(), "expected NLL release after dyn last use, got: {:?}", rep_nll_ok.diagnostics);
}
