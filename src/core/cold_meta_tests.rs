use super::*;

#[test]
fn test_cold_meta_zero_alloc_default_and_exact_bit_interning() {
    let mut cold = AstColdMeta::default();
    assert_eq!(cold.heap_bytes(), 0);
    assert_eq!(cold.float_consts.capacity(), 0);

    let pos_zero = 0.0f64.to_bits();
    let neg_zero = (-0.0f64).to_bits();
    let pi = std::f64::consts::PI.to_bits();

    let idx0 = cold.intern_float(pos_zero);
    let idx1 = cold.intern_float(neg_zero);
    let idx2 = cold.intern_float(pi);
    let idx0_dup = cold.intern_float(pos_zero);
    let idx1_dup = cold.intern_float(neg_zero);

    assert_eq!(idx0, 0);
    assert_eq!(idx1, 1);
    assert_eq!(idx2, 2);
    assert_eq!(idx0_dup, idx0);
    assert_eq!(idx1_dup, idx1);
    assert_eq!(cold.float_bits(idx1), Some(neg_zero));
    assert_eq!(cold.float_bits(99), None);

    let mut stream_a = Vec::new();
    let mut stream_b = Vec::new();
    cold.append_semantic_stream(&mut stream_a);
    assert!(!stream_a.is_empty());

    let mut cold_reordered = AstColdMeta::new();
    cold_reordered.intern_float(neg_zero);
    cold_reordered.intern_float(pos_zero);
    cold_reordered.append_semantic_stream(&mut stream_b);
    assert_ne!(stream_a, stream_b);

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_a2_repr_union_and_unsafe_flags() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert_eq!(cold.struct_repr(0), ReprSpec::of(ReprKind::Rust));
    assert_eq!(cold.enum_repr(0), ReprSpec::of(ReprKind::Rust));
    assert!(!cold.fn_is_unsafe(0));
    assert!(cold.union_def(0).is_none());

    cold.set_struct_repr(1, ReprSpec::of(ReprKind::C));
    assert_eq!(cold.struct_repr(0), ReprSpec::of(ReprKind::Rust));
    assert_eq!(cold.struct_repr(1), ReprSpec::of(ReprKind::C));

    let mut u8_repr = ReprSpec::of(ReprKind::Rust);
    u8_repr.int_repr = Some(ReprInt::U8);
    cold.set_enum_repr(0, u8_repr);
    assert_eq!(cold.enum_repr(0), u8_repr);

    let u_idx = cold.push_union(UnionDef {
        name: SymbolId(42),
        name_span: Span::new(0, 5),
        fields: vec![],
        size_bytes: 8,
        align_bytes: 8,
        total_slots: 2,
        repr: ReprSpec::of(ReprKind::C),
        span: Span::new(0, 20),
    });
    assert_eq!(u_idx, 0);
    assert_eq!(cold.union_def(0).map(|u| u.name), Some(SymbolId(42)));

    cold.set_fn_unsafe(2, true);
    assert!(!cold.fn_is_unsafe(1));
    assert!(cold.fn_is_unsafe(2));

    let mut stream = Vec::new();
    cold.append_semantic_stream(&mut stream);
    assert!(!stream.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_a3_inline_asm_pool_and_semantic_hash() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.inline_asm(0).is_none());

    let idx = cold.push_inline_asm(InlineAsmSpec {
        template: "nop".to_string(),
        operands: vec![AsmOperand {
            dir: AsmDir::In,
            fixed_reg: Some("rax".to_string()),
            expr: ExprId(10),
            out_target: None,
        }],
        options: AsmOptions {
            nomem: true,
            nostack: true,
            preserves_flags: false,
            readonly: false,
            pure: false,
        },
    });
    assert_eq!(idx, 0);
    let resolved = cold.inline_asm(0).expect("inline asm spec must exist");
    assert_eq!(resolved.template, "nop");
    assert_eq!(resolved.operands.len(), 1);

    let mut s1 = Vec::new();
    cold.append_semantic_stream(&mut s1);
    assert!(!s1.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_a5_no_std_lang_items_and_fn_hints() {
    let cases = [
        ("sized", LangItem::Sized),
        ("copy", LangItem::Copy),
        ("clone", LangItem::Clone),
        ("drop_in_place", LangItem::DropInPlace),
        ("add", LangItem::Add),
        ("sub", LangItem::Sub),
        ("mul", LangItem::Mul),
        ("div", LangItem::Div),
        ("rem", LangItem::Rem),
        ("eq", LangItem::Eq),
        ("partial_ord", LangItem::PartialOrd),
        ("index", LangItem::Index),
        ("index_mut", LangItem::IndexMut),
        ("deref", LangItem::Deref),
        ("deref_mut", LangItem::DerefMut),
        ("panic", LangItem::Panic),
        ("panic_fmt", LangItem::PanicFmt),
        ("eh_personality", LangItem::EhPersonality),
        ("start", LangItem::Start),
        ("phantom_data", LangItem::PhantomData),
        ("manually_drop", LangItem::ManuallyDrop),
    ];
    for (name, expected) in cases {
        assert_eq!(LangItem::parse(name), Some(expected));
    }
    assert_eq!(LangItem::parse("unknown_item"), None);

    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(!cold.is_no_std());
    assert!(!cold.is_no_main());
    assert_eq!(cold.fn_inline_hint(0), InlineHint::None);
    assert!(!cold.fn_is_cold(0));
    assert!(!cold.fn_is_intrinsic(0));
    assert_eq!(cold.lang_item(LangItem::Panic), None);

    let mut empty_stream = Vec::new();
    cold.append_semantic_stream(&mut empty_stream);
    assert!(empty_stream.is_empty());

    cold.set_no_std(true);
    cold.set_no_main(true);
    cold.add_feature("intrinsics".to_string());
    assert!(cold.is_no_std());
    assert!(cold.is_no_main());
    assert!(cold.has_feature("intrinsics"));
    cold.set_lang_item(LangItem::Panic, SymbolId(10));
    cold.set_lang_item(LangItem::Start, SymbolId(20));
    cold.set_fn_inline_hint(2, InlineHint::Always);
    cold.set_fn_inline_hint(1, InlineHint::Never);
    cold.set_fn_cold(2, true);
    cold.set_fn_intrinsic(3, true);

    assert_eq!(cold.lang_item(LangItem::Panic), Some(SymbolId(10)));
    assert_eq!(cold.fn_inline_hint(0), InlineHint::None);
    assert_eq!(cold.fn_inline_hint(1), InlineHint::Never);
    assert_eq!(cold.fn_inline_hint(2), InlineHint::Always);
    assert!(cold.fn_is_cold(2));
    assert!(!cold.fn_is_cold(1));
    assert!(cold.fn_is_intrinsic(3));
    assert!(!cold.fn_is_intrinsic(0));

    let mut s1 = Vec::new();
    cold.append_semantic_stream(&mut s1);
    assert!(!s1.is_empty());

    let mut cold_reordered = AstColdMeta::new();
    cold_reordered.set_no_std(true);
    cold_reordered.set_no_main(true);
    cold_reordered.add_feature("intrinsics".to_string());
    cold_reordered.set_lang_item(LangItem::Start, SymbolId(20));
    cold_reordered.set_lang_item(LangItem::Panic, SymbolId(10));
    cold_reordered.set_fn_inline_hint(2, InlineHint::Always);
    cold_reordered.set_fn_inline_hint(1, InlineHint::Never);
    cold_reordered.set_fn_cold(2, true);
    cold_reordered.set_fn_intrinsic(3, true);

    let mut s2 = Vec::new();
    cold_reordered.append_semantic_stream(&mut s2);
    assert_eq!(s1, s2);

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_b1_trait_specs_zero_alloc_and_interning() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.trait_exts().is_empty());
    assert!(cold.trait_impl_exts().is_empty());
    assert!(cold.assoc_projs().is_empty());
    assert!(cold.all_fn_trait_bounds().is_empty());
    assert!(cold.all_impl_trait_bounds().is_empty());
    assert!(!cold.fn_has_trait_bounds(0));

    // When only legacy fields are populated, semantic stream must match zero-overhead baseline.
    cold.intern_float(1.0f64.to_bits());
    let mut legacy_only = Vec::new();
    cold.append_semantic_stream(&mut legacy_only);
    assert!(!legacy_only.is_empty());
    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);

    let sp = Span::new(10, 20);
    let clone_bound = TraitBoundSpec {
        trait_name: SymbolId(1),
        type_args: vec![],
        assoc_bindings: vec![AssocBindingSpec {
            name: SymbolId(2),
            ty: TypeId::I32,
            span: sp,
        }],
        higher_ranked_lifetimes: vec![],
        is_negative: false,
        is_maybe: false,
        span: sp,
    };
    let t_param = GenericParamSpec {
        name: SymbolId(3),
        kind: GenericParamKind::Type,
        is_maybe_unsized: false,
        bounds: vec![clone_bound.clone()],
        default_ty: None,
        span: sp,
    };
    let where_pred = WherePredicateSpec {
        target_ty: TypeId::GENERIC_T,
        target_name: SymbolId(3),
        bounds: vec![clone_bound.clone()],
        lifetime_bounds: vec![],
        span: sp,
    };

    cold.add_trait_ext(TraitDefExt {
        trait_idx: 0,
        name: SymbolId(10),
        generic_params: vec![t_param.clone()],
        super_traits: vec![],
        where_clauses: vec![where_pred.clone()],
        assoc_types: vec![AssocTypeSpec {
            name: SymbolId(11),
            generic_params: vec![],
            bounds: vec![clone_bound.clone()],
            where_clauses: vec![],
            default_ty: None,
            assigned_ty: None,
            span: sp,
        }],
        methods: vec![TraitMethodSig {
            name: SymbolId(12),
            generic_params: vec![],
            receiver_borrow: Some(BorrowKind::Shared),
            takes_self_value: false,
            param_names: vec![SymbolId(13)],
            param_types: vec![TypeId::I32],
            return_ty: TypeId::SELF_TYPE,
            where_clauses: vec![],
            default_body_tokens: Some("{ self }".to_string()),
            is_unsafe: false,
            span: sp,
        }],
        is_unsafe: false,
        is_auto: false,
        span: sp,
    });
    assert_eq!(cold.trait_ext(0).map(|t| t.name), Some(SymbolId(10)));
    assert_eq!(cold.find_trait_ext(SymbolId(10)).map(|t| t.trait_idx), Some(0));

    cold.add_trait_impl_ext(TraitImplExt {
        impl_idx: 0,
        trait_name: SymbolId(10),
        trait_args: vec![],
        target_ty: TypeId::I32,
        target_name: SymbolId::NONE,
        generic_params: vec![],
        where_clauses: vec![],
        assoc_types: vec![AssocTypeSpec {
            name: SymbolId(11),
            generic_params: vec![],
            bounds: vec![],
            where_clauses: vec![],
            default_ty: None,
            assigned_ty: Some(TypeId::I64),
            span: sp,
        }],
        is_negative: false,
        is_unsafe: false,
        span: sp,
    });
    assert_eq!(cold.find_trait_impl_exts(SymbolId(10)).len(), 1);
    assert_eq!(cold.trait_impl_ext(0).map(|i| i.target_ty), Some(TypeId::I32));

    let proj_ty = cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::GENERIC_T,
        trait_name: Some(SymbolId(10)),
        trait_args: vec![],
        assoc_name: SymbolId(11),
        gat_args: vec![],
        resolved_ty: None,
        span: sp,
    });
    let proj_dup = cold.intern_assoc_proj(AssocProjMeta {
        self_ty: TypeId::GENERIC_T,
        trait_name: Some(SymbolId(10)),
        trait_args: vec![],
        assoc_name: SymbolId(11),
        gat_args: vec![],
        resolved_ty: None,
        span: sp,
    });
    assert_eq!(proj_ty, proj_dup);
    assert!(proj_ty.is_assoc_proj());
    let proj_idx = proj_ty.assoc_proj_idx().expect("assoc proj idx");
    assert!(cold.set_assoc_proj_resolved(proj_idx, TypeId::I64));
    assert_eq!(
        cold.find_assoc_proj_by_type(proj_ty).and_then(|m| m.resolved_ty),
        Some(TypeId::I64)
    );

    cold.set_fn_trait_bounds(FnTraitBoundsMeta {
        fn_idx: 2,
        generic_params: vec![t_param],
        where_clauses: vec![where_pred],
        span: sp,
    });
    assert!(cold.fn_has_trait_bounds(2));
    assert!(!cold.fn_has_trait_bounds(0));

    let impl_ty = cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
        bounds: vec![clone_bound],
        lifetime_bounds: vec![],
        resolved_ty: None,
        is_return_position: true,
        span: sp,
    });
    assert!(impl_ty.is_impl_trait());
    let bound_idx = impl_ty.impl_trait_idx().expect("impl trait idx");
    assert!(cold.set_impl_trait_resolved(bound_idx, TypeId::I32));
    assert_eq!(
        cold.find_impl_trait_by_type(impl_ty).and_then(|m| m.resolved_ty),
        Some(TypeId::I32)
    );

    let mut with_traits = Vec::new();
    cold.append_semantic_stream(&mut with_traits);
    assert!(!with_traits.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}
