use super::*;
use crate::core::layout::ReprInt;
use crate::core::{BorrowKind, ExprId, Span};

#[test]
fn test_cold_meta_zero_alloc_default_and_exact_bit_interning() {
    let mut cold = AstColdMeta::default();
    assert_eq!(cold.heap_bytes(), 0);
    assert_eq!(cold.float_consts.capacity(), 0);

    let pos_zero = 0.0f64.to_bits();
    let neg_zero = (-0.0f64).to_bits();
    let pi = std::f64::consts::PI.to_bits();

    let idx0 = cold.intern_const64(Const64Kind::Float, pos_zero);
    let idx1 = cold.intern_const64(Const64Kind::Float, neg_zero);
    let idx2 = cold.intern_const64(Const64Kind::Float, pi);
    let idx0_dup = cold.intern_const64(Const64Kind::Float, pos_zero);
    let idx1_dup = cold.intern_const64(Const64Kind::Float, neg_zero);

    assert_eq!(idx0, 0);
    assert_eq!(idx1, 1);
    assert_eq!(idx2, 2);
    assert_eq!(idx0_dup, idx0);
    assert_eq!(idx1_dup, idx1);
    assert_eq!(cold.const64_bits(Const64Kind::Float, idx1), Some(neg_zero));
    assert_eq!(cold.const64_bits(Const64Kind::Float, 99), None);

    let mut stream_a = Vec::new();
    let mut stream_b = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut stream_a);
    assert!(!stream_a.is_empty());

    let mut cold_reordered = AstColdMeta::new();
    cold_reordered.intern_const64(Const64Kind::Float, neg_zero);
    cold_reordered.intern_const64(Const64Kind::Float, pos_zero);
    cold_reordered.append_stream(ColdStreamKind::Semantic, &mut stream_b);
    assert_ne!(stream_a, stream_b);

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_a2_repr_union_and_unsafe_flags() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert_eq!(cold.repr(ColdReprTarget::Struct(0)), ReprSpec::of(ReprKind::Rust));
    assert_eq!(cold.repr(ColdReprTarget::Enum(0)), ReprSpec::of(ReprKind::Rust));
    assert!(!cold.fn_attrs(0).is_unsafe);
    assert!(cold.union_def(0).is_none());

    cold.set_repr(ColdReprTarget::Struct(1), ReprSpec::of(ReprKind::C));
    assert_eq!(cold.repr(ColdReprTarget::Struct(0)), ReprSpec::of(ReprKind::Rust));
    assert_eq!(cold.repr(ColdReprTarget::Struct(1)), ReprSpec::of(ReprKind::C));

    let mut u8_repr = ReprSpec::of(ReprKind::Rust);
    u8_repr.int_repr = Some(ReprInt::U8);
    cold.set_repr(ColdReprTarget::Enum(0), u8_repr);
    assert_eq!(cold.repr(ColdReprTarget::Enum(0)), u8_repr);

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

    cold.set_fn_attr(2, FnColdAttr::Unsafe(true));
    assert!(!cold.fn_attrs(1).is_unsafe);
    assert!(cold.fn_attrs(2).is_unsafe);

    let mut stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut stream);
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
    cold.append_stream(ColdStreamKind::Semantic, &mut s1);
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
    assert!(!cold.query_crate_attr(CrateAttrQuery::NoStd));
    assert!(!cold.query_crate_attr(CrateAttrQuery::NoMain));
    assert_eq!(cold.fn_attrs(0).inline_hint, InlineHint::None);
    assert!(!cold.fn_attrs(0).is_cold);
    assert!(!cold.fn_attrs(0).is_intrinsic);
    assert_eq!(cold.lang_item(LangItem::Panic), None);

    let mut empty_stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut empty_stream);
    assert!(empty_stream.is_empty());

    cold.apply_crate_attr(CrateAttrOp::NoStd(true));
    cold.apply_crate_attr(CrateAttrOp::NoMain(true));
    cold.apply_crate_attr(CrateAttrOp::Feature("intrinsics".to_string()));
    assert!(cold.query_crate_attr(CrateAttrQuery::NoStd));
    assert!(cold.query_crate_attr(CrateAttrQuery::NoMain));
    assert!(cold.query_crate_attr(CrateAttrQuery::Feature("intrinsics")));
    cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Panic, SymbolId(10)));
    cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Start, SymbolId(20)));
    cold.set_fn_attr(2, FnColdAttr::Inline(InlineHint::Always));
    cold.set_fn_attr(1, FnColdAttr::Inline(InlineHint::Never));
    cold.set_fn_attr(2, FnColdAttr::Cold(true));
    cold.set_fn_attr(3, FnColdAttr::Intrinsic(true));

    assert_eq!(cold.lang_item(LangItem::Panic), Some(SymbolId(10)));
    assert_eq!(cold.fn_attrs(0).inline_hint, InlineHint::None);
    assert_eq!(cold.fn_attrs(1).inline_hint, InlineHint::Never);
    assert_eq!(cold.fn_attrs(2).inline_hint, InlineHint::Always);
    assert!(cold.fn_attrs(2).is_cold);
    assert!(!cold.fn_attrs(1).is_cold);
    assert!(cold.fn_attrs(3).is_intrinsic);
    assert!(!cold.fn_attrs(0).is_intrinsic);

    let mut s1 = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut s1);
    assert!(!s1.is_empty());

    let mut cold_reordered = AstColdMeta::new();
    cold_reordered.apply_crate_attr(CrateAttrOp::NoStd(true));
    cold_reordered.apply_crate_attr(CrateAttrOp::NoMain(true));
    cold_reordered.apply_crate_attr(CrateAttrOp::Feature("intrinsics".to_string()));
    cold_reordered.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Start, SymbolId(20)));
    cold_reordered.apply_crate_attr(CrateAttrOp::LangItem(LangItem::Panic, SymbolId(10)));
    cold_reordered.set_fn_attr(2, FnColdAttr::Inline(InlineHint::Always));
    cold_reordered.set_fn_attr(1, FnColdAttr::Inline(InlineHint::Never));
    cold_reordered.set_fn_attr(2, FnColdAttr::Cold(true));
    cold_reordered.set_fn_attr(3, FnColdAttr::Intrinsic(true));

    let mut s2 = Vec::new();
    cold_reordered.append_stream(ColdStreamKind::Semantic, &mut s2);
    assert_eq!(s1, s2);

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_b1_trait_specs_zero_alloc_and_interning() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.pools().trait_exts.is_empty());
    assert!(cold.pools().trait_impl_exts.is_empty());
    assert!(cold.pools().assoc_projs.is_empty());
    assert!(cold.pools().fn_trait_bounds.is_empty());
    assert!(cold.pools().impl_trait_bounds.is_empty());
    assert!(cold.fn_trait_bounds(0).is_none());

    // When only legacy fields are populated, semantic stream must match zero-overhead baseline.
    cold.intern_const64(Const64Kind::Float, 1.0f64.to_bits());
    let mut legacy_only = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut legacy_only);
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
        hrtb_lifetimes: vec![],
        span: sp,
    };

    cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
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
    }));
    assert_eq!(cold.find_trait_ext(TraitExtKey::Index(0)).map(|t| t.name), Some(SymbolId(10)));
    assert_eq!(cold.find_trait_ext(TraitExtKey::Name(SymbolId(10))).map(|t| t.trait_idx), Some(0));

    cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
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
    }));
    assert_eq!(
        cold.pools()
            .trait_impl_exts
            .iter()
            .filter(|i| i.trait_name == SymbolId(10))
            .count(),
        1
    );
    assert_eq!(
        cold.pools()
            .trait_impl_exts
            .iter()
            .find(|i| i.impl_idx == 0)
            .map(|i| i.target_ty),
        Some(TypeId::I32)
    );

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
    assert!(cold.update_entry(ColdEntryUpdate::AssocProjResolved {
        proj_idx,
        resolved_ty: TypeId::I64,
    }));
    assert_eq!(
        cold.find_assoc_proj_by_type(proj_ty).and_then(|m| m.resolved_ty),
        Some(TypeId::I64)
    );

    cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: 2,
        generic_params: vec![t_param],
        where_clauses: vec![where_pred],
        span: sp,
    }));
    assert!(cold
        .fn_trait_bounds(2)
        .is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty()));
    assert!(cold.fn_trait_bounds(0).is_none());

    let impl_ty = cold.intern_impl_trait_bounds(ImplTraitBoundsMeta {
        bounds: vec![clone_bound],
        lifetime_bounds: vec![],
        resolved_ty: None,
        is_return_position: true,
        span: sp,
    });
    assert!(impl_ty.is_impl_trait());
    let bound_idx = impl_ty.impl_trait_idx().expect("impl trait idx");
    assert!(cold.update_entry(ColdEntryUpdate::ImplTraitResolved {
        bound_idx,
        resolved_ty: TypeId::I32,
    }));
    assert_eq!(
        cold.find_impl_trait_by_type(impl_ty).and_then(|m| m.resolved_ty),
        Some(TypeId::I32)
    );

    let mut with_traits = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut with_traits);
    assert!(!with_traits.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_b2_tuples_fn_ptrs_closures_and_hrtb() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.pools().tuples.is_empty());
    assert!(cold.pools().fn_ptrs.is_empty());
    assert!(cold.pools().closures.is_empty());

    let sp = Span::new(1, 20);
    let make_tup = |elems: Vec<TypeId>| TupleMeta {
        elem_types: elems,
        elem_offsets: Vec::new(),
        size_bytes: 0,
        align_bytes: 1,
        is_copy: false,
        span: sp,
    };
    let t_ty = cold.intern_tuple(make_tup(vec![TypeId::I32, TypeId::BOOL]));
    let t_dup = cold.intern_tuple(make_tup(vec![TypeId::I32, TypeId::BOOL]));
    let t_other = cold.intern_tuple(make_tup(vec![TypeId::I64]));
    assert_eq!(t_ty, t_dup);
    assert_ne!(t_ty, t_other);
    assert!(t_ty.is_tuple());
    let t_idx = t_ty.tuple_idx().expect("tuple idx");
    assert!(cold.update_entry(ColdEntryUpdate::TupleLayout {
        tuple_idx: t_idx,
        elem_offsets: vec![0, 4],
        size_bytes: 8,
        align_bytes: 4,
        is_copy: true,
    }));
    let t_meta = cold.tuple_meta(t_idx).expect("tuple meta");
    assert_eq!(t_meta.elem_types, vec![TypeId::I32, TypeId::BOOL]);
    assert_eq!(t_meta.elem_offsets, vec![0, 4]);
    assert_eq!(t_meta.size_bytes, 8);
    assert_eq!(t_meta.align_bytes, 4);
    assert!(t_meta.is_copy);

    let lt_a = SymbolId(100);
    let ref_i32 = TypeId::REF_I32;
    let fp_ty = cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![ref_i32, TypeId::I32],
        return_ty: TypeId::I64,
        is_unsafe: false,
        hrtb_lifetimes: vec![lt_a],
        span: sp,
    });
    let fp_dup = cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![ref_i32, TypeId::I32],
        return_ty: TypeId::I64,
        is_unsafe: false,
        hrtb_lifetimes: vec![lt_a],
        span: sp,
    });
    let fp_unsafe = cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![ref_i32, TypeId::I32],
        return_ty: TypeId::I64,
        is_unsafe: true,
        hrtb_lifetimes: vec![lt_a],
        span: sp,
    });
    assert_eq!(fp_ty, fp_dup);
    assert_ne!(fp_ty, fp_unsafe);
    assert!(fp_ty.is_fn_ptr());
    let fp_idx = fp_ty.fn_ptr_idx().expect("fn ptr idx");
    let sig = cold.fn_ptr_sig(fp_idx).expect("fn ptr sig");
    assert_eq!(sig.param_types, vec![ref_i32, TypeId::I32]);
    assert_eq!(sig.return_ty, TypeId::I64);
    assert_eq!(sig.hrtb_lifetimes, vec![lt_a]);
    assert!(!sig.is_unsafe);

    let (clo_idx, clo_ty) = cold.push_closure(ClosureMeta {
        closure_idx: 99,
        env_struct_idx: None,
        env_struct_name: SymbolId(200),
        fn_kind: ClosureFnKind::FnMut,
        is_move: false,
        is_copy: false,
        param_names: vec![SymbolId(201)],
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        captures: vec![ClosureCaptureSpec {
            name: SymbolId(202),
            ty: TypeId::MUT_REF_I32,
            mode: CaptureMode::ByMutRef,
            field_idx: 0,
            span: sp,
        }],
        call_fn_name: SymbolId::NONE,
        call_mut_fn_name: SymbolId(203),
        call_once_fn_name: SymbolId(204),
        fn_ptr_adapter_name: SymbolId::NONE,
        span: sp,
    });
    assert_eq!(clo_idx, 0);
    assert_eq!(clo_ty.closure_idx(), Some(0));
    assert!(clo_ty.is_closure_ty());
    assert!(cold.update_entry(ColdEntryUpdate::ClosureEnv {
        closure_idx: clo_idx,
        env_struct_idx: 7,
        is_copy: false,
    }));
    let c_meta = cold.closure_meta(clo_idx).expect("closure meta");
    assert_eq!(c_meta.closure_idx, 0);
    assert_eq!(c_meta.env_struct_idx, Some(7));
    assert!(!c_meta.captures.is_empty());
    assert_eq!(c_meta.fn_kind, ClosureFnKind::FnMut);

    let wp = WherePredicateSpec {
        target_ty: TypeId::GENERIC_T,
        target_name: SymbolId(1),
        bounds: vec![],
        lifetime_bounds: vec![],
        hrtb_lifetimes: vec![lt_a],
        span: sp,
    };
    assert_eq!(wp.hrtb_lifetimes, vec![lt_a]);

    let mut stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut stream);
    assert!(!stream.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_cold_meta_b3_dyn_trait_vtable_and_dyn_call_pools() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.pools().dyn_traits.is_empty());
    assert!(cold.pools().vtable_specs.is_empty());
    assert!(cold.pools().dyn_calls.is_empty());

    let sp = Span::new(5, 25);
    let dt0 = cold.intern_dyn_trait(DynTraitSpec {
        trait_name: SymbolId(10),
        trait_args: vec![TypeId::I32],
        assoc_bindings: vec![AssocBindingSpec {
            name: SymbolId(11),
            ty: TypeId::BOOL,
            span: sp,
        }],
        auto_bounds: vec![SymbolId(12)],
        lifetime_bound: None,
        span: sp,
    });
    let dt0_dup = cold.intern_dyn_trait(DynTraitSpec {
        trait_name: SymbolId(10),
        trait_args: vec![TypeId::I32],
        assoc_bindings: vec![AssocBindingSpec {
            name: SymbolId(11),
            ty: TypeId::BOOL,
            span: sp,
        }],
        auto_bounds: vec![SymbolId(12)],
        lifetime_bound: None,
        span: sp,
    });
    assert_eq!(dt0, dt0_dup);
    assert!(dt0.is_dyn_trait());
    assert_eq!(cold.pools().dyn_traits.len(), 1);

    let vt_idx = cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_S_for_Tr".to_string(),
        concrete_ty: TypeId::struct_type(0),
        dyn_ty: dt0,
        trait_name: SymbolId(10),
        drop_fn_name: None,
        method_fn_names: vec![SymbolId(20)],
        concrete_size: 8,
        concrete_align: 4,
        span: sp,
    });
    let vt_dup = cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vtable_S_for_Tr".to_string(),
        concrete_ty: TypeId::struct_type(0),
        dyn_ty: dt0,
        trait_name: SymbolId(10),
        drop_fn_name: None,
        method_fn_names: vec![],
        concrete_size: 0,
        concrete_align: 1,
        span: sp,
    });
    assert_eq!(vt_idx, vt_dup);
    assert!(cold.update_entry(ColdEntryUpdate::VTableResolved {
        vtable_spec_idx: vt_idx,
        drop_fn_name: Some(SymbolId(21)),
        method_fn_names: vec![SymbolId(20), SymbolId(22)],
        concrete_size: 16,
        concrete_align: 8,
    }));
    assert_eq!(cold.pools().vtable_specs[vt_idx as usize].concrete_size, 16);
    assert_eq!(
        cold.pools().vtable_specs[vt_idx as usize].drop_fn_name,
        Some(SymbolId(21))
    );

    let dc_idx = cold.push_dyn_call(DynCallMeta {
        dyn_ty: dt0,
        trait_name: SymbolId(10),
        method_name: SymbolId(30),
        method_slot: 0,
        receiver_borrow: BorrowKind::Mutable,
        param_types: vec![TypeId::I32],
        return_ty: TypeId::UNKNOWN,
        span: sp,
    });
    assert_eq!(dc_idx, 0);
    assert!(cold.update_entry(ColdEntryUpdate::DynCallResolved {
        dyn_call_idx: dc_idx,
        method_slot: 1,
        return_ty: TypeId::I64,
    }));
    assert_eq!(cold.pools_mut().dyn_calls[0].method_slot, 1);
    assert_eq!(cold.pools().dyn_calls[0].return_ty, TypeId::I64);

    let mut stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut stream);
    assert!(!stream.is_empty());

    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_b4_async_machine_cold_pool_and_updates() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.pools().async_machines.is_empty());

    let sp = Span::new(10, 42);
    let (m_idx, sm_ty) = cold.push_async_machine(AsyncMachineMeta {
        machine_idx: 99,
        fn_idx: Some(0),
        state_struct_idx: None,
        state_struct_name: SymbolId(100),
        poll_fn_name: SymbolId(101),
        poll_fn_idx: None,
        output_ty: TypeId::I32,
        suspend_count: 2,
        is_move: true,
        is_send: false,
        suspend_vars: Vec::new(),
        span: sp,
    });
    assert_eq!(m_idx, 0);
    assert_eq!(sm_ty, TypeId::future_sm(0));
    assert_eq!(cold.async_machine_meta(0).map(|m| m.machine_idx), Some(0));
    assert_eq!(cold.pools().async_machines.len(), 1);

    assert!(cold.update_entry(ColdEntryUpdate::AsyncMachineResolved {
        machine_idx: 0,
        state_struct_idx: Some(3),
        poll_fn_idx: Some(7),
        is_send: true,
        suspend_vars: vec![AsyncSuspendVarSpec {
            name: SymbolId(200),
            ty: TypeId::I64,
            def_stage: 0,
            last_use_stage: 1,
            slot_offset: 8,
            field_idx: 1,
            span: sp,
        }],
    }));
    let updated = cold.async_machine_meta(0).unwrap();
    assert_eq!(updated.state_struct_idx, Some(3));
    assert_eq!(updated.poll_fn_idx, Some(7));
    assert!(updated.is_send);
    assert_eq!(updated.suspend_vars.len(), 1);
    assert_eq!(updated.suspend_vars[0].slot_offset, 8);
    cold.pools_mut().async_machines[0].suspend_count = 3;
    assert_eq!(cold.async_machine_meta(0).unwrap().suspend_count, 3);

    let mut stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut stream);
    assert!(!stream.is_empty());
    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}

#[test]
fn test_b4_async_fn_signature_flag_and_hash() {
    use crate::core::pod_ast::{AstTable, FunctionDef};

    let mut table = AstTable::default();
    let f_name = table.symbols.intern("async_fetch");
    let sm_name = table.symbols.intern("__AsyncState_0");
    let poll_name = table.symbols.intern("__AsyncState_0::poll");
    let sp = Span::new(0, 20);
    table.functions.push(FunctionDef {
        name: f_name,
        name_span: sp,
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });
    let sync_sig = table.signature("m", Some(&table.functions[0]));
    assert!(!sync_sig.is_async());
    let sync_ih = table.interface_hash();

    table.cold.push_async_machine(AsyncMachineMeta {
        machine_idx: 0,
        fn_idx: Some(0),
        state_struct_idx: None,
        state_struct_name: sm_name,
        poll_fn_name: poll_name,
        poll_fn_idx: None,
        output_ty: TypeId::I32,
        suspend_count: 1,
        is_move: false,
        is_send: true,
        suspend_vars: Vec::new(),
        span: sp,
    });
    let async_sig = table.signature("m", Some(&table.functions[0]));
    assert!(async_sig.is_async());
    assert_ne!(async_sig.semantic_hash, sync_sig.semantic_hash);
    assert_ne!(table.interface_hash(), sync_ih);
}

#[test]
fn test_b5_proc_macro_cold_pool_roundtrip_and_flag() {
    use crate::core::pod_ast::{AstTable, FunctionDef, FunctionSignature};

    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.pools().proc_macro_defs.is_empty());
    assert_eq!(
        cold.find_proc_macro(ProcMacroKind::Derive, SymbolId(1)),
        None
    );

    let sp = Span::new(4, 28);
    let idx0 = cold.push_proc_macro(ProcMacroMeta {
        kind: ProcMacroKind::Derive,
        macro_name: SymbolId(10),
        fn_name: SymbolId(11),
        fn_idx: None,
        helper_attrs: vec![SymbolId(12)],
        span: sp,
    });
    assert_eq!(idx0, 0);
    assert!(cold.heap_bytes() > 0);
    assert_eq!(
        cold.find_proc_macro(ProcMacroKind::Derive, SymbolId(10))
            .map(|m| (m.fn_name, m.fn_idx, m.helper_attrs.as_slice())),
        Some((SymbolId(11), None, &[SymbolId(12)][..]))
    );

    // Same (kind, macro_name) deduplicates and updates cleanly; distinct kind stays separate.
    let idx0_dup = cold.push_proc_macro(ProcMacroMeta {
        kind: ProcMacroKind::Derive,
        macro_name: SymbolId(10),
        fn_name: SymbolId(11),
        fn_idx: None,
        helper_attrs: vec![SymbolId(12), SymbolId(13)],
        span: sp,
    });
    assert_eq!(idx0_dup, 0);
    assert_eq!(cold.pools().proc_macro_defs.len(), 1);
    assert_eq!(cold.pools().proc_macro_defs[0].helper_attrs.len(), 2);

    let idx1 = cold.push_proc_macro(ProcMacroMeta {
        kind: ProcMacroKind::Attribute,
        macro_name: SymbolId(10),
        fn_name: SymbolId(14),
        fn_idx: Some(2),
        helper_attrs: Vec::new(),
        span: sp,
    });
    assert_eq!(idx1, 1);

    assert!(cold.update_entry(ColdEntryUpdate::ProcMacroResolved {
        proc_idx: idx0,
        fn_idx: Some(5),
    }));
    assert!(!cold.update_entry(ColdEntryUpdate::ProcMacroResolved {
        proc_idx: 99,
        fn_idx: Some(1),
    }));
    assert_eq!(cold.pools().proc_macro_defs[0].fn_idx, Some(5));
    cold.pools_mut().proc_macro_defs[1].fn_idx = Some(8);
    assert_eq!(
        cold.find_proc_macro(ProcMacroKind::Attribute, SymbolId(10))
            .and_then(|m| m.fn_idx),
        Some(8)
    );

    let mut stream = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut stream);
    assert!(!stream.is_empty());
    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);

    let mut table = AstTable::default();
    let f_name = table.symbols.intern("my_derive");
    table.functions.push(FunctionDef {
        name: f_name,
        name_span: sp,
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: sp,
    });
    let mut plain_sig = table.signature("m", Some(&table.functions[0]));
    assert!(!plain_sig.is_proc_macro());
    plain_sig.set_proc_macro(true);
    assert!(plain_sig.is_proc_macro());
    plain_sig.set_proc_macro(false);
    assert!(!plain_sig.is_proc_macro());
    let plain_ih = table.interface_hash();

    table.cold.push_proc_macro(ProcMacroMeta {
        kind: ProcMacroKind::Function,
        macro_name: f_name,
        fn_name: f_name,
        fn_idx: Some(0),
        helper_attrs: Vec::new(),
        span: sp,
    });
    let macro_sig = table.signature("m", Some(&table.functions[0]));
    assert!(macro_sig.is_proc_macro());
    assert_ne!(macro_sig.fn_flags() & FunctionSignature::FN_FLAG_PROC_MACRO, 0);
    assert_ne!(macro_sig.semantic_hash, plain_sig.semantic_hash);
    assert_ne!(table.interface_hash(), plain_ih);
}

#[test]
fn test_cold_meta_d4_match_pat_let_else_mod_path_zero_alloc() {
    let mut cold = AstColdMeta::new();
    assert_eq!(cold.heap_bytes(), 0);
    assert!(cold.match_arm_exts().is_empty());
    assert!(cold.let_elses().is_empty());
    assert!(cold.mod_paths().is_empty());

    let sp = Span::new(1, 25);
    let pat = MatchPatKind::Variant {
        enum_name: SymbolId(1),
        variant_name: SymbolId(2),
        subpats: vec![
            MatchPatKind::Range {
                start: 0,
                end: 10,
                inclusive: false,
            },
            MatchPatKind::CharLit('a' as u32),
            MatchPatKind::IntLit(42),
        ],
    };
    let arm_idx = cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp,
        guard: Some(ExprId(9)),
        pat: pat.clone(),
    });
    assert_eq!(arm_idx, 0);
    assert_eq!(cold.match_arm_ext(arm_idx).map(|m| &m.pat), Some(&pat));
    assert_eq!(
        cold.match_arm_ext_by_span(sp).and_then(|m| m.guard),
        Some(ExprId(9))
    );

    let le_idx = cold.push_let_else(LetElseMeta {
        pat: MatchPatKind::Tuple(vec![MatchPatKind::Wildcard, MatchPatKind::Binding(SymbolId(3))]),
        init: ExprId(5),
        else_start: 10,
        else_len: 3,
        span: sp,
    });
    assert_eq!(le_idx, 0);
    if let Some(m) = cold.let_else_mut(le_idx) {
        m.else_len = 4;
    }
    assert_eq!(cold.let_else(le_idx).map(|m| m.else_len), Some(4));

    let mp_idx = cold.register_mod_path(ModPathMeta {
        mod_name: SymbolId(7),
        file_path: "dir/foo.rs".to_string(),
        span: sp,
    });
    assert_eq!(mp_idx, 0);
    assert_eq!(
        cold.mod_path_by_name(SymbolId(7)).map(|m| m.file_path.as_str()),
        Some("dir/foo.rs")
    );

    let mut s = Vec::new();
    cold.append_stream(ColdStreamKind::Semantic, &mut s);
    assert!(!s.is_empty());
    assert!(cold.reclaim() > 0);
    assert_eq!(cold.heap_bytes(), 0);
}
