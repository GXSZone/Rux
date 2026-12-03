use super::*;
use crate::core::BorrowKind;

fn f(ty: TypeId) -> FieldLayoutInput {
    FieldLayoutInput::from_primitive(ty).expect("primitive type should have known layout")
}

#[test]
fn test_primitive_size_align_64bit_abi() {
    assert_eq!(primitive_size_align(TypeId::UNIT), Some((0, 1)));
    assert_eq!(primitive_size_align(TypeId::NEVER), Some((0, 1)));
    assert_eq!(primitive_size_align(TypeId::BOOL), Some((1, 1)));
    assert_eq!(primitive_size_align(TypeId::U8), Some((1, 1)));
    assert_eq!(primitive_size_align(TypeId::I8), Some((1, 1)));
    assert_eq!(primitive_size_align(TypeId::U16), Some((2, 2)));
    assert_eq!(primitive_size_align(TypeId::I16), Some((2, 2)));
    assert_eq!(primitive_size_align(TypeId::I32), Some((4, 4)));
    assert_eq!(primitive_size_align(TypeId::U32), Some((4, 4)));
    assert_eq!(primitive_size_align(TypeId::F32), Some((4, 4)));
    assert_eq!(primitive_size_align(TypeId::CHAR), Some((4, 4)));
    assert_eq!(primitive_size_align(TypeId::I64), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::U64), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::F64), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::ISIZE), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::USIZE), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::REF_I32), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::MUT_REF_I32), Some((8, 8)));
    let ref_vec = TypeId::ref_of_elem(TypeId::VEC_I32, crate::core::BorrowKind::Shared);
    assert_eq!(primitive_size_align(ref_vec), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::fn_ptr(0)), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::STR), Some((16, 8)));
    assert_eq!(primitive_size_align(TypeId::BYTES), Some((16, 8)));
    assert_eq!(primitive_size_align(TypeId::STRING), Some((16, 8)));
    assert_eq!(primitive_size_align(TypeId::VEC_I32), Some((16, 8)));
    assert_eq!(
        primitive_size_align(TypeId::map_of(TypeId::I32, TypeId::I64)),
        Some((16, 8))
    );
    assert_eq!(primitive_size_align(TypeId::array_i32(3)), Some((12, 4)));
    assert_eq!(primitive_size_align(TypeId::struct_type(0)), None);

    // Wave B3: `dyn Trait` DST is unsized (`None`), while `&dyn`/`&mut dyn`/`*const dyn`/`*mut dyn` are 16B fat pointers.
    let dyn_ty = TypeId::dyn_trait(0);
    let ref_dyn = TypeId::ref_of_elem(dyn_ty, crate::core::BorrowKind::Shared);
    let mut_ref_dyn = TypeId::ref_of_elem(dyn_ty, crate::core::BorrowKind::Mutable);
    let ptr_const_dyn = TypeId::raw_ptr_of(dyn_ty, false);
    let ptr_mut_dyn = TypeId::raw_ptr_of(dyn_ty, true);
    let ref_ref_dyn = TypeId::ref_of_elem(ref_dyn, crate::core::BorrowKind::Shared);
    assert_eq!(primitive_size_align(dyn_ty), None);
    assert_eq!(primitive_size_align(ref_dyn), Some((16, 8)));
    assert_eq!(primitive_size_align(mut_ref_dyn), Some((16, 8)));
    assert_eq!(primitive_size_align(ptr_const_dyn), Some((16, 8)));
    assert_eq!(primitive_size_align(ptr_mut_dyn), Some((16, 8)));
    assert_eq!(primitive_size_align(ref_ref_dyn), Some((8, 8)));
    // Thin pointers to sized/slice/str targets remain untouched.
    assert_eq!(primitive_size_align(TypeId::raw_ptr_of(TypeId::I32, false)), Some((8, 8)));
    assert_eq!(primitive_size_align(TypeId::ref_of_elem(TypeId::array_i32(4), crate::core::BorrowKind::Shared)), Some((8, 8)));
}

#[test]
fn test_resolve_nested_array_and_composite_query() {
    let query = |ty: TypeId| -> Option<(u32, u32)> {
        if ty == TypeId::struct_type(7) {
            Some((24, 8))
        } else {
            None
        }
    };
    let arr_s = TypeId::array_of(TypeId::struct_type(7), 3);
    assert_eq!(resolve_type_size_align(arr_s, &query), Some((72, 8)));
    let nested_arr = TypeId::array_of(arr_s, 2);
    assert_eq!(resolve_type_size_align(nested_arr, &query), Some((144, 8)));
}

#[test]
fn test_repr_spec_validation_and_conflicts() {
    let mut base = ReprSpec::c();
    assert!(base.merge(ReprSpec::transparent()).is_err());

    let packed_and_align = ReprSpec {
        kind: ReprKind::C,
        packed: Some(2),
        align: Some(8),
        int_repr: None,
    };
    assert!(packed_and_align.validate_for(ReprTarget::Generic).is_err());

    let bad_packed = ReprSpec {
        kind: ReprKind::C,
        packed: Some(3),
        align: None,
        int_repr: None,
    };
    assert!(bad_packed.validate_for(ReprTarget::Generic).is_err());

    let zero_align = ReprSpec {
        kind: ReprKind::Rust,
        packed: None,
        align: Some(0),
        int_repr: None,
    };
    assert!(zero_align.validate_for(ReprTarget::Generic).is_err());

    let trans_align = ReprSpec {
        kind: ReprKind::Transparent,
        packed: None,
        align: Some(4),
        int_repr: None,
    };
    assert!(trans_align.validate_for(ReprTarget::Generic).is_err());

    let struct_int = ReprSpec {
        kind: ReprKind::Rust,
        packed: None,
        align: None,
        int_repr: Some(ReprInt::U8),
    };
    assert!(struct_int.validate_for(ReprTarget::Struct).is_err());
    assert!(struct_int.validate_for(ReprTarget::Enum).is_ok());

    let enum_packed = ReprSpec {
        kind: ReprKind::C,
        packed: Some(1),
        align: None,
        int_repr: None,
    };
    assert!(enum_packed.validate_for(ReprTarget::Enum).is_err());
}

#[test]
fn test_repr_c_padding_tail_and_align_modifiers_match_rustc() {
    // #[repr(C)] struct S { a: u8, b: i32, c: u8, d: i64 } -> size=24, align=8, off=(0,4,8,16)
    let fields = [f(TypeId::U8), f(TypeId::I32), f(TypeId::U8), f(TypeId::I64)];
    let layout = LayoutEngine::compute_struct_layout(
        ReprSpec::c(),
        &fields,
        LayoutOptions::default(),
    )
    .unwrap();
    assert_eq!(layout.size_bytes, 24);
    assert_eq!(layout.align_bytes, 8);
    assert_eq!(layout.field_offsets, vec![0, 4, 8, 16]);
    assert_eq!(layout.total_slots, 6);
    assert!(!layout.is_zst);

    // #[repr(C, align(16))] struct A { a: u8, b: i32 } -> size=16, align=16, off=(0,4)
    let align16 = ReprSpec {
        kind: ReprKind::C,
        packed: None,
        align: Some(16),
        int_repr: None,
    };
    let l_align16 = LayoutEngine::compute_struct_layout(
        align16,
        &[f(TypeId::U8), f(TypeId::I32)],
        LayoutOptions::default(),
    )
    .unwrap();
    assert_eq!(l_align16.size_bytes, 16);
    assert_eq!(l_align16.align_bytes, 16);
    assert_eq!(l_align16.field_offsets, vec![0, 4]);
}

#[test]
fn test_repr_c_packed_1_and_2_match_rustc() {
    let fields = [f(TypeId::U8), f(TypeId::I32), f(TypeId::U8), f(TypeId::I64)];

    let p1 = ReprSpec {
        kind: ReprKind::C,
        packed: Some(1),
        align: None,
        int_repr: None,
    };
    let l1 =
        LayoutEngine::compute_struct_layout(p1, &fields, LayoutOptions::default()).unwrap();
    assert_eq!(l1.size_bytes, 14);
    assert_eq!(l1.align_bytes, 1);
    assert_eq!(l1.field_offsets, vec![0, 1, 5, 6]);

    let p2 = ReprSpec {
        kind: ReprKind::C,
        packed: Some(2),
        align: None,
        int_repr: None,
    };
    let l2 =
        LayoutEngine::compute_struct_layout(p2, &fields, LayoutOptions::default()).unwrap();
    assert_eq!(l2.size_bytes, 16);
    assert_eq!(l2.align_bytes, 2);
    assert_eq!(l2.field_offsets, vec![0, 2, 6, 8]);
}

#[test]
fn test_repr_rust_reordering_and_original_index_mapping_match_rustc() {
    // struct RustReordered { a: u8, b: i32, c: u8, d: i64 } -> size=16, align=8, off=(12,8,13,0)
    let fields = [f(TypeId::U8), f(TypeId::I32), f(TypeId::U8), f(TypeId::I64)];
    let layout = LayoutEngine::compute_struct_layout(
        ReprSpec::rust(),
        &fields,
        LayoutOptions::default(),
    )
    .unwrap();
    assert_eq!(layout.size_bytes, 16);
    assert_eq!(layout.align_bytes, 8);
    assert_eq!(layout.field_offsets, vec![12, 8, 13, 0]);
    assert_eq!(layout.field_slots, vec![3, 2, 3, 0]);

    // #[repr(packed(2))] on repr(Rust) -> size=14, align=2, off=(12,0,13,4)
    let rp2 = ReprSpec {
        kind: ReprKind::Rust,
        packed: Some(2),
        align: None,
        int_repr: None,
    };
    let l_rp2 =
        LayoutEngine::compute_struct_layout(rp2, &fields, LayoutOptions::default()).unwrap();
    assert_eq!(l_rp2.size_bytes, 14);
    assert_eq!(l_rp2.align_bytes, 2);
    assert_eq!(l_rp2.field_offsets, vec![12, 0, 13, 4]);

    // Legacy decl-order compatibility mode preserves declaration order.
    let l_decl = LayoutEngine::compute_struct_layout(
        ReprSpec::rust(),
        &[f(TypeId::I32), f(TypeId::I64), f(TypeId::I32)],
        LayoutOptions {
            preserve_decl_order: true,
        },
    )
    .unwrap();
    assert_eq!(l_decl.field_offsets, vec![0, 8, 16]);
    assert_eq!(l_decl.size_bytes, 24);
}

#[test]
fn test_repr_transparent_valid_and_invalid() {
    let fields = [f(TypeId::UNIT), f(TypeId::I32), f(TypeId::NEVER)];
    let layout = LayoutEngine::compute_struct_layout(
        ReprSpec::transparent(),
        &fields,
        LayoutOptions::default(),
    )
    .unwrap();
    assert_eq!(layout.size_bytes, 4);
    assert_eq!(layout.align_bytes, 4);
    assert_eq!(layout.field_offsets, vec![0, 0, 0]);
    assert!(!layout.is_zst);

    let all_zst = [f(TypeId::UNIT), f(TypeId::NEVER)];
    let zst_layout = LayoutEngine::compute_struct_layout(
        ReprSpec::transparent(),
        &all_zst,
        LayoutOptions::default(),
    )
    .unwrap();
    assert_eq!(zst_layout.size_bytes, 0);
    assert_eq!(zst_layout.align_bytes, 1);
    assert!(zst_layout.is_zst);

    let err = LayoutEngine::compute_struct_layout(
        ReprSpec::transparent(),
        &[f(TypeId::I32), f(TypeId::U8)],
        LayoutOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("more than one non-zero-sized field"));
}

#[test]
fn test_zst_structs() {
    let empty =
        LayoutEngine::compute_struct_layout(ReprSpec::c(), &[], LayoutOptions::default())
            .unwrap();
    assert_eq!(empty.size_bytes, 0);
    assert_eq!(empty.align_bytes, 1);
    assert_eq!(empty.total_slots, 0);
    assert!(empty.is_zst);

    let empty_align16 = LayoutEngine::compute_struct_layout(
        ReprSpec {
            kind: ReprKind::C,
            packed: None,
            align: Some(16),
            int_repr: None,
        },
        &[],
        LayoutOptions::default(),
    )
    .unwrap();
    assert_eq!(empty_align16.size_bytes, 0);
    assert_eq!(empty_align16.align_bytes, 16);
    assert!(empty_align16.is_zst);
}

#[test]
fn test_union_overlapping_layout_and_union_def() {
    // #[repr(C)] union U { a: u8, b: i32, c: [u8; 5] } -> size=8, align=4
    let inputs = [
        f(TypeId::U8),
        f(TypeId::I32),
        FieldLayoutInput::new(TypeId::UNKNOWN, 5, 1),
    ];
    let u = LayoutEngine::compute_union_layout(ReprSpec::c(), &inputs).unwrap();
    assert_eq!(u.size_bytes, 8);
    assert_eq!(u.align_bytes, 4);
    assert_eq!(u.field_offsets, vec![0, 0, 0]);
    assert_eq!(u.field_slots, vec![0, 0, 0]);
    assert_eq!(u.total_slots, 2);

    let udef = UnionDef {
        name: SymbolId(1),
        name_span: Span::new(0, 1),
        repr: ReprSpec::c(),
        fields: vec![
            UnionFieldDef {
                name: SymbolId(2),
                ty: TypeId::U8,
                span: Span::new(2, 3),
            },
            UnionFieldDef {
                name: SymbolId(3),
                ty: TypeId::I64,
                span: Span::new(4, 5),
            },
        ],
        size_bytes: 0,
        align_bytes: 0,
        total_slots: 0,
        is_copy: true,
        span: Span::new(0, 6),
    };
    let ul = udef.compute_layout(&|_| None).unwrap();
    assert_eq!(ul.size_bytes, 8);
    assert_eq!(ul.align_bytes, 8);
    assert_eq!(ul.field_offsets, vec![0, 0]);
}

#[test]
fn test_enum_layouts_c_like_and_payload_match_rustc() {
    // #[repr(u8)] enum E { A, B, C } -> size=1, align=1
    let repr_u8 = ReprSpec {
        kind: ReprKind::Rust,
        packed: None,
        align: None,
        int_repr: Some(ReprInt::U8),
    };
    let eu8 = LayoutEngine::compute_enum_layout(repr_u8, &[&[], &[], &[]]).unwrap();
    assert_eq!(eu8.size_bytes, 1);
    assert_eq!(eu8.align_bytes, 1);
    assert_eq!(eu8.tag_size_bytes, 1);
    assert_eq!(eu8.max_payload_size_bytes, 0);

    // #[repr(u16)] enum E { A, B } -> size=2, align=2
    let repr_u16 = ReprSpec {
        kind: ReprKind::Rust,
        packed: None,
        align: None,
        int_repr: Some(ReprInt::U16),
    };
    let eu16 = LayoutEngine::compute_enum_layout(repr_u16, &[&[], &[]]).unwrap();
    assert_eq!(eu16.size_bytes, 2);
    assert_eq!(eu16.align_bytes, 2);
    assert_eq!(eu16.tag_size_bytes, 2);

    // #[repr(C, u8)] enum E { A(u8), B(i32) } -> size=8, align=4, tag_off=0, payload_off=4
    let repr_c_u8 = ReprSpec {
        kind: ReprKind::C,
        packed: None,
        align: None,
        int_repr: Some(ReprInt::U8),
    };
    let v_a = [f(TypeId::U8)];
    let v_b = [f(TypeId::I32)];
    let ec_u8 = LayoutEngine::compute_enum_layout(repr_c_u8, &[&v_a, &v_b]).unwrap();
    assert_eq!(ec_u8.size_bytes, 8);
    assert_eq!(ec_u8.align_bytes, 4);
    assert_eq!(ec_u8.tag_offset_bytes, 0);
    assert_eq!(ec_u8.payload_offset_bytes, 4);
    assert_eq!(ec_u8.max_payload_size_bytes, 4);

    // #[repr(C)] enum E { A(u8), B(i32) } -> size=8, align=4, tag=4B
    let ec = LayoutEngine::compute_enum_layout(ReprSpec::c(), &[&v_a, &v_b]).unwrap();
    assert_eq!(ec.size_bytes, 8);
    assert_eq!(ec.align_bytes, 4);
    assert_eq!(ec.tag_size_bytes, 4);
    assert_eq!(ec.payload_offset_bytes, 4);

    // Zero-variant enum with explicit repr(u8) is invalid.
    assert!(LayoutEngine::compute_enum_layout(repr_u8, &[]).is_err());
    // Zero-variant default Rust enum is uninhabited ZST.
    let empty = LayoutEngine::compute_enum_layout(ReprSpec::rust(), &[]).unwrap();
    assert_eq!(empty.size_bytes, 0);
    assert!(empty.is_zst);
}

#[test]
fn test_overflow_guards() {
    let huge = [
        FieldLayoutInput::new(TypeId::UNKNOWN, u32::MAX - 4, 8),
        f(TypeId::I64),
    ];
    assert!(LayoutEngine::compute_struct_layout(ReprSpec::c(), &huge, LayoutOptions::default()).is_err());
    assert!(LayoutEngine::align_up(u32::MAX, 8).is_err());
    assert!(LayoutEngine::align_up(16, 3).is_err());
}

#[test]
fn test_b4_pin_transparent_layout_delegation() {
    let sm0 = TypeId::future_sm(0);
    let mut_ref_sm = TypeId::ref_of_elem(sm0, BorrowKind::Mutable);
    let pin_thin = TypeId::pin_ty(mut_ref_sm);
    assert_eq!(primitive_size_align(pin_thin), Some((8, 8)));

    let dyn_fut = TypeId::dyn_trait(0);
    let mut_ref_dyn = TypeId::ref_of_elem(dyn_fut, BorrowKind::Mutable);
    let pin_fat = TypeId::pin_ty(mut_ref_dyn);
    assert_eq!(primitive_size_align(pin_fat), Some((16, 8)));

    let raw_const_dyn = TypeId::raw_ptr_of(dyn_fut, false);
    assert_eq!(primitive_size_align(TypeId::pin_ty(raw_const_dyn)), Some((16, 8)));

    let query = |ty: TypeId| {
        if ty == TypeId::struct_type(7) {
            Some((24, 8))
        } else {
            None
        }
    };
    assert_eq!(resolve_type_size_align(pin_thin, &query), Some((8, 8)));
    assert_eq!(resolve_type_size_align(pin_fat, &query), Some((16, 8)));
    assert_eq!(
        resolve_type_size_align(TypeId::pin_ty(TypeId::struct_type(7)), &query),
        Some((24, 8))
    );
}
