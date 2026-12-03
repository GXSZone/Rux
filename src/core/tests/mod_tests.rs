use crate::core::*;

#[test]
fn test_type_id_unsigned_and_integer_classification() {
    assert_eq!(std::mem::size_of::<TypeId>(), 4);
    assert!(TypeId::U8.is_unsigned());
    assert!(TypeId::U16.is_unsigned());
    assert!(TypeId::U32.is_unsigned());
    assert!(TypeId::U64.is_unsigned());
    assert!(TypeId::USIZE.is_unsigned());
    assert!(!TypeId::ISIZE.is_unsigned());
    assert!(!TypeId::I32.is_unsigned());
    assert!(!TypeId::I64.is_unsigned());
    assert!(!TypeId::BOOL.is_unsigned());

    for ty in [
        TypeId::I32,
        TypeId::I64,
        TypeId::I8,
        TypeId::I16,
        TypeId::U8,
        TypeId::U16,
        TypeId::U32,
        TypeId::U64,
        TypeId::USIZE,
        TypeId::ISIZE,
    ] {
        assert!(ty.is_integer());
        assert!(!ty.is_float());
    }
    assert!(TypeId::F32.is_float());
    assert!(!TypeId::F32.is_f64());
    assert!(!TypeId::F32.is_integer());
    assert!(TypeId::F64.is_float());
    assert!(TypeId::F64.is_f64());
    assert!(!TypeId::F64.is_integer());
    assert!(!TypeId::CHAR.is_integer());
    assert!(!TypeId::NEVER.is_integer());
    assert!(!TypeId::BOOL.is_integer());
    assert!(!TypeId::STRING.is_integer());
    assert_eq!(TypeId::CHAR.classify(), TypeKind::Primitive("char"));
    assert_eq!(TypeId::U8.classify(), TypeKind::Primitive("u8"));
    assert_eq!(TypeId::U16.classify(), TypeKind::Primitive("u16"));
    assert_eq!(TypeId::U32.classify(), TypeKind::Primitive("u32"));
    assert_eq!(TypeId::U64.classify(), TypeKind::Primitive("u64"));
    assert_eq!(TypeId::USIZE.classify(), TypeKind::Primitive("usize"));
    assert_eq!(TypeId::ISIZE.classify(), TypeKind::Primitive("isize"));
    assert_eq!(TypeId::F32.classify(), TypeKind::Primitive("f32"));
    assert_eq!(TypeId::F64.classify(), TypeKind::Primitive("f64"));
    assert_eq!(TypeId::I8.classify(), TypeKind::Primitive("i8"));
    assert_eq!(TypeId::I16.classify(), TypeKind::Primitive("i16"));
    assert_eq!(TypeId::NEVER.classify(), TypeKind::Primitive("!"));
}

#[test]
fn test_map_of_no_14bit_truncation_for_vec_keys() {
    assert_eq!(TypeId::VEC_I32, TypeId::vec_of(TypeId::I32));

    let vec_i32 = TypeId::VEC_I32;
    let vec_str = TypeId::vec_of(TypeId::STRING);
    let vec_enum = TypeId::vec_of(TypeId::enum_type(42));
    let m1 = TypeId::map_of(vec_i32, TypeId::I32);
    let m2 = TypeId::map_of(vec_str, vec_enum);
    let m3 = TypeId::map_of(TypeId::enum_type(13_618), TypeId::I32);

    assert_eq!(m1.classify(), TypeKind::Map(vec_i32, TypeId::I32));
    assert_eq!(m2.classify(), TypeKind::Map(vec_str, vec_enum));
    assert_eq!(m3.classify(), TypeKind::Map(TypeId::enum_type(13_618), TypeId::I32));
    assert_ne!(m1, m3);
}

#[test]
fn test_nested_vec_and_map_collision_free_and_no_u32_overflow() {
    // 1. Vec<Vec<Vec<i32>>> vs Enum(16002) in HashMap keys (former % 64_000 collision).
    let v1 = TypeId::vec_of(TypeId::I32);
    let v2 = TypeId::vec_of(v1);
    let v3 = TypeId::vec_of(v2);
    assert_eq!(v3.classify(), TypeKind::Vec(v2));

    let map_v3 = TypeId::map_of(v3, TypeId::I32);
    let map_enum = TypeId::map_of(TypeId::enum_type(16_002), TypeId::I32);
    assert_ne!(map_v3, map_enum);
    assert_eq!(map_v3.classify(), TypeKind::Map(v3, TypeId::I32));
    assert_eq!(map_enum.classify(), TypeKind::Map(TypeId::enum_type(16_002), TypeId::I32));

    // 2. HashMap<i32, HashMap<i32, i32>> round-trip.
    let inner_map = TypeId::map_of(TypeId::I32, TypeId::I32);
    let nested_map = TypeId::map_of(TypeId::I32, inner_map);
    assert_eq!(nested_map.classify(), TypeKind::Map(TypeId::I32, inner_map));
    assert_eq!(inner_map.classify(), TypeKind::Map(TypeId::I32, TypeId::I32));

    // 3. Vec<HashMap<Struct(12), i32>> (former u32 overflow panic) & Vec<HashMap<Vec<i32>, i32>>.
    let s12_map = TypeId::map_of(TypeId::struct_type(12), TypeId::I32);
    let vec_s12_map = TypeId::vec_of(s12_map);
    assert_eq!(vec_s12_map.classify(), TypeKind::Vec(s12_map));
    assert_eq!(s12_map.classify(), TypeKind::Map(TypeId::struct_type(12), TypeId::I32));

    let vec_map_vec = TypeId::vec_of(TypeId::map_of(v1, TypeId::I32));
    assert_eq!(
        vec_map_vec.classify(),
        TypeKind::Vec(TypeId::map_of(v1, TypeId::I32))
    );

    // 4. High struct index and deep heterogeneous composition + interning idempotency.
    let big_map = TypeId::map_of(TypeId::struct_type(1048), TypeId::STRING);
    let vec_big_map = TypeId::vec_of(big_map);
    let deep = TypeId::map_of(vec_big_map, nested_map);
    let deep_again = TypeId::map_of(TypeId::vec_of(TypeId::map_of(TypeId::struct_type(1048), TypeId::STRING)), nested_map);
    assert_eq!(deep_again, deep);
    assert_eq!(deep.classify(), TypeKind::Map(vec_big_map, nested_map));
    assert_eq!(vec_big_map.classify(), TypeKind::Vec(big_map));
    assert_eq!(big_map.classify(), TypeKind::Map(TypeId::struct_type(1048), TypeId::STRING));

    let arr_i32 = TypeId::array_of(TypeId::I32, 4);
    assert_eq!(arr_i32, TypeId::array_i32(4));
    assert_eq!(arr_i32.classify(), TypeKind::ArrayI32(4));

    let arr_str = TypeId::array_of(TypeId::STR, 3);
    let arr_str_again = TypeId::array_of(TypeId::STR, 3);
    assert_eq!(arr_str, arr_str_again);
    assert_eq!(arr_str.classify(), TypeKind::Array(TypeId::STR, 3));

    let arr_bytes = TypeId::array_of(TypeId::BYTES, 2);
    assert_eq!(arr_bytes.classify(), TypeKind::Array(TypeId::BYTES, 2));
    assert_ne!(arr_str, arr_bytes);
}

#[test]
fn test_raw_ptr_and_union_type_isolation() {
    let u0 = TypeId::union_type(0);
    let u9 = TypeId::union_type(9);
    assert_eq!(u0.classify(), TypeKind::Union(0));
    assert_eq!(u9.classify(), TypeKind::Union(9));
    assert_ne!(u0, TypeId::enum_type(0));
    assert_ne!(u0, TypeId::VEC_I32);

    let p_const = TypeId::raw_ptr_of(TypeId::I32, false);
    let p_mut = TypeId::raw_ptr_of(TypeId::I32, true);
    assert_ne!(p_const, p_mut);
    assert_eq!(p_const, TypeId::raw_ptr_of(TypeId::I32, false));
    assert_eq!(p_mut, TypeId::raw_ptr_of(TypeId::I32, true));

    assert!(p_const.is_raw_ptr());
    assert!(!p_const.is_mut_raw_ptr());
    assert!(p_mut.is_raw_ptr());
    assert!(p_mut.is_mut_raw_ptr());
    assert!(p_const.is_pointer_like());
    assert!(p_mut.is_pointer_like());
    assert!(TypeId::REF_I32.is_pointer_like());
    assert!(TypeId::MUT_REF_I32.is_pointer_like());
    assert!(!TypeId::I32.is_pointer_like());

    assert_eq!(p_const.strip_one_raw_ptr(), Some((TypeId::I32, false)));
    assert_eq!(p_mut.strip_one_raw_ptr(), Some((TypeId::I32, true)));
    assert_eq!(TypeId::REF_I32.strip_one_raw_ptr(), None);

    // Raw pointers must never be treated as safe references.
    assert_eq!(p_const.borrow_kind(), None);
    assert_eq!(p_mut.borrow_kind(), None);
    assert!(!p_const.is_explicit_ref());
    assert!(!p_mut.is_explicit_ref());
    assert_eq!(p_const.strip_one_ref(), p_const);
    assert_eq!(p_mut.strip_one_ref(), p_mut);
    assert_eq!(p_const.strip_ref(), p_const);
    assert_eq!(p_mut.strip_ref(), p_mut);

    assert_eq!(
        p_const.classify(),
        TypeKind::RawPtr {
            inner: TypeId::I32,
            mutable: false
        }
    );
    assert_eq!(
        p_mut.classify(),
        TypeKind::RawPtr {
            inner: TypeId::I32,
            mutable: true
        }
    );

    let ref_to_raw = TypeId::ref_of_elem(p_const, BorrowKind::Shared);
    assert!(ref_to_raw.is_explicit_ref());
    assert!(!ref_to_raw.is_raw_ptr());
    assert_eq!(ref_to_raw.strip_ref(), p_const);
    assert_eq!(
        ref_to_raw.classify(),
        TypeKind::RawPtr {
            inner: TypeId::I32,
            mutable: false
        }
    );

    assert_eq!(crate::core::layout::primitive_size_align(p_const), Some((8, 8)));
    assert_eq!(crate::core::layout::primitive_size_align(p_mut), Some((8, 8)));
}

#[test]
fn test_phase_b_frozen_constants_and_pod_sizes() {
    use crate::core::pod_ast::{FunctionSignature, PodExpr, PodStmt};

    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(std::mem::size_of::<Span>(), 8);
    assert_eq!(std::mem::size_of::<FunctionSignature>(), 64);

    assert_eq!(TypeId::SELF_TYPE, TypeId(31));
    assert_eq!(TypeId::WAKER, TypeId(32));
    assert_eq!(TypeId::SELF_TYPE.classify(), TypeKind::Primitive("Self"));
    assert_eq!(TypeId::WAKER.classify(), TypeKind::Primitive("Waker"));

    assert_eq!(FN_FLAG_ASYNC, 1 << 8);
    assert_eq!(FN_FLAG_HAS_TRAIT_BOUNDS, 1 << 9);
    assert_eq!(FN_FLAG_VTABLE_THUNK, 1 << 10);
    assert_eq!(FN_FLAG_PROC_MACRO, 1 << 11);
    assert_eq!(FunctionSignature::FN_FLAG_ASYNC, FN_FLAG_ASYNC);
    assert_eq!(
        FunctionSignature::FN_FLAG_HAS_TRAIT_BOUNDS,
        FN_FLAG_HAS_TRAIT_BOUNDS
    );
    assert_eq!(FunctionSignature::FN_FLAG_VTABLE_THUNK, FN_FLAG_VTABLE_THUNK);
    assert_eq!(FunctionSignature::FN_FLAG_PROC_MACRO, FN_FLAG_PROC_MACRO);
}

#[test]
fn test_assoc_proj_and_impl_trait_interning_and_defaults() {
    let proj0 = TypeId::assoc_proj(0);
    let proj0_dup = TypeId::assoc_proj(0);
    let proj1 = TypeId::assoc_proj(1);
    assert_eq!(proj0, proj0_dup);
    assert_ne!(proj0, proj1);
    assert!(proj0.is_assoc_proj());
    assert!(!proj0.is_impl_trait());
    assert_eq!(proj0.assoc_proj_idx(), Some(0));
    assert_eq!(proj1.assoc_proj_idx(), Some(1));
    assert_eq!(proj0.impl_trait_idx(), None);
    assert_eq!(proj0.classify(), TypeKind::Primitive("AssocProj"));
    assert_eq!(proj0.default_size_align(), None);
    assert!(!proj0.is_copy_default());
    assert!(!proj0.is_sized_default());

    let impl0 = TypeId::impl_trait(0);
    let impl0_dup = TypeId::impl_trait(0);
    let impl2 = TypeId::impl_trait(2);
    assert_eq!(impl0, impl0_dup);
    assert_ne!(impl0, impl2);
    assert_ne!(impl0, proj0);
    assert!(impl0.is_impl_trait());
    assert!(!impl0.is_assoc_proj());
    assert_eq!(impl0.impl_trait_idx(), Some(0));
    assert_eq!(impl2.impl_trait_idx(), Some(2));
    assert_eq!(impl0.assoc_proj_idx(), None);
    assert_eq!(impl0.classify(), TypeKind::Primitive("ImplTrait"));
    assert_eq!(impl0.default_size_align(), None);
    assert!(!impl0.is_copy_default());
    assert!(!impl0.is_sized_default());

    // References/raw pointers to abstract projections remain 8-byte thin pointers.
    let ref_proj = TypeId::ref_of_elem(proj0, BorrowKind::Shared);
    let ptr_impl = TypeId::raw_ptr_of(impl0, false);
    assert_eq!(ref_proj.default_size_align(), Some((8, 8)));
    assert_eq!(ptr_impl.default_size_align(), Some((8, 8)));
    assert!(ref_proj.is_copy_default());
    assert!(ptr_impl.is_copy_default());
    assert!(ref_proj.is_sized_default());
    assert!(ptr_impl.is_sized_default());

    assert!(TypeId::SELF_TYPE.is_self_type());
    assert!(!TypeId::I32.is_self_type());
    assert_eq!(TypeId::SELF_TYPE.default_size_align(), None);
    assert!(!TypeId::SELF_TYPE.is_copy_default());
    assert!(!TypeId::SELF_TYPE.is_sized_default());
}

#[test]
fn test_b2_fn_ptr_tuple_and_closure_type_interning() {
    let fn0 = TypeId::fn_ptr(0);
    let fn0_dup = TypeId::fn_ptr(0);
    let fn1 = TypeId::fn_ptr(1);
    assert_eq!(fn0, fn0_dup);
    assert_ne!(fn0, fn1);
    assert!(fn0.is_fn_ptr());
    assert!(!fn0.is_tuple());
    assert!(!fn0.is_closure_ty());
    assert_eq!(fn0.fn_ptr_idx(), Some(0));
    assert_eq!(fn1.fn_ptr_idx(), Some(1));
    assert_eq!(fn0.tuple_idx(), None);
    assert_eq!(fn0.closure_idx(), None);
    assert_eq!(fn0.classify(), TypeKind::Primitive("FnPtr"));
    assert_eq!(fn0.default_size_align(), Some((8, 8)));
    assert_eq!(crate::core::layout::primitive_size_align(fn0), Some((8, 8)));
    assert!(fn0.is_copy_default());
    assert!(fn0.is_sized_default());
    assert!(fn0.is_pointer_like());

    let tup0 = TypeId::tuple(0);
    let tup0_dup = TypeId::tuple(0);
    let tup2 = TypeId::tuple(2);
    assert_eq!(tup0, tup0_dup);
    assert_ne!(tup0, tup2);
    assert_ne!(tup0, fn0);
    assert!(tup0.is_tuple());
    assert!(!tup0.is_fn_ptr());
    assert!(!tup0.is_closure_ty());
    assert_eq!(tup0.tuple_idx(), Some(0));
    assert_eq!(tup2.tuple_idx(), Some(2));
    assert_eq!(tup0.classify(), TypeKind::Primitive("Tuple"));
    assert_eq!(tup0.default_size_align(), None);
    assert!(!tup0.is_copy_default());
    assert!(tup0.is_sized_default());

    let clo0 = TypeId::closure_ty(0);
    let clo0_dup = TypeId::closure_ty(0);
    let clo3 = TypeId::closure_ty(3);
    assert_eq!(clo0, clo0_dup);
    assert_ne!(clo0, clo3);
    assert_ne!(clo0, tup0);
    assert_ne!(clo0, fn0);
    assert!(clo0.is_closure_ty());
    assert!(!clo0.is_tuple());
    assert!(!clo0.is_fn_ptr());
    assert_eq!(clo0.closure_idx(), Some(0));
    assert_eq!(clo3.closure_idx(), Some(3));
    assert_eq!(clo0.classify(), TypeKind::Primitive("ClosureTy"));
    assert_eq!(clo0.default_size_align(), None);
    assert!(!clo0.is_copy_default());
    assert!(clo0.is_sized_default());

    let ref_tup = TypeId::ref_of_elem(tup0, BorrowKind::Shared);
    let ptr_clo = TypeId::raw_ptr_of(clo0, true);
    assert_eq!(ref_tup.default_size_align(), Some((8, 8)));
    assert_eq!(ptr_clo.default_size_align(), Some((8, 8)));
    assert!(ref_tup.is_copy_default());
    assert!(ptr_clo.is_copy_default());
}

#[test]
fn test_b3_dyn_trait_type_interning_and_fat_ptr_predicates() {
    let dyn0 = TypeId::dyn_trait(0);
    let dyn0_dup = TypeId::dyn_trait(0);
    let dyn1 = TypeId::dyn_trait(1);
    assert_eq!(dyn0, dyn0_dup);
    assert_ne!(dyn0, dyn1);
    assert!(dyn0.is_dyn_trait());
    assert!(!dyn0.is_dyn_fat_ptr());
    assert_eq!(dyn0.dyn_trait_idx(), Some(0));
    assert_eq!(dyn1.dyn_trait_idx(), Some(1));
    assert_eq!(dyn0.classify(), TypeKind::Primitive("DynTrait"));
    assert!(!dyn0.is_sized_default());
    assert!(!dyn0.is_copy_default());

    let ref_dyn = TypeId::ref_of_elem(dyn0, BorrowKind::Shared);
    let mut_ref_dyn = TypeId::ref_of_elem(dyn0, BorrowKind::Mutable);
    let ptr_const_dyn = TypeId::raw_ptr_of(dyn0, false);
    let ptr_mut_dyn = TypeId::raw_ptr_of(dyn0, true);
    let ref_ref_dyn = TypeId::ref_of_elem(ref_dyn, BorrowKind::Shared);

    assert!(ref_dyn.is_dyn_fat_ptr());
    assert!(mut_ref_dyn.is_dyn_fat_ptr());
    assert!(ptr_const_dyn.is_dyn_fat_ptr());
    assert!(ptr_mut_dyn.is_dyn_fat_ptr());
    assert!(!ref_ref_dyn.is_dyn_fat_ptr());
    assert!(!TypeId::REF_I32.is_dyn_fat_ptr());
    assert!(!TypeId::STR.is_dyn_fat_ptr());
    assert!(!TypeId::BYTES.is_dyn_fat_ptr());

    assert!(ref_dyn.is_sized_default());
    assert!(mut_ref_dyn.is_sized_default());
    assert!(ptr_const_dyn.is_sized_default());
    assert!(ptr_mut_dyn.is_sized_default());
    assert!(ref_dyn.is_copy_default());
    assert!(!mut_ref_dyn.is_copy_default());
    assert!(ptr_const_dyn.is_copy_default());
    assert!(ptr_mut_dyn.is_copy_default());
}

#[test]
fn test_b4_pin_and_future_state_machine_type_interning() {
    let sm0 = TypeId::future_sm(0);
    let sm0_dup = TypeId::future_sm(0);
    let sm1 = TypeId::future_sm(1);
    assert_eq!(sm0, sm0_dup);
    assert_ne!(sm0, sm1);
    assert!(sm0.is_future_sm());
    assert!(!sm0.is_pin());
    assert_eq!(sm0.future_sm_idx(), Some(0));
    assert_eq!(sm1.future_sm_idx(), Some(1));
    assert_eq!(sm0.pin_inner_ty(), None);
    assert_eq!(sm0.classify(), TypeKind::Primitive("FutureStateMachine"));
    assert_eq!(sm0.default_size_align(), None);
    assert!(!sm0.is_copy_default());
    assert!(sm0.is_sized_default());

    let mut_sm_ref = TypeId::ref_of_elem(sm0, BorrowKind::Mutable);
    let pin_mut_sm = TypeId::pin_ty(mut_sm_ref);
    let pin_mut_sm_dup = TypeId::pin_ty(mut_sm_ref);
    assert_eq!(pin_mut_sm, pin_mut_sm_dup);
    assert!(pin_mut_sm.is_pin());
    assert!(!pin_mut_sm.is_future_sm());
    assert_eq!(pin_mut_sm.pin_inner_ty(), Some(mut_sm_ref));
    assert_eq!(pin_mut_sm.future_sm_idx(), None);
    assert_eq!(pin_mut_sm.classify(), TypeKind::Primitive("Pin"));
    assert_eq!(pin_mut_sm.default_size_align(), Some((8, 8)));
    assert!(!pin_mut_sm.is_copy_default());
    assert!(pin_mut_sm.is_sized_default());

    let shared_sm_ref = TypeId::ref_of_elem(sm0, BorrowKind::Shared);
    let pin_shared_sm = TypeId::pin_ty(shared_sm_ref);
    assert!(pin_shared_sm.is_copy_default());
    assert_eq!(pin_shared_sm.default_size_align(), Some((8, 8)));

    let dyn_fut = TypeId::dyn_trait(0);
    let mut_dyn_fut = TypeId::ref_of_elem(dyn_fut, BorrowKind::Mutable);
    let pin_dyn_fut = TypeId::pin_ty(mut_dyn_fut);
    assert!(pin_dyn_fut.is_pin());
    assert_eq!(pin_dyn_fut.pin_inner_ty(), Some(mut_dyn_fut));
    assert_eq!(pin_dyn_fut.default_size_align(), Some((16, 8)));
    assert!(!pin_dyn_fut.is_copy_default());
    assert!(pin_dyn_fut.is_sized_default());
}
