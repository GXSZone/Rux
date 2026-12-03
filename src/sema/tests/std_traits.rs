//! Wave C2 `std` trait checking, auto-trait marker propagation (`Send`/`Sync`/`Clone`/`PartialEq`/`Eq`),
//! method inference, and `thread::spawn` / `catch_unwind` closure bound tests.

use super::*;
use crate::core::cold_meta::{
    CaptureMode, ClosureCaptureSpec, ClosureFnKind, ClosureMeta, GenericParamKind,
    GenericParamSpec, TraitBoundSpec, TraitExtEntry, TraitImplExt,
};
use crate::core::ext_meta::{ExtConfigOp, StdModuleMask, StdTierMode};
use crate::core::pod_ast::AstTable;
use crate::core::{ExprId, TypeId};
use crate::sema::trait_sys::auto_traits::{satisfies_marker, AutoTraitKind, AutoTraitOutcome};
use crate::sema::trait_sys::{
    infer_std_call_ty, is_std_builtin_callee, is_std_rt_enabled, verify_dyn_coerce_bounds,
    verify_std_closure_call_bounds, verify_trait_impls, ParamEnv,
};

fn sp() -> Span {
    Span::new(10, 40)
}

fn add_std_struct(table: &mut AstTable, name: &str, fields: Vec<(&str, TypeId)>) -> TypeId {
    let sname = table.symbols.intern(name);
    let mut sfields = Vec::new();
    let mut off = 0u32;
    let mut slot = 0u32;
    for (fname, fty) in fields {
        sfields.push(StructFieldDef {
            name: table.symbols.intern(fname),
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
        size_bytes: off.max(8),
        align_bytes: 8,
        total_slots: slot.max(2),
        is_copy: false,
        span: sp(),
    });
    TypeId::struct_type(idx as u32)
}

fn solve_trait_ok(table: &mut AstTable, ty: TypeId, trait_name: &str) -> bool {
    let tsym = table.symbols.intern(trait_name);
    let bound = TraitBoundSpec {
        trait_name: tsym,
        type_args: Vec::new(),
        assoc_bindings: Vec::new(),
        higher_ranked_lifetimes: Vec::new(),
        is_negative: false,
        is_maybe: false,
        span: sp(),
    };
    let mut rep = SemaReport::default();
    verify_dyn_coerce_bounds(table, ty, &bound, &[], sp(), &mut rep);
    rep.diagnostics.is_empty()
}

fn check_marker(table: &AstTable, ty: TypeId, kind: AutoTraitKind) -> bool {
    matches!(
        satisfies_marker(table, &ParamEnv::empty(), kind, ty),
        AutoTraitOutcome::Satisfied
    )
}

fn make_closure_with_capture(
    table: &mut AstTable,
    idx: u32,
    cap_name: &str,
    cap_ty: TypeId,
    mode: CaptureMode,
) -> TypeId {
    let env_sym = table.symbols.intern(&format!("__ClosureEnv_{idx}"));
    let fn_sym = table.symbols.intern(&format!("__closure_body_{idx}"));
    let cap_sym = table.symbols.intern(cap_name);
    let env_idx = table.structs.len();
    table.structs.push(StructDef {
        name: env_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: cap_sym,
            ty: cap_ty,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 8,
        align_bytes: 8,
        total_slots: 2,
        is_copy: false,
        span: sp(),
    });
    let (_, cty) = table.cold.push_closure(ClosureMeta {
        closure_idx: idx,
        env_struct_idx: Some(env_idx),
        env_struct_name: env_sym,
        fn_kind: ClosureFnKind::FnOnce,
        is_move: mode == CaptureMode::ByMove,
        is_copy: false,
        param_names: Vec::new(),
        param_types: Vec::new(),
        return_ty: TypeId::I32,
        captures: vec![ClosureCaptureSpec {
            name: cap_sym,
            ty: cap_ty,
            mode,
            field_idx: 0,
            span: sp(),
        }],
        call_fn_name: fn_sym,
        call_mut_fn_name: fn_sym,
        call_once_fn_name: fn_sym,
        fn_ptr_adapter_name: fn_sym,
        span: sp(),
    });
    cty
}

#[test]
fn test_sema_wave_c2_std_type_trait_matrix() {
    let mut t = AstTable::default();
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    let box_i32 = add_std_struct(&mut t, "std::boxed::Box", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))]);
    let vec_i32 = TypeId::vec_of(TypeId::I32);
    let rc_i32 = add_std_struct(&mut t, "std::rc::Rc", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))]);
    let box_rc = add_std_struct(&mut t, "__Box_Rc", vec![("ptr", TypeId::raw_ptr_of(rc_i32, true))]);
    let arc_i32 = add_std_struct(&mut t, "std::sync::Arc", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))]);
    let mutex_i32 = add_std_struct(&mut t, "std::sync::Mutex", vec![("val", TypeId::I32)]);
    let mutex_guard = add_std_struct(&mut t, "std::sync::MutexGuard", vec![("val", TypeId::I32)]);
    let rwlock_i32 = add_std_struct(&mut t, "std::sync::RwLock", vec![("val", TypeId::I32)]);
    let condvar = add_std_struct(&mut t, "std::sync::Condvar", vec![("raw", TypeId::U64)]);
    let oncelock_i32 = add_std_struct(&mut t, "std::sync::OnceLock", vec![("val", TypeId::I32)]);
    let file_ty = add_std_struct(&mut t, "std::fs::File", vec![("fd", TypeId::I64)]);
    let open_opts = add_std_struct(&mut t, "std::fs::OpenOptions", vec![("flags", TypeId::U32)]);
    let buf_reader = add_std_struct(&mut t, "std::io::BufReader", vec![("inner", file_ty)]);
    let buf_writer = add_std_struct(&mut t, "std::io::BufWriter", vec![("inner", file_ty)]);
    let command = add_std_struct(&mut t, "std::process::Command", vec![("prog", TypeId::STR)]);
    let join_handle = add_std_struct(&mut t, "std::thread::JoinHandle", vec![("val", TypeId::I32)]);
    let tcp_listener = add_std_struct(&mut t, "std::net::TcpListener", vec![("fd", TypeId::I64)]);
    let tcp_stream = add_std_struct(&mut t, "std::net::TcpStream", vec![("fd", TypeId::I64)]);
    let udp_socket = add_std_struct(&mut t, "std::net::UdpSocket", vec![("fd", TypeId::I64)]);
    let duration = add_std_struct(&mut t, "std::time::Duration", vec![("nanos", TypeId::U64)]);
    let instant = add_std_struct(&mut t, "std::time::Instant", vec![("nanos", TypeId::U64)]);
    let sys_time = add_std_struct(&mut t, "std::time::SystemTime", vec![("nanos", TypeId::U64)]);
    let io_err = add_std_struct(&mut t, "std::io::Error", vec![("code", TypeId::I32)]);
    let into_iter = add_std_struct(&mut t, "std::vec::IntoIter", vec![("ptr", TypeId::U64)]);

    // Display
    assert!(solve_trait_ok(&mut t, TypeId::STR, "Display"));
    assert!(solve_trait_ok(&mut t, io_err, "Display"));
    assert!(!solve_trait_ok(&mut t, vec_i32, "Display"));
    assert!(!solve_trait_ok(&mut t, file_ty, "Display"));

    // Debug across core + IO + Sync + Net + Time
    for ty in [
        TypeId::STR,
        vec_i32,
        box_i32,
        arc_i32,
        rc_i32,
        mutex_i32,
        rwlock_i32,
        condvar,
        oncelock_i32,
        file_ty,
        open_opts,
        buf_reader,
        buf_writer,
        command,
        join_handle,
        tcp_listener,
        tcp_stream,
        udp_socket,
        duration,
        instant,
        sys_time,
        io_err,
        into_iter,
    ] {
        assert!(solve_trait_ok(&mut t, ty, "Debug"), "expected Debug for {ty:?}");
    }

    // Clone / PartialEq / Eq / Error / Iterator / Drop
    assert!(check_marker(&t, box_i32, AutoTraitKind::Clone));
    assert!(check_marker(&t, arc_i32, AutoTraitKind::Clone));
    assert!(check_marker(&t, rc_i32, AutoTraitKind::Clone));
    assert!(check_marker(&t, duration, AutoTraitKind::Clone));
    assert!(check_marker(&t, instant, AutoTraitKind::Clone));
    assert!(check_marker(&t, sys_time, AutoTraitKind::Clone));
    assert!(!check_marker(&t, file_ty, AutoTraitKind::Clone));
    assert!(!check_marker(&t, mutex_i32, AutoTraitKind::Clone));

    assert!(solve_trait_ok(&mut t, duration, "PartialEq"));
    assert!(solve_trait_ok(&mut t, duration, "Eq"));
    assert!(solve_trait_ok(&mut t, box_i32, "PartialEq"));
    assert!(solve_trait_ok(&mut t, io_err, "Error"));
    assert!(solve_trait_ok(&mut t, into_iter, "Iterator"));
    assert!(solve_trait_ok(&mut t, box_i32, "Drop"));
    assert!(solve_trait_ok(&mut t, file_ty, "Drop"));

    // Send & Sync lattice + negative Rc / MutexGuard / Box<Rc>
    for ty in [
        box_i32, arc_i32, mutex_i32, rwlock_i32, condvar, oncelock_i32, file_ty, tcp_listener,
        tcp_stream, udp_socket, duration, instant, sys_time,
    ] {
        assert!(check_marker(&t, ty, AutoTraitKind::Send), "expected Send for {ty:?}");
        assert!(check_marker(&t, ty, AutoTraitKind::Sync), "expected Sync for {ty:?}");
    }
    assert!(check_marker(&t, join_handle, AutoTraitKind::Send));
    assert!(!check_marker(&t, rc_i32, AutoTraitKind::Send));
    assert!(!check_marker(&t, rc_i32, AutoTraitKind::Sync));
    assert!(!check_marker(&t, box_rc, AutoTraitKind::Send));
    assert!(!check_marker(&t, mutex_guard, AutoTraitKind::Send));
    assert!(check_marker(&t, mutex_guard, AutoTraitKind::Sync));

    // Built-in method recognition & type inference
    assert!(is_std_builtin_callee("std::time::Instant::now"));
    assert!(is_std_builtin_callee("std::sync::Mutex::lock"));
    assert!(is_std_builtin_callee("std::panic::catch_unwind"));
    assert!(infer_std_call_ty(&t, "std::time::Duration::as_millis", &[], &mut |_| None).is_some());
}

#[test]
fn test_sema_thread_spawn_send_and_static_bounds() {
    let mut t = AstTable::default();
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    let rc_ty = add_std_struct(&mut t, "std::rc::Rc", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))]);
    let arc_ty = add_std_struct(&mut t, "std::sync::Arc", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))]);

    let cl_borrowed = make_closure_with_capture(
        &mut t,
        0,
        "borrowed",
        TypeId::ref_of_elem(TypeId::I32, BorrowKind::Shared),
        CaptureMode::ByRef,
    );
    let cl_rc = make_closure_with_capture(&mut t, 1, "rc_val", rc_ty, CaptureMode::ByMove);
    let cl_arc = make_closure_with_capture(&mut t, 2, "arc_val", arc_ty, CaptureMode::ByMove);

    let mut ref_diags = Vec::new();
    verify_std_closure_call_bounds(&t, "std::thread::spawn", &[Some(cl_borrowed)], sp(), &mut ref_diags);
    assert!(
        ref_diags.iter().any(|d| d.code == "E0597"),
        "expected E0597 for borrowed capture in thread::spawn, got: {ref_diags:?}"
    );

    let mut rc_diags = Vec::new();
    verify_std_closure_call_bounds(&t, "std::thread::spawn", &[Some(cl_rc)], sp(), &mut rc_diags);
    assert!(
        rc_diags.iter().any(|d| d.code == "E0277"),
        "expected E0277 for Rc capture in thread::spawn, got: {rc_diags:?}"
    );

    let mut ok_diags = Vec::new();
    verify_std_closure_call_bounds(&t, "std::thread::spawn", &[Some(cl_arc)], sp(), &mut ok_diags);
    verify_std_closure_call_bounds(&t, "std::panic::catch_unwind", &[Some(cl_arc)], sp(), &mut ok_diags);
    assert!(ok_diags.is_empty(), "expected 0 errors for Arc capture, got: {ok_diags:?}");
}

#[test]
fn test_sema_no_std_disables_std_traits_and_builtins() {
    let mut t = AstTable::default();
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::NoStd)));
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::NONE));

    assert!(!is_std_rt_enabled(&t));
    assert!(infer_std_call_ty(&t, "std::sync::Arc::new", &[], &mut |_| None).is_none());
    let arc_ty = add_std_struct(&mut t, "std::sync::Arc", vec![("ptr", TypeId::raw_ptr_of(TypeId::I32, true))]);
    assert!(!solve_trait_ok(&mut t, arc_ty, "Debug"));
}

#[test]
fn test_sema_generic_nominal_drop_impls_no_false_e0119_e0117_and_vec_as_ptr() {
    let mut t = AstTable::default();
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold
        .pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    // Marker injected std function so generic std templates are recognized as injected stdlib.
    add_fn_ret(&mut t, "std::boxed::Box::new", Vec::new(), TypeId::UNIT, Vec::new());

    let drop_sym = t.symbols.intern("Drop");
    let t_param = GenericParamSpec {
        name: t.symbols.intern("T"),
        kind: GenericParamKind::Type,
        is_maybe_unsized: false,
        bounds: Vec::new(),
        default_ty: None,
        span: sp(),
    };

    for (idx, target) in ["Box", "Rc", "Arc", "MutexGuard"].iter().enumerate() {
        let tgt_sym = t.symbols.intern(target);
        t.trait_impls.push(TraitImplDef {
            struct_name: tgt_sym,
            trait_name: drop_sym,
            implemented_methods: Vec::new(),
            span: sp(),
        });
        t.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
            impl_idx: idx as u32,
            trait_name: drop_sym,
            trait_args: Vec::new(),
            target_ty: TypeId::UNKNOWN,
            target_name: tgt_sym,
            generic_params: vec![t_param.clone()],
            where_clauses: Vec::new(),
            assoc_types: Vec::new(),
            is_negative: false,
            is_unsafe: false,
            span: sp(),
        }));
    }

    let trace_ty = add_std_struct(&mut t, "TraceDrop", vec![("id", TypeId::I32)]);
    let trace_sym = t.symbols.intern("TraceDrop");
    t.trait_impls.push(TraitImplDef {
        struct_name: trace_sym,
        trait_name: drop_sym,
        implemented_methods: Vec::new(),
        span: sp(),
    });
    t.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
        impl_idx: 4,
        trait_name: drop_sym,
        trait_args: Vec::new(),
        target_ty: trace_ty,
        target_name: trace_sym,
        generic_params: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types: Vec::new(),
        is_negative: false,
        is_unsafe: false,
        span: sp(),
    }));

    let diags = verify_trait_impls(&t);
    assert!(
        diags.is_empty(),
        "generic nominal Drop impls (Box/Rc/Arc/MutexGuard + TraceDrop) must not emit E0119/E0117, got: {diags:?}"
    );

    assert!(is_std_builtin_callee("Vec::as_ptr"));
    assert!(is_std_builtin_callee("Vec::as_mut_ptr"));
    assert!(is_std_builtin_callee("Array::as_ptr"));
    assert!(is_std_builtin_callee("Array::as_mut_ptr"));
    let v_u16 = TypeId::vec_of(TypeId::U16);
    let arr_u8 = TypeId::array_of(TypeId::U8, 16);
    let e0 = ExprId(0);
    assert_eq!(
        infer_std_call_ty(&t, "Vec::as_ptr", &[e0], &mut |_| Some(v_u16)),
        Some(Some(TypeId::raw_ptr_of(TypeId::U16, false)))
    );
    assert_eq!(
        infer_std_call_ty(&t, "Vec::as_mut_ptr", &[e0], &mut |_| Some(v_u16)),
        Some(Some(TypeId::raw_ptr_of(TypeId::U16, true)))
    );
    assert_eq!(
        infer_std_call_ty(&t, "Array::as_mut_ptr", &[e0], &mut |_| Some(arr_u8)),
        Some(Some(TypeId::raw_ptr_of(TypeId::U8, true)))
    );

    // std::string::String field fallback vs invalid field E0609
    let _str_s = add_std_struct(
        &mut t,
        "std::string::String",
        vec![
            ("ptr", TypeId::raw_ptr_of(TypeId::U8, true)),
            ("len", TypeId::USIZE),
            ("cap", TypeId::USIZE),
        ],
    );
    let s_sym = t.symbols.intern("s");
    let len_sym = t.symbols.intern("len");
    let vs = t.pod.push_expr(ExprView::Var(s_sym), sp());
    let s_len = t.pod.push_expr(ExprView::FieldAccess { base: vs, field: len_sym }, sp());
    add_fn_ret(
        &mut t,
        "read_str_len",
        vec![(s_sym, TypeId::ref_of_elem(TypeId::STRING, BorrowKind::Shared))],
        TypeId::USIZE,
        vec![(StmtView::Return(s_len), sp())],
    );
    let rep = SemaAnalyzer::analyze(&t);
    assert!(
        !rep.diagnostics.iter().any(|d| d.code == "E0609"),
        "injected std::string::String fields must not emit E0609, got: {:?}",
        rep.diagnostics
    );
}
