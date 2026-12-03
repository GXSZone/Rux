//! Phase C Wave C1 semantic analysis tests for `extern` unsafe boundaries,
//! variadic C calls, `#[no_mangle]`/`#[export_name]` collisions, and FFI `#[repr]`.

use super::{add_fn_ret, push_call};
use crate::core::cold_meta::{ColdReprTarget, Const64Kind, FnColdAttr, FnPtrSig};
use crate::core::ext_meta::{ExternAbi, ExternFnDecl, ExternStaticDecl, FnExportMeta};
use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, ExprId, Span, TypeId};
use crate::sema::SemaAnalyzer;

fn sp() -> Span {
    Span::new(10, 30)
}

fn push_expr(table: &mut AstTable, view: ExprView) -> ExprId {
    table.pod.push_expr(view, sp())
}

fn add_extern_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<TypeId>,
    return_ty: TypeId,
    is_variadic: bool,
) {
    let local_name = table.symbols.intern(name);
    table.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
        local_name,
        link_name: name.to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        params,
        return_ty,
        is_variadic,
        is_unsafe: true,
        span: sp(),
    });
}

fn add_extern_static(table: &mut AstTable, name: &str, ty: TypeId, is_mut: bool) {
    let local_name = table.symbols.intern(name);
    table
        .cold
        .pools_mut()
        .ext
        .register_extern_static(ExternStaticDecl {
            local_name,
            link_name: name.to_string(),
            ty,
            is_mut,
            span: sp(),
        });
}

#[test]
fn test_extern_fn_and_static_unsafe_boundary_e0133() {
    let build_base = || {
        let mut table = AstTable::default();
        add_extern_fn(&mut table, "c_abs", vec![TypeId::I32], TypeId::I32, false);
        add_extern_static(&mut table, "EXT_VAL", TypeId::I32, false);
        add_extern_static(&mut table, "EXT_MUT", TypeId::I32, true);
        table
    };

    let build_body = |table: &mut AstTable| {
        let neg5 = push_expr(table, ExprView::IntLit(-5));
        let call_abs = push_call(table, "c_abs", &[neg5], sp());
        let a_sym = table.symbols.intern("a");
        let ext_val_sym = table.symbols.intern("EXT_VAL");
        let ext_mut_sym = table.symbols.intern("EXT_MUT");
        let ext_val_expr = push_expr(table, ExprView::Var(ext_val_sym));
        let b_sym = table.symbols.intern("b");
        let ten = push_expr(table, ExprView::IntLit(10));
        let a_expr = push_expr(table, ExprView::Var(a_sym));
        let b_expr = push_expr(table, ExprView::Var(b_sym));
        let sum = push_expr(
            table,
            ExprView::Binary {
                op: BinaryOp::Add,
                lhs: a_expr,
                rhs: b_expr,
            },
        );
        vec![
            (
                StmtView::Let {
                    name: a_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: call_abs,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: b_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: ext_val_expr,
                },
                sp(),
            ),
            (
                StmtView::Assign {
                    target: ext_mut_sym,
                    value: ten,
                },
                sp(),
            ),
            (StmtView::Return(sum), sp()),
        ]
    };

    let mut bad_tbl = build_base();
    let bad_stmts = build_body(&mut bad_tbl);
    add_fn_ret(&mut bad_tbl, "bad_fn", vec![], TypeId::I32, bad_stmts);
    let bad_rep = SemaAnalyzer::analyze(&bad_tbl);
    let e0133_count = bad_rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0133")
        .count();
    assert_eq!(
        e0133_count, 3,
        "expected 3 E0133 errors (call, read, write), got: {:?}",
        bad_rep.diagnostics
    );

    let mut iw_tbl = AstTable::default();
    add_extern_static(&mut iw_tbl, "EXT_IMMUT", TypeId::I32, false);
    let im_sym = iw_tbl.symbols.intern("EXT_IMMUT");
    let v42 = push_expr(&mut iw_tbl, ExprView::IntLit(42));
    let iw_idx = add_fn_ret(
        &mut iw_tbl,
        "bad_write",
        vec![],
        TypeId::UNIT,
        vec![(
            StmtView::Assign {
                target: im_sym,
                value: v42,
            },
            sp(),
        )],
    );
    iw_tbl.cold.set_fn_attr(iw_idx, FnColdAttr::Unsafe(true));
    let iw_rep = SemaAnalyzer::analyze(&iw_tbl);
    assert!(
        iw_rep.diagnostics.iter().any(|d| d.code == "E0594"),
        "expected E0594 on immutable extern static write: {:?}",
        iw_rep.diagnostics
    );

    let mut ok_tbl = build_base();
    let ok_stmts = build_body(&mut ok_tbl);
    let ok_idx = add_fn_ret(&mut ok_tbl, "ok_fn", vec![], TypeId::I32, ok_stmts);
    ok_tbl.cold.set_fn_attr(ok_idx, FnColdAttr::Unsafe(true));
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok(),
        "unsafe access to extern fn/static must pass: {:?}",
        ok_rep.diagnostics
    );
}

#[test]
fn test_variadic_and_non_variadic_extern_calls_and_fn_ptrs() {
    let ptr_u8 = TypeId::raw_ptr_of(TypeId::U8, false);
    let mut ok_tbl = AstTable::default();
    add_extern_fn(&mut ok_tbl, "c_printf", vec![ptr_u8], TypeId::I32, true);
    add_extern_fn(
        &mut ok_tbl,
        "c_add",
        vec![TypeId::I32, TypeId::I32],
        TypeId::I32,
        false,
    );
    let var_fp_ty = ok_tbl.cold.intern_fn_ptr_with_abi(
        FnPtrSig {
            param_types: vec![ptr_u8],
            return_ty: TypeId::I32,
            is_unsafe: true,
            hrtb_lifetimes: Vec::new(),
            span: sp(),
        },
        ExternAbi::C,
        true,
    );
    let fmt_sym = ok_tbl.symbols.intern("fmt");
    let fmt_e1 = push_expr(&mut ok_tbl, ExprView::Var(fmt_sym));
    let c1 = push_call(&mut ok_tbl, "c_printf", &[fmt_e1], sp());

    let fmt_e2 = push_expr(&mut ok_tbl, ExprView::Var(fmt_sym));
    let i1 = push_expr(&mut ok_tbl, ExprView::IntLit(1));
    let f_pool = ok_tbl
        .cold
        .intern_const64(Const64Kind::Float, 2.5f64.to_bits());
    let f25 = push_expr(
        &mut ok_tbl,
        ExprView::FloatLit {
            is_f64: true,
            pool_idx: f_pool,
        },
    );
    let fmt_e3 = push_expr(&mut ok_tbl, ExprView::Var(fmt_sym));
    let c2 = push_call(&mut ok_tbl, "c_printf", &[fmt_e2, i1, f25, fmt_e3], sp());

    let i10 = push_expr(&mut ok_tbl, ExprView::IntLit(10));
    let i20 = push_expr(&mut ok_tbl, ExprView::IntLit(20));
    let c3 = push_call(&mut ok_tbl, "c_add", &[i10, i20], sp());

    let printf_sym = ok_tbl.symbols.intern("c_printf");
    let printf_ref = push_expr(&mut ok_tbl, ExprView::Var(printf_sym));
    let fp_sym = ok_tbl.symbols.intern("fp");
    let fp_ref = push_expr(&mut ok_tbl, ExprView::Var(fp_sym));
    let fmt_e4 = push_expr(&mut ok_tbl, ExprView::Var(fmt_sym));
    let i99 = push_expr(&mut ok_tbl, ExprView::IntLit(99));
    let (ls, ac) = ok_tbl.pod.push_expr_list(&[fmt_e4, i99]);
    let c4 = push_expr(
        &mut ok_tbl,
        ExprView::FnPtrCall {
            fn_expr: fp_ref,
            list_start: ls,
            arg_count: ac,
        },
    );
    let a_sym = ok_tbl.symbols.intern("a");
    let b_sym = ok_tbl.symbols.intern("b");
    let c_sym = ok_tbl.symbols.intern("c");
    let d_sym = ok_tbl.symbols.intern("d");
    let ae = push_expr(&mut ok_tbl, ExprView::Var(a_sym));
    let be = push_expr(&mut ok_tbl, ExprView::Var(b_sym));
    let ce = push_expr(&mut ok_tbl, ExprView::Var(c_sym));
    let de = push_expr(&mut ok_tbl, ExprView::Var(d_sym));
    let ab = push_expr(
        &mut ok_tbl,
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: ae,
            rhs: be,
        },
    );
    let abc = push_expr(
        &mut ok_tbl,
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: ab,
            rhs: ce,
        },
    );
    let abcd = push_expr(
        &mut ok_tbl,
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: abc,
            rhs: de,
        },
    );
    let ok_idx = add_fn_ret(
        &mut ok_tbl,
        "ok_calls",
        vec![(fmt_sym, ptr_u8)],
        TypeId::I32,
        vec![
            (
                StmtView::Let {
                    name: a_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: c1,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: b_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: c2,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: c_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: c3,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: fp_sym,
                    mutable: false,
                    ty: var_fp_ty,
                    init: printf_ref,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: d_sym,
                    mutable: false,
                    ty: TypeId::UNKNOWN,
                    init: c4,
                },
                sp(),
            ),
            (StmtView::Return(abcd), sp()),
        ],
    );
    ok_tbl.cold.set_fn_attr(ok_idx, FnColdAttr::Unsafe(true));
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok(),
        "valid variadic/non-variadic extern calls must pass: {:?}",
        ok_rep.diagnostics
    );

    let mut bad_tbl = AstTable::default();
    add_extern_fn(
        &mut bad_tbl,
        "c_add",
        vec![TypeId::I32, TypeId::I32],
        TypeId::I32,
        false,
    );
    add_extern_fn(&mut bad_tbl, "c_printf", vec![ptr_u8], TypeId::I32, true);
    let a1 = push_expr(&mut bad_tbl, ExprView::IntLit(1));
    let a2 = push_expr(&mut bad_tbl, ExprView::IntLit(2));
    let a3 = push_expr(&mut bad_tbl, ExprView::IntLit(3));
    let bad_c1 = push_call(&mut bad_tbl, "c_add", &[a1, a2, a3], sp());
    let bad_c2 = push_call(&mut bad_tbl, "c_printf", &[], sp());
    let btrue = push_expr(&mut bad_tbl, ExprView::BoolLit(true));
    let bad_c3 = push_call(&mut bad_tbl, "c_printf", &[btrue], sp());
    let bad_idx = add_fn_ret(
        &mut bad_tbl,
        "bad_calls",
        vec![],
        TypeId::I32,
        vec![
            (StmtView::Expr(bad_c1), sp()),
            (StmtView::Expr(bad_c2), sp()),
            (StmtView::Expr(bad_c3), sp()),
            (StmtView::Return(a1), sp()),
        ],
    );
    bad_tbl.cold.set_fn_attr(bad_idx, FnColdAttr::Unsafe(true));
    let bad_rep = SemaAnalyzer::analyze(&bad_tbl);
    let e0401 = bad_rep.diagnostics.iter().filter(|d| d.code == "E0401").count();
    let e0308 = bad_rep.diagnostics.iter().filter(|d| d.code == "E0308").count();
    assert_eq!(e0401, 2, "expected 2 E0401 errors: {:?}", bad_rep.diagnostics);
    assert_eq!(e0308, 1, "expected 1 E0308 error: {:?}", bad_rep.diagnostics);

    let mut abi_tbl = AstTable::default();
    let x_sym = abi_tbl.symbols.intern("x");
    let x_ref = push_expr(&mut abi_tbl, ExprView::Var(x_sym));
    let one = push_expr(&mut abi_tbl, ExprView::IntLit(1));
    let x_plus_1 = push_expr(
        &mut abi_tbl,
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: x_ref,
            rhs: one,
        },
    );
    add_fn_ret(
        &mut abi_tbl,
        "rust_cb",
        vec![(x_sym, TypeId::I32)],
        TypeId::I32,
        vec![(StmtView::Return(x_plus_1), sp())],
    );
    let c_fp_ty = abi_tbl.cold.intern_fn_ptr_with_abi(
        FnPtrSig {
            param_types: vec![TypeId::I32],
            return_ty: TypeId::I32,
            is_unsafe: false,
            hrtb_lifetimes: Vec::new(),
            span: sp(),
        },
        ExternAbi::C,
        false,
    );
    let cb_sym = abi_tbl.symbols.intern("rust_cb");
    let cb_ref = push_expr(&mut abi_tbl, ExprView::Var(cb_sym));
    let fp_local = abi_tbl.symbols.intern("fp");
    add_fn_ret(
        &mut abi_tbl,
        "bad_coerce",
        vec![],
        TypeId::UNIT,
        vec![(
            StmtView::Let {
                name: fp_local,
                mutable: false,
                ty: c_fp_ty,
                init: cb_ref,
            },
            sp(),
        )],
    );
    let abi_rep = SemaAnalyzer::analyze(&abi_tbl);
    assert!(
        abi_rep.diagnostics.iter().any(|d| d.code == "E0308"),
        "expected E0308 when coercing Rust fn to extern \"C\" fn: {:?}",
        abi_rep.diagnostics
    );
}

#[test]
fn test_export_collisions_and_ffi_repr_checks() {
    let mut col_tbl = AstTable::default();
    let v1 = push_expr(&mut col_tbl, ExprView::IntLit(1));
    let v2 = push_expr(&mut col_tbl, ExprView::IntLit(2));
    let fn0 = add_fn_ret(
        &mut col_tbl,
        "a::shared_sym",
        vec![],
        TypeId::I32,
        vec![(StmtView::Return(v1), sp())],
    );
    let fn1 = add_fn_ret(
        &mut col_tbl,
        "other_fn",
        vec![],
        TypeId::I32,
        vec![(StmtView::Return(v2), sp())],
    );
    col_tbl.cold.pools_mut().ext.register_fn_export(FnExportMeta {
        fn_idx: fn0 as u32,
        abi: ExternAbi::C,
        export_name: None,
        no_mangle: true,
        link_section: None,
    });
    col_tbl.cold.pools_mut().ext.register_fn_export(FnExportMeta {
        fn_idx: fn1 as u32,
        abi: ExternAbi::C,
        export_name: Some("shared_sym".to_string()),
        no_mangle: false,
        link_section: None,
    });
    let col_rep = SemaAnalyzer::analyze(&col_tbl);
    assert!(
        col_rep.diagnostics.iter().any(|d| d.code == "E0428"),
        "expected E0428 on colliding exported symbols: {:?}",
        col_rep.diagnostics
    );

    let mut repr_tbl = AstTable::default();
    let rust_s_sym = repr_tbl.symbols.intern("RustOnly");
    let fx_sym = repr_tbl.symbols.intern("x");
    repr_tbl.structs.push(StructDef {
        name: rust_s_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: fx_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: sp(),
    });
    add_extern_fn(
        &mut repr_tbl,
        "takes_rust_by_val",
        vec![TypeId::struct_type(0)],
        TypeId::I32,
        false,
    );
    let repr_rep = SemaAnalyzer::analyze(&repr_tbl);
    assert!(
        repr_rep.diagnostics.iter().any(|d| d.code == "E0517"),
        "expected E0517 on #[repr(Rust)] struct in extern \"C\": {:?}",
        repr_rep.diagnostics
    );

    let mut ok_tbl = AstTable::default();
    let cp_sym = ok_tbl.symbols.intern("CPoint");
    let fx = ok_tbl.symbols.intern("x");
    let fy = ok_tbl.symbols.intern("y");
    ok_tbl.structs.push(StructDef {
        name: cp_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: fx,
                ty: TypeId::F64,
                offset_bytes: 0,
                slot_index: 0,
                span: sp(),
            },
            StructFieldDef {
                name: fy,
                ty: TypeId::F64,
                offset_bytes: 8,
                slot_index: 1,
                span: sp(),
            },
        ],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    ok_tbl
        .cold
        .set_repr(ColdReprTarget::Struct(0), ReprSpec::of(ReprKind::C));

    let h_sym = ok_tbl.symbols.intern("Handle");
    let ptr_sym = ok_tbl.symbols.intern("ptr");
    let mut_u8 = TypeId::raw_ptr_of(TypeId::U8, true);
    ok_tbl.structs.push(StructDef {
        name: h_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: ptr_sym,
            ty: mut_u8,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 8,
        align_bytes: 8,
        total_slots: 1,
        is_copy: true,
        span: sp(),
    });
    ok_tbl
        .cold
        .set_repr(ColdReprTarget::Struct(1), ReprSpec::of(ReprKind::Transparent));

    let op_sym = ok_tbl.symbols.intern("OpaqueState");
    let hid_sym = ok_tbl.symbols.intern("hidden");
    ok_tbl.structs.push(StructDef {
        name: op_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: hid_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: sp(),
    });

    let st_sym = ok_tbl.symbols.intern("Status");
    let ok_v = ok_tbl.symbols.intern("Ok");
    let err_v = ok_tbl.symbols.intern("Err");
    ok_tbl.enums.push(EnumDef {
        name: st_sym,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: ok_v,
                name_span: sp(),
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp(),
            },
            EnumVariantDef {
                name: err_v,
                name_span: sp(),
                discriminant: 1,
                payload_types: Vec::new(),
                span: sp(),
            },
        ],
        max_payload_slots: 0,
        total_slots: 1,
        span: sp(),
    });
    let mut enum_repr = ReprSpec::of(ReprKind::Rust);
    enum_repr.int_repr = Some(ReprInt::U8);
    ok_tbl.cold.set_repr(ColdReprTarget::Enum(0), enum_repr);

    let op_ptr = TypeId::raw_ptr_of(TypeId::struct_type(2), true);
    add_extern_fn(
        &mut ok_tbl,
        "use_ffi_types",
        vec![
            TypeId::struct_type(0),
            TypeId::struct_type(1),
            TypeId::enum_type(0),
            op_ptr,
        ],
        TypeId::struct_type(0),
        false,
    );
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok(),
        "valid #[repr(C/transparent/u8)] and opaque ptrs must pass: {:?}",
        ok_rep.diagnostics
    );
}
