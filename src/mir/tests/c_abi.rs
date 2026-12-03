//! Wave C1 MIR C-ABI lowering, marshaling, optimizer, regalloc, and VM tests.

use crate::core::c_abi::CAbiArgClass;
use crate::core::cold_meta::{ColdReprTarget, Const64Kind, FnPtrSig};
use crate::core::ext_meta::{ExternAbi, ExternFnDecl, FnExportMeta};
use crate::core::layout::{ReprKind, ReprSpec};
use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, ExprId, IsaKind, OptLevel, Span, TypeId};
use crate::mir::ir::{CallArgEntry, FloatCvtKind, MirFloatOp, MirInst};
use crate::mir::regalloc::LinearScanRegAlloc;
use crate::mir::{MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn i32_lit(t: &mut AstTable, v: i32) -> ExprId {
    t.pod.push_expr(ExprView::IntLit(v), sp())
}

fn i8_lit(t: &mut AstTable, v: i32) -> ExprId {
    let e = i32_lit(t, v);
    t.pod.push_expr(
        ExprView::Cast {
            expr: e,
            ty: TypeId::I8,
        },
        sp(),
    )
}

fn f32_lit(t: &mut AstTable, v: f32) -> ExprId {
    let pool_idx = t
        .cold
        .intern_const64(Const64Kind::Float, v.to_bits() as u64);
    t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: false,
            pool_idx,
        },
        sp(),
    )
}

fn f64_lit(t: &mut AstTable, v: f64) -> ExprId {
    let pool_idx = t.cold.intern_const64(Const64Kind::Float, v.to_bits());
    t.pod.push_expr(
        ExprView::FloatLit {
            is_f64: true,
            pool_idx,
        },
        sp(),
    )
}

fn push_call(t: &mut AstTable, callee: &str, args: &[ExprId]) -> ExprId {
    let sym = t.symbols.intern(callee);
    let (list_start, arg_count) = t.pod.push_expr_list(args);
    t.pod.push_expr(
        ExprView::Call {
            callee: sym,
            list_start,
            arg_count,
        },
        sp(),
    )
}

fn push_struct(
    t: &mut AstTable,
    name: &str,
    fields: &[(&str, TypeId, u32, u32)],
    size_bytes: u32,
    align_bytes: u32,
    repr: ReprSpec,
) -> TypeId {
    let sidx = t.structs.len();
    let sname = t.symbols.intern(name);
    let fdefs = fields
        .iter()
        .map(|&(fnm, fty, off, slot)| StructFieldDef {
            name: t.symbols.intern(fnm),
            ty: fty,
            offset_bytes: off,
            slot_index: slot,
            span: sp(),
        })
        .collect();
    t.structs.push(StructDef {
        name: sname,
        name_span: sp(),
        fields: fdefs,
        size_bytes,
        align_bytes,
        total_slots: size_bytes.div_ceil(4).max(1),
        is_copy: true,
        span: sp(),
    });
    t.cold.set_repr(ColdReprTarget::Struct(sidx), repr);
    TypeId::struct_type(sidx as u32)
}

fn push_struct_init(t: &mut AstTable, name: &str, vals: &[ExprId]) -> ExprId {
    let sname = t.symbols.intern(name);
    let (list_start, list_len) = t.pod.push_expr_list(vals);
    t.pod.push_expr(
        ExprView::StructInit {
            struct_name: sname,
            list_start,
            list_len,
        },
        sp(),
    )
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(&str, TypeId)>,
    return_ty: TypeId,
    stmts: &[(StmtView, Span)],
) -> usize {
    let ps = params
        .into_iter()
        .map(|(n, ty)| (t.symbols.intern(n), ty))
        .collect();
    let (stmt_start, stmt_len) = t.pod.push_stmts(stmts);
    let idx = t.functions.len();
    t.functions.push(FunctionDef {
        name: t.symbols.intern(name),
        name_span: sp(),
        params: ps,
        return_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: sp(),
    });
    idx
}

#[test]
fn test_call_extern_win64_vs_sysv64_byval_and_sret() {
    let mut t = AstTable::default();
    let pair_ty = push_struct(
        &mut t,
        "Pair12",
        &[
            ("a", TypeId::I32, 0, 0),
            ("b", TypeId::I32, 4, 1),
            ("c", TypeId::I32, 8, 2),
        ],
        12,
        4,
        ReprSpec::of(ReprKind::C),
    );
    let big_ty = push_struct(
        &mut t,
        "Big24",
        &[
            ("x", TypeId::I64, 0, 0),
            ("y", TypeId::I64, 8, 2),
            ("z", TypeId::I64, 16, 4),
        ],
        24,
        8,
        ReprSpec::of(ReprKind::C),
    );
    let ext_sym = t.symbols.intern("c_transform");
    t.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
        local_name: ext_sym,
        link_name: "c_transform".to_string(),
        lib_name: Some("c_helper".to_string()),
        abi: ExternAbi::C,
        params: vec![pair_ty, TypeId::F64],
        return_ty: big_ty,
        is_variadic: false,
        is_unsafe: true,
        span: sp(),
    });

    let p1 = i32_lit(&mut t, 1);
    let p2 = i32_lit(&mut t, 2);
    let p3 = i32_lit(&mut t, 3);
    let p_init = push_struct_init(&mut t, "Pair12", &[p1, p2, p3]);
    let f_val = f64_lit(&mut t, 2.5);
    let call_e = push_call(&mut t, "c_transform", &[p_init, f_val]);
    let res_sym = t.symbols.intern("res");
    let res_var = t.pod.push_expr(ExprView::Var(res_sym), sp());
    let ret_x = t.pod.push_expr(
        ExprView::FieldAccess {
            base: res_var,
            field: t.symbols.intern("x"),
        },
        sp(),
    );
    let ret_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: ret_x,
            ty: TypeId::I32,
        },
        sp(),
    );
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        &[
            (
                StmtView::Let {
                    name: res_sym,
                    mutable: false,
                    ty: big_ty,
                    init: call_e,
                },
                sp(),
            ),
            (StmtView::Return(ret_i32), sp()),
        ],
    );

    for target in [
        crate::core::TargetTriple::X86_64Windows,
        crate::core::TargetTriple::X86_64Linux,
    ] {
        let module = MirLowerer::lower_module_for_target(&t, OptLevel::O2, target);
        assert_eq!(module.extern_imports.len(), 1);
        assert_eq!(module.extern_imports[0].link_name, "c_transform");
        assert_eq!(module.extern_imports[0].lib_name.as_deref(), Some("c_helper"));
        assert_eq!(module.extern_imports[0].abi, ExternAbi::C);
        assert_eq!(module.c_abi_sigs.len(), 1);

        let sig = &module.c_abi_sigs[0];
        if target == crate::core::TargetTriple::X86_64Windows {
            assert_eq!(
                sig.params[0],
                CAbiArgClass::IndirectByVal { size: 12, align: 4 }
            );
        } else {
            assert_eq!(
                sig.params[0],
                CAbiArgClass::PairGp {
                    lo_bytes: 8,
                    hi_bytes: 4
                }
            );
        }
        assert_eq!(sig.params[1], CAbiArgClass::DirectFp { is_f64: true });
        assert_eq!(
            sig.ret,
            CAbiArgClass::IndirectSret { size: 24, align: 8 }
        );

        let main_fn = &module.functions[module.entry_index];
        let (arg_start, arg_count) = main_fn
            .insts
            .iter()
            .find_map(|inst| match *inst {
                MirInst::CallExtern {
                    ext_idx: 0,
                    arg_start,
                    arg_count,
                    ..
                } => Some((arg_start, arg_count)),
                _ => None,
            })
            .expect("expected MirInst::CallExtern");
        let entries = main_fn.call_args(arg_start, arg_count);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].kind, CallArgEntry::KIND_C_BYVAL_COPY);
        assert!(entries[0].is_stack_slot());
        assert!(!entries[0].is_vreg());
        assert_eq!(entries[1].kind, CallArgEntry::KIND_F64);
        assert!(entries[1].is_vreg());
        assert_eq!(entries[2].kind, CallArgEntry::KIND_C_SRET);
        assert!(entries[2].is_stack_slot());
        assert_eq!(
            main_fn.c_call_metas[arg_start as usize + 2],
            CAbiArgClass::IndirectSret { size: 24, align: 8 }
        );

        let plan_x64 = LinearScanRegAlloc::allocate(&main_fn.insts, IsaKind::X86_64);
        let plan_a64 = LinearScanRegAlloc::allocate(&main_fn.insts, IsaKind::AArch64);
        assert!(!plan_x64.locations.is_empty());
        assert!(!plan_a64.locations.is_empty());
    }
}

#[test]
fn test_call_extern_variadic_f32_promotion_and_aapcs64_hfa() {
    let mut t = AstTable::default();
    let vec4_ty = push_struct(
        &mut t,
        "Vec4",
        &[
            ("x", TypeId::F64, 0, 0),
            ("y", TypeId::F64, 8, 2),
            ("z", TypeId::F64, 16, 4),
            ("w", TypeId::F64, 24, 6),
        ],
        32,
        8,
        ReprSpec::of(ReprKind::C),
    );
    let hfa_sym = t.symbols.intern("sum_vec4");
    t.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
        local_name: hfa_sym,
        link_name: "sum_vec4".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        params: vec![vec4_ty],
        return_ty: vec4_ty,
        is_variadic: false,
        is_unsafe: true,
        span: sp(),
    });
    let var_sym = t.symbols.intern("c_printf_like");
    t.cold.pools_mut().ext.register_extern_fn(ExternFnDecl {
        local_name: var_sym,
        link_name: "c_printf_like".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        params: vec![TypeId::I32],
        return_ty: TypeId::I32,
        is_variadic: true,
        is_unsafe: true,
        span: sp(),
    });

    let v1 = f64_lit(&mut t, 1.0);
    let v2 = f64_lit(&mut t, 2.0);
    let v3 = f64_lit(&mut t, 3.0);
    let v4 = f64_lit(&mut t, 4.0);
    let v_init = push_struct_init(&mut t, "Vec4", &[v1, v2, v3, v4]);
    let call_hfa = push_call(&mut t, "sum_vec4", &[v_init]);
    let out_sym = t.symbols.intern("out_v");
    let va0 = i32_lit(&mut t, 1);
    let va1 = f32_lit(&mut t, 1.5);
    let va2 = i8_lit(&mut t, 7);
    let call_var = push_call(&mut t, "c_printf_like", &[va0, va1, va2]);
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        &[
            (
                StmtView::Let {
                    name: out_sym,
                    mutable: false,
                    ty: vec4_ty,
                    init: call_hfa,
                },
                sp(),
            ),
            (StmtView::Return(call_var), sp()),
        ],
    );

    let module_o0 = MirLowerer::lower_module_for_target(
        &t,
        OptLevel::O0,
        crate::core::TargetTriple::AArch64Linux,
    );
    let main_o0 = &module_o0.functions[module_o0.entry_index];
    assert!(main_o0.insts.iter().any(|i| matches!(
        i,
        MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::F32ToF64,
            ..
        })
    )));

    let module = MirLowerer::lower_module_for_target(
        &t,
        OptLevel::O2,
        crate::core::TargetTriple::AArch64Linux,
    );
    assert_eq!(module.c_abi_sigs[0].params[0], CAbiArgClass::Hfa { is_f64: true, count: 4 });
    assert_eq!(module.c_abi_sigs[0].ret, CAbiArgClass::Hfa { is_f64: true, count: 4 });

    let main_fn = &module.functions[module.entry_index];
    assert!(main_fn.agg_slots >= 16);
    assert!(main_fn.insts.iter().any(|i| matches!(
        i,
        MirInst::FloatOp(MirFloatOp::LoadConst { is_f64: true, .. })
    )));
    let var_call_start = main_fn
        .insts
        .iter()
        .find_map(|i| match *i {
            MirInst::CallExtern {
                ext_idx: 1,
                arg_start,
                arg_count: 3,
                ..
            } => Some(arg_start),
            _ => None,
        })
        .expect("expected variadic CallExtern");
    let v_entries = main_fn.call_args(var_call_start, 3);
    assert_eq!(v_entries[1].kind, CallArgEntry::KIND_F64);
    assert_eq!(
        main_fn.c_call_metas[var_call_start as usize + 1],
        CAbiArgClass::DirectFp { is_f64: true }
    );
    assert_eq!(
        main_fn.c_call_metas[var_call_start as usize + 2],
        CAbiArgClass::DirectGp { bytes: 4 }
    );
}

#[test]
fn test_c_fn_ptr_call_indirect_and_local_extern_c_callback_vm_parity() {
    let mut t = AstTable::default();
    let wrap_ty = push_struct(
        &mut t,
        "WrapPtr",
        &[("raw", TypeId::raw_ptr_of(TypeId::U8, false), 0, 0)],
        8,
        8,
        ReprSpec::of(ReprKind::Transparent),
    );
    let _ = wrap_ty;

    let c_fn_ptr_ty = t.cold.intern_fn_ptr_with_abi(
        FnPtrSig {
            param_types: vec![TypeId::I32, TypeId::I32],
            return_ty: TypeId::I32,
            is_unsafe: false,
            hrtb_lifetimes: Vec::new(),
            span: sp(),
        },
        ExternAbi::C,
        false,
    );

    let x_sym = t.symbols.intern("x");
    let y_sym = t.symbols.intern("y");
    let vx = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let vy = t.pod.push_expr(ExprView::Var(y_sym), sp());
    let sum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: vx,
            rhs: vy,
        },
        sp(),
    );
    let cb_idx = push_fn(
        &mut t,
        "c_add_cb",
        vec![("x", TypeId::I32), ("y", TypeId::I32)],
        TypeId::I32,
        &[(StmtView::Return(sum), sp())],
    );
    t.cold.pools_mut().ext.register_fn_export(FnExportMeta {
        fn_idx: cb_idx as u32,
        abi: ExternAbi::C,
        export_name: Some("exported_c_add".to_string()),
        no_mangle: true,
        link_section: None,
    });

    let fp_sym = t.symbols.intern("fp");
    let cb_addr = t.pod.push_expr(
        ExprView::Var(t.symbols.intern("c_add_cb")),
        sp(),
    );
    let fp_var = t.pod.push_expr(ExprView::Var(fp_sym), sp());
    let fp_a0 = i32_lit(&mut t, 17);
    let fp_a1 = i32_lit(&mut t, 25);
    let (ls, ac) = t.pod.push_expr_list(&[fp_a0, fp_a1]);
    let fp_call = t.pod.push_expr(
        ExprView::FnPtrCall {
            fn_expr: fp_var,
            list_start: ls,
            arg_count: ac,
        },
        sp(),
    );
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        &[
            (
                StmtView::Let {
                    name: fp_sym,
                    mutable: false,
                    ty: c_fn_ptr_ty,
                    init: cb_addr,
                },
                sp(),
            ),
            (StmtView::Return(fp_call), sp()),
        ],
    );

    for opt in [OptLevel::O0, OptLevel::O2] {
        let module = MirLowerer::lower_module_for_target(
            &t,
            opt,
            crate::core::TargetTriple::X86_64Windows,
        );
        let cb_fn = &module.functions[cb_idx];
        assert!(cb_fn.c_abi_sig_idx.is_some());
        assert_eq!(cb_fn.export_symbol.as_deref(), Some("exported_c_add"));

        let main_fn = &module.functions[module.entry_index];
        let (arg_start, arg_count) = main_fn
            .insts
            .iter()
            .find_map(|i| match *i {
                MirInst::CallIndirect {
                    arg_start,
                    arg_count,
                    ..
                } => Some((arg_start, arg_count)),
                _ => None,
            })
            .expect("expected C-ABI CallIndirect");
        let entries = main_fn.call_args(arg_start, arg_count);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[2].kind, CallArgEntry::KIND_C_ABI_SIG);
        assert!(!entries[2].is_vreg());
        let sig_idx = (entries[2].reg_or_slot as u32) | ((entries[2].flags as u32) << 16);
        assert!(module.c_abi_sigs.get(sig_idx as usize).is_some());

        let (ret, stdout, audit) = MirVm::execute_audited(&module, &[])
            .expect("MirVm should execute C-ABI CallIndirect cleanly");
        assert_eq!(ret, 42);
        assert!(stdout.is_empty());
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);

        let plan = LinearScanRegAlloc::allocate(&main_fn.insts, IsaKind::X86_64);
        assert!(!plan.locations.is_empty());
    }
}

#[test]
fn test_pure_no_std_module_keeps_c_abi_pools_empty() {
    let mut t = AstTable::default();
    let e = i32_lit(&mut t, 7);
    push_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        &[(StmtView::Return(e), sp())],
    );
    let module = MirLowerer::lower_module(&t, OptLevel::O2);
    assert!(module.extern_imports.is_empty());
    assert!(module.c_abi_sigs.is_empty());
    let main_fn = &module.functions[module.entry_index];
    assert!(main_fn.c_abi_sig_idx.is_none());
    assert!(main_fn.export_symbol.is_none());
    assert!(main_fn.c_call_metas.is_empty());
}
