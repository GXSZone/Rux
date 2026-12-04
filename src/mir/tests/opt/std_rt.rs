//! Wave C2 MIR lowering & differential `MirVm` (`O0` vs `O2`) tests for
//! `MirInst::StdRt` (`Alloc`, `AllocZeroed`, `Realloc`, `Dealloc`, `TlsGet`,
//! `PanicAbort`, `CatchUnwind`, `UnwindPush`, `UnwindPop`, `UnwindRaise`),
//! `Box`/`Arc`/`Rc` heap ownership, `thread_local!`, and `#![no_std]` zero-overhead gates.

use crate::core::ext_meta::{ExtConfigOp, StdModuleMask, StdTierMode};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
use crate::core::{BinaryOp, OptLevel, Span, SymbolId, TypeId};
use crate::mir::{MirFunction, MirInst, MirLowerer, MirModule, MirOptStats, MirPtrOp, MirVm, StdRtOp};
use std::collections::HashMap;

fn sp() -> Span {
    Span::new(1, 20)
}

fn add_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    return_ty: TypeId,
    stmts: Vec<(StmtView, Span)>,
) {
    let sym = table.symbols.intern(name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    table.functions.push(FunctionDef {
        name: sym,
        name_span: sp(),
        params,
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
}

fn add_smart_ptr_struct(table: &mut AstTable, name: &str, inner_ty: TypeId) -> (SymbolId, TypeId) {
    let sname = table.symbols.intern(name);
    let idx = table.structs.len();
    table.structs.push(StructDef {
        name: sname,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: table.symbols.intern("ptr"),
            ty: TypeId::raw_ptr_of(inner_ty, true),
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
    (sname, TypeId::struct_type(idx as u32))
}

fn count_std_rt_insts(module: &MirModule) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| f.insts.iter())
        .filter(|inst| matches!(inst, MirInst::StdRt { .. }))
        .count()
}

fn lower_and_run_diff(table: &AstTable) -> (i32, String, crate::mir::HeapAudit) {
    let m_o0 = MirLowerer::lower_module(table, OptLevel::O0);
    let m_o2 = MirLowerer::lower_module(table, OptLevel::O2);
    let (r0, out0, a0) = MirVm::execute_audited(&m_o0, &[]).expect("MirVm O0 failed");
    let (r2, out2, a2) = MirVm::execute_audited(&m_o2, &[]).expect("MirVm O2 failed");
    assert_eq!(r0, r2, "O0 ({r0}) vs O2 ({r2}) return mismatch");
    assert_eq!(out0, out2, "O0 vs O2 stdout mismatch");
    assert_eq!(a0.double_frees, 0, "O0 double free: {a0:?}");
    assert_eq!(a0.use_after_frees, 0, "O0 use-after-free: {a0:?}");
    assert_eq!(a2.double_frees, 0, "O2 double free: {a2:?}");
    assert_eq!(a2.use_after_frees, 0, "O2 use-after-free: {a2:?}");
    assert_eq!(a0.live_allocs, a2.live_allocs, "O0 vs O2 live_allocs mismatch");
    (r0, out0, a0)
}

#[test]
fn test_mir_std_rt_zero_overhead_when_no_std_or_empty_mask() {
    for (mode, mask) in [
        (Some(StdTierMode::NoStd), StdModuleMask::ALL),
        (Some(StdTierMode::StdTiered), StdModuleMask::NONE),
    ] {
        let mut t = AstTable::default();
        t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMode(mode));
        t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(mask));

        let (_, box_ty) = add_smart_ptr_struct(&mut t, "std::boxed::Box", TypeId::I32);
        let init = t.pod.push_expr(ExprView::IntLit(7), sp());
        let bvar = t.symbols.intern("b");
        let zero = t.pod.push_expr(ExprView::IntLit(0), sp());
        add_fn(
            &mut t,
            "main",
            Vec::new(),
            TypeId::I32,
            vec![
                (StmtView::Let { name: bvar, mutable: false, ty: box_ty, init }, sp()),
                (StmtView::Return(zero), sp()),
            ],
        );

        let m_o0 = MirLowerer::lower_module(&t, OptLevel::O0);
        let m_o2 = MirLowerer::lower_module(&t, OptLevel::O2);
        assert_eq!(count_std_rt_insts(&m_o0), 0, "expected 0 StdRt insts in O0 for {mode:?}/{mask:?}");
        assert_eq!(count_std_rt_insts(&m_o2), 0, "expected 0 StdRt insts in O2 for {mode:?}/{mask:?}");
    }
}

#[test]
fn test_mir_std_rt_vm_alloc_zeroed_realloc_dealloc_diff() {
    let raw = vec![
        MirInst::LoadImm64 { dst: 1, lo: 16, hi: 0 },
        MirInst::LoadImm64 { dst: 2, lo: 8, hi: 0 },
        MirInst::StdRt { op: StdRtOp::AllocZeroed, dst: 3, a: 1, b: 2, c: u16::MAX },
        MirInst::PtrOp(MirPtrOp::PtrFromInt { dst_ptr_slot: 0, addr_reg: 3 }),
        MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: 4,
            ptr_slot: 0,
            byte_offset: 8,
            width_bytes: 8,
            signed: false,
        }),
        MirInst::LoadImm64 { dst: 5, lo: 55, hi: 0 },
        MirInst::PtrOp(MirPtrOp::StoreToPtrBytes { ptr_slot: 0, byte_offset: 0, src: 5, width_bytes: 8 }),
        MirInst::LoadImm64 { dst: 6, lo: 32, hi: 0 },
        MirInst::StdRt { op: StdRtOp::Realloc, dst: 7, a: 3, b: 6, c: 2 },
        MirInst::PtrOp(MirPtrOp::PtrFromInt { dst_ptr_slot: 0, addr_reg: 7 }),
        MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: 8,
            ptr_slot: 0,
            byte_offset: 0,
            width_bytes: 8,
            signed: false,
        }),
        MirInst::BinOp { op: BinaryOp::Add, dst: 9, lhs: 4, rhs: 8 },
        MirInst::StdRt { op: StdRtOp::Dealloc, dst: u16::MAX, a: 7, b: 6, c: 2 },
        MirInst::Ret { src: 9 },
    ];
    let mut mf = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "main".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        insts: raw,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None,
        export_symbol: None,
        c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let m0 = MirModule {
        functions: vec![mf.clone()],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn: name_to_fn.clone(),
        vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: Vec::new(), source_files: None,
    };
    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("VM alloc O0");
    assert_eq!(r0, 55);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a0.double_frees, 0);

    mf.opt_stats = MirOptStats::default();
    let mut m2 = MirModule {
        functions: vec![mf],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
        vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: Vec::new(), source_files: None,
    };
    crate::mir::opt::optimize_mir_module(&mut m2);
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("VM alloc O2");
    assert_eq!(r2, 55);
    assert_eq!(a2.live_allocs, 0);
    assert_eq!(a2.double_frees, 0);
}

#[test]
fn test_mir_box_and_arc_lowering_scope_drop_diff() {
    let mut t = AstTable::default();
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    let (_, box_ty) = add_smart_ptr_struct(&mut t, "std::boxed::Box", TypeId::I32);
    let (_, arc_ty) = add_smart_ptr_struct(&mut t, "std::sync::Arc", TypeId::I32);

    let box_new = t.symbols.intern("std::boxed::Box::new");
    let arc_new = t.symbols.intern("std::sync::Arc::new");
    let arc_clone = t.symbols.intern("std::sync::Arc::clone");
    let arc_cnt = t.symbols.intern("std::sync::Arc::strong_count");

    let e40 = t.pod.push_expr(ExprView::IntLit(40), sp());
    let l_bnew = t.pod.push_expr_list(&[e40]);
    let call_bnew = t.pod.push_expr(ExprView::Call { callee: box_new, list_start: l_bnew.0, arg_count: 1 }, sp());

    let e2 = t.pod.push_expr(ExprView::IntLit(2), sp());
    let l_anew = t.pod.push_expr_list(&[e2]);
    let call_anew = t.pod.push_expr(ExprView::Call { callee: arc_new, list_start: l_anew.0, arg_count: 1 }, sp());

    let sym_b = t.symbols.intern("b");
    let sym_a1 = t.symbols.intern("a1");
    let sym_a2 = t.symbols.intern("a2");
    let sym_c = t.symbols.intern("cnt");

    let e_a1_ref = t.pod.push_expr(ExprView::Var(sym_a1), sp());
    let l_acl = t.pod.push_expr_list(&[e_a1_ref]);
    let call_acl = t.pod.push_expr(ExprView::Call { callee: arc_clone, list_start: l_acl.0, arg_count: 1 }, sp());

    let e_a2_ref = t.pod.push_expr(ExprView::Var(sym_a2), sp());
    let l_acnt = t.pod.push_expr_list(&[e_a2_ref]);
    let call_acnt = t.pod.push_expr(ExprView::Call { callee: arc_cnt, list_start: l_acnt.0, arg_count: 1 }, sp());

    let e_c = t.pod.push_expr(ExprView::Var(sym_c), sp());
    let e_ret = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: e_c,
            rhs: e40,
        },
        sp(),
    );
    add_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        vec![
            (StmtView::Let { name: sym_b, mutable: false, ty: box_ty, init: call_bnew }, sp()),
            (StmtView::Let { name: sym_a1, mutable: false, ty: arc_ty, init: call_anew }, sp()),
            (StmtView::Let { name: sym_a2, mutable: false, ty: arc_ty, init: call_acl }, sp()),
            (StmtView::Let { name: sym_c, mutable: false, ty: TypeId::USIZE, init: call_acnt }, sp()),
            (StmtView::Return(e_ret), sp()),
        ],
    );

    let (res, _, audit) = lower_and_run_diff(&t);
    assert_eq!(res, 42);
    assert_eq!(audit.live_allocs, 0, "Box + Arc leaks detected: {audit:?}");
}

#[test]
fn test_mir_tls_get_persistence_diff() {
    let mut t = AstTable::default();
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    let lk_sym = t.symbols.intern("__LocalKey_counter");
    let lk_idx = t.structs.len();
    t.structs.push(StructDef {
        name: lk_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: t.symbols.intern("_tls_key"),
            ty: TypeId::U64,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 8,
        align_bytes: 8,
        total_slots: 2,
        is_copy: true,
        span: sp(),
    });
    let lk_ty = TypeId::struct_type(lk_idx as u32);
    let init_10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    add_fn(
        &mut t,
        "__LocalKey_counter::__rux_tls_init",
        Vec::new(),
        TypeId::I32,
        vec![(StmtView::Return(init_10), sp())],
    );

    let get_ptr_sym = t.symbols.intern("__LocalKey_counter::get_ptr");
    let get_val_sym = t.symbols.intern("__LocalKey_counter::get");
    let lk_var = t.symbols.intern("KEY");
    let lk_init = t.pod.push_expr(
        ExprView::StructInit {
            struct_name: lk_sym,
            list_start: 0,
            list_len: 0,
        },
        sp(),
    );
    let e_lk = t.pod.push_expr(ExprView::Var(lk_var), sp());
    let l_gp = t.pod.push_expr_list(&[e_lk]);
    let p_var = t.symbols.intern("p");
    let p_call = t.pod.push_expr(ExprView::Call { callee: get_ptr_sym, list_start: l_gp.0, arg_count: 1 }, sp());
    let e_p = t.pod.push_expr(ExprView::Var(p_var), sp());
    let v99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let e_lk2 = t.pod.push_expr(ExprView::Var(lk_var), sp());
    let l_get = t.pod.push_expr_list(&[e_lk2]);
    let g_call = t.pod.push_expr(ExprView::Call { callee: get_val_sym, list_start: l_get.0, arg_count: 1 }, sp());
    add_fn(
        &mut t,
        "bump_tls",
        Vec::new(),
        TypeId::I32,
        vec![
            (StmtView::Let { name: lk_var, mutable: false, ty: lk_ty, init: lk_init }, sp()),
            (StmtView::Let { name: p_var, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: p_call }, sp()),
            (StmtView::RawDerefAssign { ptr_expr: e_p, value: v99 }, sp()),
            (StmtView::Return(g_call), sp()),
        ],
    );
    let zero_list = t.pod.push_expr_list(&[]);
    let bump_sym = t.symbols.intern("bump_tls");
    let call_b = t.pod.push_expr(ExprView::Call { callee: bump_sym, list_start: zero_list.0, arg_count: 0 }, sp());
    add_fn(&mut t, "main", Vec::new(), TypeId::I32, vec![(StmtView::Return(call_b), sp())]);

    let (res, _, _) = lower_and_run_diff(&t);
    assert_eq!(res, 99);
}

#[test]
fn test_mir_catch_unwind_raii_drop_and_panic_abort_diff() {
    let mut t = AstTable::default();
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    let (_, box_ty) = add_smart_ptr_struct(&mut t, "std::boxed::Box", TypeId::I32);
    let box_new = t.symbols.intern("std::boxed::Box::new");
    let panic_sym = t.symbols.intern("__rux_panic_msg");
    let catch_sym = t.symbols.intern("__rux_rt_catch_unwind");

    let e5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let l5 = t.pod.push_expr_list(&[e5]);
    let call_bnew = t.pod.push_expr(ExprView::Call { callee: box_new, list_start: l5.0, arg_count: 1 }, sp());
    let b_sym = t.symbols.intern("b_inner");
    let msg_lit = t.symbols.intern("boom");
    let msg_expr = t.pod.push_expr(ExprView::StrLit(msg_lit), sp());
    let l_panic = t.pod.push_expr_list(&[msg_expr]);
    let call_panic = t.pod.push_expr(ExprView::Call { callee: panic_sym, list_start: l_panic.0, arg_count: 1 }, sp());
    let zero = t.pod.push_expr(ExprView::IntLit(0), sp());
    let env_param = t.symbols.intern("env");
    add_fn(
        &mut t,
        "may_panic",
        vec![(env_param, TypeId::USIZE)],
        TypeId::I32,
        vec![
            (StmtView::Let { name: b_sym, mutable: false, ty: box_ty, init: call_bnew }, sp()),
            (StmtView::Expr(call_panic), sp()),
            (StmtView::Return(zero), sp()),
        ],
    );

    let may_panic_sym = t.symbols.intern("may_panic");
    let fn_ref = t.pod.push_expr(ExprView::Var(may_panic_sym), sp());
    let fn_ptr_cast = t.pod.push_expr(ExprView::Cast { expr: fn_ref, ty: TypeId::USIZE }, sp());
    let env_arg = t.pod.push_expr(ExprView::IntLit(0), sp());
    let l_cu = t.pod.push_expr_list(&[fn_ptr_cast, env_arg]);
    let call_cu = t.pod.push_expr(ExprView::Call { callee: catch_sym, list_start: l_cu.0, arg_count: 2 }, sp());
    let payload_sym = t.symbols.intern("payload");
    let e_pay = t.pod.push_expr(ExprView::Var(payload_sym), sp());
    let e_z0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let is_nonzero = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Ne,
            lhs: e_pay,
            rhs: e_z0,
        },
        sp(),
    );
    let ret_val = t.pod.push_expr(ExprView::Cast { expr: is_nonzero, ty: TypeId::I32 }, sp());
    add_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        vec![
            (StmtView::Let { name: payload_sym, mutable: false, ty: TypeId::U64, init: call_cu }, sp()),
            (StmtView::Return(ret_val), sp()),
        ],
    );

    let (res, _, audit) = lower_and_run_diff(&t);
    assert_eq!(res, 1, "catch_unwind should catch UnwindRaise with non-zero payload");
    assert_eq!(audit.live_allocs, 0, "RAII Box inside panicking frame must be freed on unwind: {audit:?}");

    // Uncaught panic -> PanicAbort exit code 101
    let mut t_abort = AstTable::default();
    t_abort.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t_abort.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));
    let ps = t_abort.symbols.intern("panic_any");
    let m_sym = t_abort.symbols.intern("fatal_msg");
    let m_expr = t_abort.pod.push_expr(ExprView::StrLit(m_sym), sp());
    let ml = t_abort.pod.push_expr_list(&[m_expr]);
    let cp = t_abort.pod.push_expr(ExprView::Call { callee: ps, list_start: ml.0, arg_count: 1 }, sp());
    let z2 = t_abort.pod.push_expr(ExprView::IntLit(0), sp());
    add_fn(
        &mut t_abort,
        "main",
        Vec::new(),
        TypeId::I32,
        vec![(StmtView::Expr(cp), sp()), (StmtView::Return(z2), sp())],
    );
    let (abort_code, _, _) = lower_and_run_diff(&t_abort);
    assert_eq!(abort_code, 101);
}

#[test]
fn test_mir_vec_and_array_as_ptr_lowering_diff() {
    let mut t = AstTable::default();
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
    t.cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::ALL));

    let v_sym = t.symbols.intern("v");
    let a_sym = t.symbols.intern("arr");
    let pv_sym = t.symbols.intern("pv");
    let pa_sym = t.symbols.intern("pa");
    let v_new = t.symbols.intern("Vec::new");
    let v_push = t.symbols.intern("Vec::push");
    let v_as_mut_ptr = t.symbols.intern("Vec::as_mut_ptr");
    let a_as_ptr = t.symbols.intern("Array::as_ptr");

    let e_vnew = t.pod.push_expr(ExprView::Call { callee: v_new, list_start: 0, arg_count: 0 }, sp());
    let e_k41 = t.pod.push_expr(ExprView::IntLit(41), sp());
    let e_k1 = t.pod.push_expr(ExprView::IntLit(1), sp());
    let e_k0 = t.pod.push_expr(ExprView::IntLit(0), sp());
    let arr_lits = t.pod.push_expr_list(&[e_k1, e_k41]);
    let e_arr = t.pod.push_expr(ExprView::ArrayLit { list_start: arr_lits.0, list_len: arr_lits.1 }, sp());

    let ev = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let l_push = t.pod.push_expr_list(&[ev, e_k41]);
    let call_push = t.pod.push_expr(ExprView::Call { callee: v_push, list_start: l_push.0, arg_count: l_push.1 }, sp());

    let ev2 = t.pod.push_expr(ExprView::Var(v_sym), sp());
    let l_vp = t.pod.push_expr_list(&[ev2]);
    let call_vp = t.pod.push_expr(ExprView::Call { callee: v_as_mut_ptr, list_start: l_vp.0, arg_count: l_vp.1 }, sp());

    let ea = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let l_ap = t.pod.push_expr_list(&[ea]);
    let call_ap = t.pod.push_expr(ExprView::Call { callee: a_as_ptr, list_start: l_ap.0, arg_count: l_ap.1 }, sp());

    let epv = t.pod.push_expr(ExprView::Var(pv_sym), sp());
    let epa = t.pod.push_expr(ExprView::Var(pa_sym), sp());
    let d_pv = t.pod.push_expr(ExprView::Deref(epv), sp());
    let d_pa = t.pod.push_expr(ExprView::Deref(epa), sp());
    let sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: d_pv, rhs: d_pa }, sp());
    let _ = e_k0;

    add_fn(
        &mut t,
        "main",
        Vec::new(),
        TypeId::I32,
        vec![
            (StmtView::Let { name: v_sym, mutable: true, ty: TypeId::vec_of(TypeId::I32), init: e_vnew }, sp()),
            (StmtView::Expr(call_push), sp()),
            (StmtView::Let { name: a_sym, mutable: false, ty: TypeId::array_of(TypeId::I32, 2), init: e_arr }, sp()),
            (StmtView::Let { name: pv_sym, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, true), init: call_vp }, sp()),
            (StmtView::Let { name: pa_sym, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, false), init: call_ap }, sp()),
            (StmtView::Return(sum), sp()),
        ],
    );

    let (res, _, audit) = lower_and_run_diff(&t);
    assert_eq!(res, 42);
    assert_eq!(audit.live_allocs, 0);
}
