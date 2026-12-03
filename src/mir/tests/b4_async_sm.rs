//! Wave B4 unit tests covering transparent `Pin<P>`, `FutureStateMachine`
//! (`__AsyncState_N`) layout, `AsyncBlock` initialization, multi-`.await` stackless
//! state machines (including multi-round `Pending -> Pending -> Ready` resumption
//! and slot-aliased variables), state-aware `Drop`, and `MirVm` O0/O2 parity.

use crate::core::cold_meta::{
    AsyncMachineMeta, AsyncSuspendVarSpec, Const64Kind, DynTraitSpec, VTableMeta,
};
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, BorrowKind, ExprId, IsaKind, OptLevel, Span, TypeId};
use crate::mir::regalloc::LinearScanRegAlloc;
use crate::mir::{MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn i32_lit(t: &mut AstTable, v: i32) -> ExprId {
    t.pod.push_expr(ExprView::IntLit(v), sp())
}

fn i64_lit(t: &mut AstTable, v: i64) -> ExprId {
    let idx = t.cold.intern_const64(Const64Kind::Int, v as u64);
    t.pod.push_expr(
        ExprView::Int64Lit {
            is_unsigned: false,
            pool_idx: idx,
        },
        sp(),
    )
}

fn var_expr(t: &mut AstTable, name: &str) -> ExprId {
    let sym = t.symbols.intern(name);
    t.pod.push_expr(ExprView::Var(sym), sp())
}

fn bin_expr(t: &mut AstTable, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
    t.pod.push_expr(ExprView::Binary { op, lhs, rhs }, sp())
}

fn field_expr(t: &mut AstTable, base: ExprId, field: &str) -> ExprId {
    let fsym = t.symbols.intern(field);
    t.pod
        .push_expr(ExprView::FieldAccess { base, field: fsym }, sp())
}

fn borrow_expr(t: &mut AstTable, kind: BorrowKind, target: &str) -> ExprId {
    let sym = t.symbols.intern(target);
    t.pod
        .push_expr(ExprView::Borrow { kind, target: sym }, sp())
}

fn struct_init_expr(t: &mut AstTable, struct_name: &str, fields: &[ExprId]) -> ExprId {
    let sname = t.symbols.intern(struct_name);
    let (list_start, list_len) = t.pod.push_expr_list(fields);
    t.pod.push_expr(
        ExprView::StructInit {
            struct_name: sname,
            list_start,
            list_len,
        },
        sp(),
    )
}

fn enum_init_expr(t: &mut AstTable, enum_name: &str, variant: &str, payload: &[ExprId]) -> ExprId {
    let ename = t.symbols.intern(enum_name);
    let vname = t.symbols.intern(variant);
    let (list_start, len) = t.pod.push_expr_list(payload);
    t.pod.push_expr(
        ExprView::EnumInit {
            enum_name: ename,
            variant: vname,
            list_start,
            payload_len: len as u8,
        },
        sp(),
    )
}

fn call_expr(t: &mut AstTable, callee: &str, args: &[ExprId]) -> ExprId {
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

fn str_lit_expr(t: &mut AstTable, text: &str) -> ExprId {
    let sym = t.symbols.intern(text);
    t.pod.push_expr(ExprView::StrLit(sym), sp())
}

fn let_stmt(t: &mut AstTable, name: &str, ty: TypeId, init: ExprId) -> (StmtView, Span) {
    let sym = t.symbols.intern(name);
    (
        StmtView::Let {
            name: sym,
            mutable: true,
            ty,
            init,
        },
        sp(),
    )
}

fn assign_stmt(t: &mut AstTable, name: &str, value: ExprId) -> (StmtView, Span) {
    let sym = t.symbols.intern(name);
    (StmtView::Assign { target: sym, value }, sp())
}

fn field_assign_stmt(t: &mut AstTable, base: &str, field: &str, value: ExprId) -> (StmtView, Span) {
    let bsym = t.symbols.intern(base);
    let fsym = t.symbols.intern(field);
    (
        StmtView::FieldAssign {
            base: bsym,
            field: fsym,
            value,
        },
        sp(),
    )
}

fn push_struct(
    t: &mut AstTable,
    name: &str,
    fields: &[(&str, TypeId, u32)],
    size_bytes: u32,
) -> (usize, TypeId) {
    let sname = t.symbols.intern(name);
    let sfields: Vec<StructFieldDef> = fields
        .iter()
        .map(|&(fnm, fty, off)| StructFieldDef {
            name: t.symbols.intern(fnm),
            ty: fty,
            offset_bytes: off,
            slot_index: off / 4,
            span: sp(),
        })
        .collect();
    let idx = t.structs.len();
    t.structs.push(StructDef {
        name: sname,
        name_span: sp(),
        fields: sfields,
        size_bytes,
        align_bytes: 8,
        total_slots: size_bytes.div_ceil(4).max(1),
        is_copy: false,
        span: sp(),
    });
    (idx, TypeId::struct_type(idx as u32))
}

fn push_poll_enum(t: &mut AstTable, name: &str, out_ty: TypeId) -> TypeId {
    let ename = t.symbols.intern(name);
    let ready_sym = t.symbols.intern("Ready");
    let pending_sym = t.symbols.intern("Pending");
    let payload_slots = if out_ty == TypeId::UNIT || out_ty == TypeId::NEVER {
        0
    } else if out_ty == TypeId::I64 || out_ty == TypeId::U64 || out_ty == TypeId::F64 {
        2
    } else if out_ty == TypeId::STRING || out_ty == TypeId::STR {
        4
    } else {
        1
    };
    let eidx = t.enums.len();
    t.enums.push(EnumDef {
        name: ename,
        name_span: sp(),
        variants: vec![
            EnumVariantDef {
                name: ready_sym,
                name_span: sp(),
                discriminant: 0,
                payload_types: if payload_slots == 0 {
                    vec![]
                } else {
                    vec![out_ty]
                },
                span: sp(),
            },
            EnumVariantDef {
                name: pending_sym,
                name_span: sp(),
                discriminant: 1,
                payload_types: vec![],
                span: sp(),
            },
        ],
        max_payload_slots: payload_slots,
        total_slots: 1 + payload_slots,
        span: sp(),
    });
    TypeId::enum_type(eidx as u32)
}

fn push_fn(
    t: &mut AstTable,
    name: &str,
    params: Vec<(&str, TypeId, Option<BorrowKind>)>,
    return_ty: TypeId,
    receiver_struct: Option<usize>,
    receiver_borrow: Option<BorrowKind>,
    stmts: Vec<(StmtView, Span)>,
) -> usize {
    let fn_idx = t.functions.len();
    let sym = t.symbols.intern(name);
    let p_borrows: Vec<_> = params.iter().map(|p| p.2).collect();
    let p_muts: Vec<_> = params
        .iter()
        .map(|p| p.2 == Some(BorrowKind::Mutable))
        .collect();
    let p_pairs: Vec<_> = params
        .into_iter()
        .map(|(pn, pt, _)| (t.symbols.intern(pn), pt))
        .collect();
    let (stmt_start, stmt_len) = t.pod.push_stmts(&stmts);
    t.functions.push(FunctionDef {
        name: sym,
        name_span: sp(),
        params: p_pairs,
        return_ty,
        stmt_start,
        stmt_len,
        is_generic: false,
        receiver_struct,
        receiver_borrow,
        self_read_mask: 0,
        self_write_mask: 0,
        span: sp(),
    });
    t.set_fn_param_borrows(fn_idx, p_borrows);
    t.set_fn_param_muts(fn_idx, p_muts);
    fn_idx
}

fn match_poll_arm_expr(t: &mut AstTable, scrutinee: ExprId, ready_body: ExprId, pending_body: ExprId) -> ExprId {
    let val_sym = t.symbols.intern("v");
    let ready_sym = t.symbols.intern("Ready");
    let pending_sym = t.symbols.intern("Pending");
    let poll_enum_sym = t.symbols.intern("Poll_i32");
    let mut bindings = [Default::default(); 8];
    bindings[0] = val_sym;
    let arms = [
        MatchArm {
            enum_name: poll_enum_sym,
            variant_name: ready_sym,
            bindings,
            binding_count: 1,
            is_wildcard: false,
            body: ready_body,
            span: sp(),
        },
        MatchArm {
            enum_name: poll_enum_sym,
            variant_name: pending_sym,
            bindings: Default::default(),
            binding_count: 0,
            is_wildcard: true,
            body: pending_body,
            span: sp(),
        },
    ];
    let (arm_start, arm_count) = t.pod.push_match_arms(&arms);
    t.pod.push_expr(
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        },
        sp(),
    )
}

fn register_countdown_future(t: &mut AstTable, poll_i32_ty: TypeId, cx_ty: TypeId) -> (usize, TypeId) {
    let (fut_sidx, fut_ty) = push_struct(
        t,
        "CountdownFut",
        &[("rem", TypeId::I32, 0), ("val", TypeId::I32, 4)],
        8,
    );
    let pin_self_ty = TypeId::pin_ty(TypeId::ref_of_elem(fut_ty, BorrowKind::Mutable));
    let mut_cx_ty = TypeId::ref_of_elem(cx_ty, BorrowKind::Mutable);

    let self_v0 = var_expr(t, "self");
    let self_rem = field_expr(t, self_v0, "rem");
    let zero = i32_lit(t, 0);
    let gt_zero = bin_expr(t, BinaryOp::Gt, self_rem, zero);
    let one = i32_lit(t, 1);
    let self_v1 = var_expr(t, "self");
    let self_rem_r = field_expr(t, self_v1, "rem");
    let dec = bin_expr(t, BinaryOp::Sub, self_rem_r, one);
    let pend = enum_init_expr(t, "Poll_i32", "Pending", &[]);
    let then_stmts = vec![
        field_assign_stmt(t, "self", "rem", dec),
        (StmtView::Return(pend), sp()),
    ];
    let (ts, tl) = t.pod.push_stmts(&then_stmts);
    let self_v2 = var_expr(t, "self");
    let self_val = field_expr(t, self_v2, "val");
    let rdy = enum_init_expr(t, "Poll_i32", "Ready", &[self_val]);

    push_fn(
        t,
        "CountdownFut::poll",
        vec![
            ("self", pin_self_ty, Some(BorrowKind::Mutable)),
            ("_cx", mut_cx_ty, Some(BorrowKind::Mutable)),
        ],
        poll_i32_ty,
        Some(fut_sidx),
        Some(BorrowKind::Mutable),
        vec![
            (
                StmtView::IfStmt {
                    cond: gt_zero,
                    then_start: ts,
                    then_len: tl as u16,
                    else_len: 0,
                },
                sp(),
            ),
            (StmtView::Return(rdy), sp()),
        ],
    );
    (fut_sidx, fut_ty)
}

#[test]
fn test_b4_pin_transparent_layout_thin_and_fat_ptr_o0_o2() {
    let mut t = AstTable::default();
    let (_, cx_ty) = push_struct(&mut t, "Context", &[("tag", TypeId::I32, 0)], 4);
    let poll_i32_ty = push_poll_enum(&mut t, "Poll_i32", TypeId::I32);
    let (_, fut_ty) = register_countdown_future(&mut t, poll_i32_ty, cx_ty);

    let trait_sym = t.symbols.intern("DynFut");
    let dyn_ty = t.cold.intern_dyn_trait(DynTraitSpec {
        trait_name: trait_sym,
        trait_args: vec![],
        assoc_bindings: vec![],
        auto_bounds: vec![],
        lifetime_bound: None,
        span: sp(),
    });
    let dyn_mut_ty = TypeId::ref_of_elem(dyn_ty, BorrowKind::Mutable);
    let pin_dyn_mut_ty = TypeId::pin_ty(dyn_mut_ty);
    let poll_sym = t.symbols.intern("CountdownFut::poll");
    let vt_idx = t.cold.intern_vtable_spec(VTableMeta {
        symbol_name: "__vt_Countdown_DynFut".to_string(),
        concrete_ty: fut_ty,
        dyn_ty,
        trait_name: trait_sym,
        concrete_size: 8,
        concrete_align: 8,
        drop_fn_name: None,
        method_fn_names: vec![poll_sym],
        span: sp(),
    });

    let mut_cx_ty = TypeId::ref_of_elem(cx_ty, BorrowKind::Mutable);
    let pin_thin_ty = TypeId::pin_ty(TypeId::ref_of_elem(fut_ty, BorrowKind::Mutable));
    let p_var = var_expr(&mut t, "p");
    let p_ptr = field_expr(&mut t, p_var, "pointer");
    let cx_var = var_expr(&mut t, "cx");
    let call_poll = call_expr(&mut t, "CountdownFut::poll", &[p_ptr, cx_var]);
    push_fn(
        &mut t,
        "drive_thin_pin",
        vec![
            ("p", pin_thin_ty, Some(BorrowKind::Mutable)),
            ("cx", mut_cx_ty, Some(BorrowKind::Mutable)),
        ],
        poll_i32_ty,
        None,
        None,
        vec![(StmtView::Return(call_poll), sp())],
    );

    let fp_var = var_expr(&mut t, "fp");
    push_fn(
        &mut t,
        "id_fat_pin",
        vec![("fp", pin_dyn_mut_ty, None)],
        pin_dyn_mut_ty,
        None,
        None,
        vec![(StmtView::Return(fp_var), sp())],
    );

    let l1 = i32_lit(&mut t, 1);
    let l42 = i32_lit(&mut t, 42);
    let f_init = struct_init_expr(&mut t, "CountdownFut", &[l1, l42]);
    let l0 = i32_lit(&mut t, 0);
    let cx_init = struct_init_expr(&mut t, "Context", &[l0]);
    let bf1 = borrow_expr(&mut t, BorrowKind::Mutable, "f");
    let pin1 = call_expr(&mut t, "Pin::new_unchecked", &[bf1]);
    let bcx1 = borrow_expr(&mut t, BorrowKind::Mutable, "cx");
    let pv1 = var_expr(&mut t, "p");
    let r1 = call_expr(&mut t, "drive_thin_pin", &[pv1, bcx1]);

    let bf2 = borrow_expr(&mut t, BorrowKind::Mutable, "f");
    let fat_e = t.pod.push_expr(
        ExprView::DynCoerce {
            expr: bf2,
            vtable_spec_idx: vt_idx,
            is_mut: true,
        },
        sp(),
    );
    let fat_v = var_expr(&mut t, "fat");
    let pfat_e = call_expr(&mut t, "Pin::new_unchecked", &[fat_v]);
    let pfat_v = var_expr(&mut t, "pfat");
    let pfat2_e = call_expr(&mut t, "id_fat_pin", &[pfat_v]);
    let pfat2_v = var_expr(&mut t, "pfat2");
    let _fat2_e = field_expr(&mut t, pfat2_v, "pointer");

    let bf3 = borrow_expr(&mut t, BorrowKind::Mutable, "f");
    let pin3 = call_expr(&mut t, "Pin::new_unchecked", &[bf3]);
    let bcx2 = borrow_expr(&mut t, BorrowKind::Mutable, "cx");
    let r2 = call_expr(&mut t, "drive_thin_pin", &[pin3, bcx2]);

    let r2_v = var_expr(&mut t, "r2");
    let v_v = var_expr(&mut t, "v");
    let m_one = i32_lit(&mut t, -1);
    let match_r2 = match_poll_arm_expr(&mut t, r2_v, v_v, m_one);

    let main_stmts = vec![
        let_stmt(&mut t, "f", fut_ty, f_init),
        let_stmt(&mut t, "cx", cx_ty, cx_init),
        let_stmt(&mut t, "p", pin_thin_ty, pin1),
        let_stmt(&mut t, "r1", poll_i32_ty, r1),
        let_stmt(&mut t, "fat", dyn_mut_ty, fat_e),
        let_stmt(&mut t, "pfat", pin_dyn_mut_ty, pfat_e),
        let_stmt(&mut t, "pfat2", pin_dyn_mut_ty, pfat2_e),
        let_stmt(&mut t, "r2", poll_i32_ty, r2),
        (StmtView::Return(match_r2), sp()),
    ];
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        None,
        main_stmts,
    );

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&mir, &[]).expect("execute");
        assert_eq!(ret, 42, "failed at {:?}", opt);
        assert_eq!(audit.live_bytes, 0);
    }
}

#[test]
fn test_b4_multi_await_pending_to_ready_and_slot_aliasing_o0_o2() {
    let mut t = AstTable::default();
    let (_, cx_ty) = push_struct(&mut t, "Context", &[("tag", TypeId::I32, 0)], 4);
    let poll_i32_ty = push_poll_enum(&mut t, "Poll_i32", TypeId::I32);
    let (_, fut_ty) = register_countdown_future(&mut t, poll_i32_ty, cx_ty);

    let state_name = t.symbols.intern("__AsyncState_0");
    let poll_fn_name = t.symbols.intern("__async_poll_0");
    let base_sym = t.symbols.intern("base_arg");
    let s0_sym = t.symbols.intern("s0");
    let s1_sym = t.symbols.intern("s1");
    let (sm_sidx, _) = push_struct(
        &mut t,
        "__AsyncState_0",
        &[
            ("__state", TypeId::I32, 0),
            ("base_arg", TypeId::I32, 4),
            ("__await_fut_0", fut_ty, 8),
            ("__await_fut_1", fut_ty, 16),
            ("__live_slot_0", TypeId::I64, 24),
        ],
        32,
    );

    let (m_idx, sm_ty) = t.cold.push_async_machine(AsyncMachineMeta {
        machine_idx: 0,
        fn_idx: None,
        state_struct_idx: Some(sm_sidx),
        state_struct_name: state_name,
        poll_fn_name,
        poll_fn_idx: None,
        output_ty: TypeId::I32,
        suspend_count: 2,
        is_move: false,
        is_send: true,
        suspend_vars: vec![
            AsyncSuspendVarSpec {
                name: base_sym,
                ty: TypeId::I32,
                def_stage: 0,
                last_use_stage: 2,
                slot_offset: 4,
                field_idx: 1,
                span: sp(),
            },
            AsyncSuspendVarSpec {
                name: s0_sym,
                ty: TypeId::I32,
                def_stage: 0,
                last_use_stage: 1,
                slot_offset: 24,
                field_idx: 4,
                span: sp(),
            },
            AsyncSuspendVarSpec {
                name: s1_sym,
                ty: TypeId::I64,
                def_stage: 1,
                last_use_stage: 2,
                slot_offset: 24,
                field_idx: 4,
                span: sp(),
            },
        ],
        span: sp(),
    });

    let l5 = i32_lit(&mut t, 5);
    let bv = var_expr(&mut t, "base_arg");
    let s0_init = bin_expr(&mut t, BinaryOp::Add, bv, l5);
    let l2 = i32_lit(&mut t, 2);
    let l100 = i32_lit(&mut t, 100);
    let fut0_init = struct_init_expr(&mut t, "CountdownFut", &[l2, l100]);
    let await0 = t.pod.push_expr(
        ExprView::Await {
            future_expr: fut0_init,
            suspend_id: 0,
        },
        sp(),
    );
    let vs0 = var_expr(&mut t, "s0");
    let vr0 = var_expr(&mut t, "r0");
    let s1_sum = bin_expr(&mut t, BinaryOp::Add, vs0, vr0);
    let s1_cast = t.pod.push_expr(
        ExprView::Cast {
            expr: s1_sum,
            ty: TypeId::I64,
        },
        sp(),
    );
    let l1 = i32_lit(&mut t, 1);
    let l23 = i32_lit(&mut t, 23);
    let fut1_init = struct_init_expr(&mut t, "CountdownFut", &[l1, l23]);
    let await1 = t.pod.push_expr(
        ExprView::Await {
            future_expr: fut1_init,
            suspend_id: 1,
        },
        sp(),
    );
    let vs1 = var_expr(&mut t, "s1");
    let s1_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: vs1,
            ty: TypeId::I32,
        },
        sp(),
    );
    let vr1 = var_expr(&mut t, "r1");
    let sum1 = bin_expr(&mut t, BinaryOp::Add, s1_i32, vr1);
    let bv2 = var_expr(&mut t, "base_arg");
    let final_sum = bin_expr(&mut t, BinaryOp::Add, sum1, bv2);

    let pin_sm_ty = TypeId::pin_ty(TypeId::ref_of_elem(sm_ty, BorrowKind::Mutable));
    let mut_cx_ty = TypeId::ref_of_elem(cx_ty, BorrowKind::Mutable);
    let poll0_stmts = vec![
        let_stmt(&mut t, "s0", TypeId::I32, s0_init),
        let_stmt(&mut t, "r0", TypeId::I32, await0),
        let_stmt(&mut t, "s1", TypeId::I64, s1_cast),
        let_stmt(&mut t, "r1", TypeId::I32, await1),
        (StmtView::Expr(final_sum), sp()),
    ];
    let poll_fn_idx = push_fn(
        &mut t,
        "__async_poll_0",
        vec![
            ("self", pin_sm_ty, Some(BorrowKind::Mutable)),
            ("cx", mut_cx_ty, Some(BorrowKind::Mutable)),
        ],
        poll_i32_ty,
        Some(sm_sidx),
        Some(BorrowKind::Mutable),
        poll0_stmts,
    );
    t.cold.pools_mut().async_machines[m_idx as usize].poll_fn_idx = Some(poll_fn_idx as u32);

    let z0 = i32_lit(&mut t, 0);
    let z1 = i32_lit(&mut t, 0);
    let z2 = i32_lit(&mut t, 0);
    let zf0 = struct_init_expr(&mut t, "CountdownFut", &[z1, z2]);
    let z3 = i32_lit(&mut t, 0);
    let z4 = i32_lit(&mut t, 0);
    let zf1 = struct_init_expr(&mut t, "CountdownFut", &[z3, z4]);
    let z64 = i64_lit(&mut t, 0);
    let bvar = var_expr(&mut t, "base_arg");
    let env_init = struct_init_expr(&mut t, "__AsyncState_0", &[z0, bvar, zf0, zf1, z64]);
    let ab_expr = t.pod.push_expr(
        ExprView::AsyncBlock {
            machine_idx: m_idx,
            env_init,
            is_move: false,
        },
        sp(),
    );
    push_fn(
        &mut t,
        "compute",
        vec![("base_arg", TypeId::I32, None)],
        sm_ty,
        None,
        None,
        vec![(StmtView::Return(ab_expr), sp())],
    );

    let arg7 = i32_lit(&mut t, 7);
    let fut_call = call_expr(&mut t, "compute", &[arg7]);
    let cz = i32_lit(&mut t, 0);
    let cx_init = struct_init_expr(&mut t, "Context", &[cz]);
    let done_v = var_expr(&mut t, "done");
    let done_z = i32_lit(&mut t, 0);
    let while_cond = bin_expr(&mut t, BinaryOp::Eq, done_v, done_z);
    let polls_v = var_expr(&mut t, "polls");
    let one_v = i32_lit(&mut t, 1);
    let inc_polls = bin_expr(&mut t, BinaryOp::Add, polls_v, one_v);
    let bf = borrow_expr(&mut t, BorrowKind::Mutable, "fut");
    let p_arg = call_expr(&mut t, "Pin::new_unchecked", &[bf]);
    let bcx = borrow_expr(&mut t, BorrowKind::Mutable, "cx");
    let poll_call = call_expr(&mut t, "__async_poll_0", &[p_arg, bcx]);

    let lit_one = i32_lit(&mut t, 1);
    let vv = var_expr(&mut t, "v");
    let ready_block_stmts = vec![
        assign_stmt(&mut t, "done", lit_one),
        assign_stmt(&mut t, "ans", vv),
    ];
    let (rbs, rbl) = t.pod.push_stmts(&ready_block_stmts);
    let rbt = i32_lit(&mut t, 0);
    let ready_block = t.pod.push_expr(
        ExprView::Block {
            stmt_start: rbs,
            stmt_len: rbl as u16,
            tail: rbt,
        },
        sp(),
    );
    let res_v = var_expr(&mut t, "res");
    let pend_z = i32_lit(&mut t, 0);
    let match_res = match_poll_arm_expr(&mut t, res_v, ready_block, pend_z);
    let while_body = vec![
        assign_stmt(&mut t, "polls", inc_polls),
        let_stmt(&mut t, "res", poll_i32_ty, poll_call),
        (StmtView::Expr(match_res), sp()),
    ];
    let (wbs, wbl) = t.pod.push_stmts(&while_body);
    let pv = var_expr(&mut t, "polls");
    let k1000 = i32_lit(&mut t, 1000);
    let p_mul = bin_expr(&mut t, BinaryOp::Mul, pv, k1000);
    let av = var_expr(&mut t, "ans");
    let encoded_ret = bin_expr(&mut t, BinaryOp::Add, p_mul, av);

    let lz0 = i32_lit(&mut t, 0);
    let lz1 = i32_lit(&mut t, 0);
    let lz2 = i32_lit(&mut t, 0);
    let main_stmts = vec![
        let_stmt(&mut t, "fut", sm_ty, fut_call),
        let_stmt(&mut t, "cx", cx_ty, cx_init),
        let_stmt(&mut t, "done", TypeId::I32, lz0),
        let_stmt(&mut t, "polls", TypeId::I32, lz1),
        let_stmt(&mut t, "ans", TypeId::I32, lz2),
        (
            StmtView::While {
                cond: while_cond,
                body_start: wbs,
                body_len: wbl,
            },
            sp(),
        ),
        (StmtView::Return(encoded_ret), sp()),
    ];
    push_fn(&mut t, "main", vec![], TypeId::I32, None, None, main_stmts);

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&mir, &[]).expect("execute");
        assert_eq!(ret, 4142, "failed at {:?}", opt);
        assert_eq!(audit.live_bytes, 0);
        if opt == OptLevel::O2 {
            for mf in &mir.functions {
                let _ = LinearScanRegAlloc::allocate(&mf.insts, IsaKind::X86_64);
                let _ = LinearScanRegAlloc::allocate(&mf.insts, IsaKind::AArch64);
            }
        }
    }
}

#[test]
fn test_b4_nested_async_sm_and_state_aware_drop_o0_o2() {
    let mut t = AstTable::default();
    let (_, cx_ty) = push_struct(&mut t, "Context", &[("tag", TypeId::I32, 0)], 4);
    let poll_i32_ty = push_poll_enum(&mut t, "Poll_i32", TypeId::I32);
    let (_, fut_ty) = register_countdown_future(&mut t, poll_i32_ty, cx_ty);

    let sm0_name = t.symbols.intern("__AsyncState_0");
    let poll0_name = t.symbols.intern("__async_poll_0");
    let (sm0_sidx, _) = push_struct(
        &mut t,
        "__AsyncState_0",
        &[("__state", TypeId::I32, 0), ("__await_fut_0", fut_ty, 8)],
        16,
    );
    let (m0_idx, sm0_ty) = t.cold.push_async_machine(AsyncMachineMeta {
        machine_idx: 0,
        fn_idx: None,
        state_struct_idx: Some(sm0_sidx),
        state_struct_name: sm0_name,
        poll_fn_name: poll0_name,
        poll_fn_idx: None,
        output_ty: TypeId::I32,
        suspend_count: 1,
        is_move: false,
        is_send: true,
        suspend_vars: vec![],
        span: sp(),
    });
    let ia_l1 = i32_lit(&mut t, 1);
    let ia_l30 = i32_lit(&mut t, 30);
    let ia_fut = struct_init_expr(&mut t, "CountdownFut", &[ia_l1, ia_l30]);
    let inner_await = t.pod.push_expr(
        ExprView::Await {
            future_expr: ia_fut,
            suspend_id: 0,
        },
        sp(),
    );
    let pin_sm0_ty = TypeId::pin_ty(TypeId::ref_of_elem(sm0_ty, BorrowKind::Mutable));
    let mut_cx_ty = TypeId::ref_of_elem(cx_ty, BorrowKind::Mutable);
    let xv = var_expr(&mut t, "x");
    let lit5 = i32_lit(&mut t, 5);
    let ret_x5 = bin_expr(&mut t, BinaryOp::Add, xv, lit5);
    let p0_stmts = vec![
        let_stmt(&mut t, "x", TypeId::I32, inner_await),
        (StmtView::Return(ret_x5), sp()),
    ];
    let p0_fn_idx = push_fn(
        &mut t,
        "__async_poll_0",
        vec![
            ("self", pin_sm0_ty, Some(BorrowKind::Mutable)),
            ("cx", mut_cx_ty, Some(BorrowKind::Mutable)),
        ],
        poll_i32_ty,
        Some(sm0_sidx),
        Some(BorrowKind::Mutable),
        p0_stmts,
    );
    t.cold.pools_mut().async_machines[m0_idx as usize].poll_fn_idx = Some(p0_fn_idx as u32);

    let sm1_name = t.symbols.intern("__AsyncState_1");
    let poll1_name = t.symbols.intern("__async_poll_1");
    let sk_sym = t.symbols.intern("s_keep");
    let (sm1_sidx, _) = push_struct(
        &mut t,
        "__AsyncState_1",
        &[
            ("__state", TypeId::I32, 0),
            ("__await_fut_0", sm0_ty, 8),
            ("__await_fut_1", fut_ty, 24),
            ("__live_slot_0", TypeId::STRING, 32),
        ],
        48,
    );
    let (m1_idx, sm1_ty) = t.cold.push_async_machine(AsyncMachineMeta {
        machine_idx: 1,
        fn_idx: None,
        state_struct_idx: Some(sm1_sidx),
        state_struct_name: sm1_name,
        poll_fn_name: poll1_name,
        poll_fn_idx: None,
        output_ty: TypeId::I32,
        suspend_count: 2,
        is_move: false,
        is_send: true,
        suspend_vars: vec![AsyncSuspendVarSpec {
            name: sk_sym,
            ty: TypeId::STRING,
            def_stage: 0,
            last_use_stage: 1,
            slot_offset: 32,
            field_idx: 3,
            span: sp(),
        }],
        span: sp(),
    });
    let lit_h = str_lit_expr(&mut t, "hello_async");
    let mk_str = call_expr(&mut t, "String::from", &[lit_h]);
    let in_z0 = i32_lit(&mut t, 0);
    let in_z1 = i32_lit(&mut t, 0);
    let in_z2 = i32_lit(&mut t, 0);
    let in_f0 = struct_init_expr(&mut t, "CountdownFut", &[in_z1, in_z2]);
    let in_env = struct_init_expr(&mut t, "__AsyncState_0", &[in_z0, in_f0]);
    let inner_ab = t.pod.push_expr(
        ExprView::AsyncBlock {
            machine_idx: m0_idx,
            env_init: in_env,
            is_move: false,
        },
        sp(),
    );
    let outer_aw0 = t.pod.push_expr(
        ExprView::Await {
            future_expr: inner_ab,
            suspend_id: 0,
        },
        sp(),
    );
    let sk_v = var_expr(&mut t, "s_keep");
    let slen = call_expr(&mut t, "String::len", &[sk_v]);
    let oa1_z = i32_lit(&mut t, 0);
    let oa1_4 = i32_lit(&mut t, 4);
    let oa1_fut = struct_init_expr(&mut t, "CountdownFut", &[oa1_z, oa1_4]);
    let outer_aw1 = t.pod.push_expr(
        ExprView::Await {
            future_expr: oa1_fut,
            suspend_id: 1,
        },
        sp(),
    );
    let vv0 = var_expr(&mut t, "v0");
    let vslen = var_expr(&mut t, "slen");
    let sum_a = bin_expr(&mut t, BinaryOp::Add, vv0, vslen);
    let vv1 = var_expr(&mut t, "v1");
    let total = bin_expr(&mut t, BinaryOp::Add, sum_a, vv1);
    let pin_sm1_ty = TypeId::pin_ty(TypeId::ref_of_elem(sm1_ty, BorrowKind::Mutable));
    let p1_stmts = vec![
        let_stmt(&mut t, "s_keep", TypeId::STRING, mk_str),
        let_stmt(&mut t, "v0", TypeId::I32, outer_aw0),
        let_stmt(&mut t, "slen", TypeId::I32, slen),
        let_stmt(&mut t, "v1", TypeId::I32, outer_aw1),
        (StmtView::Return(total), sp()),
    ];
    let p1_fn_idx = push_fn(
        &mut t,
        "__async_poll_1",
        vec![
            ("self", pin_sm1_ty, Some(BorrowKind::Mutable)),
            ("cx", mut_cx_ty, Some(BorrowKind::Mutable)),
        ],
        poll_i32_ty,
        Some(sm1_sidx),
        Some(BorrowKind::Mutable),
        p1_stmts,
    );
    t.cold.pools_mut().async_machines[m1_idx as usize].poll_fn_idx = Some(p1_fn_idx as u32);

    let make_outer_ab = |t: &mut AstTable| {
        let z0 = i32_lit(t, 0);
        let z1 = i32_lit(t, 0);
        let z2 = i32_lit(t, 0);
        let z3 = i32_lit(t, 0);
        let zf = struct_init_expr(t, "CountdownFut", &[z2, z3]);
        let zsm0 = struct_init_expr(t, "__AsyncState_0", &[z1, zf]);
        let z4 = i32_lit(t, 0);
        let z5 = i32_lit(t, 0);
        let zf1 = struct_init_expr(t, "CountdownFut", &[z4, z5]);
        let zs = call_expr(t, "String::new", &[]);
        let env = struct_init_expr(t, "__AsyncState_1", &[z0, zsm0, zf1, zs]);
        t.pod.push_expr(
            ExprView::AsyncBlock {
                machine_idx: m1_idx,
                env_init: env,
                is_move: false,
            },
            sp(),
        )
    };

    let f_full_ab = make_outer_ab(&mut t);
    let f_drop_ab = make_outer_ab(&mut t);
    let cz = i32_lit(&mut t, 0);
    let cx_init = struct_init_expr(&mut t, "Context", &[cz]);

    let bf_drop = borrow_expr(&mut t, BorrowKind::Mutable, "f_drop");
    let p_drop = call_expr(&mut t, "Pin::new_unchecked", &[bf_drop]);
    let bcx_d = borrow_expr(&mut t, BorrowKind::Mutable, "cx");
    let poll_drop_once = call_expr(&mut t, "__async_poll_1", &[p_drop, bcx_d]);

    let dv = var_expr(&mut t, "done");
    let dz = i32_lit(&mut t, 0);
    let while_cond = bin_expr(&mut t, BinaryOp::Eq, dv, dz);
    let bf_full = borrow_expr(&mut t, BorrowKind::Mutable, "f_full");
    let p_full = call_expr(&mut t, "Pin::new_unchecked", &[bf_full]);
    let bcx_f = borrow_expr(&mut t, BorrowKind::Mutable, "cx");
    let poll_full = call_expr(&mut t, "__async_poll_1", &[p_full, bcx_f]);
    let done_one = i32_lit(&mut t, 1);
    let v_ans = var_expr(&mut t, "v");
    let ready_block_stmts = vec![
        assign_stmt(&mut t, "done", done_one),
        assign_stmt(&mut t, "ans", v_ans),
    ];
    let (rbs, rbl) = t.pod.push_stmts(&ready_block_stmts);
    let rbt = i32_lit(&mut t, 0);
    let ready_block = t.pod.push_expr(
        ExprView::Block {
            stmt_start: rbs,
            stmt_len: rbl as u16,
            tail: rbt,
        },
        sp(),
    );
    let res_v2 = var_expr(&mut t, "res");
    let pz2 = i32_lit(&mut t, 0);
    let match_res = match_poll_arm_expr(&mut t, res_v2, ready_block, pz2);
    let while_body = vec![
        let_stmt(&mut t, "res", poll_i32_ty, poll_full),
        (StmtView::Expr(match_res), sp()),
    ];
    let (wbs, wbl) = t.pod.push_stmts(&while_body);

    let done_z2 = i32_lit(&mut t, 0);
    let ans_z2 = i32_lit(&mut t, 0);
    let ret_ans = var_expr(&mut t, "ans");
    let main_stmts = vec![
        let_stmt(&mut t, "cx", cx_ty, cx_init),
        let_stmt(&mut t, "f_drop", sm1_ty, f_drop_ab),
        (StmtView::Expr(poll_drop_once), sp()),
        let_stmt(&mut t, "f_full", sm1_ty, f_full_ab),
        let_stmt(&mut t, "done", TypeId::I32, done_z2),
        let_stmt(&mut t, "ans", TypeId::I32, ans_z2),
        (
            StmtView::While {
                cond: while_cond,
                body_start: wbs,
                body_len: wbl,
            },
            sp(),
        ),
        (StmtView::Return(ret_ans), sp()),
    ];
    push_fn(&mut t, "main", vec![], TypeId::I32, None, None, main_stmts);

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module(&t, opt);
        let (ret, _, audit) = MirVm::execute_audited(&mir, &[]).expect("execute");
        assert_eq!(ret, 50, "failed at {:?}", opt);
        assert_eq!(audit.live_bytes, 0, "leak at {:?}: {:?}", opt, audit);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}

#[test]
fn test_b4_zero_overhead_when_async_machines_empty() {
    let mut t = AstTable::default();
    let l19 = i32_lit(&mut t, 19);
    let l23 = i32_lit(&mut t, 23);
    let sum = bin_expr(&mut t, BinaryOp::Add, l19, l23);
    push_fn(
        &mut t,
        "main",
        vec![],
        TypeId::I32,
        None,
        None,
        vec![(StmtView::Return(sum), sp())],
    );
    assert!(t.cold.pools().async_machines.is_empty());
    let m = MirLowerer::lower_module(&t, OptLevel::O2);
    let (ret, _, audit) = MirVm::execute_audited(&m, &[]).expect("execute");
    assert_eq!(ret, 42);
    assert_eq!(audit.live_bytes, 0);
}
