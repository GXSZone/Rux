//! Wave B4 parser and frontend lowering tests: zero-bloat async primitives,
//! `async fn` / `async {}` / `async move {}` / `.await` stackless state machines,
//! across-`.await` liveness exclusion, greedy interval slot aliasing, and `Send` lattice.

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, TypeId};
use crate::syntax::PodParser;

fn collect_fn_exprs(table: &crate::core::pod_ast::AstTable, fn_name: &str) -> Vec<ExprView> {
    fn walk_stmt(table: &crate::core::pod_ast::AstTable, sid: StmtId, out: &mut Vec<ExprView>) {
        let Some((stmt, _)) = table.pod.stmt_node(sid) else {
            return;
        };
        match stmt {
            StmtView::Let { init, .. }
            | StmtView::Assign { value: init, .. }
            | StmtView::FieldAssign { value: init, .. }
            | StmtView::Print { value: init, .. }
            | StmtView::Return(init)
            | StmtView::Expr(init) => walk_expr(table, init, out),
            StmtView::IndexAssign { index, value, .. } => {
                walk_expr(table, index, out);
                walk_expr(table, value, out);
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign {
                ptr_expr: target_expr,
                value,
            } => {
                walk_expr(table, target_expr, out);
                walk_expr(table, value, out);
            }
            StmtView::DerefAssign { value, .. } => walk_expr(table, value, out),
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                walk_expr(table, cond, out);
                for i in 0..body_len as u32 {
                    walk_stmt(table, StmtId(body_start + i), out);
                }
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                walk_expr(table, cond, out);
                for i in 0..(then_len + else_len) as u32 {
                    walk_stmt(table, StmtId(then_start + i), out);
                }
            }
            StmtView::Break | StmtView::Continue | StmtView::Move { .. } | StmtView::LetElse(_) => {}
        }
    }

    fn walk_expr(table: &crate::core::pod_ast::AstTable, eid: ExprId, out: &mut Vec<ExprView>) {
        if eid == ExprId::NONE {
            return;
        }
        let Some((view, _)) = table.pod.expr_node(eid) else {
            return;
        };
        out.push(view);
        match view {
            ExprView::Deref(inner)
            | ExprView::FieldAccess { base: inner, .. }
            | ExprView::SliceLen(inner)
            | ExprView::Try(inner)
            | ExprView::UnaryNeg(inner)
            | ExprView::UnsafeBlock(inner)
            | ExprView::RawAddrOf { target: inner, .. }
            | ExprView::UnionInit { value: inner, .. }
            | ExprView::Cast { expr: inner, .. }
            | ExprView::Transmute { expr: inner, .. }
            | ExprView::Closure {
                env_init: inner, ..
            }
            | ExprView::AsyncBlock {
                env_init: inner, ..
            }
            | ExprView::Await {
                future_expr: inner, ..
            }
            | ExprView::DynCoerce { expr: inner, .. } => walk_expr(table, inner, out),
            ExprView::Binary { lhs, rhs, .. }
            | ExprView::SliceIndex {
                base: lhs,
                index: rhs,
            } => {
                walk_expr(table, lhs, out);
                walk_expr(table, rhs, out);
            }
            ExprView::ArrayIndex { index, .. } => walk_expr(table, index, out),
            ExprView::SubSlice { base, start, end } => {
                walk_expr(table, base, out);
                walk_expr(table, start, out);
                walk_expr(table, end, out);
            }
            ExprView::Call {
                list_start,
                arg_count,
                ..
            } => {
                for &arg in table.pod.expr_list(list_start, arg_count) {
                    walk_expr(table, arg, out);
                }
            }
            ExprView::FnPtrCall {
                fn_expr,
                list_start,
                arg_count,
            } => {
                walk_expr(table, fn_expr, out);
                for &arg in table.pod.expr_list(list_start, arg_count) {
                    walk_expr(table, arg, out);
                }
            }
            ExprView::DynCall {
                receiver,
                list_start,
                arg_count,
                ..
            } => {
                walk_expr(table, receiver, out);
                for &arg in table.pod.expr_list(list_start, arg_count) {
                    walk_expr(table, arg, out);
                }
            }
            ExprView::StructInit {
                list_start,
                list_len,
                ..
            }
            | ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::TupleLit {
                list_start,
                list_len,
            } => {
                for &item in table.pod.expr_list(list_start, list_len) {
                    walk_expr(table, item, out);
                }
            }
            ExprView::EnumInit {
                list_start,
                payload_len,
                ..
            } => {
                for &item in table.pod.expr_list(list_start, payload_len as u16) {
                    walk_expr(table, item, out);
                }
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                for i in 0..stmt_len as u32 {
                    walk_stmt(table, StmtId(stmt_start + i), out);
                }
                walk_expr(table, tail, out);
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                walk_expr(table, cond, out);
                walk_expr(table, then_expr, out);
                if has_else {
                    walk_expr(table, else_expr, out);
                }
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => {
                walk_expr(table, scrutinee, out);
                for arm in table.pod.match_arms(arm_start, arm_count) {
                    walk_expr(table, arm.body, out);
                }
            }
            _ => {}
        }
    }

    let Some(fdef) = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == fn_name)
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for i in 0..fdef.stmt_len as u32 {
        walk_stmt(table, StmtId(fdef.stmt_start + i), &mut out);
    }
    out
}

#[test]
fn test_b4_zero_bloat_when_async_unused() {
    let src = r#"
struct Counter {
    val: i32,
}

fn sum_even(xs: Vec<i32>) -> i32 {
    xs.iter().copied().filter(|x| x % 2 == 0).map(|x| x + 1).sum()
}

fn main() -> i32 {
    let c = Counter { val: 42 };
    let v = vec![1, 2, 3, 4];
    c.val + sum_even(v)
}
"#;
    let table = PodParser::parse_module(src).expect("sync program should parse cleanly");
    assert!(table.cold.pools().async_machines.is_empty());
    assert_eq!(table.structs.len(), 1);
    assert!(table.enums.is_empty());
    assert!(table.traits.is_empty());
    assert_eq!(table.functions.len(), 2);
    for f in &table.functions {
        let nm = table.symbols.resolve(f.name);
        assert!(!table.signature(nm, Some(f)).is_async());
    }
    let sum_exprs = collect_fn_exprs(&table, "sum_even");
    assert!(
        !sum_exprs
            .iter()
            .any(|e| matches!(e, ExprView::Closure { .. } | ExprView::AsyncBlock { .. })),
        "fused iter chain must remain zero-allocation without closures or async blocks"
    );
}

#[test]
fn test_b4_lazy_async_primitives_and_raw_waker_callbacks() {
    let src = r#"
struct Countdown {
    rem: i32,
}

impl Future for Countdown {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<i32> {
        let this = unsafe { self.get_unchecked_mut() };
        if this.rem == 0 {
            Poll::Ready(77)
        } else {
            this.rem = this.rem - 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

fn my_clone(data: *const ()) -> RawWaker {
    RawWaker::new(data, core::ptr::null::<RawWakerVTable>())
}
fn my_wake(_data: *const ()) {}
fn my_wake_by_ref(_data: *const ()) {}
fn my_drop(_data: *const ()) {}

fn drive_custom(mut fut: Countdown) -> i32 {
    let vt = RawWakerVTable::new(my_clone, my_wake, my_wake_by_ref, my_drop);
    let raw = RawWaker::new(core::ptr::null::<()>(), &raw const vt);
    let waker = unsafe { Waker::from_raw(raw) };
    let mut cx = Context::from_waker(&waker);
    let pinned = unsafe { Pin::new_unchecked(&mut fut) };
    match Countdown::poll(pinned, &mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => 0,
    }
}

fn main() -> i32 {
    let c = Countdown { rem: 2 };
    let a = block_on(c);
    let b = drive_custom(Countdown { rem: 0 });
    let nw = noop_waker();
    nw.wake();
    a + b
}
"#;
    let table = PodParser::parse_module(src).expect("manual Future + RawWaker + block_on should parse");
    assert!(table
        .traits
        .iter()
        .any(|t| table.symbols.resolve(t.name) == "Future"));
    let poll_enum = table
        .enums
        .iter()
        .find(|e| table.symbols.resolve(e.name) == "Poll")
        .expect("Poll enum should be synthesized");
    assert_eq!(table.symbols.resolve(poll_enum.variants[0].name), "Ready");
    assert_eq!(poll_enum.variants[0].discriminant, 0);
    assert_eq!(table.symbols.resolve(poll_enum.variants[1].name), "Pending");
    assert_eq!(poll_enum.variants[1].discriminant, 1);

    for sname in ["RawWakerVTable", "RawWaker", "Waker", "Context"] {
        assert!(
            table
                .structs
                .iter()
                .any(|s| table.symbols.resolve(s.name) == sname),
            "expected synthesized primitive struct `{}`",
            sname
        );
    }

    let new_unck = table
        .functions
        .iter()
        .enumerate()
        .find(|(_, f)| table.symbols.resolve(f.name).starts_with("__pin_new_unchecked_"))
        .expect("Pin::new_unchecked helper should be synthesized");
    assert!(table.cold.fn_attrs(new_unck.0).is_unsafe);
    assert!(new_unck.1.return_ty.is_pin());

    let get_unck = table
        .functions
        .iter()
        .enumerate()
        .find(|(_, f)| table.symbols.resolve(f.name).starts_with("__pin_get_unchecked_mut_"))
        .expect("Pin::get_unchecked_mut helper should be synthesized");
    assert!(table.cold.fn_attrs(get_unck.0).is_unsafe);

    assert!(
        table
            .functions
            .iter()
            .any(|f| table.symbols.resolve(f.name).starts_with("block_on__mono__Countdown")),
        "block_on should be monomorphized for Countdown"
    );
}

#[test]
fn test_b4_async_fn_state_machine_and_wrapper_contract() {
    let src = r#"
async fn leaf(x: i32) -> i64 {
    (x + 1) as i64
}

async fn outer(a: i32, b: u64) -> i64 {
    let r1 = leaf(a).await;
    let r2 = leaf(a + 2).await;
    r1 + r2 + (b as i64)
}

fn main() -> i64 {
    block_on(outer(10, 5u64))
}
"#;
    let table = PodParser::parse_module(src).expect("async fn chain should parse");
    assert_eq!(table.cold.pools().async_machines.len(), 2);

    let leaf_fn_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "leaf")
        .unwrap();
    let outer_fn_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "outer")
        .unwrap();
    assert!(table
        .signature("leaf", Some(&table.functions[leaf_fn_idx]))
        .is_async());
    assert!(table
        .signature("outer", Some(&table.functions[outer_fn_idx]))
        .is_async());
    assert!(table.functions[outer_fn_idx].return_ty.is_future_sm());

    let outer_m = &table.cold.pools().async_machines[1];
    assert_eq!(outer_m.fn_idx, Some(outer_fn_idx as u32));
    assert_eq!(outer_m.output_ty, TypeId::I64);
    assert_eq!(outer_m.suspend_count, 2);
    assert!(outer_m.is_send);
    assert_eq!(
        table.symbols.resolve(outer_m.state_struct_name),
        "__AsyncState_1"
    );
    assert_eq!(
        table.symbols.resolve(outer_m.poll_fn_name),
        "__AsyncState_1::poll"
    );

    let sm_struct = &table.structs[outer_m.state_struct_idx.unwrap()];
    assert_eq!(table.symbols.resolve(sm_struct.fields[0].name), "__state");
    assert_eq!(sm_struct.fields[0].offset_bytes, 0);
    assert_eq!(sm_struct.fields[0].ty, TypeId::I32);
    assert_eq!(table.symbols.resolve(sm_struct.fields[1].name), "a");
    assert_eq!(table.symbols.resolve(sm_struct.fields[2].name), "b");
    assert_eq!(table.symbols.resolve(sm_struct.fields[3].name), "__await_fut_0");
    assert_eq!(
        sm_struct.fields[3].ty,
        TypeId::future_sm(0),
        "sub-future field must record child FutureStateMachine type"
    );
    assert_eq!(table.symbols.resolve(sm_struct.fields[4].name), "__await_fut_1");
    assert_eq!(sm_struct.fields[4].ty, TypeId::future_sm(0));

    let outer_exprs = collect_fn_exprs(&table, "outer");
    assert!(outer_exprs.iter().any(|e| matches!(
        e,
        ExprView::AsyncBlock {
            machine_idx: 1,
            is_move: false,
            ..
        }
    )));

    let poll_exprs = collect_fn_exprs(&table, "__AsyncState_1::poll");
    let await_ids: Vec<u16> = poll_exprs
        .iter()
        .filter_map(|e| match *e {
            ExprView::Await { suspend_id, .. } => Some(suspend_id),
            _ => None,
        })
        .collect();
    assert_eq!(await_ids, vec![0, 1]);

    let poll_fn = &table.functions[outer_m.poll_fn_idx.unwrap() as usize];
    assert_eq!(poll_fn.params.len(), 2);
    assert!(poll_fn.params[0].1.is_pin());
    assert_eq!(poll_fn.receiver_struct, outer_m.state_struct_idx);
}

#[test]
fn test_b4_async_blocks_move_captures_and_nested_awaits() {
    let src = r#"
async fn step(v: i32) -> i32 {
    v * 2
}

fn test_blocks() -> i32 {
    let read_only = 10;
    let mut counter = 1;
    let owned_vec = vec![7, 8];

    let f_borrow = async {
        let a = step(read_only).await;
        counter = counter + a;
        let inner = async {
            step(3).await
        };
        inner.await + counter
    };

    let f_move = async move {
        let x = step(owned_vec[0]).await;
        x + 1
    };

    block_on(f_borrow) + block_on(f_move)
}
"#;
    let table = PodParser::parse_module(src).expect("async and async move blocks should parse");
    // 0: step, 1: inner async {}, 2: f_borrow async {}, 3: f_move async move {}
    assert_eq!(table.cold.pools().async_machines.len(), 4);

    let m_inner = &table.cold.pools().async_machines[1];
    assert_eq!(m_inner.suspend_count, 1);
    assert!(!m_inner.is_move);

    let m_borrow = &table.cold.pools().async_machines[2];
    assert_eq!(m_borrow.suspend_count, 2);
    assert!(!m_borrow.is_move);
    let borrow_sidx = m_borrow.state_struct_idx.unwrap();
    let borrow_sd = &table.structs[borrow_sidx];
    let ro_fi = borrow_sd
        .fields
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "read_only")
        .expect("read_only should be captured");
    let cnt_fi = borrow_sd
        .fields
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "counter")
        .expect("counter should be captured");
    assert_eq!(table.struct_field_borrow(borrow_sidx, ro_fi), Some(BorrowKind::Shared));
    assert_eq!(table.struct_field_borrow(borrow_sidx, cnt_fi), Some(BorrowKind::Mutable));

    let m_move = &table.cold.pools().async_machines[3];
    assert!(m_move.is_move);
    let move_sidx = m_move.state_struct_idx.unwrap();
    let move_sd = &table.structs[move_sidx];
    let vec_fi = move_sd
        .fields
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "owned_vec")
        .expect("owned_vec should be moved into async move state");
    assert_eq!(table.struct_field_borrow(move_sidx, vec_fi), None);

    let fn_exprs = collect_fn_exprs(&table, "test_blocks");
    assert!(fn_exprs
        .iter()
        .any(|e| matches!(e, ExprView::AsyncBlock { is_move: false, .. })));
    assert!(fn_exprs
        .iter()
        .any(|e| matches!(e, ExprView::AsyncBlock { is_move: true, .. })));
}

#[test]
fn test_b4_across_await_liveness_slot_aliasing_and_send_lattice() {
    let src = r#"
async fn tick(v: i32) -> i32 {
    v
}

async fn aliased_worker() -> u64 {
    let stage0_tmp = [9u64; 8];
    let use_tmp = stage0_tmp[0];
    let buf_a = [1u64, 2u64, 3u64, 4u64];
    let _t0 = tick(use_tmp as i32).await;
    let sum_a = buf_a[0] + buf_a[1];

    let _t1 = tick(1).await;
    let buf_b = [5u64, 6u64, 7u64, 8u64];
    let _t2 = tick(2).await;
    sum_a + buf_b[2] + buf_b[3]
}

async fn send_ok_dropped_ptr(x: i32) -> i32 {
    let p = &raw const x;
    let read_before = unsafe { *p };
    let r = tick(read_before).await;
    r + 1
}

async fn not_send_live_ptr(x: i32) -> i32 {
    let p = &raw const x;
    let r = tick(1).await;
    let read_after = unsafe { *p };
    r + read_after
}
"#;
    let table = PodParser::parse_module(src).expect("liveness and Send tests should parse");
    let m_alias = table
        .cold
        .pools()
        .async_machines
        .iter()
        .find(|m| table.symbols.resolve(m.state_struct_name) == "__AsyncState_1")
        .expect("aliased_worker state machine missing");
    assert_eq!(m_alias.suspend_count, 3);
    assert!(m_alias.is_send);

    // `stage0_tmp` and `use_tmp` are strictly inside stage 0 and must NOT be saved.
    let saved_names: Vec<&str> = m_alias
        .suspend_vars
        .iter()
        .map(|sv| table.symbols.resolve(sv.name))
        .collect();
    assert!(!saved_names.contains(&"stage0_tmp"));
    assert!(!saved_names.contains(&"use_tmp"));
    assert!(saved_names.contains(&"buf_a"));
    assert!(saved_names.contains(&"buf_b"));

    let sv_a = m_alias
        .suspend_vars
        .iter()
        .find(|sv| table.symbols.resolve(sv.name) == "buf_a")
        .unwrap();
    let sv_b = m_alias
        .suspend_vars
        .iter()
        .find(|sv| table.symbols.resolve(sv.name) == "buf_b")
        .unwrap();
    assert_eq!(sv_a.def_stage, 0);
    assert_eq!(sv_a.last_use_stage, 1);
    assert_eq!(sv_b.def_stage, 2);
    assert_eq!(sv_b.last_use_stage, 3);
    assert_eq!(
        sv_a.field_idx, sv_b.field_idx,
        "disjoint [0,1] and [2,3] arrays must share the same aliased slot field"
    );
    assert_eq!(sv_a.slot_offset, sv_b.slot_offset);

    let sm_sd = &table.structs[m_alias.state_struct_idx.unwrap()];
    assert!(
        sm_sd.size_bytes <= 72,
        "aliased 32B arrays (plus 4B state, 3*8B sub-futures, 8B sum_a = 68B) must stay compact without buf_b/stage0_tmp bloat, got {}",
        sm_sd.size_bytes
    );

    let m_send_ok = &table.cold.pools().async_machines[2];
    assert!(
        m_send_ok.is_send,
        "raw pointer dropped before .await must leave state machine Send"
    );
    assert!(
        m_send_ok
            .suspend_vars
            .iter()
            .all(|sv| table.symbols.resolve(sv.name) != "p")
    );

    let m_not_send = &table.cold.pools().async_machines[3];
    assert!(
        !m_not_send.is_send,
        "raw pointer live across .await must mark state machine !Send"
    );
    assert!(
        m_not_send
            .suspend_vars
            .iter()
            .any(|sv| table.symbols.resolve(sv.name) == "p")
    );
}

#[test]
fn test_b4_await_outside_async_still_emits_expr_for_sema_e0728() {
    let src = r#"
async fn make_val() -> i32 {
    5
}

fn bad_sync() -> i32 {
    make_val().await
}
"#;
    let table = PodParser::parse_module(src).expect("parser should still emit Await for sema E0728");
    let exprs = collect_fn_exprs(&table, "bad_sync");
    assert!(
        exprs
            .iter()
            .any(|e| matches!(e, ExprView::Await { suspend_id: 0, .. })),
        "bad_sync should contain ExprView::Await for sema E0728 check"
    );
}

#[test]
fn test_b4_loop_across_await_liveness_and_struct_poll_output() {
    let src = r#"
struct Pair {
    x: i32,
    y: i64,
}

async fn next_step(i: i32) -> i32 {
    i + 1
}

async fn loop_sum(limit: i32) -> Pair {
    let mut acc = 0i64;
    let mut idx = 0;
    while idx < limit {
        let pre_only = idx * 10;
        let v = next_step(pre_only).await;
        acc = acc + (v as i64);
        idx = idx + 1;
    }
    let p = Poll::Ready(Pair { x: idx, y: acc });
    let _ready = p.is_ready();
    Pair { x: idx, y: acc }
}

fn main() -> i64 {
    let out = block_on(loop_sum(3));
    out.y
}
"#;
    let table = PodParser::parse_module(src).expect("loop async + Pair output should parse");
    let m_loop = &table.cold.pools().async_machines[1];
    assert_eq!(m_loop.suspend_count, 1);
    assert!(m_loop.is_send);
    let saved_names: Vec<&str> = m_loop
        .suspend_vars
        .iter()
        .map(|sv| table.symbols.resolve(sv.name))
        .collect();
    assert!(
        saved_names.contains(&"acc"),
        "loop-carried `acc` across .await must be saved: {:?}",
        saved_names
    );
    assert!(
        saved_names.contains(&"idx"),
        "loop-carried `idx` across .await must be saved: {:?}",
        saved_names
    );
    assert!(
        !saved_names.contains(&"pre_only"),
        "single-stage `pre_only` before .await must NOT be saved: {:?}",
        saved_names
    );
    assert!(
        table
            .enums
            .iter()
            .any(|e| table.symbols.resolve(e.name).starts_with("__Poll_Pair")),
        "Poll<Pair> monomorphized enum should be synthesized"
    );
}

