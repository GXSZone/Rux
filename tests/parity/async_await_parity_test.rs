//! # Rux Wave B4 End-to-End `async`/`await`, `Pin<P>` & Stackless State-Machine Parity Suite
//!
//! Verifies byte-for-byte stdout, exit-code, and zero-leak equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (emitted to `%TEMP%` and cleaned up)
//! 6. Host `rustc -O` reference binary
//!
//! Also verifies across-`.await` slot aliasing, state-aware `Drop`, `Send` acceptance when
//! raw pointers are dropped before `.await`, zero async bloat on sync sources, and negative
//! diagnostics (`E0728`, `E0597`, `E0277`, `E0382`, `E0499`, `E0502`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirModule, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer, SemaReport};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_b4_parity_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn compile_checked(name: &str, src: &str) -> (AstTable, MirModule, MirModule) {
    let mut table =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        sema.is_ok(),
        "{name}: expected clean sema, got diagnostics: {:?}",
        sema.diagnostics
    );
    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);
    (table, mir_o0, mir_o2)
}

fn analyze_source(name: &str, src: &str) -> SemaReport {
    let mut table =
        PodParser::parse_module(src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    SemaAnalyzer::analyze(&table)
}

fn assert_diag(name: &str, src: &str, expected_code: &str) {
    let rep = analyze_source(name, src);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == expected_code),
        "{name}: expected diagnostic {expected_code}, got {:?}",
        rep.diagnostics
    );
}

fn adapt_for_rustc(src: &str) -> String {
    let mut out = String::from(
        "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_imports, unused_unsafe)]\n\
         use std::future::Future;\n\
         use std::pin::Pin;\n\
         use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};\n\
         fn __rux_noop_clone(d: *const ()) -> RawWaker { RawWaker::new(d, &__RU_NOOP_VT) }\n\
         fn __rux_noop_fn(_: *const ()) {}\n\
         static __RU_NOOP_VT: RawWakerVTable = RawWakerVTable::new(__rux_noop_clone, __rux_noop_fn, __rux_noop_fn, __rux_noop_fn);\n\
         fn noop_waker() -> Waker { unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &__RU_NOOP_VT)) } }\n\
         fn __rux_raw_waker_new(data: *const (), vtable: *const RawWakerVTable) -> RawWaker {\n\
             RawWaker::new(data, unsafe { &*vtable })\n\
         }\n\
         fn block_on<F: Future>(mut fut: F) -> F::Output {\n\
             let waker = noop_waker();\n\
             let mut cx = Context::from_waker(&waker);\n\
             loop {\n\
                 let pinned = unsafe { Pin::new_unchecked(&mut fut) };\n\
                 match F::poll(pinned, &mut cx) {\n\
                     Poll::Ready(v) => return v,\n\
                     Poll::Pending => {}\n\
                 }\n\
             }\n\
         }\n",
    );
    let patched_src = src.replace("RawWaker::new(", "__rux_raw_waker_new(");
    out.push_str(&patched_src);
    if out.contains("fn main() -> i32") {
        out = out.replacen("fn main() -> i32", "fn __rux_entry() -> i32", 1);
        out.push_str("\nfn main() { std::process::exit(__rux_entry()); }\n");
    }
    out
}

fn verify_six_way_parity(name: &str, src: &str, expected_exit: i32) -> (AstTable, MirModule) {
    let (table, mir_o0, mir_o2) = compile_checked(name, src);

    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) failed: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(
        ret_o0, expected_exit,
        "{name}: MirVm(O0) exit mismatch (stdout={out_o0:?})"
    );

    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) failed: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(
        ret_o2, ret_o0,
        "{name}: MirVm(O2) exit mismatch\nO0 stdout:\n{out_o0}\nO2 stdout:\n{out_o2}"
    );
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64VerifierVm leaked heap"
    );
    assert_eq!(
        arm_rep.exit_code, ret_o0,
        "{name}: Arm64VerifierVm exit mismatch"
    );
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{out_o0}\nArm64:\n{}",
        arm_rep.stdout
    );

    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_o0, "{name}: HostJit exit mismatch");
    assert_eq!(
        jit_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: HostJit stdout mismatch\nMirVm:\n{out_o0}\nHostJit:\n{}",
        jit_rep.stdout
    );

    let guard = TempDirGuard::new(name);
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin = emit_binary(&pe_img, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));
        let pe_out = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: execute Win64 PE failed: {e}"));
        assert_eq!(
            pe_out.status.code(),
            Some(ret_o0),
            "{name}: Win64 PE exit mismatch (stderr={})",
            String::from_utf8_lossy(&pe_out.stderr)
        );
        assert_eq!(
            pe_out.stdout.as_slice(),
            out_o0.as_bytes(),
            "{name}: Win64 PE stdout mismatch\nMirVm:\n{out_o0}\nPE:\n{}",
            String::from_utf8_lossy(&pe_out.stdout)
        );
    }

    let rs_path = guard.path.join("ref.rs");
    let rc_exe = guard
        .path
        .join(if cfg!(windows) { "ref.exe" } else { "ref" });
    fs::write(&rs_path, adapt_for_rustc(src)).expect("write ref.rs");
    let compile = Command::new("rustc")
        .args([
            "--edition=2021",
            "-O",
            rs_path.to_str().unwrap(),
            "-o",
            rc_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("{name}: rustc compile failed: {e}"));
    assert!(
        compile.status.success(),
        "{name}: rustc -O failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let rc_out = Command::new(&rc_exe)
        .output()
        .unwrap_or_else(|e| panic!("{name}: run rustc binary failed: {e}"));
    assert_eq!(
        rc_out.status.code(),
        Some(ret_o0),
        "{name}: rustc -O exit mismatch (rustc={:?}, rux={})",
        rc_out.status.code(),
        ret_o0
    );
    assert_eq!(
        rc_out.stdout.as_slice(),
        out_o0.as_bytes(),
        "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
        String::from_utf8_lossy(&rc_out.stdout)
    );

    (table, mir_o2)
}

#[test]
fn test_b4_parity_1_nested_async_move_custom_future_and_waker_counter() {
    let src = r#"
struct Countdown {
    rem: i32,
    acc: i32,
}

impl Future for Countdown {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<i32> {
        let this = unsafe { self.get_unchecked_mut() };
        if this.rem == 0 {
            Poll::Ready(this.acc)
        } else {
            this.acc += this.rem * 10;
            this.rem -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

fn cnt_clone(data: *const ()) -> RawWaker {
    RawWaker::new(data, core::ptr::null::<RawWakerVTable>())
}
fn cnt_wake(data: *const ()) {
    let p = data as *mut i32;
    unsafe { *p += 1; }
}
fn cnt_wake_by_ref(data: *const ()) {
    let p = data as *mut i32;
    unsafe { *p += 1; }
}
fn cnt_drop(_data: *const ()) {}

fn drive_counted<F: Future>(mut fut: F, wake_hits: &mut i32) -> F::Output {
    let vt = RawWakerVTable::new(cnt_clone, cnt_wake, cnt_wake_by_ref, cnt_drop);
    let raw = RawWaker::new((&raw mut *wake_hits) as *const (), &raw const vt);
    let waker = unsafe { Waker::from_raw(raw) };
    let mut cx = Context::from_waker(&waker);
    loop {
        let pinned = unsafe { Pin::new_unchecked(&mut fut) };
        match F::poll(pinned, &mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => {}
        }
    }
}

async fn leaf(n: i32) -> i32 {
    let c = Countdown { rem: n, acc: 5 };
    c.await
}

async fn outer(seed: i32) -> i32 {
    let a = leaf(2).await;
    let moved_base = seed + 3;
    let blk = async move {
        let b = leaf(3).await;
        moved_base + b
    };
    let c = blk.await;
    a + c
}

fn main() -> i32 {
    let mut wakes = 0;
    let counted_res = drive_counted(outer(10), &mut wakes);
    let block_on_res = block_on(outer(20));
    println!("counted={} wakes={} block_on={}", counted_res, wakes, block_on_res);
    counted_res + wakes + block_on_res
}
"#;
    verify_six_way_parity("b4_p1_nested_waker", src, (35 + 65 + 13) + 5 + (35 + 65 + 23));
}

#[test]
fn test_b4_parity_2_slot_aliasing_and_compact_state_size() {
    let src = r#"
struct Tick {
    rem: i32,
    val: i32,
}

impl Future for Tick {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<i32> {
        let this = unsafe { self.get_unchecked_mut() };
        if this.rem == 0 {
            Poll::Ready(this.val)
        } else {
            this.rem -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

async fn step(v: i32) -> i32 {
    Tick { rem: 1, val: v }.await
}

async fn aliased_pipeline() -> i32 {
    let stage0_scratch = [100i64, 200i64, 300i64, 400i64];
    let init_sum = (stage0_scratch[0] + stage0_scratch[3]) as i32;

    let buf_a = [1i64, 2i64, 3i64, 4i64];
    let t0 = step(init_sum).await;
    let sum_a = (buf_a[0] + buf_a[1] + buf_a[2] + buf_a[3]) as i32;

    let _t1 = step(t0 + sum_a).await;
    let buf_b = [5i64, 6i64, 7i64, 8i64];
    let t2 = step(9).await;
    let sum_b = (buf_b[0] + buf_b[1] + buf_b[2] + buf_b[3]) as i32;
    t0 + sum_a + t2 + sum_b
}

fn main() -> i32 {
    let r = block_on(aliased_pipeline());
    println!("aliased={}", r);
    r
}
"#;
    let (table, _) = verify_six_way_parity("b4_p2_slot_aliasing", src, 500 + 10 + 9 + 26);
    let m_alias = table
        .cold
        .pools()
        .async_machines
        .iter()
        .find(|m| m.suspend_count == 3)
        .expect("aliased_pipeline machine");
    let sv_a = m_alias
        .suspend_vars
        .iter()
        .find(|sv| table.symbols.resolve(sv.name) == "buf_a")
        .expect("buf_a saved");
    let sv_b = m_alias
        .suspend_vars
        .iter()
        .find(|sv| table.symbols.resolve(sv.name) == "buf_b")
        .expect("buf_b saved");
    assert_eq!(sv_a.field_idx, sv_b.field_idx, "buf_a and buf_b must share slot");
    assert_eq!(sv_a.slot_offset, sv_b.slot_offset);
    assert!(
        m_alias
            .suspend_vars
            .iter()
            .all(|sv| table.symbols.resolve(sv.name) != "stage0_scratch"),
        "stage0_scratch must not be stored in state machine"
    );
    let sm_size = table.structs[m_alias.state_struct_idx.unwrap()].size_bytes;
    assert!(
        sm_size <= 96,
        "aliased state machine must remain compact (<= 96 B, vs unaliased 156 B), got {sm_size}"
    );
}

#[test]
fn test_b4_parity_3_state_aware_drop_and_send_bound_ok() {
    let src = r#"
struct DropTracker {
    id: i32,
    drops: *mut i32,
}

impl Drop for DropTracker {
    fn drop(&mut self) {
        if self.drops != core::ptr::null_mut::<i32>() {
            unsafe { *self.drops += self.id; }
        }
    }
}

struct Delay {
    rem: i32,
    out: i32,
}

impl Future for Delay {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<i32> {
        let this = unsafe { self.get_unchecked_mut() };
        if this.rem == 0 {
            Poll::Ready(this.out)
        } else {
            this.rem -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

async fn drop_across_awaits(drops_ptr: *mut i32) -> i32 {
    let g1 = DropTracker { id: 10, drops: drops_ptr };
    let a = Delay { rem: 2, out: 4 }.await;
    let g2 = DropTracker { id: 20, drops: drops_ptr };
    let b = Delay { rem: 1, out: 5 }.await;
    let s = String::from("ok");
    let sl = s.len() as i32;
    a + b + g1.id + g2.id + sl
}

async fn send_ok_scoped_ptr(v: i32) -> i32 {
    let mut tmp = v + 1;
    let base = {
        let p: *const i32 = &raw const tmp;
        unsafe { *p }
    };
    let d = Delay { rem: 1, out: base + 2 }.await;
    d
}

fn require_send<T: Send>(_v: T) {}

fn main() -> i32 {
    let mut drop_sum = 0;
    let dp = &raw mut drop_sum;
    let res1 = block_on(drop_across_awaits(dp));
    let fut_send = send_ok_scoped_ptr(7);
    require_send(fut_send);
    let res2 = block_on(send_ok_scoped_ptr(7));
    println!("res1={} drops={} res2={}", res1, drop_sum, res2);
    res1 + drop_sum + res2
}
"#;
    verify_six_way_parity("b4_p3_drop_and_send_ok", src, (4 + 5 + 10 + 20 + 2) + 30 + 10);
}

#[test]
fn test_b4_diagnostics_e0728_e0597_e0277_and_capture_loans() {
    let src_e0728 = r#"
async fn val() -> i32 { 1 }
fn bad() -> i32 { val().await }
fn main() -> i32 { bad() }
"#;
    assert_diag("e0728_await_outside_async", src_e0728, "E0728");

    let src_e0597 = r#"
async fn pause() -> i32 { 1 }
async fn self_borrow() -> i32 {
    let x = 10;
    let r = &x;
    let _ = pause().await;
    *r
}
fn main() -> i32 { 0 }
"#;
    assert_diag("e0597_across_await_borrow", src_e0597, "E0597");

    let src_e0277 = r#"
async fn pause() -> i32 { 1 }
async fn bad_not_send(x: i32) -> i32 {
    let p: *const u8 = (&raw const x) as *const u8;
    let _ = pause().await;
    if p != core::ptr::null::<u8>() { 1 } else { 0 }
}
fn assert_send<T: Send>(_v: T) {}
fn main() -> i32 {
    let f = bad_not_send(5);
    assert_send(f);
    0
}
"#;
    assert_diag("e0277_non_send_raw_ptr_across_await", src_e0277, "E0277");

    let src_e0382 = r#"
async fn pause() -> i32 { 1 }
fn bad_move() -> i32 {
    let s = String::from("hi");
    let f = async move {
        let _ = pause().await;
        s.len() as i32
    };
    let _ = f;
    s.len() as i32
}
fn main() -> i32 { bad_move() }
"#;
    assert_diag("e0382_use_after_async_move", src_e0382, "E0382");

    let src_e0499 = r#"
async fn pause() -> i32 { 1 }
fn bad_double_mut() -> i32 {
    let mut x = 1;
    let f = async {
        let _ = pause().await;
        x = x + 1;
        x
    };
    let r = &mut x;
    *r = 2;
    let _ = f;
    0
}
fn main() -> i32 { bad_double_mut() }
"#;
    assert_diag("e0499_double_mut_async_capture", src_e0499, "E0499");

    let src_e0502 = r#"
async fn pause() -> i32 { 1 }
fn bad_mut_then_shared() -> i32 {
    let mut x = 1;
    let f = async {
        let _ = pause().await;
        x = x + 1;
        x
    };
    let r = &x;
    let v = *r;
    let _ = f;
    v
}
fn main() -> i32 { bad_mut_then_shared() }
"#;
    assert_diag("e0502_mut_capture_shared_conflict", src_e0502, "E0502");
}

#[test]
fn test_b4_parity_4_mut_params_midflight_drop_and_early_return() {
    let src = r#"
struct DropTracker {
    id: i32,
    drops: *mut i32,
}

impl Drop for DropTracker {
    fn drop(&mut self) {
        if self.drops != core::ptr::null_mut::<i32>() {
            unsafe { *self.drops += self.id; }
        }
    }
}

struct DropDelay {
    rem: i32,
    out: i32,
    id: i32,
    drops: *mut i32,
}

impl Future for DropDelay {
    type Output = i32;
    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<i32> {
        let this = unsafe { self.get_unchecked_mut() };
        if this.rem == 0 {
            Poll::Ready(this.out)
        } else {
            this.rem -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

impl Drop for DropDelay {
    fn drop(&mut self) {
        if self.drops != core::ptr::null_mut::<i32>() {
            unsafe { *self.drops += self.id; }
        }
    }
}

async fn midflight_target(mut p_dt: DropTracker, mut acc: i32, drops_ptr: *mut i32) -> i32 {
    let local_before = DropTracker { id: 1, drops: drops_ptr };
    acc += 10;
    let r1 = DropDelay { rem: 2, out: 3, id: 10, drops: drops_ptr }.await;
    let local_after = DropTracker { id: 1000, drops: drops_ptr };
    acc + r1 + p_dt.id + local_before.id + local_after.id
}

async fn mutate_and_early(mut val: i32, out_ref: &mut i32, dt: DropTracker, stop: bool) -> i32 {
    *out_ref += 5;
    val += 7;
    if stop {
        return val + dt.id;
    }
    let d = DropDelay { rem: 1, out: 2, id: 0, drops: core::ptr::null_mut::<i32>() }.await;
    *out_ref += 10;
    val += 2;
    val + d + dt.id
}

fn vt_clone(d: *const ()) -> RawWaker { RawWaker::new(d, core::ptr::null::<RawWakerVTable>()) }
fn vt_noop(_: *const ()) {}

fn main() -> i32 {
    let mut drop_sum = 0;
    let dp = &raw mut drop_sum;

    {
        let _unpolled = midflight_target(DropTracker { id: 100, drops: dp }, 5, dp);
    }
    let after_unpolled = drop_sum;

    let vt = RawWakerVTable::new(vt_clone, vt_noop, vt_noop, vt_noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null::<()>(), &raw const vt)) };
    let mut cx = Context::from_waker(&waker);
    {
        let mut fut = midflight_target(DropTracker { id: 100, drops: dp }, 5, dp);
        let pinned = unsafe { Pin::new_unchecked(&mut fut) };
        let _ = pinned.poll(&mut cx);
    }
    let after_midflight = drop_sum;

    let mut ref_acc = 1;
    let r_early = block_on(mutate_and_early(10, &mut ref_acc, DropTracker { id: 4, drops: dp }, true));
    let r_full = block_on(mutate_and_early(10, &mut ref_acc, DropTracker { id: 8, drops: dp }, false));

    let r_mv = {
        let cap_dt = DropTracker { id: 50, drops: dp };
        let f_mv = async move {
            let d = DropDelay { rem: 1, out: 6, id: 0, drops: core::ptr::null_mut::<i32>() }.await;
            let moved = cap_dt;
            d + moved.id
        };
        block_on(f_mv)
    };

    let done_all = block_on(midflight_target(DropTracker { id: 100, drops: dp }, 5, dp));
    println!(
        "u={} m={} re={} rf={} ra={} mv={} full={} tot={}",
        after_unpolled, after_midflight, r_early, r_full, ref_acc, r_mv, done_all, drop_sum
    );
    (after_unpolled == 100) as i32
        + (after_midflight == 100 + 111) as i32
        + r_early
        + r_full
        + ref_acc
        + r_mv
        + done_all
        + drop_sum
}
"#;
    let expected = 1 + 1 + 21 + 29 + 21 + 56 + (15 + 3 + 100 + 1 + 1000) + (100 + 111 + 4 + 8 + 50 + 1111);
    let (table, _) = verify_six_way_parity("b4_p4_mut_midflight_early", src, expected);
    assert!(
        !table.cold.pools().async_machines.is_empty(),
        "async program must record async machines"
    );

    let non_async_src = r#"
fn add(a: i32, b: i32) -> i32 { a + b }
fn main() -> i32 { add(20, 22) }
"#;
    let (plain_table, _) = verify_six_way_parity("b4_p4_non_async_zero_emission", non_async_src, 42);
    assert_eq!(
        plain_table.cold.pools().async_machines.len(),
        0,
        "non-async program must emit 0 async machines"
    );
    assert!(
        !plain_table
            .structs
            .iter()
            .any(|s| plain_table.symbols.resolve(s.name).starts_with("__AsyncState_")
                || plain_table.symbols.resolve(s.name) == "RawWaker"
                || plain_table.symbols.resolve(s.name) == "Context"),
        "non-async program must not lazily inject async primitives or state structs"
    );
}
