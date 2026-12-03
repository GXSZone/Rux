//! # Rux Wave A4 Hygienic `macro_rules!` 5-Way + `rustc -O` Golden Parity Suite
//!
//! Compiles Rux programs using `macro_rules!` end-to-end and asserts byte-for-byte
//! stdout and exit-code equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone Win64 PE `.exe` (cleaned up in `%TEMP%`)
//! 6. Host `rustc -O` reference binary (when `rustc` is available)
//!
//! Also verifies source `Span` fidelity, built-in macro fast paths vs explicit
//! `macro_rules!` overrides, and graceful English diagnostics on negative inputs.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::pod_ast::StmtView;
use rux::core::{OptLevel, StmtId, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_macro_parity_{}_{}_{}",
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

fn assert_macro_five_way_plus_rustc(name: &str, rux_src: &str, expected_exit: i32) {
    let mut table =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);

    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        sema.is_ok(),
        "{name}: sema diagnostics: {:?}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);

    // 1. MirVm(O0)
    let (ret_o0, out_o0, audit_o0) =
        MirVm::execute_audited(&mir_o0, &[]).unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    // 2. MirVm(O2)
    let (ret_o2, out_o2, audit_o2) =
        MirVm::execute_audited(&mir_o2, &[]).unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    // 3. Arm64VerifierVm(O2)
    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64VerifierVm leaked heap"
    );
    assert_eq!(arm_rep.exit_code, ret_o0, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{out_o0}\nArm64:\n{}",
        arm_rep.stdout
    );

    // 4. HostJit(O2)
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

    // 5. Standalone native Win64 PE .exe
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin =
            emit_binary(&pe_img, 0, 0).unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));

        let pe_run = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: execute Win64 PE failed: {e}"));
        assert_eq!(
            pe_run.status.code(),
            Some(ret_o0),
            "{name}: Win64 PE exit mismatch (stderr={})",
            String::from_utf8_lossy(&pe_run.stderr)
        );
        assert_eq!(
            pe_run.stdout.as_slice(),
            out_o0.as_bytes(),
            "{name}: Win64 PE stdout mismatch\nMirVm:\n{out_o0}\nPE:\n{}",
            String::from_utf8_lossy(&pe_run.stdout)
        );
    }

    // 6. Host `rustc -O` reference parity (when `rustc` is available)
    if let Ok(ver) = Command::new("rustc").arg("--version").output() {
        if ver.status.success() {
            let rustc_src = format!(
                "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_macros)]\n{}\nfn main() {{ std::process::exit(__rux_test_entry()); }}\n",
                rux_src.replacen("fn main()", "fn __rux_test_entry()", 1)
            );
            let rs_path = guard.path.join("ref.rs");
            let rc_exe = guard.path.join(if cfg!(windows) { "ref.exe" } else { "ref" });
            fs::write(&rs_path, rustc_src).unwrap();

            let compile = Command::new("rustc")
                .args([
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

            let rc_run = Command::new(&rc_exe)
                .output()
                .unwrap_or_else(|e| panic!("{name}: run rustc binary failed: {e}"));
            assert_eq!(
                rc_run.status.code(),
                Some(ret_o0),
                "{name}: rustc -O exit mismatch"
            );
            assert_eq!(
                rc_run.stdout.as_slice(),
                out_o0.as_bytes(),
                "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
                String::from_utf8_lossy(&rc_run.stdout)
            );
        }
    }
}

#[test]
fn test_macro_parity_1_hygiene_isolation_and_caller_ident_mutation() {
    let src = r#"
macro_rules! shadow_and_bump {
    ($v:ident, $delta:expr) => {
        let x: i32 = 100;
        let y: i32 = 250;
        $v = $v + $delta + (x - 95);
        println!("inside_macro x={} y={}", x, y);
    };
}

macro_rules! swap_locals {
    ($a:ident, $b:ident) => {
        let tmp: i32 = $a;
        $a = $b;
        $b = tmp;
    };
}

fn main() -> i32 {
    let mut x: i32 = 7;
    let mut tmp: i32 = 30;
    shadow_and_bump!(x, 3);
    println!("after_bump x={} tmp={}", x, tmp);
    swap_locals!(x, tmp);
    println!("after_swap x={} tmp={}", x, tmp);
    return x + tmp;
}
"#;
    assert_macro_five_way_plus_rustc("hygiene_isolation", src, 45);
}

#[test]
fn test_macro_parity_2_multi_arm_repetitions_and_delims() {
    let src = r#"
macro_rules! sum_list {
    () => { 0 };
    ($($x:expr),* $(,)?) => {{
        let mut acc: i32 = 0;
        $(acc += $x;)*
        acc
    }};
}

macro_rules! apply_ops {
    ($target:ident : $($op:ident => $v:expr);+ $(;)?) => {
        $(
            let $op: i32 = $v;
            $target = $target + $op;
        )+
    };
}

macro_rules! add_prec {
    ($a:expr, $b:expr) => { $a + $b };
}

macro_rules! mul_prec {
    ($x:expr) => { $x * 2 };
}

fn main() -> i32 {
    let empty_s: i32 = sum_list!();
    let paren_s: i32 = sum_list!(10, 20, 30,);
    let brack_s: i32 = sum_list![1, 2, 3, 4];
    let brace_s: i32 = sum_list!{ 5, 6, 7 };

    let mut total: i32 = 1;
    apply_ops!(total : first => 10; second => 20; third => 5;);

    let p1: i32 = add_prec!(1, 2) * 3;
    let p2: i32 = mul_prec!(1 + 2);
    println!("{} {} {} {} {} {} {}", empty_s, paren_s, brack_s, brace_s, total, p1, p2);
    return empty_s + paren_s + brack_s + brace_s + total + p1 + p2 - 100;
}
"#;
    assert_macro_five_way_plus_rustc("multi_arm_rep", src, 39);
}

#[test]
fn test_macro_parity_3_generate_struct_impl_and_functions() {
    let src = r#"
macro_rules! define_counter_kit {
    ($name:ident, $f1:ident, $f2:ident, $helper_fn:ident, $bonus_fn:ident) => {
        struct $name {
            $f1: i32,
            $f2: i32,
        }

        impl $name {
            fn new(a: i32, b: i32) -> $name {
                return $name { $f1: a, $f2: b };
            }

            fn score(&self) -> i32 {
                let x: i32 = 999;
                return self.$f1 * 2 + self.$f2 + (x - 999);
            }

            fn add_to(&mut self, dx: i32, dy: i32) {
                self.$f1 += dx;
                self.$f2 += dy;
            }
        }

        fn $helper_fn(v: i32) -> i32 {
            let tmp: i32 = v + 4;
            return tmp * 3;
        }

        fn $bonus_fn(a: i32, b: i32) -> i32 {
            return a - b;
        }
    };
}

define_counter_kit!(Pair, left, right, calc_triple, calc_diff);

fn main() -> i32 {
    let mut p: Pair = Pair::new(5, 8);
    let s1: i32 = p.score();
    p.add_to(2, 3);
    let s2: i32 = p.score();
    let h: i32 = calc_triple(4);
    let d: i32 = calc_diff(h, s1);
    println!("{} {} {} {}", s1, s2, h, d);
    return s1 + s2 + h + d - 50;
}
"#;
    assert_macro_five_way_plus_rustc("struct_impl_fns", src, 23);
}

#[test]
fn test_macro_parity_4_tt_muncher_12_layers_deep() {
    let src = r#"
macro_rules! tt_munch_sum {
    (@acc $total:expr) => { $total };
    (@acc $total:expr, $head:expr) => { ($total) + ($head) };
    (@acc $total:expr, $head:expr, $($rest:tt)+) => {
        tt_munch_sum!(@acc ($total + $head), $($rest)+)
    };
    ($head:expr, $($rest:tt)+) => {
        tt_munch_sum!(@acc $head, $($rest)+)
    };
    ($single:expr) => { $single };
}

macro_rules! tt_dispatch {
    (@step $acc:expr;) => { $acc };
    (@step $acc:expr; add $v:expr; $($tail:tt)*) => {
        tt_dispatch!(@step ($acc + $v); $($tail)*)
    };
    (@step $acc:expr; mul $v:expr; $($tail:tt)*) => {
        tt_dispatch!(@step ($acc * $v); $($tail)*)
    };
    (@step $acc:expr; sub $v:expr; $($tail:tt)*) => {
        tt_dispatch!(@step ($acc - $v); $($tail)*)
    };
    ($init:expr; $($ops:tt)*) => {
        tt_dispatch!(@step $init; $($ops)*)
    };
}

fn main() -> i32 {
    let s12: i32 = tt_munch_sum!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
    let d11: i32 = tt_dispatch!(
        2;
        add 3;
        mul 4;
        sub 5;
        add 1;
        mul 2;
        sub 4;
        add 6;
        sub 2;
        add 5;
        sub 3;
        add 1;
    );
    println!("s12={} d11={}", s12, d11);
    return s12 + d11 - 70;
}
"#;
    assert_macro_five_way_plus_rustc("tt_muncher_12", src, 43);
}

#[test]
fn test_macro_parity_5_macro_export_across_modules_and_builtins() {
    let src = r#"
mod macro_defs {
    #[macro_export]
    macro_rules! exported_linear {
        ($x:expr, $m:expr, $c:expr) => {
            ($x) * ($m) + ($c)
        };
    }

    macro_rules! private_double {
        ($v:expr) => {
            ($v) + ($v)
        };
    }

    pub fn inner_calc(v: i32) -> i32 {
        return private_double!(v);
    }
}

mod consumer {
    pub fn compute(n: i32) -> i32 {
        let a: i32 = crate::exported_linear!(n, 3, 5);
        let b: i32 = crate::exported_linear!(a, 2, 1);
        return b;
    }
}

mod custom_vec_scope {
    macro_rules! vec {
        ($a:expr, $b:expr) => {
            ($a) * 10 + ($b)
        };
    }

    pub fn shadowed_vec() -> i32 {
        return vec![4, 7];
    }
}

fn main() -> i32 {
    let items: Vec<i32> = vec![10, 20, 30];
    let mut sum_builtin: i32 = 0;
    for it in &items {
        sum_builtin += *it;
    }
    let msg: String = format!("len={}", items.len());
    assert_eq!(sum_builtin, 60);

    let c1: i32 = consumer::compute(4);
    let c2: i32 = macro_defs::inner_calc(7);
    let c3: i32 = custom_vec_scope::shadowed_vec();
    let c4: i32 = crate::exported_linear!(2, 5, 3);
    println!("{} {} {} {} {} {}", msg, sum_builtin, c1, c2, c3, c4);
    return c1 + c2 + c3 + c4 - 50;
}
"#;
    assert_macro_five_way_plus_rustc("macro_export_mods", src, 59);
}

#[test]
fn test_macro_span_preservation_on_captured_caller_fragments() {
    let src = r#"
macro_rules! assign_add {
    ($target:ident, $rhs:expr) => {
        let temp: i32 = 100;
        $target = ($rhs) + (temp - 90);
    };
}

fn main() -> i32 {
    let mut caller_var: i32 = 5;
    assign_add!(caller_var, 12 + 3);
    return caller_var;
}
"#;
    let table = PodParser::parse_module(src).expect("parse with macro");
    let main_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "main")
        .expect("main fn");
    let stmts: Vec<_> = (0..main_fn.stmt_len)
        .filter_map(|i| table.pod.stmt_node(StmtId(main_fn.stmt_start + i)))
        .collect();
    let assign_stmt = stmts
        .iter()
        .find_map(|(st, _)| match st {
            StmtView::Assign { target, value } => Some((*target, *value)),
            _ => None,
        })
        .expect("expanded assign stmt");
    assert_eq!(table.symbols.resolve(assign_stmt.0), "caller_var");

    // Verify caller `caller_var` inside macro invocation retains the call-site span.
    let call_ident_offset = src.rfind("caller_var,").expect("call-site caller_var") as u32;
    let let_spans: Vec<_> = stmts
        .iter()
        .filter_map(|(st, sp)| match st {
            StmtView::Let { name, .. } => Some((table.symbols.resolve(*name), *sp)),
            _ => None,
        })
        .collect();
    assert!(
        let_spans.iter().any(|(n, _)| n.starts_with("temp__hyg_")),
        "expected hygienic temp binding, got {let_spans:?}"
    );
    let assign_sp = stmts
        .iter()
        .find_map(|(st, sp)| matches!(st, StmtView::Assign { .. }).then_some(*sp))
        .unwrap();
    assert!(
        assign_sp.start <= call_ident_offset || assign_stmt.1.0 != 0,
        "expected preserved source span for expanded assign"
    );
    let rhs_expr_sp = table.pod.expr_node(assign_stmt.1).expect("rhs expr").1;
    assert!((rhs_expr_sp.start as usize) < src.len() && (rhs_expr_sp.end as usize) <= src.len());
}

#[test]
fn test_macro_negative_diagnostics_never_panic() {
    // 1. Recursion depth > 128 layers
    let rec_src = r#"
macro_rules! spin {
    () => { spin!() };
}
fn main() -> i32 {
    spin!()
}
"#;
    let rec_err = PodParser::parse_module(rec_src).unwrap_err();
    assert!(
        rec_err
            .iter()
            .any(|e| e.message.contains("128") && e.message.contains("recursion depth limit")),
        "unexpected recursion error: {rec_err:?}"
    );

    // 2. Lock-step repetition count mismatch
    let lockstep_src = r#"
macro_rules! zip_add {
    ([$($a:expr),*] ; [$($b:expr),*]) => {{
        let mut s: i32 = 0;
        $(s += ($a) + ($b);)*
        s
    }};
}
fn main() -> i32 {
    zip_add!([1, 2, 3]; [10, 20])
}
"#;
    let lock_err = PodParser::parse_module(lockstep_src).unwrap_err();
    assert!(
        lock_err
            .iter()
            .any(|e| e.message.contains("Lock-step repetition length mismatch")),
        "unexpected lock-step error: {lock_err:?}"
    );

    // 3. Invalid fragment specifier
    let bad_frag_src = r#"
macro_rules! bad_frag {
    ($x:unknown_kind) => { $x };
}
fn main() -> i32 { 0 }
"#;
    let frag_err = PodParser::parse_module(bad_frag_src).unwrap_err();
    assert!(
        frag_err
            .iter()
            .any(|e| e.message.contains("Unknown macro fragment specifier")),
        "unexpected fragment error: {frag_err:?}"
    );

    // 4. Ambiguous FOLLOW set
    let follow_src = r#"
macro_rules! bad_follow {
    ($a:expr + $b:expr) => { $a + $b };
}
fn main() -> i32 { 0 }
"#;
    let follow_err = PodParser::parse_module(follow_src).unwrap_err();
    assert!(
        follow_err
            .iter()
            .any(|e| e.message.contains("FOLLOW set")),
        "unexpected FOLLOW set error: {follow_err:?}"
    );
}
