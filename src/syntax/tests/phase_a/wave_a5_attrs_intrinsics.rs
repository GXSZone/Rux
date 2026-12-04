use crate::core::cold_meta::{CrateAttrQuery};
use crate::core::cold_meta::{InlineHint, LangItem};
use crate::core::pod_ast::{ExprView, FunctionSignature, StmtView};
use crate::core::{ExprId, StmtId, TypeId};
use crate::syntax::tests::collect_stmt_calls_and_vars;
use crate::syntax::PodParser;

fn collect_transmutes(
    table: &crate::core::pod_ast::AstTable,
    eid: ExprId,
    out: &mut Vec<(ExprId, TypeId)>,
) {
    if eid == ExprId::NONE {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return;
    };
    match view {
        ExprView::Transmute { expr, target_ty } => {
            out.push((expr, target_ty));
            collect_transmutes(table, expr, out);
        }
        ExprView::UnsafeBlock(inner)
        | ExprView::Deref(inner)
        | ExprView::Try(inner)
        | ExprView::UnaryNeg(inner)
        | ExprView::Cast { expr: inner, .. } => collect_transmutes(table, inner, out),
        ExprView::Binary { lhs, rhs, .. } => {
            collect_transmutes(table, lhs, out);
            collect_transmutes(table, rhs, out);
        }
        ExprView::Call {
            list_start,
            arg_count,
            ..
        } => {
            for &a in table.pod.expr_list(list_start, arg_count) {
                collect_transmutes(table, a, out);
            }
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            collect_stmt_transmutes(table, stmt_start as usize, stmt_len as usize, out);
            collect_transmutes(table, tail, out);
        }
        _ => {}
    }
}

fn collect_stmt_transmutes(
    table: &crate::core::pod_ast::AstTable,
    start: usize,
    len: usize,
    out: &mut Vec<(ExprId, TypeId)>,
) {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { init, .. }
            | StmtView::Assign { value: init, .. }
            | StmtView::Return(init)
            | StmtView::Expr(init) => collect_transmutes(table, init, out),
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                collect_transmutes(table, cond, out);
                collect_stmt_transmutes(
                    table,
                    then_start as usize,
                    (then_len + else_len) as usize,
                    out,
                );
            }
            _ => {}
        }
    }
}

#[test]
fn test_wave_a5_crate_attrs_lang_inline_cold_and_intrinsic_flags() {
    let src = r#"
#![no_std]
#![no_main]
#![feature(core_intrinsics, lang_items)]
#![allow(dead_code, unused_variables)]

#[lang = "sized"]
trait MySized {}

#[lang = "phantom_data"]
struct MyPhantom<T> {
    _marker: i32,
}

#[lang = "add"]
#[inline(always)]
fn lang_add(a: i32, b: i32) -> i32 {
    a + b
}

#[inline]
fn inline_default(x: i32) -> i32 {
    x + 1
}

#[inline(never)]
#[cold]
#[allow(unused_mut)]
fn cold_error_path(x: i32) -> i32 {
    x - 1
}

#[rustc_intrinsic]
unsafe fn custom_intrinsic_stub(x: i32) -> i32 {
    x
}

#[inline(always)]
fn generic_fast<T>(x: T) -> T {
    x
}

fn caller() -> i32 {
    generic_fast::<i32>(7)
}
"#;
    let table = PodParser::parse_module(src).expect("crate and item attributes must parse");
    assert!(table.cold.query_crate_attr(CrateAttrQuery::NoStd));
    assert!(table.cold.query_crate_attr(CrateAttrQuery::NoMain));
    assert_eq!(
        table.cold.pools().features,
        &["core_intrinsics".to_string(), "lang_items".to_string()]
    );

    let sized_sym = table
        .cold
        .lang_item(LangItem::Sized)
        .expect("MySized lang item");
    assert_eq!(table.symbols.resolve(sized_sym), "MySized");
    let phantom_sym = table
        .cold
        .lang_item(LangItem::PhantomData)
        .expect("MyPhantom lang item");
    assert_eq!(table.symbols.resolve(phantom_sym), "MyPhantom");
    let add_sym = table
        .cold
        .lang_item(LangItem::Add)
        .expect("lang_add lang item");
    assert_eq!(table.symbols.resolve(add_sym), "lang_add");

    let idx_of = |name: &str| {
        table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == name)
            .expect(name)
    };

    let add_idx = idx_of("lang_add");
    assert_eq!(table.cold.fn_attrs(add_idx).inline_hint, InlineHint::Always);
    let add_sig = table.signature("m", Some(&table.functions[add_idx]));
    assert!(add_sig.is_inline_always());
    assert!(add_sig.is_lang_or_intrinsic());
    assert_ne!(
        add_sig.fn_flags() & FunctionSignature::FN_FLAG_INLINE_ALWAYS,
        0
    );
    assert_ne!(
        add_sig.fn_flags() & FunctionSignature::FN_FLAG_LANG_OR_INTRINSIC,
        0
    );

    let def_idx = idx_of("inline_default");
    assert_eq!(table.cold.fn_attrs(def_idx).inline_hint, InlineHint::Always);
    assert!(table
        .signature("m", Some(&table.functions[def_idx]))
        .is_inline_always());

    let cold_idx = idx_of("cold_error_path");
    assert_eq!(table.cold.fn_attrs(cold_idx).inline_hint, InlineHint::Never);
    assert!(table.cold.fn_attrs(cold_idx).is_cold);
    let cold_sig = table.signature("m", Some(&table.functions[cold_idx]));
    assert!(cold_sig.is_inline_never());
    assert!(cold_sig.is_cold_fn());

    let intr_idx = idx_of("custom_intrinsic_stub");
    assert!(table.cold.fn_attrs(intr_idx).is_intrinsic);
    let intr_sig = table.signature("m", Some(&table.functions[intr_idx]));
    assert!(intr_sig.is_unsafe_fn());
    assert!(intr_sig.is_lang_or_intrinsic());

    let mono_idx = idx_of("generic_fast__mono__i32");
    assert_eq!(table.cold.fn_attrs(mono_idx).inline_hint, InlineHint::Always);
}

#[test]
fn test_wave_a5_cfg_conditional_compilation_host_and_test_compat() {
    let host_arch = std::env::consts::ARCH;
    let wrong_arch = if host_arch == "x86_64" {
        "aarch64"
    } else {
        "x86_64"
    };
    let host_os = std::env::consts::OS;
    let wrong_os = if host_os == "windows" {
        "linux"
    } else {
        "windows"
    };

    let src = format!(
        r#"
#![feature(enabled_feat)]

#[cfg(target_arch = "{wrong_arch}")]
struct SkippedStruct {{ x: i32 }}

#[cfg(target_os = "{wrong_os}")]
enum SkippedEnum {{ A, B }}

#[cfg(target_os = "{wrong_os}")]
union SkippedUnion {{ a: i32, b: f32 }}

#[cfg(all(target_arch = "{host_arch}", target_os = "{wrong_os}"))]
fn skipped_fn() -> i32 {{ 1 }}

#[cfg(any(target_os = "{wrong_os}", target_os = "macos_nonexistent"))]
use fake::module::Item;

#[cfg(not(target_os = "{host_os}"))]
const SKIPPED_CONST: i32 = 99;

#[cfg(target_arch = "{wrong_arch}")]
mod skipped_mod {{
    fn inside_skipped() -> i32 {{ 2 }}
}}

#[cfg(all(target_arch = "{host_arch}", target_os = "{host_os}", feature = "enabled_feat"))]
struct ActiveStruct {{ v: i32 }}

#[cfg(any(target_os = "{wrong_os}", target_os = "{host_os}"))]
impl ActiveStruct {{
    #[cfg(target_os = "{wrong_os}")]
    fn skipped_method(&self) -> i32 {{ 0 }}

    #[cfg(not(target_os = "{wrong_os}"))]
    fn active_method(&self) -> i32 {{ self.v }}
}}

#[cfg(not(test))]
fn prod_kept() -> i32 {{ 10 }}

#[cfg(test)]
fn test_kept() -> i32 {{ 20 }}
"#
    );

    let table = PodParser::parse_module(&src).expect("cfg conditional compilation must parse");
    assert!(table
        .structs
        .iter()
        .all(|s| table.symbols.resolve(s.name) != "SkippedStruct"));
    assert!(table
        .structs
        .iter()
        .any(|s| table.symbols.resolve(s.name) == "ActiveStruct"));
    assert!(table
        .enums
        .iter()
        .all(|e| table.symbols.resolve(e.name) != "SkippedEnum"));
    assert!(table.cold.unions.is_empty());
    assert!(table.imports.is_empty());
    assert!(table.constants.is_empty());

    let fn_names: Vec<&str> = table
        .functions
        .iter()
        .map(|f| table.symbols.resolve(f.name))
        .collect();
    assert!(!fn_names.contains(&"skipped_fn"));
    assert!(!fn_names.contains(&"skipped_mod::inside_skipped"));
    assert!(!fn_names.contains(&"ActiveStruct::skipped_method"));
    assert!(fn_names.contains(&"ActiveStruct::active_method"));
    assert!(fn_names.contains(&"prod_kept"));
    assert!(fn_names.contains(&"test_kept"));
}

#[test]
fn test_wave_a5_transmute_parsing_and_expected_type_inference() {
    let src = r#"
use core::mem::transmute;

unsafe fn test_transmutes(x: i32, f: f32, addr: usize) -> u32 {
    let a = core::mem::transmute::<f32, u32>(1.5);
    let b = core::intrinsics::transmute::<_, u32>(f);
    let c = transmute::<u32>(x);
    let p: *const u8 = transmute(addr);
    let d: u32 = transmute(f);
    let e = a + b + c + d;
    if p as usize == 0 {
        return unsafe { core::mem::transmute(f) };
    }
    e
}
"#;
    let table = PodParser::parse_module(src).expect("transmute forms must parse");
    let func = &table.functions[0];
    let mut transmutes = Vec::new();
    collect_stmt_transmutes(
        &table,
        func.stmt_start as usize,
        func.stmt_len as usize,
        &mut transmutes,
    );
    assert_eq!(transmutes.len(), 6);
    assert_eq!(transmutes[0].1, TypeId::U32);
    assert!(matches!(
        table.pod.expr_node(transmutes[0].0),
        Some((ExprView::FloatLit { is_f64: false, .. }, _))
    ));
    assert_eq!(transmutes[1].1, TypeId::U32);
    assert_eq!(transmutes[2].1, TypeId::U32);
    assert_eq!(transmutes[3].1, TypeId::raw_ptr_of(TypeId::U8, false));
    assert_eq!(transmutes[4].1, TypeId::U32);
    assert_eq!(transmutes[5].1, TypeId::U32);
}

#[test]
fn test_wave_a5_memory_bit_and_hint_intrinsics_lowering() {
    let src = r#"
use core::ptr::{self, copy};
use core::hint::black_box;
use core::intrinsics::{ctlz, rotate_left};

struct HasDrop {
    fd: i32,
}

impl Drop for HasDrop {
    fn drop(&mut self) {}
}

fn copy(v: i32) -> i32 {
    v + 1
}

unsafe fn exercise_intrinsics(src: *const u8, dst: *mut u8, x: u32, y: u64, flag: bool) -> u32 {
    core::intrinsics::copy_nonoverlapping(src, dst, 4);
    ptr::copy_nonoverlapping(src, dst, 2);
    core::ptr::copy(src, dst, 8);
    copy(src, dst, 4);
    core::intrinsics::write_bytes(dst, 0xffu8, 16);
    ptr::write_bytes(dst, 0u8, 4);
    let nd1 = core::mem::needs_drop::<HasDrop>();
    let nd2 = core::intrinsics::needs_drop::<i32>();
    let a = x.leading_zeros();
    let b = x.trailing_zeros();
    let c = y.count_ones();
    let d = y.swap_bytes();
    let e = x.rotate_left(3);
    let f = y.rotate_right(5);
    let g = ctlz(x);
    let h = rotate_left(x, 2);
    let l1 = core::intrinsics::likely(flag);
    let l2 = unlikely(nd1 || nd2);
    let bb = black_box(e + h);
    if !l1 && l2 && d == 0 && f == 0 {
        core::intrinsics::abort();
    }
    a + b + c + g + bb
}

unsafe fn trap_never() -> ! {
    core::hint::unreachable_unchecked()
}
"#;
    let table = PodParser::parse_module(src).expect("intrinsics and bit methods must parse");
    let ex_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "exercise_intrinsics")
        .expect("exercise_intrinsics");
    let mut callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        &table,
        ex_fn.stmt_start as usize,
        ex_fn.stmt_len as usize,
        &mut callees,
        &mut has_cont,
    );

    assert_eq!(
        callees
            .iter()
            .filter(|c| c.as_str() == "intrinsic::copy_nonoverlapping")
            .count(),
        2
    );
    assert_eq!(
        callees
            .iter()
            .filter(|c| c.as_str() == "intrinsic::copy")
            .count(),
        2
    );
    assert_eq!(
        callees
            .iter()
            .filter(|c| c.as_str() == "intrinsic::write_bytes")
            .count(),
        2
    );
    assert_eq!(
        callees
            .iter()
            .filter(|c| c.as_str() == "intrinsic::needs_drop")
            .count(),
        2
    );
    assert!(callees.iter().any(|c| c == "intrinsic::ctlz"));
    assert!(callees.iter().any(|c| c == "intrinsic::cttz"));
    assert!(callees.iter().any(|c| c == "intrinsic::ctpop"));
    assert!(callees.iter().any(|c| c == "intrinsic::bswap"));
    assert!(callees.iter().any(|c| c == "intrinsic::rol"));
    assert!(callees.iter().any(|c| c == "intrinsic::ror"));
    assert!(callees.iter().any(|c| c == "intrinsic::likely"));
    assert!(callees.iter().any(|c| c == "intrinsic::unlikely"));
    assert!(callees.iter().any(|c| c == "intrinsic::black_box"));
    assert!(callees.iter().any(|c| c == "intrinsic::abort"));

    let trap_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "trap_never")
        .expect("trap_never");
    assert_eq!(trap_fn.return_ty, TypeId::NEVER);

    let mut needs_drop_types = Vec::new();
    for raw_id in 0u32.. {
        let Some((view, _)) = table.pod.expr_node(ExprId(raw_id)) else {
            break;
        };
        if let ExprView::Call {
            callee,
            list_start,
            arg_count,
        } = view
        {
            if table.symbols.resolve(callee) == "intrinsic::needs_drop" && arg_count == 1 {
                let marker = table.pod.expr_list(list_start, arg_count)[0];
                if let Some((ExprView::Cast { ty, .. }, _)) = table.pod.expr_node(marker) {
                    needs_drop_types.push(ty);
                }
            }
        }
    }
    assert_eq!(needs_drop_types.len(), 2);
    assert_eq!(needs_drop_types[0], TypeId::struct_type(0));
    assert_eq!(needs_drop_types[1], TypeId::I32);

    // Ensure local user `fn copy` without path isn't hijacked when not imported as core::ptr::copy
    let plain_src = "fn copy(x: i32) -> i32 { x } fn use_it() -> i32 { copy(3) }";
    let plain_tbl = PodParser::parse_module(plain_src).expect("plain user fn copy must parse");
    let use_fn = &plain_tbl.functions[1];
    let mut plain_calls = Vec::new();
    collect_stmt_calls_and_vars(
        &plain_tbl,
        use_fn.stmt_start as usize,
        use_fn.stmt_len as usize,
        &mut plain_calls,
        &mut has_cont,
    );
    assert_eq!(plain_calls, vec!["copy".to_string()]);
}
