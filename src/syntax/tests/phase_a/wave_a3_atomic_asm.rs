use crate::core::cold_meta::{Const64Kind};
use crate::core::cold_meta::{AsmDir, AsmOptions};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, TypeId, TypeKind};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::PodParser;
use super::super::collect_stmt_calls_and_vars;

fn collect_inline_asms(table: &crate::core::pod_ast::AstTable, eid: ExprId, out: &mut Vec<u32>) {
    if eid == ExprId::NONE {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return;
    };
    match view {
        ExprView::InlineAsm(idx) => out.push(idx),
        ExprView::UnsafeBlock(inner)
        | ExprView::UnaryNeg(inner)
        | ExprView::Deref(inner)
        | ExprView::Cast { expr: inner, .. } => collect_inline_asms(table, inner, out),
        ExprView::Block { stmt_start, stmt_len, tail } => {
            for off in 0..stmt_len as u32 {
                if let Some((st, _)) = table.pod.stmt_node(StmtId(stmt_start + off)) {
                    match st {
                        StmtView::Expr(e)
                        | StmtView::Return(e)
                        | StmtView::Let { init: e, .. }
                        | StmtView::Assign { value: e, .. } => {
                            collect_inline_asms(table, e, out);
                        }
                        _ => {}
                    }
                }
            }
            collect_inline_asms(table, tail, out);
        }
        _ => {}
    }
}

#[test]
fn test_wave_a3_int64_literals_boundaries_and_context_inference() {
    let lex_src = "42 42_i64 99u64 12_isize 34_usize 0x8000_0000 5_000_000_000 9223372036854775808 18446744073709551615u64";
    let toks = SwarLexer::tokenize(lex_src);
    assert_eq!(toks[0].kind, TokenKind::IntLit(42));
    assert_eq!(toks[1].kind, TokenKind::Int64Lit(42, Some(TypeId::I64)));
    assert_eq!(toks[2].kind, TokenKind::Int64Lit(99, Some(TypeId::U64)));
    assert_eq!(toks[3].kind, TokenKind::Int64Lit(12, Some(TypeId::ISIZE)));
    assert_eq!(toks[4].kind, TokenKind::Int64Lit(34, Some(TypeId::USIZE)));
    assert_eq!(toks[5].kind, TokenKind::Int64Lit(0x8000_0000, None));
    assert_eq!(toks[6].kind, TokenKind::Int64Lit(5_000_000_000, None));
    assert_eq!(toks[7].kind, TokenKind::Int64Lit(9_223_372_036_854_775_808, None));
    assert_eq!(toks[8].kind, TokenKind::Int64Lit(u64::MAX, Some(TypeId::U64)));

    let src = r#"
const BIG_C: u64 = 5_000_000_000;

fn check_64() -> u64 {
    let a: u64 = 5_000_000_000;
    let b: i64 = -5_000_000_000;
    let min_v: i64 = -9223372036854775808;
    let max_u = 18446744073709551615u64;
    let small_u64: u64 = 42;
    let neg32: i32 = -2147483648;
    let neg64: i64 = -2147483648;
    let sum = 1 + small_u64;
    let cmp_u = 10 < small_u64;
    let c_use = BIG_C;
    let idx_u: usize = 100;
    let idx_i: isize = -7;
    if cmp_u && neg32 < 0 {
        return sum + c_use + max_u + (idx_u as u64) + (idx_i as u64) + (b as u64) + (min_v as u64) + (neg64 as u64);
    }
    0
}
"#;
    let table = PodParser::parse_module(src).expect("64-bit integer literals must parse cleanly");
    let f = &table.functions[0];
    let mut let_nodes = std::collections::HashMap::new();
    for i in 0..f.stmt_len {
        if let Some((StmtView::Let { name, ty, init, .. }, _)) =
            table.pod.stmt_node(StmtId(f.stmt_start + i))
        {
            let_nodes.insert(table.symbols.resolve(name).to_string(), (ty, init));
        }
    }

    assert_eq!(let_nodes["a"].0, TypeId::U64);
    match table.pod.expr_node(let_nodes["a"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: true, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some(5_000_000_000));
        }
        other => panic!("expected unsigned Int64Lit for `a`, got {other:?}"),
    }

    assert_eq!(let_nodes["b"].0, TypeId::I64);
    match table.pod.expr_node(let_nodes["b"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: false, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some((-5_000_000_000i64) as u64));
        }
        other => panic!("expected signed Int64Lit for `b`, got {other:?}"),
    }

    match table.pod.expr_node(let_nodes["min_v"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: false, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some(i64::MIN as u64));
        }
        other => panic!("expected i64::MIN Int64Lit for `min_v`, got {other:?}"),
    }

    match table.pod.expr_node(let_nodes["max_u"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: true, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some(u64::MAX));
        }
        other => panic!("expected u64::MAX Int64Lit for `max_u`, got {other:?}"),
    }

    match table.pod.expr_node(let_nodes["small_u64"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: true, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some(42));
        }
        other => panic!("expected unsigned Int64Lit(42) for `small_u64`, got {other:?}"),
    }

    assert_eq!(
        table.pod.expr_node(let_nodes["neg32"].1).map(|(v, _)| v),
        Some(ExprView::IntLit(i32::MIN))
    );
    match table.pod.expr_node(let_nodes["neg64"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: false, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some((-2_147_483_648i64) as u64));
        }
        other => panic!("expected i64 Int64Lit for `neg64`, got {other:?}"),
    }

    assert_eq!(let_nodes["sum"].0, TypeId::U64);
    match table.pod.expr_node(let_nodes["sum"].1).map(|(v, _)| v) {
        Some(ExprView::Binary { op: BinaryOp::Add, lhs, .. }) => {
            match table.pod.expr_node(lhs).map(|(v, _)| v) {
                Some(ExprView::Int64Lit { is_unsigned: true, pool_idx }) => {
                    assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some(1));
                }
                other => panic!("expected retyped lhs Int64Lit(1) in `sum`, got {other:?}"),
            }
        }
        other => panic!("expected Binary Add for `sum`, got {other:?}"),
    }

    match table.pod.expr_node(let_nodes["cmp_u"].1).map(|(v, _)| v) {
        Some(ExprView::Binary { op: BinaryOp::ULt, .. }) => {}
        other => panic!("expected unsigned ULt for `10 < small_u64`, got {other:?}"),
    }

    match table.pod.expr_node(let_nodes["c_use"].1).map(|(v, _)| v) {
        Some(ExprView::Int64Lit { is_unsigned: true, pool_idx }) => {
            assert_eq!(table.cold.const64_bits(Const64Kind::Int, pool_idx), Some(5_000_000_000));
        }
        other => panic!("expected 64-bit const expansion for `c_use`, got {other:?}"),
    }

    assert_eq!(let_nodes["idx_u"].0, TypeId::USIZE);
    assert_eq!(let_nodes["idx_i"].0, TypeId::ISIZE);
    let last_stmt = table.pod.stmt_node(StmtId(f.stmt_start + f.stmt_len - 1)).map(|(s, _)| s);
    match last_stmt {
        Some(StmtView::Expr(tail_e) | StmtView::Return(tail_e)) => {
            assert!(matches!(
                table.pod.expr_node(tail_e).map(|(v, _)| v),
                Some(ExprView::Int64Lit { is_unsigned: true, .. })
            ));
        }
        other => panic!("expected tail 64-bit Int64Lit(0), got {other:?}"),
    }
}

#[test]
fn test_wave_a3_atomic_types_ordering_methods_and_layout() {
    let src = r#"
use core::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicI64, AtomicU64, AtomicIsize, AtomicUsize,
    AtomicPtr, Ordering, fence, compiler_fence,
};

#[repr(C)]
struct AtomicPair {
    flag: AtomicBool,
    count: AtomicU64,
    ptr: AtomicPtr<u32>,
}

fn take_atomic_ref(r: &AtomicU64, m: &mut AtomicI32) -> u64 {
    m.store(7, core::sync::atomic::Ordering::Release);
    r.load(std::sync::atomic::Ordering::Acquire)
}

fn exercise_atomics(raw_p: *mut u64) -> u64 {
    let b = AtomicBool::new(false);
    let i32a = AtomicI32::new(1);
    let u32a: core::sync::atomic::AtomicU32 = AtomicU32::new(2);
    let i64a: AtomicI64 = AtomicI64::new(-10);
    let u64a = AtomicU64::new(10);
    let isz = AtomicIsize::new(3);
    let usz = AtomicUsize::new(4);
    let ap = AtomicPtr::<u64>::new(raw_p);
    let ap_null: AtomicPtr<u64> = AtomicPtr::new(core::ptr::null_mut());

    let o_rel = Ordering::Relaxed;
    let o_acq = Ordering::Acquire;
    let o_rls = Ordering::Release;
    let o_ar = Ordering::AcqRel;
    let o_sc = core::sync::atomic::Ordering::SeqCst;

    b.store(true, o_rls);
    let bv = b.into_inner();
    let old32 = i32a.compare_exchange_weak(1, 2, o_sc, o_rel);
    let cur64 = u64a.load(o_acq);
    let prev64 = u64a.fetch_add(5, o_rel);
    let sw = u64a.swap(99, o_sc);
    let cas64 = u64a.compare_exchange(99, 100, o_ar, o_acq);
    ap.store(raw_p, o_rls);
    let loaded_p = ap.load(o_acq);
    let _u32v = u32a.fetch_sub(1, o_rel);
    let _i64v = i64a.fetch_and(15, o_rel);
    let _iszv = isz.fetch_or(1, o_rel);
    let _uszv = usz.fetch_xor(2, o_rel);

    fence(Ordering::SeqCst);
    compiler_fence(Ordering::Acquire);
    let _ = ap_null;
    let _ = old32;
    let _ = cas64;
    let _ = loaded_p;
    if bv { cur64 + prev64 + sw } else { 0 }
}
"#;
    let table = PodParser::parse_module(src).expect("atomic types and methods must parse");

    let pair = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "AtomicPair")
        .expect("AtomicPair struct");
    assert_eq!(pair.fields[0].ty, TypeId::ATOMIC_BOOL);
    assert_eq!(pair.fields[0].offset_bytes, 0);
    assert_eq!(pair.fields[1].ty, TypeId::ATOMIC_U64);
    assert_eq!(pair.fields[1].offset_bytes, 8);
    assert_eq!(pair.fields[2].ty, TypeId::atomic_ptr_of(TypeId::U32));
    assert_eq!(pair.fields[2].offset_bytes, 16);
    assert_eq!(pair.size_bytes, 24);
    assert_eq!(pair.align_bytes, 8);

    let f_ref = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "take_atomic_ref")
        .expect("take_atomic_ref");
    assert_eq!(f_ref.params[0].1.strip_ref(), TypeId::ATOMIC_U64);
    assert_eq!(f_ref.params[0].1.borrow_kind(), Some(BorrowKind::Shared));
    assert_eq!(f_ref.params[1].1.strip_ref(), TypeId::ATOMIC_I32);
    assert_eq!(f_ref.params[1].1.borrow_kind(), Some(BorrowKind::Mutable));

    let f_ex = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "exercise_atomics")
        .expect("exercise_atomics");
    let mut let_map = std::collections::HashMap::new();
    for i in 0..f_ex.stmt_len {
        if let Some((StmtView::Let { name, ty, init, .. }, _)) =
            table.pod.stmt_node(StmtId(f_ex.stmt_start + i))
        {
            let_map.insert(table.symbols.resolve(name).to_string(), (ty, init));
        }
    }

    assert_eq!(let_map["b"].0, TypeId::ATOMIC_BOOL);
    assert_eq!(let_map["i32a"].0, TypeId::ATOMIC_I32);
    assert_eq!(let_map["u32a"].0, TypeId::ATOMIC_U32);
    assert_eq!(let_map["i64a"].0, TypeId::ATOMIC_I64);
    assert_eq!(let_map["u64a"].0, TypeId::ATOMIC_U64);
    assert_eq!(let_map["isz"].0, TypeId::ATOMIC_ISIZE);
    assert_eq!(let_map["usz"].0, TypeId::ATOMIC_USIZE);
    assert_eq!(let_map["ap"].0, TypeId::atomic_ptr_of(TypeId::U64));
    assert_eq!(let_map["ap_null"].0, TypeId::atomic_ptr_of(TypeId::U64));

    assert_eq!(let_map["bv"].0, TypeId::BOOL);
    assert_eq!(let_map["cur64"].0, TypeId::U64);
    assert_eq!(let_map["prev64"].0, TypeId::U64);
    assert_eq!(let_map["sw"].0, TypeId::U64);
    assert_eq!(let_map["loaded_p"].0, TypeId::raw_ptr_of(TypeId::U64, true));

    match let_map["cas64"].0.classify() {
        TypeKind::Enum(eidx) => {
            assert_eq!(table.symbols.resolve(table.enums[eidx].name), "__Result_u64_u64");
        }
        other => panic!("expected __Result_u64_u64 for compare_exchange, got {other:?}"),
    }
    match let_map["old32"].0.classify() {
        TypeKind::Enum(eidx) => {
            assert_eq!(table.symbols.resolve(table.enums[eidx].name), "Result");
        }
        other => panic!("expected Result for AtomicI32 compare_exchange_weak, got {other:?}"),
    }

    for (ord_var, expected_code) in [
        ("o_rel", 0),
        ("o_acq", 1),
        ("o_rls", 2),
        ("o_ar", 3),
        ("o_sc", 4),
    ] {
        assert_eq!(let_map[ord_var].0, TypeId::ORDERING);
        match table.pod.expr_node(let_map[ord_var].1).map(|(v, _)| v) {
            Some(ExprView::Cast { expr, ty: TypeId::ORDERING }) => {
                assert_eq!(
                    table.pod.expr_node(expr).map(|(v, _)| v),
                    Some(ExprView::IntLit(expected_code))
                );
            }
            other => panic!("expected Ordering Cast for `{ord_var}`, got {other:?}"),
        }
    }

    let mut callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        &table,
        f_ex.stmt_start as usize,
        f_ex.stmt_len as usize,
        &mut callees,
        &mut has_cont,
    );
    for expected_call in [
        "atomic::new::AtomicBool",
        "atomic::new::AtomicU64",
        "atomic::new::AtomicPtr",
        "atomic::store",
        "atomic::into_inner",
        "atomic::compare_exchange_weak",
        "atomic::load",
        "atomic::fetch_add",
        "atomic::swap",
        "atomic::compare_exchange",
        "atomic::fetch_sub",
        "atomic::fetch_and",
        "atomic::fetch_or",
        "atomic::fetch_xor",
        "atomic::fence",
        "atomic::compiler_fence",
    ] {
        assert!(
            callees.iter().any(|c| c == expected_call),
            "missing lowered call `{expected_call}` in {callees:?}"
        );
    }
}

#[test]
fn test_wave_a3_inline_asm_templates_operands_and_options() {
    let src = r#"
use core::arch::asm;

unsafe fn asm_suite(inp: u64) -> u64 {
    let mut out_v: u64 = 0;
    let mut io_same: u64 = inp;
    let mut io_split: u64 = 0;
    let mut late_v: u64 = 0;

    asm!("nop");

    core::arch::asm!(
        "mov {0}, {1}",
        "add {0}, 1",
        out(reg) out_v,
        in(reg) inp,
        in("rcx") 7u64,
        out("rdx") _,
        lateout(reg) late_v,
        inout(reg) io_same,
        inout(reg) (inp + 1) => io_split,
        options(nomem, nostack, preserves_flags, readonly, pure),
    );

    out_v + io_same + io_split + late_v
}
"#;
    let table = PodParser::parse_module(src).expect("inline asm! syntax must parse");
    let f = &table.functions[0];
    let mut asm_indices = Vec::new();
    for i in 0..f.stmt_len {
        if let Some((StmtView::Expr(e), _)) = table.pod.stmt_node(StmtId(f.stmt_start + i)) {
            collect_inline_asms(&table, e, &mut asm_indices);
        }
    }
    assert_eq!(asm_indices.len(), 2);

    let spec0 = table.cold.inline_asm(asm_indices[0]).expect("spec0");
    assert_eq!(spec0.template, "nop");
    assert!(spec0.operands.is_empty());
    assert_eq!(spec0.options, AsmOptions::default());

    let spec1 = table.cold.inline_asm(asm_indices[1]).expect("spec1");
    assert_eq!(spec1.template, "mov {0}, {1}\nadd {0}, 1");
    assert_eq!(spec1.operands.len(), 7);
    assert_eq!(
        spec1.options,
        AsmOptions {
            nomem: true,
            nostack: true,
            preserves_flags: true,
            readonly: true,
            pure: true,
        }
    );

    assert_eq!(spec1.operands[0].dir, AsmDir::Out);
    assert_eq!(spec1.operands[0].fixed_reg, None);
    assert_eq!(
        spec1.operands[0].out_target.map(|s| table.symbols.resolve(s)),
        Some("out_v")
    );

    assert_eq!(spec1.operands[1].dir, AsmDir::In);
    assert_eq!(spec1.operands[1].fixed_reg, None);
    assert_eq!(spec1.operands[1].out_target, None);

    assert_eq!(spec1.operands[2].dir, AsmDir::In);
    assert_eq!(spec1.operands[2].fixed_reg.as_deref(), Some("rcx"));
    assert_eq!(spec1.operands[2].out_target, None);

    assert_eq!(spec1.operands[3].dir, AsmDir::Out);
    assert_eq!(spec1.operands[3].fixed_reg.as_deref(), Some("rdx"));
    assert_eq!(spec1.operands[3].out_target, None);

    assert_eq!(spec1.operands[4].dir, AsmDir::LateOut);
    assert_eq!(
        spec1.operands[4].out_target.map(|s| table.symbols.resolve(s)),
        Some("late_v")
    );

    assert_eq!(spec1.operands[5].dir, AsmDir::InOut);
    let io_same_sym = spec1.operands[5].out_target.expect("io_same out_target");
    assert_eq!(table.symbols.resolve(io_same_sym), "io_same");
    assert_eq!(
        table.pod.expr_node(spec1.operands[5].expr).map(|(v, _)| v),
        Some(ExprView::Var(io_same_sym))
    );

    assert_eq!(spec1.operands[6].dir, AsmDir::InOut);
    assert_eq!(
        spec1.operands[6].out_target.map(|s| table.symbols.resolve(s)),
        Some("io_split")
    );
    assert!(matches!(
        table.pod.expr_node(spec1.operands[6].expr).map(|(v, _)| v),
        Some(ExprView::Binary { op: BinaryOp::Add, .. })
    ));
}
