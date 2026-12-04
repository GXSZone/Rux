//! Phase D Wave D4 real-world pure-Rust multi-crate parity and cold contract sanity suite.

use rux::core::cold_meta::{
    AstColdMeta, LetElseMeta, MatchArmExtMeta, MatchPatKind, ModPathMeta, TupleMeta,
};
use rux::core::ext_meta::{ExtConfigOp, StdModuleMask, StdTierMode};
use rux::core::pod_ast::{AstTable, PodStmt, StmtView};
use rux::core::{ExprId, Span, StmtId, SymbolId, TypeId};
use rux::syntax::PodParser;

#[test]
fn test_d4_t0_cold_meta_and_collections_ext_contract() {
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(StdModuleMask::COLLECTIONS_EXT, StdModuleMask(1 << 6));
    assert!(StdModuleMask::WITH_COLLECTIONS_EXT.contains(StdModuleMask::ALL));
    assert!(StdModuleMask::WITH_COLLECTIONS_EXT.contains(StdModuleMask::COLLECTIONS_EXT));

    let mut ast = AstTable::default();
    let sym_a = ast.symbols.intern("val");
    let sym_mod = ast.symbols.intern("submod");
    let sp = Span::new(10, 42);

    let pat = MatchPatKind::Or(vec![
        MatchPatKind::Range {
            start: 1,
            end: 5,
            inclusive: true,
        },
        MatchPatKind::Tuple(vec![MatchPatKind::Wildcard, MatchPatKind::Binding(sym_a)]),
    ]);
    let arm_idx = ast.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp,
        guard: Some(ExprId(7)),
        pat: pat.clone(),
    });
    assert_eq!(
        ast.cold.match_arm_ext(arm_idx).and_then(|m| m.guard),
        Some(ExprId(7))
    );
    assert_eq!(
        ast.cold.match_arm_ext_by_span(sp).map(|m| &m.pat),
        Some(&pat)
    );

    let le_idx = ast.cold.push_let_else(LetElseMeta {
        pat: MatchPatKind::BoolLit(true),
        init: ExprId(3),
        else_start: 12,
        else_len: 2,
        span: sp,
    });
    let (stmt_start, stmt_len) = ast.pod.push_stmts(&[(StmtView::LetElse(le_idx), sp)]);
    assert_eq!(stmt_len, 1);
    assert_eq!(
        ast.pod.stmt_node(StmtId(stmt_start)),
        Some((StmtView::LetElse(le_idx), sp))
    );
    assert_eq!(ast.cold.let_else(le_idx).map(|m| m.else_len), Some(2));

    let mp_idx = ast.cold.register_mod_path(ModPathMeta {
        mod_name: sym_mod,
        file_path: "custom/sub.rs".to_string(),
        span: sp,
    });
    assert_eq!(
        ast.cold.mod_path(mp_idx).map(|m| m.file_path.as_str()),
        Some("custom/sub.rs")
    );
    assert_eq!(
        ast.cold.mod_path_by_name(sym_mod).map(|m| m.file_path.as_str()),
        Some("custom/sub.rs")
    );

    let tup_ty = ast.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32, TypeId::BOOL, TypeId::I64, TypeId::U8],
        elem_offsets: vec![0, 4, 8, 16],
        size_bytes: 24,
        align_bytes: 8,
        is_copy: true,
        span: sp,
    });
    assert_eq!(
        ast.cold
            .tuple_meta(tup_ty.tuple_idx().expect("tuple idx"))
            .map(|t| t.elem_types.len()),
        Some(4)
    );

    let no_std_src = "#![no_std]\nfn main() -> i32 { 0 }\n";
    let no_std_ast = PodParser::parse_module(no_std_src).expect("parse no_std");
    assert_eq!(no_std_ast.cold.pools().ext.view().std_mode, Some(StdTierMode::NoStd));
    assert_eq!(no_std_ast.cold.pools().ext.view().std_mask, StdModuleMask::NONE);

    let col_src = r#"
use std::collections::{BTreeMap, BTreeSet, VecDeque};

fn probe() -> usize {
    let m: BTreeMap<i32, i32> = BTreeMap::new();
    let s: BTreeSet<i32> = BTreeSet::new();
    let d: VecDeque<i32> = VecDeque::new();
    m.len() + s.len() + d.len()
}
"#;
    let col_ast = PodParser::parse_module(col_src).expect("parse collections_ext");
    let ext = col_ast.cold.pools().ext.view();
    assert!(ext.std_mask.contains(StdModuleMask::COLLECTIONS_EXT));
    assert!(ext.std_mask.contains(StdModuleMask::CORE_ALLOC));
    let struct_names: Vec<&str> = col_ast
        .structs
        .iter()
        .map(|s| col_ast.symbols.resolve(s.name))
        .collect();
    for expected in ["BTreeMap__i32__i32", "BTreeSet__i32", "VecDeque__i32"] {
        assert!(struct_names.contains(&expected), "missing `{}` in {:?}", expected, struct_names);
    }

    let mut cold = AstColdMeta::new();
    cold.pools_mut()
        .ext
        .apply_config(ExtConfigOp::SetStdMask(StdModuleMask::COLLECTIONS_EXT));
    assert_eq!(cold.ext.view().std_mask, StdModuleMask::COLLECTIONS_EXT);
    let _ = SymbolId::NONE;
}
