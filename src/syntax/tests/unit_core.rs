use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, Span, StmtId, TypeId};
use crate::syntax::expr::iter_fuse::*;
use crate::syntax::PodParser;

    #[test]
    fn test_parse_bom_attrs_inline_mod_use_drop_assert_and_param_borrows() {
        let src = "\u{feff}\
use crate::a::b::item;\n\
use crate::a::b::other as aliased;\n\
\n\
#[derive(Copy, Clone)]\n\
struct Guard {\n\
    fd: i32,\n\
}\n\
\n\
impl Drop for Guard {\n\
    fn drop(&mut self) {}\n\
}\n\
\n\
fn borrow_g(g: &Guard, v: &mut Vec<i32>, owned: Vec<i32>) -> i32 {\n\
    g.fd\n\
}\n\
\n\
fn top_add(x: i32) -> i32 {\n\
    x + 1\n\
}\n\
\n\
#[cfg(not(test))]\n\
fn prod_only() -> i32 {\n\
    1\n\
}\n\
\n\
#[cfg(test)]\n\
mod tests {\n\
    use super::top_add;\n\
    const BASE: i32 = 10;\n\
    struct LocalBox { v: i32 }\n\
    fn helper(x: i32) -> i32 {\n\
        let b = LocalBox { v: x + BASE };\n\
        b.v\n\
    }\n\
    #[test]\n\
    fn test_assertions() {\n\
        let a = helper(top_add(4));\n\
        assert!(a == 15);\n\
        assert_eq!(a, 15, \"must match\");\n\
        assert_ne!(a, 0);\n\
    }\n\
}\n";

        let table = PodParser::parse_module(src).expect("parse module with BOM and inline mod");
        assert!(table.struct_has_drop(0), "impl Drop must set struct_has_drop");
        assert!(!table.structs[0].is_copy, "impl Drop must force is_copy = false");

        let borrow_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "borrow_g")
            .unwrap();
        assert_eq!(table.param_borrow(borrow_idx, 0), Some(BorrowKind::Shared));
        assert_eq!(table.param_borrow(borrow_idx, 1), Some(BorrowKind::Mutable));
        assert_eq!(table.param_borrow(borrow_idx, 2), None);

        let prod_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "prod_only")
            .unwrap();
        assert!(!table.fn_attrs(prod_idx).is_cfg_test);

        let helper_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "tests::helper")
            .unwrap();
        assert!(!table.fn_attrs(helper_idx).is_test);
        assert!(table.fn_attrs(helper_idx).is_cfg_test);

        let test_idx = table
            .functions
            .iter()
            .position(|f| table.symbols.resolve(f.name) == "tests::test_assertions")
            .unwrap();
        assert!(table.fn_attrs(test_idx).is_test);
        assert!(table.fn_attrs(test_idx).is_cfg_test);

        assert!(table.constants.iter().any(|c| table.symbols.resolve(c.name) == "tests::BASE" && c.value == 10));
        assert!(table.imports.iter().any(|imp| {
            table.symbols.resolve(imp.module_name) == "a::b"
                && imp.item_name.map(|s| table.symbols.resolve(s)) == Some("item")
        }));
        assert!(table.imports.iter().any(|imp| {
            table.symbols.resolve(imp.module_name) == "a::b"
                && imp.item_name.map(|s| table.symbols.resolve(s)) == Some("aliased")
        }));
    }

    #[test]
    fn test_parse_m1_b2b_features_and_fused_iterators() {
        use crate::core::pod_ast::{ExprView, StmtView};
        use crate::core::{StmtId, TypeId, TypeKind};

        let src = r#"
use std::collections::HashMap;
use std::env::args;

struct Inner { val: i32 }
impl Inner {
    fn get_val(&self) -> i32 { self.val }
}
struct Outer {
    inner: Inner,
    buf: Vec<i32>,
}

fn id<T>(x: T) -> T { x }

fn make_pair(x: i32) -> (i32, i32) {
    (x, x + 1)
}

fn demo() -> i32 {
    let p = make_pair(10);
    let (a, b) = p;
    let (mut c, _) = (a + p.0, b + p.1);
    c += id::<i32>(1);

    let s = String::from("  42  ");
    let t = s.trim();
    let ok_sw = t.starts_with("4");
    let parsed = " 42 ".trim().parse::<i32>().unwrap_or(0);
    let msg = format!("c={}, ok={}, p={}", c, ok_sw, parsed);
    println!("{}", msg);

    let v = vec![0, 1, 2, 5];
    let s1 = v.iter().copied().filter(|x| x != 0).map(|x| 100 / x).sum();
    let s2 = v.iter().filter(|x| x != 0).filter(|x| 100 / x > 30).count();
    let s3 = v.iter().enumerate().filter(|(i, x)| i > 0 && x > 1).fold(0, |acc, (i, x)| acc + i + x);
    let v2 = v.iter().map(|x| x * 2).collect::<Vec<_>>();

    let mut sum_for = 0;
    for (i, x) in v2.iter().enumerate() {
        sum_for += i + x;
    }

    let mut m: HashMap<i32, i32> = HashMap::new();
    m.insert(1, 10);
    for (k, val) in &m {
        sum_for += k + val;
    }

    let o = Outer { inner: Inner { val: 7 }, buf: vec![3, 4] };
    let iv = o.inner.get_val();
    let blen = o.buf.len();
    let b0 = o.buf[0];

    let fs_res = std::fs::read_to_string("nonexistent.txt");
    let fs_ok = fs_res.is_ok();
    let cli_n = std::env::args().len();
    let cli_v = args().collect::<Vec<String>>();

    if fs_ok { cli_v.len() } else { s1 + s2 + s3 + sum_for + iv + blen + b0 + cli_n }
}
"#;
        let table = PodParser::parse_module(src).expect("M1-B2B showcase must parse cleanly");
        assert!(
            table.structs.iter().any(|s| table.symbols.resolve(s.name) == "__Tuple2_i32_i32"),
            "Expected synthetic __Tuple2_i32_i32 struct"
        );
        let demo_fn = table
            .functions
            .iter()
            .find(|f| table.symbols.resolve(f.name) == "demo")
            .expect("demo function");
        let make_pair_fn = table
            .functions
            .iter()
            .find(|f| table.symbols.resolve(f.name) == "make_pair")
            .expect("make_pair function");
        assert!(matches!(make_pair_fn.return_ty.classify(), TypeKind::Struct(_)));

        let mut saw_while = false;
        let mut saw_push_int = false;
        let mut saw_hm_cap = false;
        let mut saw_fs_read = false;
        let mut saw_cli_argc = false;
        let mut saw_cli_arg = false;
        let mut saw_str_trim = false;
        let mut saw_str_parse = false;
        let mut saw_inner_method = false;
        let mut saw_buf_len = false;
        for off in 0..demo_fn.stmt_len {
            if let Some((stmt, _)) = table.pod.stmt_node(StmtId(demo_fn.stmt_start + off)) {
                match stmt {
                    StmtView::While { .. } => saw_while = true,
                    StmtView::Expr(e) | StmtView::Let { init: e, .. } => {
                        if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(e) {
                            match table.symbols.resolve(callee) {
                                "__rux_push_int" => saw_push_int = true,
                                "__rux_hashmap_cap" => saw_hm_cap = true,
                                "__rux_fs_read_to_string" => saw_fs_read = true,
                                "__rux_cli_argc" => saw_cli_argc = true,
                                "__rux_str_trim" => saw_str_trim = true,
                                "__rux_str_parse_i32" => saw_str_parse = true,
                                "Inner::get_val" => saw_inner_method = true,
                                "Vec::len" => saw_buf_len = true,
                                _ => {}
                            }
                        } else if let Some((ExprView::Var(_), _)) = table.pod.expr_node(e) {
                            let _ = TypeId::STRING;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut idx = 0u32;
        while let Some((view, _)) = table.pod.expr_node(crate::core::ExprId(idx)) {
            if let ExprView::Call { callee, .. } = view {
                let cname = table.symbols.resolve(callee);
                if cname == "__rux_cli_arg" {
                    saw_cli_arg = true;
                } else if cname == "__rux_str_parse_i32" {
                    saw_str_parse = true;
                } else if cname == "__rux_str_trim" {
                    saw_str_trim = true;
                }
            }
            idx += 1;
        }
        assert!(saw_while, "Expected fused iterator & for-loop While statements");
        assert!(saw_push_int, "Expected format! builder __rux_push_int");
        assert!(saw_hm_cap, "Expected HashMap bucket loop __rux_hashmap_cap");
        assert!(saw_fs_read, "Expected std::fs::read_to_string -> __rux_fs_read_to_string");
        assert!(saw_cli_argc && saw_cli_arg, "Expected CLI args desugaring");
        assert!(saw_str_trim && saw_str_parse, "Expected .trim() and .parse::<i32>()");
        assert!(saw_inner_method && saw_buf_len, "Expected FieldAccess method resolution");
    }

    #[test]
    fn test_parse_hashmap_if_let_while_let_match_and_for_kv_string_bindings() {
        use crate::core::pod_ast::ExprView;

        let src = r#"
use std::collections::HashMap;

fn sum_patterns() -> i32 {
    let mut m: HashMap<String, String> = HashMap::new();
    m.insert(String::from("alpha"), String::from("  beta "));
    let mut acc = 0;
    let v = 10;
    if let Some(v) = m.get("alpha") {
        acc += v.len() as i32;
        if v.starts_with(" ") {
            acc += v.trim().len() as i32;
        }
    } else {
        acc += v;
    }
    let expr_len = if let Some(v) = m.get("alpha") { v.len() as i32 } else { 0 };
    acc += expr_len + v;

    let match_len = match m.get("alpha") {
        Some(v) => v.len() as i32,
        None => 0,
    };
    acc += match_len;

    for (kk, vv) in &m {
        acc += kk.len() as i32 + vv.len() as i32;
    }
    for (kk, vv) in m.iter() {
        acc += kk.len() as i32 + vv.len() as i32;
    }

    let mut vs: Vec<String> = Vec::new();
    vs.push(String::from("xyz"));
    while let Some(s) = vs.pop() {
        acc += s.len() as i32;
    }
    acc
}
"#;
        let table = PodParser::parse_module(src).expect("pattern String bindings must parse");
        let mut string_len_calls = 0usize;
        let mut trim_calls = 0usize;
        let mut hm_get_matches = 0usize;
        let mut wlet_cont_lets = 0usize;
        let mut idx = 0u32;
        while let Some((view, _)) = table.pod.expr_node(crate::core::ExprId(idx)) {
            match view {
                ExprView::Call { callee, .. } => {
                    let cname = table.symbols.resolve(callee);
                    assert!(
                        !cname.starts_with("Self::"),
                        "Unexpected unresolved method call `{}`",
                        cname
                    );
                    if cname == "String::len" {
                        string_len_calls += 1;
                    } else if cname == "__rux_str_trim" {
                        trim_calls += 1;
                    }
                }
                ExprView::Match { scrutinee, .. } => {
                    if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(scrutinee) {
                        if table.symbols.resolve(callee) == "HashMap::get" {
                            hm_get_matches += 1;
                        }
                    }
                }
                _ => {}
            }
            idx += 1;
        }
        let mut s_idx = 0u32;
        while let Some((stmt, _)) = table.pod.stmt_node(crate::core::StmtId(s_idx)) {
            if let crate::core::pod_ast::StmtView::Let { name, .. } = stmt {
                if table.symbols.resolve(name).starts_with("__wlet_cont_") {
                    wlet_cont_lets += 1;
                }
            }
            s_idx += 1;
        }
        assert!(
            string_len_calls >= 9,
            "Expected >= 9 String::len calls, got {}",
            string_len_calls
        );
        assert_eq!(trim_calls, 1);
        assert_eq!(hm_get_matches, 3, "Expected 3 single-pass HashMap::get matches");
        assert_eq!(wlet_cont_lets, 1, "Expected single-pass __wlet_cont loop lowering");
    }

    #[test]
    fn test_parse_expr_140_nested_parens_and_ops_no_stack_overflow() {
        let mut expr = String::from("1");
        for _ in 0..145 {
            expr = format!("({} + 1)", expr);
        }
        let mut neg_expr = String::from("1");
        for _ in 0..145 {
            neg_expr = format!("-({})", neg_expr);
        }
        let src = format!(
            "fn deep() -> i32 {{ let a = {}; let b = {}; a + b }}\n",
            expr, neg_expr
        );
        let table = PodParser::parse_module(&src).expect("145-level nested expr must parse on default stack");
        assert_eq!(table.functions.len(), 1);
    }

    #[test]
    fn test_parse_slice_param_local_and_non_copy_iter_chains() {
        let src = r#"
struct Guard { id: i32 }
impl Drop for Guard { fn drop(&mut self) {} }

fn sum_slice(s: &[i32]) -> i32 {
    return s.iter().copied().filter(|x| x > 0).map(|x| x * 2).sum();
}

fn sum_guards(gs: &[Guard]) -> i32 {
    let mut acc = 0;
    for g in gs.iter() {
        acc += g.id;
    }
    acc
}

fn driver(b: &[u8]) -> i32 {
    let mut xs = vec![-2, 3, 5];
    let local_s: &[i32] = &xs;
    let a = sum_slice(&xs) + local_s.iter().copied().sum();
    let mut gs: Vec<Guard> = Vec::new();
    gs.push(Guard { id: 7 });
    let c = sum_guards(&gs);
    let d = b.iter().copied().filter(|ch| ch > 97).count();
    let arr: [i32; 3] = [1, 2, 3];
    let e = arr.iter().copied().sum();
    a + c + d + e
}
"#;
        let table = PodParser::parse_module(src).expect("slice & non-copy iter must parse");
        assert!(
            !table.pod.exprs_iter_has_self_iter(&table),
            "No unfused `Self::iter` calls should remain"
        );
        for fname in ["sum_slice", "sum_guards", "driver"] {
            let f = table
                .functions
                .iter()
                .find(|f| table.symbols.resolve(f.name) == fname)
                .unwrap();
            let has_while = (0..f.stmt_len).any(|off| {
                matches!(
                    table.pod.stmt_node(StmtId(f.stmt_start + off)),
                    Some((StmtView::While { .. }, _))
                )
            });
            assert!(has_while, "Expected fused While loop in `{}`", fname);
        }
    }

    trait ExprScanExt {
        fn exprs_iter_has_self_iter(&self, table: &crate::core::pod_ast::AstTable) -> bool;
    }
    impl ExprScanExt for crate::core::pod_ast::PodPool {
        fn exprs_iter_has_self_iter(&self, table: &crate::core::pod_ast::AstTable) -> bool {
            for f in &table.functions {
                for off in 0..f.stmt_len {
                    if let Some((StmtView::Expr(e) | StmtView::Return(e) | StmtView::Let { init: e, .. }, _)) =
                        self.stmt_node(StmtId(f.stmt_start + off))
                    {
                        if let Some((ExprView::Call { callee, .. }, _)) = self.expr_node(e) {
                            if table.symbols.resolve(callee) == "Self::iter" {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }
    }

    #[test]
    fn test_emit_fused_iter_plan_builds_single_while_loop() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let coll = table.symbols.intern("nums");
        let idx = table.symbols.intern("__idx");
        let cur = table.symbols.intern("__cur");
        let end = table.symbols.intern("__end");
        let item = table.symbols.intern("__it");
        let acc = table.symbols.intern("__acc");
        let enum_idx = table.symbols.intern("__eidx");
        let out_v = table.symbols.intern("__out");
        let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
        let it_v = table.pod.push_expr(ExprView::Var(item), sp);
        let pred = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Gt, lhs: it_v, rhs: zero },
            sp,
        );
        let one = table.pod.push_expr(ExprView::IntLit(1), sp);
        let mapped = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Add, lhs: it_v, rhs: one },
            sp,
        );

        let plan_sum = IterFusionPlan {
            coll_sym: coll,
            source_kind: IterSourceKind::Vec(TypeId::I32),
            idx_sym: idx,
            cur_sym: cur,
            end_sym: end,
            item_sym: item,
            stages: vec![
                IterStage::Copied,
                IterStage::Enumerate { idx_sym: enum_idx },
                IterStage::Filter { elem_sym: item, pred_expr: pred },
                IterStage::Map { elem_sym: item, map_expr: mapped, out_ty: TypeId::I32 },
            ],
            terminal: IterTerminal::Sum { acc_sym: acc },
            span: sp,
        };
        let mut stmts = Vec::new();
        let _res = emit_fused_iter_plan(&mut table, &plan_sum, &mut stmts);
        let while_stmt = stmts.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).expect("expected while loop");
        // Verify Filter precedes Map (nested IfStmt encloses Map Let + Sum Assign)
        let mut saw_if = false;
        for off in 0..while_stmt.1 {
            if let Some((StmtView::IfStmt { then_start, then_len, .. }, _)) =
                table.pod.stmt_node(StmtId(while_stmt.0 + off))
            {
                saw_if = true;
                assert!(then_len >= 2, "Map + Sum must execute inside Filter IfStmt");
                assert!(matches!(
                    table.pod.stmt_node(StmtId(then_start)),
                    Some((StmtView::Let { .. }, _))
                ));
            }
        }
        assert!(saw_if, "Filter must emit nested IfStmt");

        let acc2 = table.symbols.intern("__acc2");
        let fold_step = table.pod.push_expr(ExprView::IntLit(2), sp);
        for (src_kind, term) in [
            (IterSourceKind::Slice, IterTerminal::Count { acc_sym: acc2 }),
            (IterSourceKind::Vec(TypeId::I32), IterTerminal::CollectVec { out_sym: out_v, elem_ty: TypeId::I32 }),
            (
                IterSourceKind::Slice,
                IterTerminal::Fold {
                    acc_sym: acc2,
                    acc_ty: TypeId::I32,
                    elem_sym: item,
                    init_expr: zero,
                    step_expr: fold_step,
                },
            ),
        ] {
            let p = IterFusionPlan {
                source_kind: src_kind,
                terminal: term,
                stages: vec![],
                ..plan_sum.clone()
            };
            let mut out = Vec::new();
            let _ = emit_fused_iter_plan(&mut table, &p, &mut out);
            assert!(out.iter().any(|(s, _)| matches!(s, StmtView::While { .. })));
        }
    }

    #[test]
    fn test_iter_multi_filter_short_circuit_and_non_copy_elem_borrow() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let coll = table.symbols.intern("items");
        let idx = table.symbols.intern("__i");
        let cur = table.symbols.intern("__c");
        let end = table.symbols.intern("__e");
        let item = table.symbols.intern("__v");
        let acc = table.symbols.intern("__cnt");
        let v_expr = table.pod.push_expr(ExprView::Var(item), sp);
        let z = table.pod.push_expr(ExprView::IntLit(0), sp);
        let pred1 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs: v_expr, rhs: z }, sp);
        let ten = table.pod.push_expr(ExprView::IntLit(10), sp);
        let pred2 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Lt, lhs: v_expr, rhs: ten }, sp);

        let plan = IterFusionPlan {
            coll_sym: coll,
            source_kind: IterSourceKind::Vec(TypeId::I32),
            idx_sym: idx,
            cur_sym: cur,
            end_sym: end,
            item_sym: item,
            stages: vec![
                IterStage::Filter { elem_sym: item, pred_expr: pred1 },
                IterStage::Filter { elem_sym: item, pred_expr: pred2 },
            ],
            terminal: IterTerminal::Count { acc_sym: acc },
            span: sp,
        };
        let mut stmts = Vec::new();
        let _ = emit_fused_iter_plan(&mut table, &plan, &mut stmts);
        let (w_start, w_len) = stmts.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).unwrap();
        let outer_if = (0..w_len).find_map(|off| match table.pod.stmt_node(StmtId(w_start + off)) {
            Some((StmtView::IfStmt { cond, then_start, then_len, .. }, _)) => Some((cond, then_start, then_len)),
            _ => None,
        }).expect("outer filter IfStmt");
        assert_eq!(outer_if.0, pred1);
        assert_eq!(outer_if.2, 1);
        let inner_if = table.pod.stmt_node(StmtId(outer_if.1)).expect("inner filter IfStmt");
        assert!(matches!(inner_if.0, StmtView::IfStmt { cond, .. } if cond == pred2));

        // Verify non-Copy String collection iteration wraps element in `__elem_borrow`.
        let mut str_out = Vec::new();
        let var_s = table.symbols.intern("s");
        emit_for_collection_loop(
            &mut table,
            coll,
            IterSourceKind::Vec(TypeId::STRING),
            var_s,
            idx,
            cur,
            end,
            vec![],
            sp,
            sp,
            &mut str_out,
        );
        let (sw, slen) = str_out.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).unwrap();
        let saw_elem_borrow = (0..slen).any(|off| {
            if let Some((StmtView::Let { init, .. }, _)) = table.pod.stmt_node(StmtId(sw + off)) {
                if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(init) {
                    return table.symbols.resolve(callee) == "__elem_borrow";
                }
            }
            false
        });
        assert!(saw_elem_borrow, "Expected __elem_borrow call for non-Copy Vec<String> element");
    }

    #[test]
    fn test_filter_then_enumerate_uses_independent_counter() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let coll = table.symbols.intern("xs");
        let idx = table.symbols.intern("__it_i");
        let cur = table.symbols.intern("__it_c");
        let end = table.symbols.intern("__it_e");
        let item = table.symbols.intern("__it_v");
        let f_sym = table.symbols.intern("x");
        let e_sym = table.symbols.intern("i");
        let acc = table.symbols.intern("__sum");

        let fv = table.pod.push_expr(ExprView::Var(f_sym), sp);
        let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
        let pred = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Gt, lhs: fv, rhs: zero },
            sp,
        );
        let plan = IterFusionPlan {
            coll_sym: coll,
            source_kind: IterSourceKind::Vec(TypeId::I32),
            idx_sym: idx,
            cur_sym: cur,
            end_sym: end,
            item_sym: item,
            stages: vec![
                IterStage::Copied,
                IterStage::Filter { elem_sym: f_sym, pred_expr: pred },
                IterStage::Enumerate { idx_sym: e_sym },
            ],
            terminal: IterTerminal::Sum { acc_sym: acc },
            span: sp,
        };
        let mut out = Vec::new();
        let _ = emit_fused_iter_plan(&mut table, &plan, &mut out);
        let has_pre_loop_cnt = out.iter().any(|(s, _)| match *s {
            StmtView::Let { name, mutable: true, ty: TypeId::I32, .. } => {
                table.symbols.resolve(name).starts_with("__enum_cnt_")
            }
            _ => false,
        });
        assert!(has_pre_loop_cnt, "Expected pre-loop counter for Enumerate after Filter");

        let (w_start, w_len) = out.iter().find_map(|(s, _)| match *s {
            StmtView::While { body_start, body_len, .. } => Some((body_start, body_len)),
            _ => None,
        }).unwrap();
        let filter_if = (0..w_len).find_map(|off| match table.pod.stmt_node(StmtId(w_start + off)) {
            Some((StmtView::IfStmt { cond, then_start, then_len, .. }, _)) if cond == pred => {
                Some((then_start, then_len))
            }
            _ => None,
        }).expect("Filter IfStmt");
        let mut saw_cnt_assign_inside_filter = false;
        for off in 0..filter_if.1 {
            if let Some((StmtView::Assign { target, .. }, _)) =
                table.pod.stmt_node(StmtId(filter_if.0 + off as u32))
            {
                if table.symbols.resolve(target).starts_with("__enum_cnt_") {
                    saw_cnt_assign_inside_filter = true;
                }
            }
        }
        assert!(
            saw_cnt_assign_inside_filter,
            "Enumerate counter increment must occur inside Filter IfStmt body"
        );
    }
