//! Wave B2 parser and frontend lowering tests: GATs, HRTBs, real closure
//! environments (`Fn`/`FnMut`/`FnOnce`), general tuples, and `fn(...)` pointers.

use crate::core::cold_meta::{TraitExtKey};
use crate::core::cold_meta::{CaptureMode, ClosureFnKind, GenericParamKind};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{StmtId, SymbolId, TypeId, TypeKind};
use crate::syntax::PodParser;

#[test]
fn test_b2_gat_parsing_where_and_projections() {
    let src = r#"
trait LendingIter {
    type Item<'a> where Self: 'a;
    fn tag(&self) -> i32 { 1 }
}

trait Wrapper {
    type Wrap<'a, U> where Self: 'a;
}

struct Bag {
    v: i32,
}

impl LendingIter for Bag {
    type Item<'a> = &'a i32 where Self: 'a;
}

impl Wrapper for Bag {
    type Wrap<'a, U> = Vec<U> where Self: 'a;
}

fn use_proj<T: LendingIter>(x: <T as LendingIter>::Item<'static>) -> i32 {
    let _ = x;
    1
}

fn use_wrap_proj(x: <Bag as Wrapper>::Wrap<'static, i64>) -> usize {
    x.len()
}

impl Bag {
    fn self_proj(&self, v: Self::Wrap<'static, i32>) -> usize {
        v.len()
    }
}
"#;
    let table = PodParser::parse_module(src).expect("GAT traits, impls, and projections must parse");

    let lending_trait = table
        .traits
        .iter()
        .find(|t| table.symbols.resolve(t.name) == "LendingIter")
        .expect("LendingIter trait");
    let trait_idx = table
        .traits
        .iter()
        .position(|t| t.name == lending_trait.name)
        .expect("trait idx");
    let trait_ext = table
        .cold
        .find_trait_ext(TraitExtKey::Index(trait_idx as u32))
        .expect("TraitDefExt");
    let item_spec = trait_ext
        .assoc_types
        .iter()
        .find(|a| table.symbols.resolve(a.name) == "Item")
        .expect("Item GAT");
    assert_eq!(item_spec.generic_params.len(), 1);
    assert_eq!(item_spec.generic_params[0].kind, GenericParamKind::Lifetime);
    assert!(!item_spec.where_clauses.is_empty());

    let wrapper_trait_idx = table
        .traits
        .iter()
        .position(|t| table.symbols.resolve(t.name) == "Wrapper")
        .expect("Wrapper trait");
    let wrapper_ext = table
        .cold
        .find_trait_ext(TraitExtKey::Index(wrapper_trait_idx as u32))
        .expect("Wrapper TraitDefExt");
    let wrap_spec = &wrapper_ext.assoc_types[0];
    assert_eq!(wrap_spec.generic_params.len(), 2);
    assert_eq!(wrap_spec.generic_params[0].kind, GenericParamKind::Lifetime);
    assert_eq!(wrap_spec.generic_params[1].kind, GenericParamKind::Type);

    let has_impl_gat_with_where = table.cold.pools().trait_impl_exts.iter().any(|ext| {
        table.symbols.resolve(ext.trait_name) == "LendingIter"
            && ext.assoc_types.iter().any(|a| {
                table.symbols.resolve(a.name) == "Item"
                    && a.generic_params.len() == 1
                    && a.assigned_ty.is_some()
                    && !a.where_clauses.is_empty()
            })
    });
    assert!(has_impl_gat_with_where, "expected impl GAT with trailing where clause");

    let has_proj_with_gat_args = table
        .cold
        .pools().assoc_projs
        .iter()
        .any(|p| table.symbols.resolve(p.assoc_name) == "Wrap" && p.gat_args == [TypeId::I64]);
    assert!(has_proj_with_gat_args, "expected AssocTypeProjMeta with gat_args");

    let self_proj_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "Bag::self_proj")
        .expect("Bag::self_proj");
    assert!(
        matches!(self_proj_fn.params[1].1.classify(), TypeKind::Vec(TypeId::I32)),
        "expected Self::Wrap<'static, i32> to resolve to Vec<i32>"
    );
}

#[test]
fn test_b2_hrtb_trait_bounds_and_where_predicates() {
    let src = r#"
trait BorrowView<'a> {
    fn view(&self) -> i32;
}

fn with_where_hrtb<F>(f: F) -> i32
where
    for<'a, 'b> F: Fn(&'a i32) -> &'b i32,
{
    1
}

fn with_inline_hrtb<F: for<'a> Fn(&'a i32) -> i32>(f: F) -> i32 {
    2
}

fn with_trait_hrtb<T>(t: T) -> i32
where
    for<'a> T: BorrowView<'a>,
{
    3
}
"#;
    let table = PodParser::parse_module(src).expect("HRTB bounds and where clauses must parse");

    let where_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "with_where_hrtb")
        .expect("with_where_hrtb");
    let where_meta = table
        .cold
        .fn_trait_bounds(where_idx)
        .expect("with_where_hrtb bounds");
    assert_eq!(where_meta.where_clauses.len(), 1);
    assert_eq!(where_meta.where_clauses[0].hrtb_lifetimes.len(), 2);
    assert_eq!(
        where_meta.where_clauses[0].bounds[0].higher_ranked_lifetimes.len(),
        2
    );

    let inline_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "with_inline_hrtb")
        .expect("with_inline_hrtb");
    let inline_meta = table
        .cold
        .fn_trait_bounds(inline_idx)
        .expect("with_inline_hrtb bounds");
    assert_eq!(
        inline_meta.generic_params[0].bounds[0]
            .higher_ranked_lifetimes
            .len(),
        1
    );

    let trait_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "with_trait_hrtb")
        .expect("with_trait_hrtb");
    let trait_meta = table
        .cold
        .fn_trait_bounds(trait_idx)
        .expect("with_trait_hrtb bounds");
    assert_eq!(trait_meta.where_clauses[0].hrtb_lifetimes.len(), 1);
    assert_eq!(
        trait_meta.where_clauses[0].bounds[0]
            .higher_ranked_lifetimes
            .len(),
        1
    );
}

#[test]
fn test_b2_real_closure_capture_modes_all_types_and_traits() {
    let src = r#"
use std::collections::HashMap;

struct Point { x: i32, y: i32 }
enum Mode { Fast, Slow(i32) }

fn consume_vec(v: Vec<i32>) -> usize {
    v.len()
}

fn demo() -> i32 {
    let a: i32 = 10;
    let b: f64 = 2.5;
    let pt = Point { x: 1, y: 2 };
    let mode = Mode::Slow(3);
    let arr: [i32; 2] = [4, 5];
    let tup = (6, 7.0);
    let mut vec_vals: Vec<i32> = Vec::new();
    vec_vals.push(8);
    let mut map: HashMap<String, i32> = HashMap::new();
    map.insert(String::from("k"), 9);
    let s = String::from("hello");
    let s_ref: &String = &s;
    let mut mut_target: i32 = 11;
    let m_ref: &mut i32 = &mut mut_target;
    let raw_p: *mut i32 = &raw mut mut_target;

    let c_read = |d: i32| -> i32 {
        let _ = b;
        let _ = raw_p;
        let _ = tup.0;
        let _ = mode;
        let _ = s_ref.len();
        a + pt.x + arr[0] + vec_vals.len() as i32 + map.len() as i32 + d
    };
    let r0 = c_read(1);

    let mut count: i32 = 0;
    let mut c_mut = || {
        count += 1;
        vec_vals.push(count);
        *m_ref += 1;
    };
    c_mut();

    let s_move = String::from("moved");
    let vec_consume = vec![1, 2, 3];
    let c_once = || -> usize {
        let n = consume_vec(vec_consume);
        n
    };
    let r1 = c_once();

    let c_move_fn = move || -> usize {
        s_move.len()
    };
    let r2 = c_move_fn();

    r0 + r1 as i32 + r2 as i32
}
"#;
    let table = PodParser::parse_module(src).expect("real closures across types must parse");
    let closures = table.cold.pools().closures;
    assert_eq!(closures.len(), 4, "expected 4 ClosureMeta records");

    let c_read = &closures[0];
    assert_eq!(c_read.fn_kind, ClosureFnKind::Fn);
    assert!(c_read.env_struct_idx.is_some());
    assert!(!c_read.captures.is_empty());
    assert!(
        c_read.captures.iter().all(|c| c.mode == CaptureMode::ByRef),
        "read-only closure captures must all be ByRef"
    );
    assert_ne!(c_read.call_fn_name, SymbolId::NONE);
    assert_ne!(c_read.call_mut_fn_name, SymbolId::NONE);
    assert_ne!(c_read.call_once_fn_name, SymbolId::NONE);

    let c_mut = &closures[1];
    assert_eq!(c_mut.fn_kind, ClosureFnKind::FnMut);
    assert_eq!(c_mut.call_fn_name, SymbolId::NONE);
    assert_ne!(c_mut.call_mut_fn_name, SymbolId::NONE);
    assert_ne!(c_mut.call_once_fn_name, SymbolId::NONE);
    assert!(
        c_mut.captures.iter().any(|c| c.mode == CaptureMode::ByMutRef),
        "mutating closure must infer CaptureMode::ByMutRef"
    );

    let c_once = &closures[2];
    assert_eq!(c_once.fn_kind, ClosureFnKind::FnOnce);
    assert_eq!(c_once.call_fn_name, SymbolId::NONE);
    assert_eq!(c_once.call_mut_fn_name, SymbolId::NONE);
    assert!(
        c_once.captures.iter().any(|c| c.mode == CaptureMode::ByMove),
        "consuming non-Copy closure must infer CaptureMode::ByMove"
    );

    let c_move_fn = &closures[3];
    assert!(c_move_fn.is_move);
    assert!(c_move_fn.captures.iter().all(|c| c.mode == CaptureMode::ByMove));
    assert_eq!(c_move_fn.fn_kind, ClosureFnKind::Fn);

    let env0_sym = c_read.env_struct_name;
    let trait_names_for_env0: Vec<&str> = table
        .trait_impls
        .iter()
        .filter(|ti| ti.struct_name == env0_sym)
        .map(|ti| table.symbols.resolve(ti.trait_name))
        .collect();
    assert!(trait_names_for_env0.contains(&"Fn"));
    assert!(trait_names_for_env0.contains(&"FnMut"));
    assert!(trait_names_for_env0.contains(&"FnOnce"));

    let demo_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "demo")
        .expect("demo");
    let mut closure_expr_count = 0usize;
    for i in 0..demo_fn.stmt_len {
        if let Some((StmtView::Let { init, .. }, _)) =
            table.pod.stmt_node(StmtId(demo_fn.stmt_start + i))
        {
            if let Some((ExprView::Closure { .. }, _)) = table.pod.expr_node(init) {
                closure_expr_count += 1;
            }
        }
    }
    assert_eq!(closure_expr_count, 4, "expected 4 ExprView::Closure nodes");
}

#[test]
fn test_b2_closure_fn_ptr_coercion_hof_and_iter_fuse_regression() {
    let src = r#"
fn apply<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {
    f(x)
}

fn test_hof_and_iter() -> i32 {
    let f: fn(i32, i32) -> i32 = |a, b| a + b;
    let s = f(3, 4);

    let bias: i32 = 5;
    let h = apply(|x| x + bias, 10);

    let v = vec![1, 2, 3, 4, 5];
    let fused: i32 = v.iter().map(|x| x * 2).filter(|x| *x > 4).sum();

    s + h + fused
}
"#;
    let table = PodParser::parse_module(src).expect("fn ptr coercion, HOF, and iter_fuse must parse");

    let zero_cap = table
        .cold
        .pools().closures
        .iter()
        .find(|c| c.captures.is_empty() && c.fn_ptr_adapter_name != SymbolId::NONE)
        .expect("zero-capture fn-ptr coercible closure");
    assert_ne!(zero_cap.fn_ptr_adapter_name, SymbolId::NONE);

    let apply_mono = table
        .functions
        .iter()
        .find(|f| {
            let name = table.symbols.resolve(f.name);
            name.starts_with("apply__mono") && name.contains("__ClosureEnv_")
        })
        .expect("monomorphized apply::<__ClosureEnv_N>");
    let mut called_closure_method = false;
    for i in 0..apply_mono.stmt_len {
        if let Some((stmt, _)) = table.pod.stmt_node(StmtId(apply_mono.stmt_start + i)) {
            let expr = match stmt {
                StmtView::Return(e) | StmtView::Expr(e) => Some(e),
                _ => None,
            };
            if let Some(eid) = expr {
                if let Some((ExprView::Call { callee, .. }, _)) = table.pod.expr_node(eid) {
                    if table.symbols.resolve(callee).contains("__ClosureEnv_") {
                        called_closure_method = true;
                    }
                }
            }
        }
    }
    assert!(
        called_closure_method,
        "expected HOF `f(x)` to lower to `__ClosureEnv_N::call(&f, x)`"
    );

    let test_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "test_hof_and_iter")
        .expect("test_hof_and_iter");
    let has_while = (0..test_fn.stmt_len).any(|i| {
        matches!(
            table.pod.stmt_node(StmtId(test_fn.stmt_start + i)),
            Some((StmtView::While { .. }, _))
        )
    });
    assert!(
        has_while,
        "iter_fuse single-loop optimization must remain intact for Vec::iter().map().filter().sum()"
    );
}

#[test]
fn test_b2_general_tuples_and_fn_pointers() {
    let src = r#"
fn add(a: i32, b: i32) -> i32 {
    a + b
}

unsafe fn read_raw(p: *mut i32) -> i32 {
    *p
}

fn call_cb(cb: fn(i32, i32) -> i32, x: i32, y: i32) -> i32 {
    cb(x, y)
}

fn use_hrtb_ptr(cb: for<'a> fn(&'a i32) -> i32, v: &i32) -> i32 {
    cb(v)
}

fn tuple_and_fnptr_demo() -> i32 {
    let single = (42,);
    let pair: (i32, f64) = (1, 2.5);
    let triple: (i32, &str, bool) = (10, "ok", true);
    let (mut x, _s, flag) = triple;
    if flag {
        x += single.0 + pair.0;
    }

    let op: fn(i32, i32) -> i32 = add;
    let r1 = op(x, 3);
    let r2 = call_cb(add, 4, 5);
    let ops = (op, add);
    let r3 = (ops.0)(1, 2);

    let raw_cb: unsafe fn(*mut i32) -> i32 = read_raw;
    let mut local = 9;
    let r4 = unsafe { raw_cb(&raw mut local) };

    r1 + r2 + r3 + r4
}
"#;
    let table = PodParser::parse_module(src).expect("general tuples and fn pointers must parse");

    assert!(
        table.cold.pools().tuples.iter().any(|t| t.elem_types == [TypeId::I32]),
        "expected 1-tuple (i32,) TupleMeta"
    );
    assert!(
        table.cold.pools().tuples.iter().any(|t| t.elem_types == [TypeId::I32, TypeId::F64]),
        "expected 2-tuple (i32, f64) TupleMeta"
    );
    assert!(
        table
            .cold
            .pools().tuples
            .iter()
            .any(|t| t.elem_types == [TypeId::I32, TypeId::STR, TypeId::BOOL]),
        "expected 3-tuple (i32, &str, bool) TupleMeta"
    );
    assert!(
        table.structs.iter().all(|s| !table.symbols.resolve(s.name).starts_with("__Tuple2_")),
        "legacy __Tuple2_ structs must no longer be generated"
    );

    assert!(
        table
            .cold
            .pools().fn_ptrs
            .iter()
            .any(|s| s.param_types == [TypeId::I32, TypeId::I32] && s.return_ty == TypeId::I32),
        "expected fn(i32, i32) -> i32 signature"
    );
    assert!(
        table.cold.pools().fn_ptrs.iter().any(|s| s.is_unsafe),
        "expected unsafe fn(...) signature"
    );
    assert!(
        table.cold.pools().fn_ptrs.iter().any(|s| s.hrtb_lifetimes.len() == 1),
        "expected for<'a> fn(...) HRTB lifetimes"
    );

    let demo = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "tuple_and_fnptr_demo")
        .expect("tuple_and_fnptr_demo");
    let mut saw_tuple_lit = false;
    let mut fn_ptr_calls = 0usize;
    for i in 0..demo.stmt_len {
        if let Some((StmtView::Let { init, .. }, _)) = table.pod.stmt_node(StmtId(demo.stmt_start + i))
        {
            if let Some((view, _)) = table.pod.expr_node(init) {
                match view {
                    ExprView::TupleLit { .. } => saw_tuple_lit = true,
                    ExprView::FnPtrCall { .. } => fn_ptr_calls += 1,
                    ExprView::UnsafeBlock(inner) => {
                        if let Some((ExprView::FnPtrCall { .. }, _)) = table.pod.expr_node(inner) {
                            fn_ptr_calls += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(saw_tuple_lit, "expected ExprView::TupleLit");
    assert!(
        fn_ptr_calls >= 2,
        "expected at least 2 ExprView::FnPtrCall sites (op(...) and raw_cb(...)), got {}",
        fn_ptr_calls
    );
}
