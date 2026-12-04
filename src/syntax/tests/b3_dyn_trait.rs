//! Wave B3 parser and frontend lowering tests: `dyn Trait` types, 16B fat pointers,
//! unsize coercion (`DynCoerce`), on-demand `VTableMeta` + drop/scalar thunks,
//! and dynamic method dispatch (`DynCall`).

use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, StmtId, TypeId};
use crate::syntax::PodParser;

fn collect_all_exprs(table: &crate::core::pod_ast::AstTable, fn_name: &str) -> Vec<ExprView> {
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
            }
            | ExprView::FnPtrCall {
                list_start,
                arg_count,
                ..
            } => {
                if let ExprView::FnPtrCall { fn_expr, .. } = view {
                    walk_expr(table, fn_expr, out);
                }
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
            _ => {}
        }
    }

    let f = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == fn_name)
        .unwrap_or_else(|| panic!("missing function `{}`", fn_name));
    let mut out = Vec::new();
    for i in 0..f.stmt_len as u32 {
        walk_stmt(table, StmtId(f.stmt_start + i), &mut out);
    }
    out
}

#[test]
fn test_b3_dyn_trait_type_parsing_bounds_lifetimes_and_fat_ptrs() {
    let src = r#"
trait Plain {}
trait Mapper<T> {
    type Output;
    fn map(&self, v: T) -> Self::Output;
}

struct Bag {
    x: i32,
}

struct FatHolder {
    shared_obj: &dyn Plain,
    mut_obj: &mut dyn Mapper<i32, Output = i64>,
    tag: i32,
}

fn check_params<'a>(
    a: &'a dyn Plain,
    b: &'a mut dyn Plain,
    c: *const dyn Plain,
    d: *mut dyn Plain,
    e: &(dyn Mapper<i32, Output = i64> + Send + Sync),
    f: &(dyn Plain + 'static),
    plain_ref: &Bag,
    plain_slice: &[u8],
    plain_str: &str,
    plain_arr: [i32; 3],
) -> i32 {
    let _ = a;
    let _ = b;
    let _ = c;
    let _ = d;
    let _ = e;
    let _ = f;
    let _ = plain_ref;
    let _ = plain_slice;
    let _ = plain_str;
    let _ = plain_arr;
    0
}
"#;
    let table = PodParser::parse_module(src).expect("dyn Trait type variants must parse");
    let fn_def = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "check_params")
        .expect("check_params fn");

    assert!(fn_def.params[0].1.is_dyn_fat_ptr(), "&dyn Plain must be fat ptr");
    assert_eq!(fn_def.params[0].1.borrow_kind(), Some(BorrowKind::Shared));
    assert!(fn_def.params[1].1.is_dyn_fat_ptr(), "&mut dyn Plain must be fat ptr");
    assert_eq!(fn_def.params[1].1.borrow_kind(), Some(BorrowKind::Mutable));
    assert!(fn_def.params[2].1.is_dyn_fat_ptr(), "*const dyn Plain must be fat ptr");
    assert!(fn_def.params[2].1.is_raw_ptr());
    assert!(fn_def.params[3].1.is_dyn_fat_ptr(), "*mut dyn Plain must be fat ptr");
    assert!(fn_def.params[3].1.is_raw_ptr());
    assert!(fn_def.params[4].1.is_dyn_fat_ptr());
    assert!(fn_def.params[5].1.is_dyn_fat_ptr());

    // Ensure non-dyn references, slices, str, and arrays remain untouched.
    assert!(!fn_def.params[6].1.is_dyn_fat_ptr());
    assert!(!fn_def.params[7].1.is_dyn_fat_ptr());
    assert!(!fn_def.params[8].1.is_dyn_fat_ptr());
    assert!(!fn_def.params[9].1.is_dyn_fat_ptr());

    let mapper_dyn_ty = fn_def.params[4].1.strip_one_ref();
    let mapper_spec = &table.cold.pools().dyn_traits[mapper_dyn_ty.dyn_trait_idx().unwrap() as usize];
    assert_eq!(table.symbols.resolve(mapper_spec.trait_name), "Mapper");
    assert_eq!(mapper_spec.trait_args, vec![TypeId::I32]);
    assert_eq!(mapper_spec.assoc_bindings.len(), 1);
    assert_eq!(table.symbols.resolve(mapper_spec.assoc_bindings[0].name), "Output");
    assert_eq!(mapper_spec.assoc_bindings[0].ty, TypeId::I64);
    let bounds_strs: Vec<&str> = mapper_spec
        .auto_bounds
        .iter()
        .map(|&s| table.symbols.resolve(s))
        .collect();
    assert_eq!(bounds_strs, vec!["Send", "Sync"]);

    let lt_dyn_ty = fn_def.params[5].1.strip_one_ref();
    let lt_spec = &table.cold.pools().dyn_traits[lt_dyn_ty.dyn_trait_idx().unwrap() as usize];
    assert_eq!(
        lt_spec.lifetime_bound.map(|s| table.symbols.resolve(s)),
        Some("'static")
    );

    let holder = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "FatHolder")
        .expect("FatHolder struct");
    assert_eq!(holder.fields[0].slot_index, 0);
    assert_eq!(holder.fields[1].slot_index, 4);
    assert_eq!(holder.fields[2].slot_index, 8);
    assert_eq!(holder.total_slots, 9);
}

#[test]
fn test_b3_unsize_coercion_all_positions_and_vtable_slot_order() {
    let src = r#"
trait Animal {
    fn legs(&self) -> i32;
    fn speak(&self, mul: i32) -> i32 {
        self.legs() * mul
    }
    fn bump(&mut self, delta: i32) -> i32;
}

struct Dog {
    base: i32,
    extra: i64,
}

impl Animal for Dog {
    fn legs(&self) -> i32 {
        4
    }
    fn bump(&mut self, delta: i32) -> i32 {
        self.base = self.base + delta;
        self.base
    }
}

struct Kennel {
    resident: &dyn Animal,
}

fn accept_animal(a: &dyn Animal) -> i32 {
    a.speak(3)
}

fn return_implicit(d: &Dog) -> &dyn Animal {
    d
}

fn return_explicit(d: &Dog) -> &dyn Animal {
    return d;
}

fn exercise_all(flag: bool) -> i32 {
    let mut d = Dog { base: 10, extra: 2 };
    let r_let: &dyn Animal = &d;
    let r_cast = (&d) as &dyn Animal;
    let r_if: &dyn Animal = if flag { &d } else { return_implicit(&d) };
    let k = Kennel { resident: &d };
    let s1 = accept_animal(&d);
    let mut mut_d = Dog { base: 5, extra: 1 };
    let r_mut: &mut dyn Animal = &mut mut_d;
    let b = r_mut.bump(7);
    let p_const = (&raw const d) as *const dyn Animal;
    let _ = p_const;
    r_let.legs() + r_cast.speak(2) + r_if.legs() + k.resident.legs() + s1 + b + return_explicit(&d).legs()
}
"#;
    let table = PodParser::parse_module(src).expect("unsize coercions must parse cleanly");

    // Verify default method `Dog::speak` was monomorphized on demand while overridden `legs` / `bump` stayed intact.
    assert!(
        table.functions.iter().any(|f| table.symbols.resolve(f.name) == "Dog::speak"),
        "expected omitted trait default method Dog::speak to be monomorphized"
    );

    let dog_idx = table
        .structs
        .iter()
        .position(|s| table.symbols.resolve(s.name) == "Dog")
        .expect("Dog struct");
    let dog_ty = TypeId::struct_type(dog_idx as u32);
    let dog_vt = table
        .cold
        .pools()
        .vtable_specs
        .iter()
        .find(|v| v.concrete_ty == dog_ty)
        .expect("Dog VTableMeta");
    assert_eq!(table.symbols.resolve(dog_vt.trait_name), "Animal");
    assert_eq!(dog_vt.concrete_size, table.structs[dog_idx].size_bytes);
    assert_eq!(dog_vt.concrete_align, table.structs[dog_idx].align_bytes.max(1));
    assert!(dog_vt.drop_fn_name.is_none(), "POD Dog must have drop_fn_name = None");

    let vt_methods: Vec<&str> = dog_vt
        .method_fn_names
        .iter()
        .map(|&s| table.symbols.resolve(s))
        .collect();
    assert_eq!(
        vt_methods,
        vec!["Dog::legs", "Dog::speak", "Dog::bump"],
        "vtable methods must follow exact trait declaration slot order"
    );

    for fname in ["return_implicit", "return_explicit"] {
        let exprs = collect_all_exprs(&table, fname);
        assert!(
            exprs.iter().any(|e| matches!(e, ExprView::DynCoerce { is_mut: false, .. })),
            "expected DynCoerce in return of `{}`",
            fname
        );
    }

    let ex_exprs = collect_all_exprs(&table, "exercise_all");
    let mut_coerces = ex_exprs
        .iter()
        .filter(|e| matches!(e, ExprView::DynCoerce { is_mut: true, .. }))
        .count();
    let shared_coerces = ex_exprs
        .iter()
        .filter(|e| matches!(e, ExprView::DynCoerce { is_mut: false, .. }))
        .count();
    assert!(mut_coerces >= 1, "expected mutable DynCoerce");
    assert!(shared_coerces >= 5, "expected shared DynCoerce for let/as/if/struct/arg, got {}", shared_coerces);
}

#[test]
fn test_b3_vtable_drop_in_place_and_scalar_thunk_on_demand() {
    let src = r#"
trait Val {
    fn val(&self) -> i32;
}

struct Pod {
    a: i32,
}
impl Val for Pod {
    fn val(&self) -> i32 { self.a }
}

struct DirectDrop {
    a: i32,
}
impl Drop for DirectDrop {
    fn drop(&mut self) {}
}
impl Val for DirectDrop {
    fn val(&self) -> i32 { self.a }
}

struct FieldDrop {
    buf: Vec<i32>,
}
impl Val for FieldDrop {
    fn val(&self) -> i32 { 1 }
}

impl Val for i32 {
    fn val(&self) -> i32 { *self }
}

fn build() -> i32 {
    let p = Pod { a: 1 };
    let d = DirectDrop { a: 2 };
    let f = FieldDrop { buf: vec![3] };
    let n: i32 = 4;
    let vp: &dyn Val = &p;
    let vd: &dyn Val = &d;
    let vf: &dyn Val = &f;
    let vn: &dyn Val = &n;
    vp.val() + vd.val() + vf.val() + vn.val()
}
"#;
    let table = PodParser::parse_module(src).expect("drop & scalar vtables must parse");
    let vts = &table.cold.pools().vtable_specs;
    assert_eq!(vts.len(), 4);

    let pod_ty = TypeId::struct_type(0);
    let direct_ty = TypeId::struct_type(1);
    let field_ty = TypeId::struct_type(2);

    let pod_vt = vts.iter().find(|v| v.concrete_ty == pod_ty).expect("Pod vtable");
    assert!(pod_vt.drop_fn_name.is_none());

    let direct_vt = vts
        .iter()
        .find(|v| v.concrete_ty == direct_ty)
        .expect("DirectDrop vtable");
    assert_eq!(
        direct_vt.drop_fn_name.map(|s| table.symbols.resolve(s)),
        Some("DirectDrop::drop")
    );

    let field_vt = vts
        .iter()
        .find(|v| v.concrete_ty == field_ty)
        .expect("FieldDrop vtable");
    let field_drop_name = field_vt
        .drop_fn_name
        .map(|s| table.symbols.resolve(s))
        .expect("FieldDrop must synthesize drop_in_place thunk");
    assert!(field_drop_name.starts_with("__vtable_drop_in_place_"));
    assert!(
        table
            .functions
            .iter()
            .any(|f| table.symbols.resolve(f.name) == field_drop_name),
        "synthesized drop_in_place thunk must exist in functions table"
    );

    let scalar_vt = vts
        .iter()
        .find(|v| v.concrete_ty == TypeId::I32)
        .expect("i32 scalar vtable");
    assert!(scalar_vt.drop_fn_name.is_none());
    let scalar_m = table.symbols.resolve(scalar_vt.method_fn_names[0]);
    assert!(
        scalar_m.starts_with("__vtable_m_"),
        "expected scalar wrapper thunk for i32::val, got `{}`",
        scalar_m
    );
    let thunk_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == scalar_m)
        .expect("scalar thunk fn");
    assert!(thunk_fn.params[0].1.is_raw_ptr());
    assert_eq!(thunk_fn.return_ty, TypeId::I32);
}

#[test]
fn test_b3_dyn_call_lowering_generic_assoc_closure_and_field() {
    let src = r#"
trait Calc<T> {
    type Out;
    fn compute(&self, x: T, y: T) -> Self::Out;
    fn reset(&mut self, v: T);
}

struct Acc {
    cur: i64,
}

impl Calc<i64> for Acc {
    type Out = i64;
    fn compute(&self, x: i64, y: i64) -> Self::Out {
        self.cur + x + y
    }
    fn reset(&mut self, v: i64) {
        self.cur = v;
    }
}

fn dispatch(c: &mut dyn Calc<i64, Out = i64>) -> i64 {
    c.reset(10);
    let f = || c.compute(3, 4);
    f()
}
"#;
    let table = PodParser::parse_module(src).expect("generic/assoc DynCall + closure must parse");
    let calls = &table.cold.pools().dyn_calls;
    assert_eq!(calls.len(), 2);

    assert_eq!(table.symbols.resolve(calls[0].method_name), "reset");
    assert_eq!(calls[0].method_slot, 1);
    assert_eq!(calls[0].receiver_borrow, BorrowKind::Mutable);
    assert_eq!(calls[0].param_types, vec![TypeId::I64]);
    assert_eq!(calls[0].return_ty, TypeId::UNIT);

    assert_eq!(table.symbols.resolve(calls[1].method_name), "compute");
    assert_eq!(calls[1].method_slot, 0);
    assert_eq!(calls[1].receiver_borrow, BorrowKind::Shared);
    assert_eq!(calls[1].param_types, vec![TypeId::I64, TypeId::I64]);
    assert_eq!(calls[1].return_ty, TypeId::I64);

    let dispatch_exprs = collect_all_exprs(&table, "dispatch");
    let dyn_call_node = dispatch_exprs
        .iter()
        .find_map(|e| match *e {
            ExprView::DynCall {
                dyn_call_idx: 0,
                arg_count,
                ..
            } => Some(arg_count),
            _ => None,
        })
        .expect("expected DynCall for c.reset(10)");
    assert_eq!(dyn_call_node, 1, "DynCall arg_count must exclude receiver");
}

#[test]
fn test_b3_zero_dyn_metadata_when_dyn_trait_unused() {
    let src = r#"
trait Greeter {
    fn greet(&self) -> i32 { 42 }
}

struct Person {
    age: i32,
}

impl Greeter for Person {}

fn main() -> i32 {
    let p = Person { age: 7 };
    let v = vec![1, 2, 3];
    let s = "hello";
    let sum: i32 = v.iter().copied().sum();
    let f = |x: i32| x + p.age;
    let _ = s;
    p.greet() + sum + f(5)
}
"#;
    let table = PodParser::parse_module(src).expect("non-dyn program must parse cleanly");
    let pools = table.cold.pools();
    assert!(pools.dyn_traits.is_empty(), "dyn_traits must stay empty when dyn is unused");
    assert!(pools.vtable_specs.is_empty(), "vtable_specs must stay empty when dyn is unused");
    assert!(pools.dyn_calls.is_empty(), "dyn_calls must stay empty when dyn is unused");
    assert!(
        !table
            .functions
            .iter()
            .any(|f| table.symbols.resolve(f.name).starts_with("__vtable_")),
        "no vtable thunks may be synthesized when dyn is unused"
    );
}
