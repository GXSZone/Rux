use crate::core::cold_meta::{TraitExtKey};
use crate::core::cold_meta::{GenericParamKind, LangItem};
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{BinaryOp, BorrowKind, StmtId, TypeId};
use crate::syntax::tests::collect_stmt_calls_and_vars;
use crate::syntax::PodParser;

fn collect_all_calls(table: &crate::core::pod_ast::AstTable, fn_name: &str) -> Vec<String> {
    let f = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == fn_name)
        .unwrap_or_else(|| panic!("missing function `{}`", fn_name));
    let mut callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        table,
        f.stmt_start as usize,
        f.stmt_len as usize,
        &mut callees,
        &mut has_cont,
    );
    callees
}

#[test]
fn test_b1_full_trait_decl_supertraits_assoc_gat_and_default_tokens() {
    let src = r#"
trait EqBase {}
trait OrdBase: EqBase {}
auto trait Send {}
unsafe trait RawMarker {}

trait Collector<T: EqBase + ?Sized, U = i32>: EqBase + OrdBase
where
    T: OrdBase,
{
    type Item: EqBase = i32;
    type Slice<'a, X>: EqBase where Self: 'a;

    fn required_push(&mut self, item: Self::Item);
    unsafe fn default_probe(&self, x: T) -> Self::Item {
        let _ = x;
        0
    }
}
"#;
    let mut table = PodParser::parse_module(src).expect("full trait decl must parse");
    assert_eq!(table.traits.len(), 5);

    let send_sym = table.symbols.intern("Send");
    let send_ext = table
        .cold
        .find_trait_ext(TraitExtKey::Name(send_sym))
        .expect("Send TraitDefExt");
    assert!(send_ext.is_auto);
    assert!(!send_ext.is_unsafe);

    let raw_sym = table.symbols.intern("RawMarker");
    let raw_ext = table
        .cold
        .find_trait_ext(TraitExtKey::Name(raw_sym))
        .expect("RawMarker TraitDefExt");
    assert!(raw_ext.is_unsafe);

    let col_idx = table
        .traits
        .iter()
        .position(|t| table.symbols.resolve(t.name) == "Collector")
        .expect("Collector TraitDef");
    let col_def = &table.traits[col_idx];
    assert_eq!(col_def.required_methods.len(), 1);
    assert_eq!(
        table.symbols.resolve(col_def.required_methods[0]),
        "required_push"
    );

    let col_ext = table.cold.find_trait_ext(TraitExtKey::Index(col_idx as u32)).expect("Collector ext");
    assert_eq!(col_ext.generic_params.len(), 2);
    assert_eq!(col_ext.generic_params[0].kind, GenericParamKind::Type);
    assert!(col_ext.generic_params[0].is_maybe_unsized);
    assert_eq!(col_ext.generic_params[1].default_ty, Some(TypeId::I32));
    assert_eq!(col_ext.super_traits.len(), 2);
    assert_eq!(col_ext.where_clauses.len(), 1);
    assert_eq!(col_ext.assoc_types.len(), 2);
    assert_eq!(col_ext.assoc_types[0].default_ty, Some(TypeId::I32));
    assert_eq!(col_ext.assoc_types[1].generic_params.len(), 2);
    assert_eq!(
        col_ext.assoc_types[1].generic_params[0].kind,
        GenericParamKind::Lifetime
    );
    assert_eq!(col_ext.methods.len(), 2);
    assert_eq!(col_ext.methods[0].receiver_borrow, Some(BorrowKind::Mutable));
    assert!(col_ext.methods[0].default_body_tokens.is_none());
    assert!(col_ext.methods[1].is_unsafe);
    assert!(col_ext.methods[1]
        .default_body_tokens
        .as_deref()
        .is_some_and(|s| s.contains("let _ = x")));
    assert!(col_ext.methods[1].return_ty.is_assoc_proj());
}

#[test]
fn test_b1_impl_variants_primitive_ptr_generic_negative_and_blanket() {
    let src = r#"
trait Tag {
    type Out;
    fn tag(&self) -> Self::Out;
}

auto trait Send {}
trait Marker {}
trait Clone {}

struct LocalBox<T> {
    v: T,
}

struct Plain {
    a: i32,
}

impl Tag for i32 {
    type Out = i64;
    fn tag(&self) -> Self::Out {
        (*self) as i64
    }
}

impl Tag for bool {
    type Out = i32;
    fn tag(&self) -> Self::Out {
        if *self { 1 } else { 0 }
    }
}

impl Tag for *const i32 {
    type Out = i32;
    fn tag(&self) -> Self::Out { 7 }
}

impl<T> Tag for *mut T {
    type Out = i32;
    fn tag(&self) -> Self::Out { 9 }
}

impl<T: Clone> Tag for LocalBox<T> where T: Marker {
    type Out = i32;
    fn tag(&self) -> Self::Out { 1 }
}

impl !Send for Plain {}
unsafe impl Send for LocalBox<i32> {}
impl<T: Clone> Marker for T {}

fn use_tag() -> i64 {
    let x: i32 = 42;
    let b = true;
    let _ = b.tag();
    x.tag()
}
"#;
    let table = PodParser::parse_module(src).expect("all impl target variants must parse");
    assert!(table.trait_impls.len() >= 6);

    let exts = table.cold.pools().trait_impl_exts;
    assert!(exts.iter().any(|e| e.target_ty == TypeId::I32
        && e.assoc_types
            .first()
            .is_some_and(|a| a.assigned_ty == Some(TypeId::I64))));
    assert!(exts.iter().any(|e| e.target_ty == TypeId::BOOL));
    assert!(exts
        .iter()
        .any(|e| e.target_ty == TypeId::raw_ptr_of(TypeId::I32, false)));
    assert!(exts
        .iter()
        .any(|e| e.target_ty == TypeId::raw_ptr_of(TypeId::GENERIC_T, true)
            && !e.generic_params.is_empty()));
    assert!(exts
        .iter()
        .any(|e| table.symbols.resolve(e.trait_name) == "Send" && e.is_negative));
    assert!(exts
        .iter()
        .any(|e| table.symbols.resolve(e.trait_name) == "Send" && e.is_unsafe));
    assert!(exts
        .iter()
        .any(|e| table.symbols.resolve(e.trait_name) == "Marker"
            && e.target_ty == TypeId::GENERIC_T));

    let tag_i32 = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "i32::tag")
        .expect("i32::tag must exist");
    assert_eq!(tag_i32.params[0].1, TypeId::I32);
    assert_eq!(tag_i32.return_ty, TypeId::I64);
    assert_eq!(tag_i32.receiver_struct, None);
}

#[test]
fn test_b1_assoc_proj_impl_trait_and_fn_trait_bounds_meta() {
    let src = r#"
trait Mapper {
    type Item;
    fn map_it(&self) -> Self::Item;
}

trait Clone {}

struct MyNum {
    val: i32,
}

impl Clone for MyNum {}

impl Mapper for MyNum {
    type Item = i64;
    fn map_it(&self) -> Self::Item {
        self.val as i64
    }
}

fn proj_sig<T: Mapper>(x: <T as Mapper>::Item, y: T::Item) -> <T as Mapper>::Item
where
    <T as Mapper>::Item: Clone,
{
    let _ = y;
    x
}

fn apit_and_rpit(arg: impl Clone) -> impl Mapper<Item = i64> {
    let _ = arg;
    MyNum { val: 5 }
}

fn plain_fn(x: i32) -> i32 {
    x + 1
}
"#;
    let table = PodParser::parse_module(src).expect("projections and impl Trait must parse");
    assert!(!table.cold.pools().assoc_projs.is_empty());
    assert!(table.cold.pools().impl_trait_bounds.len() >= 2);

    let proj_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "proj_sig")
        .expect("proj_sig");
    let proj_fn = &table.functions[proj_idx];
    assert!(proj_fn.params[0].1.is_assoc_proj());
    assert!(proj_fn.params[1].1.is_assoc_proj());
    assert!(proj_fn.return_ty.is_assoc_proj());
    assert!(table.cold.fn_trait_bounds(proj_idx).is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty()));
    assert!(table.signature("m", Some(proj_fn)).has_trait_bounds());

    let fbounds = table.cold.fn_trait_bounds(proj_idx).expect("fn_trait_bounds");
    assert_eq!(fbounds.generic_params.len(), 1);
    assert_eq!(fbounds.where_clauses.len(), 1);

    let impl_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "apit_and_rpit")
        .expect("apit_and_rpit");
    let impl_fn = &table.functions[impl_idx];
    assert!(impl_fn.params[0].1.is_impl_trait());
    assert!(impl_fn.return_ty.is_impl_trait());
    let arg_meta = table
        .cold
        .find_impl_trait_by_type(impl_fn.params[0].1)
        .expect("arg impl trait meta");
    assert!(!arg_meta.is_return_position);
    let ret_meta = table
        .cold
        .find_impl_trait_by_type(impl_fn.return_ty)
        .expect("ret impl trait meta");
    assert!(ret_meta.is_return_position);
    assert!(ret_meta.resolved_ty.is_some());

    let plain_idx = table
        .functions
        .iter()
        .position(|f| table.symbols.resolve(f.name) == "plain_fn")
        .expect("plain_fn");
    assert!(!table.cold.fn_trait_bounds(plain_idx).is_some_and(|m| !m.generic_params.is_empty() || !m.where_clauses.is_empty()));
    assert!(!table.signature("m", Some(&table.functions[plain_idx])).has_trait_bounds());
}

#[test]
fn test_b1_trait_default_method_monomorphization_and_override_priority() {
    let src = r#"
trait Greeter<T> {
    type Output;
    fn base(&self) -> Self::Output;
    fn greet(&self) -> Self::Output {
        self.base()
    }
    fn boosted(&self, add_val: T) -> Self::Output {
        self.greet() + (add_val as Self::Output)
    }
    fn overridden(&self) -> i32 {
        999
    }
}

struct Person {
    id: i32,
}

impl Greeter<i32> for Person {
    type Output = i64;
    fn base(&self) -> Self::Output {
        self.id as i64
    }
    fn overridden(&self) -> i32 {
        self.id + 1
    }
}

fn main() -> i64 {
    let p = Person { id: 10 };
    let a = p.boosted(5);
    let b = Person::greet(&p);
    let c = p.overridden() as i64;
    a + b + c
}
"#;
    let table = PodParser::parse_module(src).expect("trait default method mono must parse");

    let boosted_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "Person::boosted")
        .expect("Person::boosted must be monomorphized");
    assert_eq!(boosted_fn.return_ty, TypeId::I64);
    assert_eq!(boosted_fn.params[1].1, TypeId::I32);

    let greet_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "Person::greet")
        .expect("Person::greet must be monomorphized");
    assert_eq!(greet_fn.return_ty, TypeId::I64);

    let overridden_fns: Vec<_> = table
        .functions
        .iter()
        .filter(|f| table.symbols.resolve(f.name) == "Person::overridden")
        .collect();
    assert_eq!(
        overridden_fns.len(),
        1,
        "Overridden impl method must take priority without synthesizing duplicate default"
    );

    let main_calls = collect_all_calls(&table, "main");
    assert!(main_calls.contains(&"Person::boosted".to_string()));
    assert!(main_calls.contains(&"Person::greet".to_string()));
    assert!(main_calls.contains(&"Person::overridden".to_string()));
}

#[test]
fn test_b1_operator_and_method_sugar_routing_and_iter_fuse_untouched() {
    let src = r#"
#[lang = "add"]
trait Add {
    type Output;
    fn add(self, rhs: Self) -> Self::Output;
}

#[lang = "sub"]
trait Sub {
    type Output;
    fn sub(self, rhs: Self) -> Self::Output;
}

#[lang = "mul"]
trait Mul {
    type Output;
    fn mul(self, rhs: Self) -> Self::Output;
}

#[lang = "div"]
trait Div {
    type Output;
    fn div(self, rhs: Self) -> Self::Output;
}

#[lang = "rem"]
trait Rem {
    type Output;
    fn rem(self, rhs: Self) -> Self::Output;
}

#[lang = "eq"]
trait PartialEq {
    fn eq(&self, other: &Self) -> bool;
    fn ne(&self, other: &Self) -> bool {
        !self.eq(other)
    }
}

#[lang = "partial_ord"]
trait PartialOrd {
    fn lt(&self, other: &Self) -> bool;
    fn le(&self, other: &Self) -> bool {
        self.lt(other)
    }
    fn gt(&self, other: &Self) -> bool {
        other.lt(self)
    }
    fn ge(&self, other: &Self) -> bool {
        !self.lt(other)
    }
}

#[lang = "clone"]
trait Clone {
    fn clone(&self) -> Self;
}

trait Iterator {
    type Item;
    fn next(&mut self) -> Option<Self::Item>;
}

struct Vec2 {
    x: i32,
    y: i32,
}

impl Add for Vec2 {
    type Output = Vec2;
    fn add(self, rhs: Self) -> Vec2 { Vec2 { x: self.x + rhs.x, y: self.y + rhs.y } }
}

impl Sub for Vec2 {
    type Output = Vec2;
    fn sub(self, rhs: Self) -> Vec2 { Vec2 { x: self.x - rhs.x, y: self.y - rhs.y } }
}

impl Mul for Vec2 {
    type Output = Vec2;
    fn mul(self, rhs: Self) -> Vec2 { Vec2 { x: self.x * rhs.x, y: self.y * rhs.y } }
}

impl Div for Vec2 {
    type Output = Vec2;
    fn div(self, rhs: Self) -> Vec2 { Vec2 { x: self.x / rhs.x, y: self.y / rhs.y } }
}

impl Rem for Vec2 {
    type Output = Vec2;
    fn rem(self, rhs: Self) -> Vec2 { Vec2 { x: self.x % rhs.x, y: self.y % rhs.y } }
}

impl PartialEq for Vec2 {
    fn eq(&self, other: &Self) -> bool { self.x == other.x && self.y == other.y }
}

impl PartialOrd for Vec2 {
    fn lt(&self, other: &Self) -> bool { self.x < other.x }
}

impl Clone for Vec2 {
    fn clone(&self) -> Self { Vec2 { x: self.x, y: self.y } }
}

struct Counter {
    cur: i32,
    end: i32,
}

impl Iterator for Counter {
    type Item = i32;
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur < self.end {
            let v = self.cur;
            self.cur += 1;
            Some(v)
        } else {
            None
        }
    }
}

fn run_ops() -> i32 {
    let a = Vec2 { x: 10, y: 20 };
    let b = Vec2 { x: 3, y: 4 };
    let c = a.clone();
    let _s1 = a + b;
    let _s2 = a - b;
    let _s3 = a * b;
    let _s4 = a / b;
    let _s5 = a % b;
    let eq1 = a == b;
    let eq2 = a != c;
    let eq3 = a.eq(&c);
    let _lt = a < b;
    let _le = a <= b;
    let _gt = a > b;
    let _ge = a >= b;
    let chained = (a + b) == c;
    let five = 5;
    let scalar_eq = five.eq(&5);
    let mut it = Counter { cur: 0, end: 3 };
    let mut acc = 0;
    while let Some(v) = it.next() {
        acc += v;
    }
    let _ = (eq1, eq2);
    let _ = (eq3, scalar_eq);
    let _ = chained;
    acc
}

fn iter_hot_path(nums: Vec<i32>) -> i32 {
    nums.iter().copied().filter(|x| x > 0).map(|x| x * 2).sum()
}
"#;
    let table = PodParser::parse_module(src).expect("operator/method sugar must parse");

    assert_eq!(
        table.cold.lang_item(LangItem::Add).map(|s| table.symbols.resolve(s)),
        Some("Add")
    );
    assert_eq!(
        table.cold.lang_item(LangItem::PartialOrd).map(|s| table.symbols.resolve(s)),
        Some("PartialOrd")
    );

    let calls = collect_all_calls(&table, "run_ops");
    for expected in [
        "Vec2::clone",
        "Vec2::add",
        "Vec2::sub",
        "Vec2::mul",
        "Vec2::div",
        "Vec2::rem",
        "Vec2::eq",
        "Vec2::ne",
        "Vec2::lt",
        "Vec2::le",
        "Vec2::gt",
        "Vec2::ge",
        "Counter::next",
    ] {
        assert!(
            calls.iter().any(|c| c == expected),
            "expected call `{}` in {:?}",
            expected,
            calls
        );
    }

    // Verify iter_fuse.rs hot path still lowers to a single While loop with zero closure calls.
    let hot_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "iter_hot_path")
        .expect("iter_hot_path");
    let mut has_while = false;
    for off in 0..hot_fn.stmt_len {
        if let Some((StmtView::While { .. }, _)) = table.pod.stmt_node(StmtId(hot_fn.stmt_start + off))
        {
            has_while = true;
        }
    }
    assert!(has_while, "iter_hot_path must stay fused into a single While loop");
    let hot_calls = collect_all_calls(&table, "iter_hot_path");
    assert!(!hot_calls.iter().any(|c| c.contains("closure")));

    // Verify scalar `five.eq(&5)` lowered directly to BinaryOp::Eq.
    let run_ops_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "run_ops")
        .expect("run_ops");
    let mut found_eq_5 = false;
    for off in 0..run_ops_fn.stmt_len {
        if let Some((StmtView::Let { init, .. }, _)) =
            table.pod.stmt_node(StmtId(run_ops_fn.stmt_start + off))
        {
            if let Some((ExprView::Binary { op: BinaryOp::Eq, lhs, rhs }, _)) =
                table.pod.expr_node(init)
            {
                if matches!(table.pod.expr_node(lhs).map(|(v, _)| v), Some(ExprView::Var(_)))
                    && matches!(table.pod.expr_node(rhs).map(|(v, _)| v), Some(ExprView::IntLit(5)))
                {
                    found_eq_5 = true;
                }
            }
        }
    }
    assert!(found_eq_5, "scalar five.eq(&5) must lower to BinaryOp::Eq");
}

#[test]
fn test_b1_generic_struct_trait_impl_with_default_method_and_operator() {
    let src = r#"
#[lang = "add"]
trait Add {
    type Output;
    fn add(self, rhs: Self) -> Self::Output;
}

trait Measurable {
    fn base_val(&self) -> i32;
    fn doubled(&self) -> i32 {
        self.base_val() * 2
    }
}

struct Wrap<T> {
    v: T,
}

impl<T> Add for Wrap<T> {
    type Output = Wrap<T>;
    fn add(self, rhs: Self) -> Self {
        Wrap { v: self.v + rhs.v }
    }
}

impl<T> Measurable for Wrap<T> {
    fn base_val(&self) -> i32 {
        self.v as i32
    }
}

fn main() -> i32 {
    let a = Wrap { v: 10 };
    let b = Wrap { v: 20 };
    let c = a + b;
    c.doubled()
}
"#;
    let table = PodParser::parse_module(src).expect("generic struct trait impl must parse");
    let calls = collect_all_calls(&table, "main");
    assert!(calls.contains(&"Wrap__i32::add".to_string()));
    assert!(calls.contains(&"Wrap__i32::doubled".to_string()));
    assert!(table
        .functions
        .iter()
        .any(|f| table.symbols.resolve(f.name) == "Wrap__i32::doubled"));
}
