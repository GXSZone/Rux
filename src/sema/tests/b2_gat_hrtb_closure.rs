//! Wave B2 semantic analysis tests:
//! - GAT: arity (`E0107`), `where Self: 'a` / `'static` bounds (`E0277`), and
//!   `AssocProjMeta` normalization with concrete `gat_args`.
//! - HRTB: `SkolemContext` rigid universe isolation, universal instantiation vs
//!   `'static`-only impl (`E0277`), and bound-lifetime return escape (`E0312`).
//! - Closures (`ByRef`/`ByMutRef`/`ByMove` loans, `Fn`/`FnMut`/`FnOnce` call &
//!   move semantics, `TraitSolver` callable bounds), `TupleLit` element typing /
//!   destructuring, `FnPtrCall` checks, and capturing closure coercion (`E0308`).

use crate::core::cold_meta::{TraitExtEntry};
use super::*;
use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, AssocTypeSpec, CaptureMode, ClosureCaptureSpec, ClosureFnKind,
    ClosureMeta, FnPtrSig, FnTraitBoundsMeta, GenericParamKind, GenericParamSpec, TraitBoundSpec,
    TraitDefExt, TraitImplExt, TupleMeta, WherePredicateSpec,
};
use crate::core::pod_ast::TraitDef;
use crate::sema::trait_sys::hrtb::{HrtbUnifyResult, LifetimeTerm, SkolemContext, UniverseId};
use crate::sema::trait_sys::projection::normalize_type;
use crate::sema::trait_sys::{normalize_and_record_projections, verify_trait_impls, ParamEnv};

fn sp() -> Span {
    Span::new(10, 30)
}

fn ref_ty(inner: TypeId) -> TypeId {
    TypeId::ref_of_elem(inner, BorrowKind::Shared)
}

fn mut_ref_ty(inner: TypeId) -> TypeId {
    TypeId::ref_of_elem(inner, BorrowKind::Mutable)
}

fn push_expr(table: &mut AstTable, view: ExprView) -> ExprId {
    table.pod.push_expr(view, sp())
}

fn add_struct_type(
    table: &mut AstTable,
    name: &str,
    fields: Vec<(&str, TypeId)>,
    is_copy: bool,
) -> TypeId {
    let sname = table.symbols.intern(name);
    let mut struct_fields = Vec::new();
    let mut off = 0u32;
    let mut slot = 0u32;
    for (fname, fty) in fields {
        struct_fields.push(StructFieldDef {
            name: table.symbols.intern(fname),
            ty: fty,
            offset_bytes: off,
            slot_index: slot,
            span: sp(),
        });
        off += 8;
        slot += 2;
    }
    let idx = table.structs.len();
    table.structs.push(StructDef {
        name: sname,
        name_span: sp(),
        fields: struct_fields,
        size_bytes: off.max(4),
        align_bytes: 8,
        total_slots: slot.max(1),
        is_copy,
        span: sp(),
    });
    TypeId::struct_type(idx as u32)
}

fn make_gp(name: SymbolId, kind: GenericParamKind) -> GenericParamSpec {
    GenericParamSpec {
        name,
        kind,
        is_maybe_unsized: false,
        bounds: Vec::new(),
        default_ty: None,
        span: sp(),
    }
}

fn make_bound(trait_name: SymbolId) -> TraitBoundSpec {
    TraitBoundSpec {
        trait_name,
        type_args: Vec::new(),
        assoc_bindings: Vec::new(),
        higher_ranked_lifetimes: Vec::new(),
        is_negative: false,
        is_maybe: false,
        span: sp(),
    }
}

fn reg_trait(
    table: &mut AstTable,
    name: SymbolId,
    generic_params: Vec<GenericParamSpec>,
    assoc_types: Vec<AssocTypeSpec>,
) {
    let trait_idx = table.traits.len() as u32;
    table.traits.push(TraitDef {
        name,
        name_span: sp(),
        required_methods: Vec::new(),
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
        trait_idx,
        name,
        generic_params,
        super_traits: Vec::new(),
        where_clauses: Vec::new(),
        assoc_types,
        methods: Vec::new(),
        is_unsafe: false,
        is_auto: false,
        span: sp(),
    }));
}

fn reg_impl(
    table: &mut AstTable,
    trait_name: SymbolId,
    target_ty: TypeId,
    target_name: SymbolId,
    generic_params: Vec<GenericParamSpec>,
    where_clauses: Vec<WherePredicateSpec>,
    assoc_types: Vec<AssocTypeSpec>,
) {
    let impl_idx = table.trait_impls.len() as u32;
    table.trait_impls.push(TraitImplDef {
        trait_name,
        struct_name: target_name,
        implemented_methods: Vec::new(),
        span: sp(),
    });
    table.cold.register_trait_ext(TraitExtEntry::TraitImpl(TraitImplExt {
        impl_idx,
        trait_name,
        trait_args: Vec::new(),
        target_ty,
        target_name,
        generic_params,
        where_clauses,
        assoc_types,
        is_negative: false,
        is_unsafe: false,
        span: sp(),
    }));
}

fn has_code(diags: &[crate::sema::SemaDiagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

#[test]
fn test_b2_gat_arity_validation_e0107() {
    let mut table = AstTable::default();
    let tr = table.symbols.intern("Container");
    let t_sym = table.symbols.intern("T");
    let gat_sym = table.symbols.intern("Ref");
    let plain_sym = table.symbols.intern("Plain");
    let owner_ty = add_struct_type(&mut table, "Bag", vec![], true);
    let owner_name = table.symbols.intern("Bag");

    reg_trait(
        &mut table,
        tr,
        Vec::new(),
        vec![
            AssocTypeSpec {
                name: gat_sym,
                generic_params: vec![make_gp(t_sym, GenericParamKind::Type)],
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: None,
                span: sp(),
            },
            AssocTypeSpec {
                name: plain_sym,
                generic_params: Vec::new(),
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: None,
                span: sp(),
            },
        ],
    );
    reg_impl(
        &mut table,
        tr,
        owner_ty,
        owner_name,
        Vec::new(),
        Vec::new(),
        vec![
            AssocTypeSpec {
                name: gat_sym,
                generic_params: vec![make_gp(t_sym, GenericParamKind::Type)],
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: Some(TypeId::GENERIC_T),
                span: sp(),
            },
            AssocTypeSpec {
                name: plain_sym,
                generic_params: Vec::new(),
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: Some(TypeId::I32),
                span: sp(),
            },
        ],
    );

    let valid_proj = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: owner_ty,
        trait_name: Some(tr),
        trait_args: Vec::new(),
        assoc_name: gat_sym,
        gat_args: vec![TypeId::I64],
        resolved_ty: None,
        span: sp(),
    });
    let diags_ok = normalize_and_record_projections(&mut table);
    assert!(diags_ok.is_empty(), "valid GAT projection failed: {:?}", diags_ok);
    assert_eq!(normalize_type(&table, &ParamEnv::empty(), valid_proj), TypeId::I64);

    // Missing required GAT arg -> E0107.
    table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: owner_ty,
        trait_name: Some(tr),
        trait_args: Vec::new(),
        assoc_name: gat_sym,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });
    assert!(has_code(&verify_trait_impls(&table), "E0107"));

    // Extra GAT arg on non-generic associated type -> E0107.
    let mut table2 = AstTable::default();
    let tr2 = table2.symbols.intern("Simple");
    let plain2 = table2.symbols.intern("Plain");
    let owner2 = add_struct_type(&mut table2, "Boxed", vec![], true);
    let owner2_name = table2.symbols.intern("Boxed");
    reg_trait(
        &mut table2,
        tr2,
        Vec::new(),
        vec![AssocTypeSpec {
            name: plain2,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
    );
    reg_impl(
        &mut table2,
        tr2,
        owner2,
        owner2_name,
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: plain2,
            generic_params: Vec::new(),
            bounds: Vec::new(),
            where_clauses: Vec::new(),
            default_ty: None,
            assigned_ty: Some(TypeId::I32),
            span: sp(),
        }],
    );
    table2.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: owner2,
        trait_name: Some(tr2),
        trait_args: Vec::new(),
        assoc_name: plain2,
        gat_args: vec![TypeId::I32],
        resolved_ty: None,
        span: sp(),
    });
    assert!(has_code(&verify_trait_impls(&table2), "E0107"));
}

#[test]
fn test_b2_gat_where_self_lifetime_bounds_and_default_fallback() {
    let mut table = AstTable::default();
    let tr = table.symbols.intern("Lending");
    let item_sym = table.symbols.intern("Item");
    let lt_a = table.symbols.intern("'a");
    let t_sym = table.symbols.intern("T");
    let self_sym = table.symbols.intern("Self");
    let owner_ty = add_struct_type(&mut table, "Reader", vec![("val", TypeId::I32)], true);
    let owner_name = table.symbols.intern("Reader");

    reg_trait(
        &mut table,
        tr,
        Vec::new(),
        vec![AssocTypeSpec {
            name: item_sym,
            generic_params: vec![
                make_gp(lt_a, GenericParamKind::Lifetime),
                make_gp(t_sym, GenericParamKind::Type),
            ],
            bounds: Vec::new(),
            where_clauses: vec![WherePredicateSpec {
                target_ty: TypeId::SELF_TYPE,
                target_name: self_sym,
                bounds: Vec::new(),
                lifetime_bounds: vec![lt_a],
                hrtb_lifetimes: Vec::new(),
                span: sp(),
            }],
            default_ty: Some(ref_ty(TypeId::GENERIC_T)),
            assigned_ty: None,
            span: sp(),
        }],
    );
    reg_impl(&mut table, tr, owner_ty, owner_name, Vec::new(), Vec::new(), Vec::new());

    let proj = table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: owner_ty,
        trait_name: Some(tr),
        trait_args: Vec::new(),
        assoc_name: item_sym,
        gat_args: vec![TypeId::I32],
        resolved_ty: None,
        span: sp(),
    });
    let diags = normalize_and_record_projections(&mut table);
    assert!(diags.is_empty(), "valid GAT default fallback failed: {:?}", diags);
    assert_eq!(normalize_type(&table, &ParamEnv::empty(), proj), ref_ty(TypeId::I32));

    // Impl adding stricter `where Self: 'static` against non-'static `BorrowedHolder` -> E0277.
    let mut bad_table = AstTable::default();
    let tr_b = bad_table.symbols.intern("StrictGat");
    let item_b = bad_table.symbols.intern("Out");
    let lt_ab = bad_table.symbols.intern("'a");
    let lt_stat_b = bad_table.symbols.intern("'static");
    let self_b = bad_table.symbols.intern("Self");
    let holder_ty = add_struct_type(&mut bad_table, "BorrowedHolder", vec![("r", ref_ty(TypeId::I32))], true);
    let holder_name = bad_table.symbols.intern("BorrowedHolder");

    reg_trait(
        &mut bad_table,
        tr_b,
        Vec::new(),
        vec![AssocTypeSpec {
            name: item_b,
            generic_params: vec![make_gp(lt_ab, GenericParamKind::Lifetime)],
            bounds: Vec::new(),
            where_clauses: vec![WherePredicateSpec {
                target_ty: TypeId::SELF_TYPE,
                target_name: self_b,
                bounds: Vec::new(),
                lifetime_bounds: vec![lt_ab],
                hrtb_lifetimes: Vec::new(),
                span: sp(),
            }],
            default_ty: None,
            assigned_ty: None,
            span: sp(),
        }],
    );
    reg_impl(
        &mut bad_table,
        tr_b,
        holder_ty,
        holder_name,
        Vec::new(),
        Vec::new(),
        vec![AssocTypeSpec {
            name: item_b,
            generic_params: vec![make_gp(lt_ab, GenericParamKind::Lifetime)],
            bounds: Vec::new(),
            where_clauses: vec![WherePredicateSpec {
                target_ty: TypeId::SELF_TYPE,
                target_name: self_b,
                bounds: Vec::new(),
                lifetime_bounds: vec![lt_stat_b],
                hrtb_lifetimes: Vec::new(),
                span: sp(),
            }],
            default_ty: None,
            assigned_ty: Some(TypeId::I32),
            span: sp(),
        }],
    );
    bad_table.cold.intern_assoc_proj(AssocProjMeta {
        self_ty: holder_ty,
        trait_name: Some(tr_b),
        trait_args: Vec::new(),
        assoc_name: item_b,
        gat_args: Vec::new(),
        resolved_ty: None,
        span: sp(),
    });
    assert!(has_code(&verify_trait_impls(&bad_table), "E0277"));
}

#[test]
fn test_b2_hrtb_skolem_context_isolation_and_unification() {
    let mut table = AstTable::default();
    let lt_a = table.symbols.intern("'a");
    let lt_b = table.symbols.intern("'b");
    let lt_static = table.symbols.intern("'static");
    let lt_ext = table.symbols.intern("'r");

    let mut ctx = SkolemContext::new();
    let (u1, sk1) = ctx.enter_scope(&table, &[lt_a]);
    let (u2, sk2) = ctx.enter_scope(&table, &[lt_b]);
    assert_eq!(u1, UniverseId(1));
    assert_eq!(u2, UniverseId(2));

    let t_a = LifetimeTerm::Skolem(sk1[0]);
    let t_b = LifetimeTerm::Skolem(sk2[0]);
    let t_stat = ctx.resolve_term(&table, lt_static);
    let t_ext = ctx.resolve_term(&table, lt_ext);

    assert_eq!(ctx.unify_terms(&table, t_a, t_a), HrtbUnifyResult::Unified);
    assert!(matches!(ctx.unify_terms(&table, t_a, t_stat), HrtbUnifyResult::RigidMismatch(_)));
    assert!(matches!(ctx.unify_terms(&table, t_a, t_ext), HrtbUnifyResult::RigidMismatch(_)));
    assert!(matches!(ctx.unify_terms(&table, t_a, t_b), HrtbUnifyResult::RigidMismatch(_)));

    ctx.exit_scope(&table, u2);
    assert_eq!(ctx.resolve_term(&table, lt_a), t_a);
    assert!(matches!(ctx.resolve_term(&table, lt_b), LifetimeTerm::External(_, UniverseId::ROOT)));
}

#[test]
fn test_b2_hrtb_for_a_trait_bounds_pass_and_e0277_static_only_impl() {
    let mut table = AstTable::default();
    let tr = table.symbols.intern("RefTrait");
    let lt_a = table.symbols.intern("'a");
    let lt_static = table.symbols.intern("'static");
    let self_sym = table.symbols.intern("Self");
    let f_param = table.symbols.intern("F");

    let good_ty = add_struct_type(&mut table, "UniversalHandler", vec![], true);
    let good_name = table.symbols.intern("UniversalHandler");
    let bad_ty = add_struct_type(&mut table, "StaticOnlyHandler", vec![], true);
    let bad_name = table.symbols.intern("StaticOnlyHandler");

    reg_trait(&mut table, tr, vec![make_gp(lt_a, GenericParamKind::Lifetime)], Vec::new());
    reg_impl(
        &mut table,
        tr,
        good_ty,
        good_name,
        vec![make_gp(lt_a, GenericParamKind::Lifetime)],
        Vec::new(),
        Vec::new(),
    );
    reg_impl(
        &mut table,
        tr,
        bad_ty,
        bad_name,
        Vec::new(),
        vec![WherePredicateSpec {
            target_ty: TypeId::SELF_TYPE,
            target_name: self_sym,
            bounds: Vec::new(),
            lifetime_bounds: vec![lt_static],
            hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        Vec::new(),
    );

    let x_sym = table.symbols.intern("x");
    let accept_fn_idx = add_fn_ret(&mut table, "accept", vec![(x_sym, TypeId::GENERIC_T)], TypeId::UNIT, vec![]);
    table.functions[accept_fn_idx].is_generic = true;
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: accept_fn_idx as u32,
        generic_params: vec![make_gp(f_param, GenericParamKind::Type)],
        where_clauses: vec![WherePredicateSpec {
            target_ty: TypeId::GENERIC_T,
            target_name: f_param,
            bounds: vec![make_bound(tr)],
            lifetime_bounds: Vec::new(),
            hrtb_lifetimes: vec![lt_a],
            span: sp(),
        }],
        span: sp(),
    }));

    let g_name = table.symbols.intern("g");
    let b_name = table.symbols.intern("b");
    let g_init = push_expr(&mut table, ExprView::StructInit { struct_name: good_name, list_start: 0, list_len: 0 });
    let b_init = push_expr(&mut table, ExprView::StructInit { struct_name: bad_name, list_start: 0, list_len: 0 });
    let g_var = push_expr(&mut table, ExprView::Var(g_name));
    let b_var = push_expr(&mut table, ExprView::Var(b_name));
    let call_good = push_call(&mut table, "accept", &[g_var], sp());
    let call_bad = push_call(&mut table, "accept", &[b_var], sp());

    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: g_name, mutable: false, ty: good_ty, init: g_init }, sp()),
            (StmtView::Let { name: b_name, mutable: false, ty: bad_ty, init: b_init }, sp()),
            (StmtView::Expr(call_good), sp()),
            (StmtView::Expr(call_bad), sp()),
        ],
    );

    let report = SemaAnalyzer::analyze(&table);
    assert!(
        report.diagnostics.iter().any(|d| d.code == "E0277" && d.message.contains("StaticOnlyHandler")),
        "expected E0277 for StaticOnlyHandler failing `for<'a> RefTrait<'a>`, got: {:?}",
        report.diagnostics
    );
    assert!(
        !report.diagnostics.iter().any(|d| d.code == "E0277" && d.message.contains("UniversalHandler")),
        "UniversalHandler should satisfy `for<'a> RefTrait<'a>`, got: {:?}",
        report.diagnostics
    );
}

#[test]
fn test_b2_hrtb_return_lifetime_escape_e0312() {
    let mut table = AstTable::default();
    let lt_a = table.symbols.intern("'a");
    let f_sym = table.symbols.intern("F");
    let f_arg = table.symbols.intern("f");
    let fn_tr = table.symbols.intern("Fn");
    let out_sym = table.symbols.intern("Output");
    let ref_i32 = ref_ty(TypeId::I32);

    let bad_fn = add_fn_ret(&mut table, "escape_ret", vec![(f_arg, TypeId::GENERIC_T)], ref_i32, vec![]);
    table.functions[bad_fn].is_generic = true;
    table.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: bad_fn as u32,
        generic_params: vec![make_gp(f_sym, GenericParamKind::Type)],
        where_clauses: vec![WherePredicateSpec {
            target_ty: TypeId::GENERIC_T,
            target_name: f_sym,
            bounds: vec![TraitBoundSpec {
                trait_name: fn_tr,
                type_args: vec![ref_i32],
                assoc_bindings: vec![AssocBindingSpec { name: out_sym, ty: ref_i32, span: sp() }],
                higher_ranked_lifetimes: vec![lt_a],
                is_negative: false,
                is_maybe: false,
                span: sp(),
            }],
            lifetime_bounds: Vec::new(),
            hrtb_lifetimes: vec![lt_a],
            span: sp(),
        }],
        span: sp(),
    }));
    assert!(has_code(&verify_trait_impls(&table), "E0312"));
}

fn push_closure_expr(
    table: &mut AstTable,
    idx: u32,
    fn_kind: ClosureFnKind,
    is_move: bool,
    param_types: Vec<TypeId>,
    return_ty: TypeId,
    captures: Vec<ClosureCaptureSpec>,
) -> (ExprId, TypeId) {
    let env_name = table.symbols.intern(&format!("__ClosureEnv_{}", idx));
    let param_names = (0..param_types.len())
        .map(|i| table.symbols.intern(&format!("_p{}", i)))
        .collect();
    let (_, cty) = table.cold.push_closure(ClosureMeta {
        closure_idx: idx,
        env_struct_idx: None,
        env_struct_name: env_name,
        fn_kind,
        is_move,
        is_copy: captures.is_empty(),
        param_names,
        param_types,
        return_ty,
        captures,
        call_fn_name: table.symbols.intern(&format!("__closure_{}_call", idx)),
        call_mut_fn_name: table.symbols.intern(&format!("__closure_{}_call_mut", idx)),
        call_once_fn_name: table.symbols.intern(&format!("__closure_{}_call_once", idx)),
        fn_ptr_adapter_name: SymbolId::NONE,
        span: sp(),
    });
    let eid = push_expr(table, ExprView::Closure { closure_idx: idx, env_init: ExprId::NONE, is_move });
    (eid, cty)
}

#[test]
fn test_b2_closure_capture_loans_and_nll_release() {
    let mut table = AstTable::default();
    let x = table.symbols.intern("x");
    let c = table.symbols.intern("c");
    let r_shared = table.symbols.intern("r_shared");
    let r_mut = table.symbols.intern("r_mut");

    let x_init = push_expr(&mut table, ExprView::IntLit(10));
    let (c_expr, c_ty) = push_closure_expr(
        &mut table,
        0,
        ClosureFnKind::FnMut,
        false,
        vec![],
        TypeId::UNIT,
        vec![ClosureCaptureSpec { name: x, ty: TypeId::I32, mode: CaptureMode::ByMutRef, field_idx: 0, span: sp() }],
    );
    let borrow_shared = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Shared, target: x });
    let borrow_mut = push_expr(&mut table, ExprView::Borrow { kind: BorrowKind::Mutable, target: x });
    let c_var = push_expr(&mut table, ExprView::Var(c));
    let call_c = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: c_var, list_start: 0, arg_count: 0 });

    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: x, mutable: true, ty: TypeId::I32, init: x_init }, sp()),
            (StmtView::Let { name: c, mutable: true, ty: c_ty, init: c_expr }, sp()),
            (StmtView::Let { name: r_shared, mutable: false, ty: ref_ty(TypeId::I32), init: borrow_shared }, sp()),
            (StmtView::Let { name: r_mut, mutable: false, ty: mut_ref_ty(TypeId::I32), init: borrow_mut }, sp()),
            (StmtView::Expr(call_c), sp()),
        ],
    );
    let report = SemaAnalyzer::analyze(&table);
    assert!(has_code(&report.diagnostics, "E0502") || has_code(&report.diagnostics, "E0503"));
    assert!(has_code(&report.diagnostics, "E0499"));

    // NLL release: borrow `&mut x` after last closure call succeeds.
    let mut table_ok = AstTable::default();
    let x_ok = table_ok.symbols.intern("x");
    let c_ok = table_ok.symbols.intern("c");
    let rm_ok = table_ok.symbols.intern("rm");
    let xi = push_expr(&mut table_ok, ExprView::IntLit(1));
    let (ce, ct) = push_closure_expr(
        &mut table_ok,
        0,
        ClosureFnKind::Fn,
        false,
        vec![],
        TypeId::UNIT,
        vec![ClosureCaptureSpec { name: x_ok, ty: TypeId::I32, mode: CaptureMode::ByRef, field_idx: 0, span: sp() }],
    );
    let cv = push_expr(&mut table_ok, ExprView::Var(c_ok));
    let call_ok = push_expr(&mut table_ok, ExprView::FnPtrCall { fn_expr: cv, list_start: 0, arg_count: 0 });
    let bmut = push_expr(&mut table_ok, ExprView::Borrow { kind: BorrowKind::Mutable, target: x_ok });
    add_test_fn(
        &mut table_ok,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: x_ok, mutable: true, ty: TypeId::I32, init: xi }, sp()),
            (StmtView::Let { name: c_ok, mutable: false, ty: ct, init: ce }, sp()),
            (StmtView::Expr(call_ok), sp()),
            (StmtView::Let { name: rm_ok, mutable: false, ty: mut_ref_ty(TypeId::I32), init: bmut }, sp()),
        ],
    );
    let report_ok = SemaAnalyzer::analyze(&table_ok);
    assert!(report_ok.diagnostics.is_empty(), "NLL should release ByRef loan: {:?}", report_ok.diagnostics);
}

#[test]
fn test_b2_closure_by_move_fnonce_fnmut_and_solver_bounds() {
    let mut table = AstTable::default();
    let token_ty = add_struct_type(&mut table, "Token", vec![("id", TypeId::I32)], false);
    let token_name = table.symbols.intern("Token");
    let tok = table.symbols.intern("tok");
    let copy_val = table.symbols.intern("n");
    let c_sym = table.symbols.intern("c");
    let tok_after = table.symbols.intern("tok2");

    let one = push_expr(&mut table, ExprView::IntLit(1));
    let (fls, flen) = table.pod.push_expr_list(&[one]);
    let tok_init = push_expr(&mut table, ExprView::StructInit { struct_name: token_name, list_start: fls, list_len: flen });
    let n_init = push_expr(&mut table, ExprView::IntLit(42));
    let (ce, ct) = push_closure_expr(
        &mut table,
        0,
        ClosureFnKind::FnOnce,
        true,
        vec![],
        TypeId::UNIT,
        vec![
            ClosureCaptureSpec { name: tok, ty: token_ty, mode: CaptureMode::ByMove, field_idx: 0, span: sp() },
            ClosureCaptureSpec { name: copy_val, ty: TypeId::I32, mode: CaptureMode::ByMove, field_idx: 1, span: sp() },
        ],
    );
    let tok_use = push_expr(&mut table, ExprView::Var(tok));
    let n_use = push_expr(&mut table, ExprView::Var(copy_val));
    let c_var1 = push_expr(&mut table, ExprView::Var(c_sym));
    let call1 = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: c_var1, list_start: 0, arg_count: 0 });
    let c_var2 = push_expr(&mut table, ExprView::Var(c_sym));
    let call2 = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: c_var2, list_start: 0, arg_count: 0 });

    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: tok, mutable: false, ty: token_ty, init: tok_init }, sp()),
            (StmtView::Let { name: copy_val, mutable: false, ty: TypeId::I32, init: n_init }, sp()),
            (StmtView::Let { name: c_sym, mutable: false, ty: ct, init: ce }, sp()),
            (StmtView::Let { name: tok_after, mutable: false, ty: token_ty, init: tok_use }, sp()),
            (StmtView::Expr(n_use), sp()),
            (StmtView::Expr(call1), sp()),
            (StmtView::Expr(call2), sp()),
        ],
    );
    let report = SemaAnalyzer::analyze(&table);
    let e0382_count = report.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert!(e0382_count >= 2, "expected E0382 on moved `tok` and second FnOnce call: {:?}", report.diagnostics);

    // Calling `FnMut` bound to immutable `let f` -> E0596; passing `FnMut` to `where F: Fn()` -> E0277.
    let mut table_mut = AstTable::default();
    let f_sym = table_mut.symbols.intern("f");
    let fn_tr = table_mut.symbols.intern("Fn");
    let f_param = table_mut.symbols.intern("F");
    let g_fn_arg = table_mut.symbols.intern("cb");
    let req_fn = add_fn_ret(&mut table_mut, "require_fn", vec![(g_fn_arg, TypeId::GENERIC_T)], TypeId::UNIT, vec![]);
    table_mut.functions[req_fn].is_generic = true;
    table_mut.cold.register_trait_ext(TraitExtEntry::FnBounds(FnTraitBoundsMeta {
        fn_idx: req_fn as u32,
        generic_params: vec![make_gp(f_param, GenericParamKind::Type)],
        where_clauses: vec![WherePredicateSpec {
            target_ty: TypeId::GENERIC_T,
            target_name: f_param,
            bounds: vec![make_bound(fn_tr)],
            lifetime_bounds: Vec::new(),
            hrtb_lifetimes: Vec::new(),
            span: sp(),
        }],
        span: sp(),
    }));
    let (fm_e, fm_t) = push_closure_expr(&mut table_mut, 0, ClosureFnKind::FnMut, false, vec![], TypeId::UNIT, vec![]);
    let fv1 = push_expr(&mut table_mut, ExprView::Var(f_sym));
    let fcall = push_expr(&mut table_mut, ExprView::FnPtrCall { fn_expr: fv1, list_start: 0, arg_count: 0 });
    let fv2 = push_expr(&mut table_mut, ExprView::Var(f_sym));
    let mono_call = push_call(&mut table_mut, "require_fn", &[fv2], sp());
    add_test_fn(
        &mut table_mut,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: f_sym, mutable: false, ty: fm_t, init: fm_e }, sp()),
            (StmtView::Expr(fcall), sp()),
            (StmtView::Expr(mono_call), sp()),
        ],
    );
    let report_mut = SemaAnalyzer::analyze(&table_mut);
    assert!(has_code(&report_mut.diagnostics, "E0596"));
    assert!(has_code(&report_mut.diagnostics, "E0277"));
}

#[test]
fn test_b2_tuple_lit_typing_and_destructuring_move_and_bounds() {
    let mut table = AstTable::default();
    let token_ty = add_struct_type(&mut table, "Token", vec![("id", TypeId::I32)], false);
    let token_name = table.symbols.intern("Token");
    let tup_ty = table.cold.intern_tuple(TupleMeta {
        elem_types: vec![token_ty, TypeId::I32],
        elem_offsets: vec![0, 4],
        size_bytes: 8,
        align_bytes: 4,
        is_copy: false,
        span: sp(),
    });
    let tup = table.symbols.intern("tup");
    let f0 = table.symbols.intern("_0");
    let f1 = table.symbols.intern("_1");
    let f2 = table.symbols.intern("_2");
    let moved = table.symbols.intern("moved");
    let rem = table.symbols.intern("rem");
    let reuse = table.symbols.intern("reuse");
    let oob = table.symbols.intern("oob");

    let one = push_expr(&mut table, ExprView::IntLit(7));
    let (ls1, ll1) = table.pod.push_expr_list(&[one]);
    let tok_lit = push_expr(&mut table, ExprView::StructInit { struct_name: token_name, list_start: ls1, list_len: ll1 });
    let two = push_expr(&mut table, ExprView::IntLit(99));
    let (tls, tlen) = table.pod.push_expr_list(&[tok_lit, two]);
    let tup_lit = push_expr(&mut table, ExprView::TupleLit { list_start: tls, list_len: tlen });

    let t_v1 = push_expr(&mut table, ExprView::Var(tup));
    let get_0_a = push_expr(&mut table, ExprView::FieldAccess { base: t_v1, field: f0 });
    let t_v2 = push_expr(&mut table, ExprView::Var(tup));
    let get_1 = push_expr(&mut table, ExprView::FieldAccess { base: t_v2, field: f1 });
    let t_v3 = push_expr(&mut table, ExprView::Var(tup));
    let get_0_b = push_expr(&mut table, ExprView::FieldAccess { base: t_v3, field: f0 });
    let t_v4 = push_expr(&mut table, ExprView::Var(tup));
    let get_2 = push_expr(&mut table, ExprView::FieldAccess { base: t_v4, field: f2 });

    add_test_fn(
        &mut table,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: tup, mutable: false, ty: tup_ty, init: tup_lit }, sp()),
            (StmtView::Let { name: moved, mutable: false, ty: token_ty, init: get_0_a }, sp()),
            (StmtView::Let { name: rem, mutable: false, ty: TypeId::I32, init: get_1 }, sp()),
            (StmtView::Let { name: reuse, mutable: false, ty: token_ty, init: get_0_b }, sp()),
            (StmtView::Let { name: oob, mutable: false, ty: TypeId::I32, init: get_2 }, sp()),
        ],
    );
    let report = SemaAnalyzer::analyze(&table);
    assert!(has_code(&report.diagnostics, "E0382"));
    assert!(has_code(&report.diagnostics, "E0609"));

    // Element type mismatch `(i32, bool)` vs `(1, 2)` -> E0308.
    let mut table_bad = AstTable::default();
    let bad_ty = table_bad.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32, TypeId::BOOL],
        elem_offsets: vec![0, 4],
        size_bytes: 8,
        align_bytes: 4,
        is_copy: true,
        span: sp(),
    });
    let e1 = push_expr(&mut table_bad, ExprView::IntLit(1));
    let e2 = push_expr(&mut table_bad, ExprView::IntLit(2));
    let (ls, ll) = table_bad.pod.push_expr_list(&[e1, e2]);
    let tlit = push_expr(&mut table_bad, ExprView::TupleLit { list_start: ls, list_len: ll });
    let p_sym = table_bad.symbols.intern("p");
    add_test_fn(
        &mut table_bad,
        "main",
        vec![],
        TypeId::UNIT,
        false,
        vec![(StmtView::Let { name: p_sym, mutable: false, ty: bad_ty, init: tlit }, sp())],
    );
    assert!(has_code(&SemaAnalyzer::analyze(&table_bad).diagnostics, "E0308"));
}

#[test]
fn test_b2_fn_ptr_call_checks_and_capturing_closure_coercion_e0308() {
    let mut table = AstTable::default();
    let fn_i32_ty = table.cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        is_unsafe: false,
        hrtb_lifetimes: Vec::new(),
        span: sp(),
    });
    let unsafe_fn_ty = table.cold.intern_fn_ptr(FnPtrSig {
        param_types: vec![TypeId::I32],
        return_ty: TypeId::I32,
        is_unsafe: true,
        hrtb_lifetimes: Vec::new(),
        span: sp(),
    });

    let outer = table.symbols.intern("outer");
    let fp_safe = table.symbols.intern("fp_safe");
    let fp_unsafe_sym = table.symbols.intern("fp_unsafe");
    let fp_from_nocap = table.symbols.intern("fp_from_nocap");
    let fp_from_cap = table.symbols.intern("fp_from_cap");
    let num = table.symbols.intern("num");

    let (nocap_e, _) = push_closure_expr(&mut table, 0, ClosureFnKind::Fn, false, vec![TypeId::I32], TypeId::I32, vec![]);
    let (cap_e, _) = push_closure_expr(
        &mut table,
        1,
        ClosureFnKind::Fn,
        false,
        vec![TypeId::I32],
        TypeId::I32,
        vec![ClosureCaptureSpec { name: outer, ty: TypeId::I32, mode: CaptureMode::ByRef, field_idx: 0, span: sp() }],
    );

    let outer_init = push_expr(&mut table, ExprView::IntLit(5));
    let safe_fn_ref = push_expr(&mut table, ExprView::Var(fp_safe));
    let bool_arg = push_expr(&mut table, ExprView::BoolLit(true));
    let (bad_ls, bad_ac) = table.pod.push_expr_list(&[bool_arg]);
    let bad_arg_call = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: safe_fn_ref, list_start: bad_ls, arg_count: bad_ac });
    let bad_arity_call = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: safe_fn_ref, list_start: 0, arg_count: 0 });
    let int_arg = push_expr(&mut table, ExprView::IntLit(9));
    let (ok_ls, ok_ac) = table.pod.push_expr_list(&[int_arg]);
    let unsafe_fn_ref = push_expr(&mut table, ExprView::Var(fp_unsafe_sym));
    let unsafe_call = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: unsafe_fn_ref, list_start: ok_ls, arg_count: ok_ac });
    let num_init = push_expr(&mut table, ExprView::IntLit(1));
    let num_ref = push_expr(&mut table, ExprView::Var(num));
    let non_call = push_expr(&mut table, ExprView::FnPtrCall { fn_expr: num_ref, list_start: 0, arg_count: 0 });
    let fp_nocap_ref = push_expr(&mut table, ExprView::Var(fp_from_nocap));

    add_test_fn(
        &mut table,
        "main",
        vec![(fp_unsafe_sym, unsafe_fn_ty)],
        TypeId::UNIT,
        false,
        vec![
            (StmtView::Let { name: outer, mutable: false, ty: TypeId::I32, init: outer_init }, sp()),
            (StmtView::Let { name: fp_from_nocap, mutable: false, ty: fn_i32_ty, init: nocap_e }, sp()),
            (StmtView::Let { name: fp_from_cap, mutable: false, ty: fn_i32_ty, init: cap_e }, sp()),
            (StmtView::Let { name: fp_safe, mutable: false, ty: fn_i32_ty, init: fp_nocap_ref }, sp()),
            (StmtView::Let { name: num, mutable: false, ty: TypeId::I32, init: num_init }, sp()),
            (StmtView::Expr(bad_arg_call), sp()),
            (StmtView::Expr(bad_arity_call), sp()),
            (StmtView::Expr(unsafe_call), sp()),
            (StmtView::Expr(non_call), sp()),
        ],
    );

    let report = SemaAnalyzer::analyze(&table);
    assert!(has_code(&report.diagnostics, "E0308"));
    assert!(has_code(&report.diagnostics, "E0401"));
    assert!(has_code(&report.diagnostics, "E0133"));
    assert!(has_code(&report.diagnostics, "E0618"));
    assert!(
        report.diagnostics.iter().any(|d| d.code == "E0308" && d.message.contains("do not capture")),
        "expected explicit capturing-closure coercion error: {:?}",
        report.diagnostics
    );
}
