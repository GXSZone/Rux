use super::*;
use crate::core::pod_ast::{
    EnumDef, EnumVariantDef, FunctionDef, MatchArm, StructDef, StructFieldDef, TraitImplDef,
};
use crate::core::BinaryOp;

fn bind1(a: SymbolId) -> [SymbolId; 8] {
    [
        a,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
    ]
}

fn bind2(a: SymbolId, b: SymbolId) -> [SymbolId; 8] {
    [
        a,
        b,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
        SymbolId::NONE,
    ]
}

fn add_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(SymbolId, TypeId)>,
    borrows: Vec<Option<BorrowKind>>,
    muts: Vec<bool>,
    stmts: Vec<(StmtView, Span)>,
) -> usize {
    let sym = table.symbols.intern(name);
    let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
    let idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: sym,
        name_span: Span::new(0, 4),
        params,
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: Span::new(0, 10),
    });
    if !borrows.is_empty() {
        table.set_fn_param_borrows(idx, borrows);
    }
    if !muts.is_empty() {
        table.set_fn_param_muts(idx, muts);
    }
    idx
}

fn push_call(table: &mut AstTable, callee: &str, args: &[ExprId], sp: Span) -> ExprId {
    let csym = table.symbols.intern(callee);
    let (ls, ac) = table.pod.push_expr_list(args);
    table.pod.push_expr(
        ExprView::Call {
            callee: csym,
            list_start: ls,
            arg_count: ac,
        },
        sp,
    )
}

fn setup_guard_pair_table() -> (AstTable, SymbolId, SymbolId, SymbolId, SymbolId, SymbolId) {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);
    let guard_sym = table.symbols.intern("Guard");
    let id_sym = table.symbols.intern("id");
    let buf_sym = table.symbols.intern("buf");
    table.structs.push(StructDef {
        name: guard_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: id_sym,
                ty: TypeId::I32,
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: buf_sym,
                ty: TypeId::VEC_I32,
                offset_bytes: 8,
                slot_index: 1,
                span: sp,
            },
        ],
        size_bytes: 24,
        align_bytes: 8,
        total_slots: 3,
        is_copy: false,
        span: sp,
    });
    table.set_struct_has_drop(0, true);

    let pair_sym = table.symbols.intern("__Tuple2_Guard_Guard");
    let f0 = table.symbols.intern("_0");
    let f1 = table.symbols.intern("_1");
    table.structs.push(StructDef {
        name: pair_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef {
                name: f0,
                ty: TypeId::struct_type(0),
                offset_bytes: 0,
                slot_index: 0,
                span: sp,
            },
            StructFieldDef {
                name: f1,
                ty: TypeId::struct_type(0),
                offset_bytes: 24,
                slot_index: 3,
                span: sp,
            },
        ],
        size_bytes: 48,
        align_bytes: 8,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });

    let g_param = table.symbols.intern("g");
    add_fn(
        &mut table,
        "take",
        vec![(g_param, TypeId::struct_type(0))],
        vec![None],
        vec![false],
        vec![],
    );
    let p_param = table.symbols.intern("p");
    add_fn(
        &mut table,
        "take_pair",
        vec![(p_param, TypeId::struct_type(1))],
        vec![None],
        vec![false],
        vec![],
    );
    let s_param = table.symbols.intern("s");
    add_fn(
        &mut table,
        "take_str",
        vec![(s_param, TypeId::STRING)],
        vec![None],
        vec![false],
        vec![],
    );
    (table, guard_sym, pair_sym, id_sym, buf_sym, f0)
}

#[test]
fn test_r3_1_vec_push_and_hashmap_insert_consume_owned_args_and_reject_borrowed() {
    let (mut table, guard_sym, _, id_sym, _, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);

    let m = table.symbols.intern("m");
    let k = table.symbols.intern("k");
    let v = table.symbols.intern("v");
    let k2 = table.symbols.intern("k2");
    let gs = table.symbols.intern("gs");
    let g = table.symbols.intern("g");

    let str_new = push_call(&mut table, "String::new", &[], sp);
    let hm_new = push_call(&mut table, "HashMap::new", &[], sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);

    // Valid: insert(k, v) then read m.len(); get/contains_key/remove on k2 keep k2 alive.
    let vm = table.pod.push_expr(ExprView::Var(m), sp);
    let vk = table.pod.push_expr(ExprView::Var(k), sp);
    let vv = table.pod.push_expr(ExprView::Var(v), sp);
    let c_ins = push_call(&mut table, "HashMap::insert", &[vm, vk, vv], sp);
    let vm2 = table.pod.push_expr(ExprView::Var(m), sp);
    let bk2 = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: k2 }, sp);
    let c_get = push_call(&mut table, "HashMap::get", &[vm2, bk2], sp);
    let vm3 = table.pod.push_expr(ExprView::Var(m), sp);
    let vk2_raw = table.pod.push_expr(ExprView::Var(k2), sp);
    let c_has = push_call(&mut table, "HashMap::contains_key", &[vm3, vk2_raw], sp);
    let vm4 = table.pod.push_expr(ExprView::Var(m), sp);
    let vk2_rm = table.pod.push_expr(ExprView::Var(k2), sp);
    let c_rm = push_call(&mut table, "HashMap::remove", &[vm4, vk2_rm], sp);
    let vk2_len_arg = table.pod.push_expr(ExprView::Var(k2), sp);
    let c_k2_len = push_call(&mut table, "String::len", &[vk2_len_arg], sp);
    let map_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);

    add_fn(
        &mut table,
        "valid_map_ops",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: true, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: k, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Let { name: v, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Let { name: k2, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Expr(c_ins), sp),
            (StmtView::Expr(c_get), sp),
            (StmtView::Expr(c_has), sp),
            (StmtView::Expr(c_rm), sp),
            (StmtView::Expr(c_k2_len), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Valid insert + readonly get/contains_key/remove must pass: {:?}", ok_rep.diagnostics);

    // Invalid: use v after m.insert(k, v), use k after m.insert(k, v), use g after gs.push(g)
    let vv_after = table.pod.push_expr(ExprView::Var(v), sp);
    let c_v_len = push_call(&mut table, "String::len", &[vv_after], sp);
    let vk_after = table.pod.push_expr(ExprView::Var(k), sp);
    let c_k_len = push_call(&mut table, "String::len", &[vk_after], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g },
        sp,
    );
    let vgs = table.pod.push_expr(ExprView::Var(gs), sp);
    let vg = table.pod.push_expr(ExprView::Var(g), sp);
    let c_push = push_call(&mut table, "Vec::push", &[vgs, vg], sp);
    let vg_after = table.pod.push_expr(ExprView::Var(g), sp);
    let read_gid = table.pod.push_expr(ExprView::FieldAccess { base: vg_after, field: id_sym }, sp);

    add_fn(
        &mut table,
        "bad_uam_insert_push",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: true, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: k, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Let { name: v, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Expr(c_ins), sp),
            (StmtView::Expr(c_v_len), sp),
            (StmtView::Expr(c_k_len), sp),
            (StmtView::Let { name: gs, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(0)), init: vec_new }, sp),
            (StmtView::Let { name: g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::Expr(c_push), sp),
            (StmtView::Expr(read_gid), sp),
        ],
    );
    let err_rep = SemaAnalyzer::analyze(&table);
    let e0382_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert_eq!(e0382_cnt, 3, "Expected 3 E0382 (v after insert, k after insert, g after push): {:?}", err_rep.diagnostics);

    // Invalid: passing borrowed &String / &Guard to Vec::push or HashMap::insert => E0507
    let ref_s = table.symbols.intern("ref_s");
    let vref_s = table.pod.push_expr(ExprView::Var(ref_s), sp);
    let vref_s2 = table.pod.push_expr(ExprView::Var(ref_s), sp);
    let out_v = table.symbols.intern("out_v");
    let vout = table.pod.push_expr(ExprView::Var(out_v), sp);
    let c_bad_push = push_call(&mut table, "Vec::push", &[vout, vref_s], sp);
    let vm_b = table.pod.push_expr(ExprView::Var(m), sp);
    let vk_b = table.pod.push_expr(ExprView::Var(k), sp);
    let c_bad_ins = push_call(&mut table, "HashMap::insert", &[vm_b, vref_s2, vk_b], sp);
    add_fn(
        &mut table,
        "bad_push_insert_borrowed",
        vec![(ref_s, TypeId::STRING)],
        vec![Some(BorrowKind::Shared)],
        vec![false],
        vec![
            (StmtView::Let { name: out_v, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vec_new }, sp),
            (StmtView::Expr(c_bad_push), sp),
            (StmtView::Let { name: m, mutable: true, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: k, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Expr(c_bad_ins), sp),
        ],
    );
    let bor_rep = SemaAnalyzer::analyze(&table);
    let e0507_cnt = bor_rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    assert_eq!(e0507_cnt, 2, "Expected 2 E0507 for pushing/inserting borrowed String: {:?}", bor_rep.diagnostics);
}

#[test]
fn test_r3_2_hashmap_borrowed_bindings_and_iter_mutation_conflict() {
    let (mut table, _, _, _, _, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);

    let m = table.symbols.intern("m");
    let k = table.symbols.intern("k");
    let v = table.symbols.intern("v");
    let v2 = table.symbols.intern("v2");
    let s_owned = table.symbols.intern("s_owned");
    let out = table.symbols.intern("out");
    let slot = table.symbols.intern("slot");
    let scrut = table.symbols.intern("scrut");
    let map_ty = TypeId::map_of(TypeId::STRING, TypeId::STRING);
    let hm_new = push_call(&mut table, "HashMap::new", &[], sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let str_new = push_call(&mut table, "String::new", &[], sp);
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);

    // Build `for (k, v) in &m` lowered shape with safe readonly ops + untyped alias `let v2 = v; v2.len();`
    let bm_k = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: m }, sp);
    let vslot_k = table.pod.push_expr(ExprView::Var(slot), sp);
    let key_call = push_call(&mut table, "__rux_hashmap_slot_key", &[bm_k, vslot_k], sp);
    let bm_v = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: m }, sp);
    let vslot_v = table.pod.push_expr(ExprView::Var(slot), sp);
    let val_call = push_call(&mut table, "__rux_hashmap_slot_val", &[bm_v, vslot_v], sp);
    let vv_len = table.pod.push_expr(ExprView::Var(v), sp);
    let c_len = push_call(&mut table, "String::len", &[vv_len], sp);
    let vv_trim = table.pod.push_expr(ExprView::Var(v), sp);
    let c_trim = push_call(&mut table, "__rux_str_trim", &[vv_trim], sp);
    let vv_alias = table.pod.push_expr(ExprView::Var(v), sp);
    let vv2 = table.pod.push_expr(ExprView::Var(v2), sp);
    let c_v2_len = push_call(&mut table, "String::len", &[vv2], sp);

    add_fn(
        &mut table,
        "valid_map_iter_readonly",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: false, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: slot, mutable: false, ty: TypeId::I32, init: zero }, sp),
            (StmtView::Let { name: k, mutable: true, ty: TypeId::STRING, init: key_call }, sp),
            (StmtView::Let { name: v, mutable: true, ty: TypeId::STRING, init: val_call }, sp),
            (StmtView::Expr(c_len), sp),
            (StmtView::Expr(c_trim), sp),
            (StmtView::Let { name: v2, mutable: false, ty: TypeId::UNKNOWN, init: vv_alias }, sp),
            (StmtView::Expr(c_v2_len), sp),
        ],
    );

    // Valid `if let Some(v) = m.get("a") { v.len(); }`
    let vm_get = table.pod.push_expr(ExprView::Var(m), sp);
    let ka = table.symbols.intern("a");
    let lit_a = table.pod.push_expr(ExprView::StrLit(ka), sp);
    let get_call = push_call(&mut table, "HashMap::get", &[vm_get, lit_a], sp);
    let vscrut = table.pod.push_expr(ExprView::Var(scrut), sp);
    let opt_sym = table.symbols.intern("Option");
    let some_sym = table.symbols.intern("Some");
    let v_match_body = table.pod.push_expr(ExprView::Var(v), sp);
    let (arms_s, arms_c) = table.pod.push_match_arms(&[
        MatchArm {
            enum_name: opt_sym,
            variant_name: some_sym,
            is_wildcard: false,
            bindings: bind1(v),
            binding_count: 1,
            body: v_match_body,
            span: sp,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: zero,
            span: sp,
        },
    ]);
    let ext_match = table.pod.push_expr(
        ExprView::Match { scrutinee: vscrut, arm_start: arms_s, arm_count: arms_c },
        sp,
    );
    let eb_1 = push_call(&mut table, "__elem_borrow", &[ext_match], sp);
    let vv_get_len = table.pod.push_expr(ExprView::Var(v), sp);
    let c_get_len = push_call(&mut table, "String::len", &[vv_get_len], sp);
    add_fn(
        &mut table,
        "valid_if_let_get_readonly",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: false, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: scrut, mutable: false, ty: TypeId::UNKNOWN, init: get_call }, sp),
            (StmtView::Let { name: v, mutable: true, ty: TypeId::STRING, init: eb_1 }, sp),
            (StmtView::Expr(c_get_len), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Readonly map iter & if let get must pass: {:?}", ok_rep.diagnostics);

    // Invalid: `for (k, v) in &m { out.push(v); take_str(k); let s_owned: String = v; }` => 3x E0507
    let vout = table.pod.push_expr(ExprView::Var(out), sp);
    let vv_push = table.pod.push_expr(ExprView::Var(v), sp);
    let c_out_push = push_call(&mut table, "Vec::push", &[vout, vv_push], sp);
    let vk_take = table.pod.push_expr(ExprView::Var(k), sp);
    let c_take_k = push_call(&mut table, "take_str", &[vk_take], sp);
    let vv_let = table.pod.push_expr(ExprView::Var(v), sp);
    add_fn(
        &mut table,
        "bad_map_iter_move_out",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: false, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: out, mutable: true, ty: TypeId::vec_of(TypeId::STRING), init: vec_new }, sp),
            (StmtView::Let { name: slot, mutable: false, ty: TypeId::I32, init: zero }, sp),
            (StmtView::Let { name: k, mutable: true, ty: TypeId::STRING, init: key_call }, sp),
            (StmtView::Let { name: v, mutable: true, ty: TypeId::STRING, init: val_call }, sp),
            (StmtView::Expr(c_out_push), sp),
            (StmtView::Expr(c_take_k), sp),
            (StmtView::Let { name: s_owned, mutable: false, ty: TypeId::STRING, init: vv_let }, sp),
        ],
    );

    // Invalid: `if let Some(v) = m.get("a") { take_str(v); let s_owned: String = v; }` => 2x E0507
    let vv_take2 = table.pod.push_expr(ExprView::Var(v), sp);
    let c_take_v2 = push_call(&mut table, "take_str", &[vv_take2], sp);
    let vv_let2 = table.pod.push_expr(ExprView::Var(v), sp);
    add_fn(
        &mut table,
        "bad_if_let_get_move_out",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: false, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: scrut, mutable: false, ty: TypeId::UNKNOWN, init: get_call }, sp),
            (StmtView::Let { name: v, mutable: true, ty: TypeId::STRING, init: eb_1 }, sp),
            (StmtView::Expr(c_take_v2), sp),
            (StmtView::Let { name: s_owned, mutable: false, ty: TypeId::STRING, init: vv_let2 }, sp),
        ],
    );

    // Invalid: `for x in xs.iter() { xs.push(3); }` => E0502
    let xs = table.symbols.intern("xs");
    let idx_sym = table.symbols.intern("__for_idx_0");
    let x_sym = table.symbols.intern("x");
    let v_idx = table.pod.push_expr(ExprView::Var(idx_sym), sp);
    let arr_idx = table.pod.push_expr(ExprView::ArrayIndex { base: xs, index: v_idx }, sp);
    let vxs = table.pod.push_expr(ExprView::Var(xs), sp);
    let three = table.pod.push_expr(ExprView::IntLit(3), sp);
    let c_xs_push = push_call(&mut table, "Vec::push", &[vxs, three], sp);
    let (w_start, w_len) = table.pod.push_stmts(&[
        (StmtView::Let { name: idx_sym, mutable: false, ty: TypeId::I32, init: zero }, sp),
        (StmtView::Let { name: x_sym, mutable: true, ty: TypeId::I32, init: arr_idx }, sp),
        (StmtView::Expr(c_xs_push), sp),
    ]);
    let w_cond = table.pod.push_expr(ExprView::BoolLit(true), sp);
    add_fn(
        &mut table,
        "bad_iter_mutate_vec",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: xs, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::While { cond: w_cond, body_start: w_start, body_len: w_len }, sp),
        ],
    );

    // Invalid: `for (k, v) in &m { m.insert(k2, v2); }` => E0502
    let vm_occ = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: m }, sp);
    let occ_call = push_call(&mut table, "__rux_hashmap_slot_occupied", &[vm_occ, zero], sp);
    let occ_cond = table.pod.push_expr(
        ExprView::Binary { op: BinaryOp::Ne, lhs: occ_call, rhs: zero },
        sp,
    );
    let (occ_s, occ_l) = table.pod.push_stmts(&[]);
    let vm_ins = table.pod.push_expr(ExprView::Var(m), sp);
    let vk_ins = table.pod.push_expr(ExprView::Var(k), sp);
    let vv_ins = table.pod.push_expr(ExprView::Var(v2), sp);
    let c_m_ins = push_call(&mut table, "HashMap::insert", &[vm_ins, vk_ins, vv_ins], sp);
    let (hm_w_start, hm_w_len) = table.pod.push_stmts(&[
        (StmtView::IfStmt { cond: occ_cond, then_start: occ_s, then_len: occ_l as u16, else_len: 0 }, sp),
        (StmtView::Expr(c_m_ins), sp),
    ]);
    add_fn(
        &mut table,
        "bad_map_iter_mutate",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m, mutable: true, ty: map_ty, init: hm_new }, sp),
            (StmtView::Let { name: k, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::Let { name: v2, mutable: false, ty: TypeId::STRING, init: str_new }, sp),
            (StmtView::While { cond: w_cond, body_start: hm_w_start, body_len: hm_w_len }, sp),
        ],
    );

    let err_rep = SemaAnalyzer::analyze(&table);
    let e0507_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    let e0502_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0502").count();
    assert_eq!(e0507_cnt, 5, "Expected 5 E0507 errors, got: {:?}", err_rep.diagnostics);
    assert_eq!(e0502_cnt, 2, "Expected 2 E0502 errors, got: {:?}", err_rep.diagnostics);
}

#[test]
fn test_r3_3_if_diverging_branches_and_while_shadow_continue() {
    let (mut table, guard_sym, _, id_sym, _, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);
    let g = table.symbols.intern("g");
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g },
        sp,
    );
    let cond = table.pod.push_expr(ExprView::BoolLit(true), sp);
    let vg = table.pod.push_expr(ExprView::Var(g), sp);
    let c_take = push_call(&mut table, "take", &[vg], sp);
    let vg_read = table.pod.push_expr(ExprView::Var(g), sp);
    let read_gid = table.pod.push_expr(ExprView::FieldAccess { base: vg_read, field: id_sym }, sp);

    // Valid: while { let g = ...; if cond { take(g); continue; } g.id; } g.id;
    let (div_then_s, div_then_l) = table.pod.push_stmts(&[
        (StmtView::Expr(c_take), sp),
        (StmtView::Continue, sp),
    ]);
    let (w_body_s, w_body_l) = table.pod.push_stmts(&[
        (StmtView::Let { name: g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
        (StmtView::IfStmt { cond, then_start: div_then_s, then_len: div_then_l as u16, else_len: 0 }, sp),
        (StmtView::Expr(read_gid), sp),
    ]);
    add_fn(
        &mut table,
        "valid_while_shadow_continue",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::While { cond, body_start: w_body_s, body_len: w_body_l }, sp),
            (StmtView::Expr(read_gid), sp),
        ],
    );

    // Valid: nested both-diverging `if outer { if inner { take(g); return 0; } else { return 0; } } g.id;`
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    let (inner_s, _) = table.pod.push_stmts(&[
        (StmtView::Expr(c_take), sp),
        (StmtView::Return(zero), sp),
        (StmtView::Return(zero), sp),
    ]);
    let (outer_s, outer_l) = table.pod.push_stmts(&[(
        StmtView::IfStmt { cond, then_start: inner_s, then_len: 2, else_len: 1 },
        sp,
    )]);
    add_fn(
        &mut table,
        "valid_nested_both_diverging",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::IfStmt { cond, then_start: outer_s, then_len: outer_l as u16, else_len: 0 }, sp),
            (StmtView::Expr(read_gid), sp),
        ],
    );

    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Diverging branch should not taint post-if state: {:?}", ok_rep.diagnostics);

    // Invalid: `if cond { return 0; } else { take(g); } g.id;` => E0382
    let (el_take_s, _) = table.pod.push_stmts(&[
        (StmtView::Return(zero), sp),
        (StmtView::Expr(c_take), sp),
    ]);
    add_fn(
        &mut table,
        "bad_else_non_diverging_move",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::IfStmt { cond, then_start: el_take_s, then_len: 1, else_len: 1 }, sp),
            (StmtView::Expr(read_gid), sp),
        ],
    );
    let err_rep = SemaAnalyzer::analyze(&table);
    assert_eq!(
        err_rep.diagnostics.iter().filter(|d| d.code == "E0382").count(),
        1,
        "Expected E0382 when non-diverging else branch moves g: {:?}",
        err_rep.diagnostics
    );
}

#[test]
fn test_r3_4_tuple_partial_field_move_enforces_e0382_and_allows_sibling() {
    let (mut table, guard_sym, pair_sym, id_sym, buf_sym, f0) = setup_guard_pair_table();
    let sp = Span::new(0, 10);
    let f1 = table.symbols.intern("_1");
    let p = table.symbols.intern("p");
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(
        ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g },
        sp,
    );
    let (ls_p, ll_p) = table.pod.push_expr_list(&[init_g, init_g]);
    let init_p = table.pod.push_expr(
        ExprView::StructInit { struct_name: pair_sym, list_start: ls_p, list_len: ll_p },
        sp,
    );
    let vp0 = table.pod.push_expr(ExprView::Var(p), sp);
    let p0 = table.pod.push_expr(ExprView::FieldAccess { base: vp0, field: f0 }, sp);
    let vp1 = table.pod.push_expr(ExprView::Var(p), sp);
    let p1 = table.pod.push_expr(ExprView::FieldAccess { base: vp1, field: f1 }, sp);
    let c_take_p0 = push_call(&mut table, "take", &[p0], sp);
    let c_take_p1 = push_call(&mut table, "take", &[p1], sp);

    // Valid: `take(p.0); take(p.1);`
    add_fn(
        &mut table,
        "valid_split_tuple_moves",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: p, mutable: false, ty: TypeId::struct_type(1), init: init_p }, sp),
            (StmtView::Expr(c_take_p0), sp),
            (StmtView::Expr(c_take_p1), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Moving distinct tuple fields p.0 and p.1 must pass: {:?}", ok_rep.diagnostics);

    // Invalid 1: `take(p.0); p.0.buf[0];` => E0382
    let p0_buf = table.pod.push_expr(ExprView::FieldAccess { base: p0, field: buf_sym }, sp);
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    let p0_buf_0 = table.pod.push_expr(ExprView::SliceIndex { base: p0_buf, index: zero }, sp);
    let p0_id = table.pod.push_expr(ExprView::FieldAccess { base: p0, field: id_sym }, sp);
    add_fn(
        &mut table,
        "bad_read_moved_tuple_field_buf",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: p, mutable: false, ty: TypeId::struct_type(1), init: init_p }, sp),
            (StmtView::Expr(c_take_p0), sp),
            (StmtView::Expr(p0_buf_0), sp),
        ],
    );

    // Invalid 2: `take(p.0); take_pair(p);` => E0382 (partially moved whole var)
    let vp_whole = table.pod.push_expr(ExprView::Var(p), sp);
    let c_take_whole = push_call(&mut table, "take_pair", &[vp_whole], sp);
    add_fn(
        &mut table,
        "bad_move_partially_moved_tuple",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: p, mutable: false, ty: TypeId::struct_type(1), init: init_p }, sp),
            (StmtView::Expr(c_take_p0), sp),
            (StmtView::Expr(c_take_whole), sp),
            (StmtView::Expr(p0_id), sp),
        ],
    );

    let err_rep = SemaAnalyzer::analyze(&table);
    let e0382_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert_eq!(e0382_cnt, 3, "Expected 3 E0382 for partial-move reuse/whole-move: {:?}", err_rep.diagnostics);
}

#[test]
fn test_r4_1_indexed_element_and_nested_field_move_reports_e0507_without_false_positive() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);
    let item_sym = table.symbols.intern("Item");
    let boxed_sym = table.symbols.intern("Boxed");
    let id_sym = table.symbols.intern("id");
    let name_sym = table.symbols.intern("name");
    let items_sym = table.symbols.intern("items");

    table.structs.push(StructDef {
        name: item_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: name_sym, ty: TypeId::STRING, offset_bytes: 8, slot_index: 1, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 8,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    table.structs.push(StructDef {
        name: boxed_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: items_sym, ty: TypeId::vec_of(TypeId::struct_type(0)), offset_bytes: 0, slot_index: 0, span: sp },
        ],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });

    let s_p = table.symbols.intern("s");
    add_fn(&mut table, "take_str", vec![(s_p, TypeId::STRING)], vec![None], vec![false], vec![]);
    let v_p = table.symbols.intern("v");
    add_fn(&mut table, "take_vec", vec![(v_p, TypeId::VEC_I32)], vec![None], vec![false], vec![]);

    let b = table.symbols.intern("b");
    let vv = table.symbols.intern("vv");
    let moved_s = table.symbols.intern("moved_s");
    let moved_v = table.symbols.intern("moved_v");
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    let one = table.pod.push_expr(ExprView::IntLit(1), sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let (ls_b, ll_b) = table.pod.push_expr_list(&[vec_new]);
    let init_b = table.pod.push_expr(ExprView::StructInit { struct_name: boxed_sym, list_start: ls_b, list_len: ll_b }, sp);

    // Valid readonly calls: `vv[0].len()`, `b.items[0].name.len()`, `b.items[0].name.starts_with("a")`, `vv[0][1]`, `b.items[0].id`
    let vb_ok = table.pod.push_expr(ExprView::Var(b), sp);
    let b_items_ok = table.pod.push_expr(ExprView::FieldAccess { base: vb_ok, field: items_sym }, sp);
    let b_items0_ok = table.pod.push_expr(ExprView::SliceIndex { base: b_items_ok, index: zero }, sp);
    let b_name_ok = table.pod.push_expr(ExprView::FieldAccess { base: b_items0_ok, field: name_sym }, sp);
    let b_id_ok = table.pod.push_expr(ExprView::FieldAccess { base: b_items0_ok, field: id_sym }, sp);
    let lit_a = table.symbols.intern("a");
    let str_a = table.pod.push_expr(ExprView::StrLit(lit_a), sp);
    let c_len = push_call(&mut table, "String::len", &[b_name_ok], sp);
    let c_sw = push_call(&mut table, "__rux_str_starts_with", &[b_name_ok, str_a], sp);
    let vv0_ok = table.pod.push_expr(ExprView::ArrayIndex { base: vv, index: zero }, sp);
    let c_vlen = push_call(&mut table, "Vec::len", &[vv0_ok], sp);
    let vv01_ok = table.pod.push_expr(ExprView::SliceIndex { base: vv0_ok, index: one }, sp);

    add_fn(
        &mut table,
        "valid_index_readonly",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: b, mutable: false, ty: TypeId::struct_type(1), init: init_b }, sp),
            (StmtView::Let { name: vv, mutable: false, ty: TypeId::vec_of(TypeId::VEC_I32), init: vec_new }, sp),
            (StmtView::Expr(c_len), sp),
            (StmtView::Expr(c_sw), sp),
            (StmtView::Expr(b_id_ok), sp),
            (StmtView::Expr(c_vlen), sp),
            (StmtView::Expr(vv01_ok), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Readonly indexed operations must pass: {:?}", ok_rep.diagnostics);

    // Invalid moves from index: `let moved_s = b.items[0].name;`, `let moved_v = vv[0];`, `take_str(b.items[0].name);`, `take_vec(vv[0]);`
    let c_take_s = push_call(&mut table, "take_str", &[b_name_ok], sp);
    let c_take_v = push_call(&mut table, "take_vec", &[vv0_ok], sp);
    add_fn(
        &mut table,
        "bad_index_moves",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: b, mutable: false, ty: TypeId::struct_type(1), init: init_b }, sp),
            (StmtView::Let { name: vv, mutable: false, ty: TypeId::vec_of(TypeId::VEC_I32), init: vec_new }, sp),
            (StmtView::Let { name: moved_s, mutable: false, ty: TypeId::UNKNOWN, init: b_name_ok }, sp),
            (StmtView::Let { name: moved_v, mutable: false, ty: TypeId::UNKNOWN, init: vv0_ok }, sp),
            (StmtView::Expr(c_take_s), sp),
            (StmtView::Expr(c_take_v), sp),
        ],
    );
    let err_rep = SemaAnalyzer::analyze(&table);
    let e0507_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0507").count();
    assert_eq!(e0507_cnt, 4, "Expected 4 E0507 for index element/field moves: {:?}", err_rep.diagnostics);
}

#[test]
fn test_r4_2_borrowed_vec_element_blocks_vec_mutation_with_e0502() {
    let mut table = AstTable::default();
    let sp = Span::new(0, 10);
    let item_sym = table.symbols.intern("Item");
    let id_sym = table.symbols.intern("id");
    let name_sym = table.symbols.intern("name");
    table.structs.push(StructDef {
        name: item_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: name_sym, ty: TypeId::STRING, offset_bytes: 8, slot_index: 1, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 8,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });

    let items = table.symbols.intern("items");
    let r = table.symbols.intern("r");
    let r2 = table.symbols.intern("r2");
    let v = table.symbols.intern("v");
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);

    // Build `let r = __elem_borrow(&items, items[0]).name;`
    let b_items = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: items }, sp);
    let idx_items = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: zero }, sp);
    let eb_items = push_call(&mut table, "__elem_borrow", &[b_items, idx_items], sp);
    let r_init = table.pod.push_expr(ExprView::FieldAccess { base: eb_items, field: name_sym }, sp);
    let v_items = table.pod.push_expr(ExprView::Var(items), sp);
    let pop_items = push_call(&mut table, "Vec::pop", &[v_items], sp);
    let vr = table.pod.push_expr(ExprView::Var(r), sp);
    let lit_h = table.symbols.intern("hello");
    let str_h = table.pod.push_expr(ExprView::StrLit(lit_h), sp);
    let r_sw = push_call(&mut table, "__rux_str_starts_with", &[vr, str_h], sp);

    // Valid: NLL releases `r` after `r_sw`, then `items.pop()` is allowed.
    add_fn(
        &mut table,
        "valid_elem_borrow_nll_release",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(0)), init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: r_init }, sp),
            (StmtView::Expr(r_sw), sp),
            (StmtView::Expr(pop_items), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "NLL-released element borrow should allow pop: {:?}", ok_rep.diagnostics);

    // Invalid 1: `let r = &items[0].name; items.pop(); if true { r.starts_with("hello"); }` => E0502
    let (if_then_s, if_then_l) = table.pod.push_stmts(&[(StmtView::Expr(r_sw), sp)]);
    let cond_true = table.pod.push_expr(ExprView::BoolLit(true), sp);
    add_fn(
        &mut table,
        "bad_elem_field_borrow_then_pop_before_if_use",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(0)), init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: r_init }, sp),
            (StmtView::Expr(pop_items), sp),
            (StmtView::IfStmt { cond: cond_true, then_start: if_then_s, then_len: if_then_l as u16, else_len: 0 }, sp),
        ],
    );

    // Invalid 2: `let r2 = &v[0]; v.push(4); *r2;` => E0502
    let b_v = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: v }, sp);
    let idx_v = table.pod.push_expr(ExprView::ArrayIndex { base: v, index: zero }, sp);
    let eb_v = push_call(&mut table, "__elem_borrow", &[b_v, idx_v], sp);
    let vv = table.pod.push_expr(ExprView::Var(v), sp);
    let four = table.pod.push_expr(ExprView::IntLit(4), sp);
    let push_v = push_call(&mut table, "Vec::push", &[vv, four], sp);
    let vr2 = table.pod.push_expr(ExprView::Var(r2), sp);
    let deref_r2 = table.pod.push_expr(ExprView::Deref(vr2), sp);
    add_fn(
        &mut table,
        "bad_scalar_elem_borrow_then_push",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: v, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r2, mutable: false, ty: TypeId::I32, init: eb_v }, sp),
            (StmtView::Expr(push_v), sp),
            (StmtView::Expr(deref_r2), sp),
        ],
    );

    let err_rep = SemaAnalyzer::analyze(&table);
    let e0502_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0502").count();
    assert_eq!(e0502_cnt, 2, "Expected 2 E0502 for live elem borrow + mutation: {:?}", err_rep.diagnostics);
}

#[test]
fn test_r4_3_impl_drop_struct_partial_move_reports_e0509() {
    let (mut table, guard_sym, _, id_sym, _, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);
    let wrap_sym = table.symbols.intern("WrapDrop");
    let f_a = table.symbols.intern("a");
    let f_b = table.symbols.intern("b");
    let wrap_idx = table.structs.len();
    table.structs.push(StructDef {
        name: wrap_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f_a, ty: TypeId::struct_type(0), offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_b, ty: TypeId::struct_type(0), offset_bytes: 24, slot_index: 3, span: sp },
        ],
        size_bytes: 48,
        align_bytes: 8,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    table.set_struct_has_drop(wrap_idx, true);

    let wd = table.symbols.intern("wd");
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g }, sp);
    let (ls_w, ll_w) = table.pod.push_expr_list(&[init_g, init_g]);
    let init_w = table.pod.push_expr(ExprView::StructInit { struct_name: wrap_sym, list_start: ls_w, list_len: ll_w }, sp);

    let vwd = table.pod.push_expr(ExprView::Var(wd), sp);
    let wd_a = table.pod.push_expr(ExprView::FieldAccess { base: vwd, field: f_a }, sp);
    let wd_a_id = table.pod.push_expr(ExprView::FieldAccess { base: wd_a, field: id_sym }, sp);

    // Valid: reading Copy subfield `wd.a.id` on Drop struct
    add_fn(
        &mut table,
        "valid_read_copy_field_of_drop_struct",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: wd, mutable: false, ty: TypeId::struct_type(wrap_idx as u32), init: init_w }, sp),
            (StmtView::Expr(wd_a_id), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Reading Copy field of Drop struct must pass: {:?}", ok_rep.diagnostics);

    // Invalid: `take(wd.a)` => E0509
    let c_take = push_call(&mut table, "take", &[wd_a], sp);
    add_fn(
        &mut table,
        "bad_move_field_of_drop_struct",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: wd, mutable: false, ty: TypeId::struct_type(wrap_idx as u32), init: init_w }, sp),
            (StmtView::Expr(c_take), sp),
        ],
    );
    let err_rep = SemaAnalyzer::analyze(&table);
    let e0509_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0509").count();
    assert_eq!(e0509_cnt, 1, "Expected E0509 when moving field out of Drop struct: {:?}", err_rep.diagnostics);
}

#[test]
fn test_r4_4_match_option_move_rejects_second_match_with_e0382() {
    let (mut table, _, _, id_sym, _, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);
    let opt_sym = table.symbols.intern("Option");
    let some_sym = table.symbols.intern("Some");
    let none_sym = table.symbols.intern("None");
    table.enums.push(crate::core::pod_ast::EnumDef {
        name: opt_sym,
        name_span: sp,
        variants: vec![
            crate::core::pod_ast::EnumVariantDef {
                name: none_sym,
                name_span: sp,
                discriminant: 0,
                payload_types: Vec::new(),
                span: sp,
            },
            crate::core::pod_ast::EnumVariantDef {
                name: some_sym,
                name_span: sp,
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: sp,
            },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp,
    });
    let opt = table.symbols.intern("opt");
    let v = table.symbols.intern("v");
    let g = table.symbols.intern("g");
    let g2 = table.symbols.intern("g2");
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let vv = table.pod.push_expr(ExprView::Var(v), sp);
    let pop_call = push_call(&mut table, "Vec::pop", &[vv], sp);
    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);

    let vg = table.pod.push_expr(ExprView::Var(g), sp);
    let c_take1 = push_call(&mut table, "take", &[vg], sp);
    let (a1_s, a1_c) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(g), binding_count: 1, body: c_take1, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: zero, span: sp },
    ]);
    let vopt1 = table.pod.push_expr(ExprView::Var(opt), sp);
    let match1 = table.pod.push_expr(ExprView::Match { scrutinee: vopt1, arm_start: a1_s, arm_count: a1_c }, sp);

    let vg2 = table.pod.push_expr(ExprView::Var(g2), sp);
    let c_take2 = push_call(&mut table, "take", &[vg2], sp);
    let (a2_s, a2_c) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(g2), binding_count: 1, body: c_take2, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: zero, span: sp },
    ]);
    let vopt2 = table.pod.push_expr(ExprView::Var(opt), sp);
    let match2 = table.pod.push_expr(ExprView::Match { scrutinee: vopt2, arm_start: a2_s, arm_count: a2_c }, sp);

    // Valid: borrow match reading `g.id` twice does not move `opt`
    let vg_id = table.pod.push_expr(ExprView::FieldAccess { base: vg, field: id_sym }, sp);
    let (ar_s, ar_c) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(g), binding_count: 1, body: vg_id, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: zero, span: sp },
    ]);
    let bor_opt_ro = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: opt }, sp);
    let match_ro = table.pod.push_expr(ExprView::Match { scrutinee: bor_opt_ro, arm_start: ar_s, arm_count: ar_c }, sp);
    add_fn(
        &mut table,
        "valid_match_opt_readonly",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: v, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(0)), init: vec_new }, sp),
            (StmtView::Let { name: opt, mutable: false, ty: TypeId::UNKNOWN, init: pop_call }, sp),
            (StmtView::Expr(match_ro), sp),
            (StmtView::Expr(match_ro), sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Readonly match on Option must pass: {:?}", ok_rep.diagnostics);

    // Invalid: match opt moving g, then second match opt => E0382
    add_fn(
        &mut table,
        "bad_double_match_move_opt",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: v, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(0)), init: vec_new }, sp),
            (StmtView::Let { name: opt, mutable: false, ty: TypeId::UNKNOWN, init: pop_call }, sp),
            (StmtView::Expr(match1), sp),
            (StmtView::Expr(match2), sp),
        ],
    );
    let err_rep = SemaAnalyzer::analyze(&table);
    let e0382_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert_eq!(e0382_cnt, 1, "Expected E0382 on second match after moving Option payload: {:?}", err_rep.diagnostics);
}

#[test]
fn test_r4_5_while_moving_outer_var_reports_e0382_and_nested_prefix_checks() {
    let (mut table, guard_sym, _, id_sym, buf_sym, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);

    // Outer + Inner for `adv_1`: `o.inner.buf` moved -> `take_inner(o.inner)` => E0382, `o.inner.id` => OK
    let inner_sym = table.symbols.intern("Inner");
    let outer_sym = table.symbols.intern("Outer");
    let f_inner = table.symbols.intern("inner");
    let inner_idx = table.structs.len();
    table.structs.push(StructDef {
        name: inner_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: buf_sym, ty: TypeId::VEC_I32, offset_bytes: 8, slot_index: 1, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 8,
        total_slots: 3,
        is_copy: false,
        span: sp,
    });
    let outer_idx = table.structs.len();
    table.structs.push(StructDef {
        name: outer_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f_inner, ty: TypeId::struct_type(inner_idx as u32), offset_bytes: 0, slot_index: 0, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 8,
        total_slots: 3,
        is_copy: false,
        span: sp,
    });
    let in_p = table.symbols.intern("in_p");
    add_fn(&mut table, "take_inner", vec![(in_p, TypeId::struct_type(inner_idx as u32))], vec![None], vec![false], vec![]);
    let v_p = table.symbols.intern("v_p");
    add_fn(&mut table, "take_vec", vec![(v_p, TypeId::VEC_I32)], vec![None], vec![false], vec![]);

    let g = table.symbols.intern("g");
    let o = table.symbols.intern("o");
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g }, sp);
    let init_in = table.pod.push_expr(ExprView::StructInit { struct_name: inner_sym, list_start: ls_g, list_len: ll_g }, sp);
    let (ls_o, ll_o) = table.pod.push_expr_list(&[init_in]);
    let init_o = table.pod.push_expr(ExprView::StructInit { struct_name: outer_sym, list_start: ls_o, list_len: ll_o }, sp);

    let cond = table.pod.push_expr(ExprView::BoolLit(true), sp);
    let vg = table.pod.push_expr(ExprView::Var(g), sp);
    let c_take = push_call(&mut table, "take", &[vg], sp);

    // Valid: `take_vec(o.inner.buf); o.inner.id;` (sibling field remains valid)
    let vo = table.pod.push_expr(ExprView::Var(o), sp);
    let o_inner = table.pod.push_expr(ExprView::FieldAccess { base: vo, field: f_inner }, sp);
    let o_inner_buf = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: buf_sym }, sp);
    let o_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: id_sym }, sp);
    let c_take_buf = push_call(&mut table, "take_vec", &[o_inner_buf], sp);
    add_fn(
        &mut table,
        "valid_sibling_after_nested_move",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: o, mutable: false, ty: TypeId::struct_type(outer_idx as u32), init: init_o }, sp),
            (StmtView::Expr(c_take_buf), sp),
            (StmtView::Expr(o_inner_id), sp),
        ],
    );

    // Valid: while moves outer `g` but reassigns `g` in same iteration
    let (w_re_s, w_re_l) = table.pod.push_stmts(&[
        (StmtView::Expr(c_take), sp),
        (StmtView::Assign { target: g, value: init_g }, sp),
    ]);
    add_fn(
        &mut table,
        "valid_while_move_with_reassign",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: g, mutable: true, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::While { cond, body_start: w_re_s, body_len: w_re_l }, sp),
        ],
    );
    let ok_rep = SemaAnalyzer::analyze(&table);
    assert!(ok_rep.is_ok(), "Valid sibling read and while-reassign must pass: {:?}", ok_rep.diagnostics);

    // Invalid 1: while moves outer `g` without reassign => E0382
    let (w_bad_s, w_bad_l) = table.pod.push_stmts(&[(StmtView::Expr(c_take), sp)]);
    add_fn(
        &mut table,
        "bad_while_move_outer_var",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: g, mutable: false, ty: TypeId::struct_type(0), init: init_g }, sp),
            (StmtView::While { cond, body_start: w_bad_s, body_len: w_bad_l }, sp),
        ],
    );

    // Invalid 2: `take_vec(o.inner.buf); take_inner(o.inner);` => E0382 (parent after nested child move)
    let c_take_inner = push_call(&mut table, "take_inner", &[o_inner], sp);
    add_fn(
        &mut table,
        "bad_parent_after_nested_child_move",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: o, mutable: false, ty: TypeId::struct_type(outer_idx as u32), init: init_o }, sp),
            (StmtView::Expr(c_take_buf), sp),
            (StmtView::Expr(c_take_inner), sp),
        ],
    );

    let err_rep = SemaAnalyzer::analyze(&table);
    let e0382_cnt = err_rep.diagnostics.iter().filter(|d| d.code == "E0382").count();
    assert!(
        e0382_cnt >= 2,
        "Expected at least 2 E0382 (while outer move + parent after nested child move), got: {:?}",
        err_rep.diagnostics
    );
}

#[test]
fn test_r5_path_field_assign_elem_borrow_mutability_and_concrete_enum_sema() {
    use crate::core::pod_ast::{EnumDef, EnumVariantDef};
    use crate::sema::view_mask::populate_ast_view_masks;

    let (mut table, guard_sym, _, id_sym, _buf_sym, _) = setup_guard_pair_table();
    let sp = Span::new(0, 10);

    // Build Inner { id: i32, name: String }, Outer { inner: Inner, other: i32 },
    // Item { id: i32, vals: Vec<i32> }, Store { items: Vec<Vec<i32>> },
    // __Result_i32_String, Holder { One(Guard), Pair(Guard, String), Empty }, Mixed { Num(i32), Text(String) }.
    let name_sym = table.symbols.intern("name");
    let inner_sym = table.symbols.intern("Inner");
    let outer_sym = table.symbols.intern("Outer");
    let item_sym = table.symbols.intern("Item");
    let store_sym = table.symbols.intern("Store");
    let f_inner = table.symbols.intern("inner");
    let f_other = table.symbols.intern("other");
    let f_vals = table.symbols.intern("vals");
    let f_items = table.symbols.intern("items");
    let f_missing = table.symbols.intern("missing");

    let inner_idx = table.structs.len();
    table.structs.push(StructDef {
        name: inner_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: name_sym, ty: TypeId::STRING, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let outer_idx = table.structs.len();
    table.structs.push(StructDef {
        name: outer_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: f_inner, ty: TypeId::struct_type(inner_idx as u32), offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_other, ty: TypeId::I32, offset_bytes: 20, slot_index: 5, span: sp },
        ],
        size_bytes: 24,
        align_bytes: 4,
        total_slots: 6,
        is_copy: false,
        span: sp,
    });
    let item_idx = table.structs.len();
    table.structs.push(StructDef {
        name: item_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: f_vals, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });
    let store_idx = table.structs.len();
    let vec_vec_i32 = TypeId::vec_of(TypeId::VEC_I32);
    table.structs.push(StructDef {
        name: store_sym,
        name_span: sp,
        fields: vec![StructFieldDef { name: f_items, ty: vec_vec_i32, offset_bytes: 0, slot_index: 0, span: sp }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });

    let res_sym = table.symbols.intern("__Result_i32_String");
    let err_sym = table.symbols.intern("Err");
    let ok_sym = table.symbols.intern("Ok");
    let res_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: res_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: err_sym, name_span: sp, discriminant: 0, payload_types: vec![TypeId::STRING], span: sp },
            EnumVariantDef { name: ok_sym, name_span: sp, discriminant: 1, payload_types: vec![TypeId::I32], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });

    let holder_sym = table.symbols.intern("Holder");
    let one_sym = table.symbols.intern("One");
    let pair_sym = table.symbols.intern("Pair");
    let empty_sym = table.symbols.intern("Empty");
    let holder_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: holder_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: one_sym, name_span: sp, discriminant: 0, payload_types: vec![TypeId::struct_type(0)], span: sp },
            EnumVariantDef { name: pair_sym, name_span: sp, discriminant: 1, payload_types: vec![TypeId::struct_type(0), TypeId::STRING], span: sp },
            EnumVariantDef { name: empty_sym, name_span: sp, discriminant: 2, payload_types: vec![], span: sp },
        ],
        max_payload_slots: 9,
        total_slots: 10,
        span: sp,
    });

    let mixed_sym = table.symbols.intern("Mixed");
    let num_sym = table.symbols.intern("Num");
    let text_sym = table.symbols.intern("Text");
    let mixed_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: mixed_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: num_sym, name_span: sp, discriminant: 0, payload_types: vec![TypeId::I32], span: sp },
            EnumVariantDef { name: text_sym, name_span: sp, discriminant: 1, payload_types: vec![TypeId::STRING], span: sp },
        ],
        max_payload_slots: 4,
        total_slots: 5,
        span: sp,
    });

    let s_p = table.symbols.intern("s_p");
    let in_p = table.symbols.intern("in_p");
    add_fn(&mut table, "take_str", vec![(s_p, TypeId::STRING)], vec![None], vec![false], vec![]);
    add_fn(&mut table, "take_inner", vec![(in_p, TypeId::struct_type(inner_idx as u32))], vec![None], vec![false], vec![]);

    // Method `Outer::set_inner_id(&mut self, v: i32) { self.inner.id = v; }`
    let self_sym = table.symbols.intern("self");
    let val_p = table.symbols.intern("v_in");
    let v_self = table.pod.push_expr(ExprView::Var(self_sym), sp);
    let self_inner = table.pod.push_expr(ExprView::FieldAccess { base: v_self, field: f_inner }, sp);
    let self_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: self_inner, field: id_sym }, sp);
    let v_val_p = table.pod.push_expr(ExprView::Var(val_p), sp);
    let (set_s, set_l) = table.pod.push_stmts(&[(
        StmtView::PathFieldAssign { target_expr: self_inner_id, value: v_val_p },
        sp,
    )]);
    let set_fn_idx = table.functions.len();
    table.functions.push(crate::core::pod_ast::FunctionDef {
        name: table.symbols.intern("Outer::set_inner_id"),
        name_span: sp,
        params: vec![(self_sym, TypeId::struct_type(outer_idx as u32)), (val_p, TypeId::I32)],
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: Some(outer_idx),
        receiver_borrow: Some(BorrowKind::Mutable),
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: set_s,
        stmt_len: set_l,
        span: sp,
    });
    table.set_fn_param_borrows(set_fn_idx, vec![Some(BorrowKind::Mutable), None]);
    table.set_fn_param_muts(set_fn_idx, vec![true, false]);

    // Valid test function covering R4-1, R4-2, R4-3.
    let o = table.symbols.intern("o");
    let ro_other = table.symbols.intern("ro_other");
    let items = table.symbols.intern("items");
    let r = table.symbols.intern("r");
    let store = table.symbols.intern("store");
    let r2 = table.symbols.intern("r2");
    let nums = table.symbols.intern("nums");
    let r_num = table.symbols.intern("r_num");
    let res_v = table.symbols.intern("res_v");
    let h_v = table.symbols.intern("h_v");
    let e_bind = table.symbols.intern("e_bind");
    let v_bind = table.symbols.intern("v_bind");
    let p_bind = table.symbols.intern("p_bind");
    let s_bind = table.symbols.intern("s_bind");

    let str_lit = table.pod.push_expr(ExprView::StrLit(table.symbols.intern("hello")), sp);
    let str_new = push_call(&mut table, "String::from", &[str_lit], sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let lit42 = table.pod.push_expr(ExprView::IntLit(42), sp);
    let (ls_in, ll_in) = table.pod.push_expr_list(&[lit1, str_new]);
    let init_in = table.pod.push_expr(ExprView::StructInit { struct_name: inner_sym, list_start: ls_in, list_len: ll_in }, sp);
    let (ls_o, ll_o) = table.pod.push_expr_list(&[init_in, lit1]);
    let init_o = table.pod.push_expr(ExprView::StructInit { struct_name: outer_sym, list_start: ls_o, list_len: ll_o }, sp);

    let vo = table.pod.push_expr(ExprView::Var(o), sp);
    let o_inner = table.pod.push_expr(ExprView::FieldAccess { base: vo, field: f_inner }, sp);
    let o_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: id_sym }, sp);
    let o_inner_name = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: name_sym }, sp);
    let borrow_other = table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o, field: f_other }, sp);
    let set_call = push_call(&mut table, "Outer::set_inner_id", &[vo, lit42], sp);
    let v_ro_other = table.pod.push_expr(ExprView::Var(ro_other), sp);
    let take_o_name = push_call(&mut table, "take_str", &[o_inner_name], sp);
    let str_len_o_name = push_call(&mut table, "String::len", &[o_inner_name], sp);

    let bor_items = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: items }, sp);
    let arr_idx_items = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: lit0 }, sp);
    let eb_items = push_call(&mut table, "__elem_borrow", &[bor_items, arr_idx_items], sp);
    let eb_items_vals = table.pod.push_expr(ExprView::FieldAccess { base: eb_items, field: f_vals }, sp);
    let vr = table.pod.push_expr(ExprView::Var(r), sp);
    let r_push = push_call(&mut table, "Vec::push", &[vr, lit42], sp);
    let vitems = table.pod.push_expr(ExprView::Var(items), sp);
    let items_len = push_call(&mut table, "Vec::len", &[vitems], sp);

    let (ls_st, ll_st) = table.pod.push_expr_list(&[vec_new]);
    let init_store = table.pod.push_expr(ExprView::StructInit { struct_name: store_sym, list_start: ls_st, list_len: ll_st }, sp);
    let bor_store_items = table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Mutable, base: store, field: f_items }, sp);
    let vstore = table.pod.push_expr(ExprView::Var(store), sp);
    let store_items = table.pod.push_expr(ExprView::FieldAccess { base: vstore, field: f_items }, sp);
    let slice_store_0 = table.pod.push_expr(ExprView::SliceIndex { base: store_items, index: lit0 }, sp);
    let eb_store = push_call(&mut table, "__elem_borrow", &[bor_store_items, slice_store_0], sp);
    let vr2 = table.pod.push_expr(ExprView::Var(r2), sp);
    let r2_push = push_call(&mut table, "Vec::push", &[vr2, lit42], sp);

    let bor_nums = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: nums }, sp);
    let arr_idx_nums = table.pod.push_expr(ExprView::ArrayIndex { base: nums, index: lit0 }, sp);
    let eb_nums = push_call(&mut table, "__elem_borrow", &[bor_nums, arr_idx_nums], sp);
    let v_rnum = table.pod.push_expr(ExprView::Var(r_num), sp);

    let (ls_err, ll_err) = table.pod.push_expr_list(&[str_new]);
    let init_res = table.pod.push_expr(
        ExprView::EnumInit { enum_name: res_sym, variant: err_sym, list_start: ls_err, payload_len: ll_err as u8 },
        sp,
    );
    let v_res = table.pod.push_expr(ExprView::Var(res_v), sp);
    let v_ebind = table.pod.push_expr(ExprView::Var(e_bind), sp);
    let v_vbind = table.pod.push_expr(ExprView::Var(v_bind), sp);
    let e_len_call = push_call(&mut table, "String::len", &[v_ebind], sp);
    let (res_as, res_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: res_sym, variant_name: ok_sym, is_wildcard: false, bindings: bind1(v_bind), binding_count: 1, body: v_vbind, span: sp },
        MatchArm { enum_name: res_sym, variant_name: err_sym, is_wildcard: false, bindings: bind1(e_bind), binding_count: 1, body: e_len_call, span: sp },
    ]);
    let match_res = table.pod.push_expr(ExprView::Match { scrutinee: v_res, arm_start: res_as, arm_count: res_ac }, sp);

    let (ls_g, ll_g) = table.pod.push_expr_list(&[lit1, vec_new]);
    let init_g = table.pod.push_expr(ExprView::StructInit { struct_name: guard_sym, list_start: ls_g, list_len: ll_g }, sp);
    let (ls_pair, ll_pair) = table.pod.push_expr_list(&[init_g, str_new]);
    let init_h = table.pod.push_expr(
        ExprView::EnumInit { enum_name: holder_sym, variant: pair_sym, list_start: ls_pair, payload_len: ll_pair as u8 },
        sp,
    );
    let vh = table.pod.push_expr(ExprView::Var(h_v), sp);
    let vp_bind = table.pod.push_expr(ExprView::Var(p_bind), sp);
    let vp_id = table.pod.push_expr(ExprView::FieldAccess { base: vp_bind, field: id_sym }, sp);
    let vs_bind = table.pod.push_expr(ExprView::Var(s_bind), sp);
    let s_len_call = push_call(&mut table, "String::len", &[vs_bind], sp);
    let pair_sum = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: vp_id, rhs: s_len_call }, sp);
    let (h_as, h_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: holder_sym, variant_name: one_sym, is_wildcard: false, bindings: bind1(p_bind), binding_count: 1, body: vp_id, span: sp },
        MatchArm { enum_name: holder_sym, variant_name: pair_sym, is_wildcard: false, bindings: bind2(p_bind, s_bind), binding_count: 2, body: pair_sum, span: sp },
        MatchArm { enum_name: holder_sym, variant_name: empty_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let match_h = table.pod.push_expr(ExprView::Match { scrutinee: vh, arm_start: h_as, arm_count: h_ac }, sp);

    // Diverging if arm moves o.inner.name then returns; subsequent read of o.inner.name is valid.
    let cond_b = table.pod.push_expr(ExprView::BoolLit(true), sp);
    let (div_s, div_l) = table.pod.push_stmts(&[
        (StmtView::Expr(take_o_name), sp),
        (StmtView::Return(lit1), sp),
    ]);

    add_fn(
        &mut table,
        "valid_r5_all",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: o, mutable: true, ty: TypeId::struct_type(outer_idx as u32), init: init_o }, sp),
            (StmtView::Let { name: ro_other, mutable: false, ty: TypeId::UNKNOWN, init: borrow_other }, sp),
            (StmtView::Expr(set_call), sp),
            (StmtView::Expr(v_ro_other), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_id, value: lit42 }, sp),
            (StmtView::Expr(take_o_name), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_name, value: str_new }, sp),
            (StmtView::Expr(str_len_o_name), sp),
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: eb_items_vals }, sp),
            (StmtView::Expr(r_push), sp),
            (StmtView::Expr(items_len), sp),
            (StmtView::Let { name: store, mutable: true, ty: TypeId::struct_type(store_idx as u32), init: init_store }, sp),
            (StmtView::Let { name: r2, mutable: false, ty: TypeId::UNKNOWN, init: eb_store }, sp),
            (StmtView::Expr(r2_push), sp),
            (StmtView::Let { name: nums, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r_num, mutable: false, ty: TypeId::UNKNOWN, init: eb_nums }, sp),
            (StmtView::Expr(v_rnum), sp),
            (StmtView::Let { name: res_v, mutable: false, ty: TypeId::enum_type(res_eidx as u32), init: init_res }, sp),
            (StmtView::Expr(match_res), sp),
            (StmtView::Let { name: h_v, mutable: false, ty: TypeId::enum_type(holder_eidx as u32), init: init_h }, sp),
            (StmtView::Expr(match_h), sp),
            (StmtView::IfStmt { cond: cond_b, then_start: div_s, then_len: div_l as u16, else_len: 0 }, sp),
            (StmtView::Expr(str_len_o_name), sp),
        ],
    );

    populate_ast_view_masks(&mut table);
    assert_eq!(
        table.functions[set_fn_idx].self_write_mask, 1,
        "PathFieldAssign `self.inner.id = v` must record top-level field 0 write bit"
    );
    let valid_rep = SemaAnalyzer::analyze(&table);
    assert!(
        valid_rep.is_ok(),
        "Valid R5 scenarios must pass Sema with zero errors, got: {:?}",
        valid_rep.diagnostics
    );

    // Negative cases:
    // 1. E0499: mutate items while r = &mut items[0].vals live (`a08a`) + Copy elem `&mut nums[0]` conflict
    // 2. E0506: write o.inner.id while r_in = &o.inner borrowed
    // 3. E0382: write o.inner.id after take_inner(o.inner) moved parent field
    // 4. E0596: mutate through shared ref `sr = &items[0].vals`
    // 5. E0384: rebind immutable `let r = &mut v; r = &mut v2;`
    // 6. E0609: missing nested field `o.inner.missing = 1`
    // 7. E0594: mutating nested field behind `&o`
    // 8. E0382: second match on `Mixed` after moving `Text(s)` variant payload
    let sr = table.symbols.intern("sr");
    let v1 = table.symbols.intern("v1");
    let v2 = table.symbols.intern("v2");
    let r_in = table.symbols.intern("r_in");
    let r_sh = table.symbols.intern("r_sh");
    let m_var = table.symbols.intern("m_var");
    let n_b = table.symbols.intern("n_b");
    let s_b = table.symbols.intern("s_b");

    let items_push = push_call(&mut table, "Vec::push", &[vitems, lit1], sp);
    let vnums = table.pod.push_expr(ExprView::Var(nums), sp);
    let nums_push = push_call(&mut table, "Vec::push", &[vnums, lit1], sp);
    let bor_in = table.pod.push_expr(ExprView::BorrowField { kind: BorrowKind::Shared, base: o, field: f_inner }, sp);
    let vr_in = table.pod.push_expr(ExprView::Var(r_in), sp);
    let vr_in_id = table.pod.push_expr(ExprView::FieldAccess { base: vr_in, field: id_sym }, sp);
    let take_in = push_call(&mut table, "take_inner", &[o_inner], sp);
    let bor_items_sh = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: items }, sp);
    let eb_items_sh = push_call(&mut table, "__elem_borrow", &[bor_items_sh, arr_idx_items], sp);
    let eb_items_sh_vals = table.pod.push_expr(ExprView::FieldAccess { base: eb_items_sh, field: f_vals }, sp);
    let vsr = table.pod.push_expr(ExprView::Var(sr), sp);
    let sr_push = push_call(&mut table, "Vec::push", &[vsr, lit1], sp);
    let bor_v1 = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v1 }, sp);
    let bor_v2 = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Mutable, target: v2 }, sp);
    let o_inner_missing = table.pod.push_expr(ExprView::FieldAccess { base: o_inner, field: f_missing }, sp);
    let bor_o_sh = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: o }, sp);
    let vr_sh = table.pod.push_expr(ExprView::Var(r_sh), sp);
    let rsh_inner = table.pod.push_expr(ExprView::FieldAccess { base: vr_sh, field: f_inner }, sp);
    let rsh_inner_id = table.pod.push_expr(ExprView::FieldAccess { base: rsh_inner, field: id_sym }, sp);

    let (ls_mx, ll_mx) = table.pod.push_expr_list(&[str_new]);
    let init_mx = table.pod.push_expr(
        ExprView::EnumInit { enum_name: mixed_sym, variant: text_sym, list_start: ls_mx, payload_len: ll_mx as u8 },
        sp,
    );
    let vm = table.pod.push_expr(ExprView::Var(m_var), sp);
    let vnb = table.pod.push_expr(ExprView::Var(n_b), sp);
    let vsb = table.pod.push_expr(ExprView::Var(s_b), sp);
    let take_sb = push_call(&mut table, "take_str", &[vsb], sp);
    let len_sb = push_call(&mut table, "String::len", &[vsb], sp);
    let (mx_as1, mx_ac1) = table.pod.push_match_arms(&[
        MatchArm { enum_name: mixed_sym, variant_name: num_sym, is_wildcard: false, bindings: bind1(n_b), binding_count: 1, body: vnb, span: sp },
        MatchArm { enum_name: mixed_sym, variant_name: text_sym, is_wildcard: false, bindings: bind1(s_b), binding_count: 1, body: take_sb, span: sp },
    ]);
    let (mx_as2, mx_ac2) = table.pod.push_match_arms(&[
        MatchArm { enum_name: mixed_sym, variant_name: num_sym, is_wildcard: false, bindings: bind1(n_b), binding_count: 1, body: vnb, span: sp },
        MatchArm { enum_name: mixed_sym, variant_name: text_sym, is_wildcard: false, bindings: bind1(s_b), binding_count: 1, body: len_sb, span: sp },
    ]);
    let match_mx1 = table.pod.push_expr(ExprView::Match { scrutinee: vm, arm_start: mx_as1, arm_count: mx_ac1 }, sp);
    let match_mx2 = table.pod.push_expr(ExprView::Match { scrutinee: vm, arm_start: mx_as2, arm_count: mx_ac2 }, sp);

    add_fn(
        &mut table,
        "bad_r5_conflicts",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: eb_items_vals }, sp),
            (StmtView::Expr(items_push), sp),
            (StmtView::Expr(r_push), sp),
            (StmtView::Let { name: nums, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r_num, mutable: false, ty: TypeId::UNKNOWN, init: eb_nums }, sp),
            (StmtView::Expr(nums_push), sp),
            (StmtView::Expr(v_rnum), sp),
            (StmtView::Let { name: sr, mutable: false, ty: TypeId::UNKNOWN, init: eb_items_sh_vals }, sp),
            (StmtView::Expr(sr_push), sp),
            (StmtView::Let { name: v1, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: v2, mutable: true, ty: TypeId::VEC_I32, init: vec_new }, sp),
            (StmtView::Let { name: r, mutable: false, ty: TypeId::UNKNOWN, init: bor_v1 }, sp),
            (StmtView::Assign { target: r, value: bor_v2 }, sp),
            (StmtView::Let { name: o, mutable: true, ty: TypeId::struct_type(outer_idx as u32), init: init_o }, sp),
            (StmtView::Let { name: r_in, mutable: false, ty: TypeId::UNKNOWN, init: bor_in }, sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_id, value: lit42 }, sp),
            (StmtView::Expr(vr_in_id), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_missing, value: lit1 }, sp),
            (StmtView::Let { name: r_sh, mutable: false, ty: TypeId::UNKNOWN, init: bor_o_sh }, sp),
            (StmtView::PathFieldAssign { target_expr: rsh_inner_id, value: lit1 }, sp),
            (StmtView::Expr(take_in), sp),
            (StmtView::PathFieldAssign { target_expr: o_inner_id, value: lit42 }, sp),
            (StmtView::Let { name: m_var, mutable: false, ty: TypeId::enum_type(mixed_eidx as u32), init: init_mx }, sp),
            (StmtView::Expr(match_mx1), sp),
            (StmtView::Expr(match_mx2), sp),
        ],
    );

    let bad_rep = SemaAnalyzer::analyze(&table);
    assert!(
        bad_rep.diagnostics.iter().filter(|d| d.code == "E0499").count() >= 2,
        "Expected >= 2 E0499 (non-Copy & Copy __elem_borrow conflicts): {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0506"),
        "Expected E0506 for o.inner.id = 42 while borrowed: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0596"),
        "Expected E0596 for sr.push on shared ref: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0384"),
        "Expected E0384 for rebinding immutable `let r`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0609"),
        "Expected E0609 for missing nested field o.inner.missing: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0594"),
        "Expected E0594 for mutating nested field behind `&o`: {:?}",
        bad_rep.diagnostics
    );
    assert!(
        bad_rep.diagnostics.iter().filter(|d| d.code == "E0382").count() >= 2,
        "Expected at least 2 E0382 (parent move + multi-variant enum second match), got: {:?}",
        bad_rep.diagnostics
    );
}

#[test]
fn test_sema_r6_block_arms_8bindings_indexed_field_assign_and_noncopy_read_field_move() {
    let mut table = AstTable::default();
    let sp = Span::new(10, 20);

    let id_sym = table.symbols.intern("id");
    let vals_sym = table.symbols.intern("vals");
    let items_sym = table.symbols.intern("items");
    let missing_sym = table.symbols.intern("missing");
    let drop_trait = table.symbols.intern("Drop");

    let probe_sym = table.symbols.intern("DropProbe");
    let probe_idx = table.structs.len();
    table.structs.push(StructDef {
        name: probe_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: id_sym,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: false,
        span: sp,
    });
    table.trait_impls.push(TraitImplDef {
        trait_name: drop_trait,
        struct_name: probe_sym,
        implemented_methods: vec![table.symbols.intern("drop")],
        span: sp,
    });
    table.set_struct_has_drop(probe_idx, true);

    let item_sym = table.symbols.intern("Item");
    let item_idx = table.structs.len();
    table.structs.push(StructDef {
        name: item_sym,
        name_span: sp,
        fields: vec![
            StructFieldDef { name: id_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: sp },
            StructFieldDef { name: vals_sym, ty: TypeId::VEC_I32, offset_bytes: 4, slot_index: 1, span: sp },
        ],
        size_bytes: 20,
        align_bytes: 4,
        total_slots: 5,
        is_copy: false,
        span: sp,
    });

    let store_sym = table.symbols.intern("Store");
    let store_idx = table.structs.len();
    table.structs.push(StructDef {
        name: store_sym,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: items_sym,
            ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)),
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 16,
        align_bytes: 4,
        total_slots: 4,
        is_copy: false,
        span: sp,
    });

    let multi_sym = table.symbols.intern("Multi");
    let triple_sym = table.symbols.intern("Triple");
    let oct_sym = table.symbols.intern("Oct");
    let empty_sym = table.symbols.intern("Empty");
    let multi_eidx = table.enums.len();
    let probe_ty = TypeId::struct_type(probe_idx as u32);
    table.enums.push(EnumDef {
        name: multi_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef {
                name: triple_sym,
                name_span: sp,
                discriminant: 0,
                payload_types: vec![probe_ty, TypeId::STRING, TypeId::VEC_I32],
                span: sp,
            },
            EnumVariantDef {
                name: oct_sym,
                name_span: sp,
                discriminant: 1,
                payload_types: vec![
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::I32,
                    TypeId::STRING,
                    TypeId::VEC_I32,
                    probe_ty,
                ],
                span: sp,
            },
            EnumVariantDef { name: empty_sym, name_span: sp, discriminant: 2, payload_types: vec![], span: sp },
        ],
        max_payload_slots: 12,
        total_slots: 13,
        span: sp,
    });

    let opt_sym = table.symbols.intern("__Option_DropProbe");
    let none_sym = table.symbols.intern("None");
    let some_sym = table.symbols.intern("Some");
    let opt_eidx = table.enums.len();
    table.enums.push(EnumDef {
        name: opt_sym,
        name_span: sp,
        variants: vec![
            EnumVariantDef { name: none_sym, name_span: sp, discriminant: 0, payload_types: vec![], span: sp },
            EnumVariantDef { name: some_sym, name_span: sp, discriminant: 1, payload_types: vec![probe_ty], span: sp },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: sp,
    });

    let lit0 = table.pod.push_expr(ExprView::IntLit(0), sp);
    let lit1 = table.pod.push_expr(ExprView::IntLit(1), sp);
    let lit42 = table.pod.push_expr(ExprView::IntLit(42), sp);
    let vec_new = push_call(&mut table, "Vec::new", &[], sp);
    let str_lit = table.pod.push_expr(ExprView::StrLit(table.symbols.intern("hi")), sp);
    let str_new = push_call(&mut table, "String::from", &[str_lit], sp);
    let (ls_p, ll_p) = table.pod.push_expr_list(&[lit1]);
    let init_probe = table.pod.push_expr(ExprView::StructInit { struct_name: probe_sym, list_start: ls_p, list_len: ll_p }, sp);
    let (ls_tri, ll_tri) = table.pod.push_expr_list(&[init_probe, str_new, vec_new]);
    let init_multi = table.pod.push_expr(ExprView::EnumInit { enum_name: multi_sym, variant: triple_sym, list_start: ls_tri, payload_len: ll_tri as u8 }, sp);

    // Valid function: wildcard slot0 (_, s, v), 8-binding arm, Block arm body, items[0].id = 42, store.items[0].id = 42.
    let m_var = table.symbols.intern("m_var");
    let m8_var = table.symbols.intern("m8_var");
    let b_s = table.symbols.intern("b_s");
    let b_v = table.symbols.intern("b_v");
    let tmp = table.symbols.intern("tmp");
    let items = table.symbols.intern("items");
    let store = table.symbols.intern("store");
    let k0 = table.symbols.intern("k0");
    let k1 = table.symbols.intern("k1");
    let k2 = table.symbols.intern("k2");
    let k3 = table.symbols.intern("k3");
    let k4 = table.symbols.intern("k4");
    let k5 = table.symbols.intern("k5");
    let k6 = table.symbols.intern("k6");
    let k7 = table.symbols.intern("k7");

    let e_b_s = table.pod.push_expr(ExprView::Var(b_s), sp);
    let vs_len = push_call(&mut table, "String::len", &[e_b_s], sp);
    let e_b_v = table.pod.push_expr(ExprView::Var(b_v), sp);
    let vv_len = push_call(&mut table, "Vec::len", &[e_b_v], sp);
    let sum_sv = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: vs_len, rhs: vv_len }, sp);
    let (blk_s, blk_l) = table.pod.push_stmts(&[(StmtView::Let { name: tmp, mutable: false, ty: TypeId::I32, init: sum_sv }, sp)]);
    let e_tmp = table.pod.push_expr(ExprView::Var(tmp), sp);
    let blk_body = table.pod.push_expr(ExprView::Block { stmt_start: blk_s, stmt_len: blk_l as u16, tail: e_tmp }, sp);
    let e_k0 = table.pod.push_expr(ExprView::Var(k0), sp);
    let e_k5 = table.pod.push_expr(ExprView::Var(k5), sp);
    let e_k6 = table.pod.push_expr(ExprView::Var(k6), sp);
    let e_k7 = table.pod.push_expr(ExprView::Var(k7), sp);
    let oct_tail = table.pod.push_expr(ExprView::FieldAccess { base: e_k7, field: id_sym }, sp);
    let oct_s_len = push_call(&mut table, "String::len", &[e_k5], sp);
    let oct_v_len = push_call(&mut table, "Vec::len", &[e_k6], sp);
    let oct_sum1 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: e_k0, rhs: oct_s_len }, sp);
    let oct_sum2 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: oct_sum1, rhs: oct_v_len }, sp);
    let oct_sum3 = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: oct_sum2, rhs: oct_tail }, sp);

    let (m_as, m_ac) = table.pod.push_match_arms(&[
        MatchArm {
            enum_name: multi_sym,
            variant_name: triple_sym,
            is_wildcard: false,
            bindings: [SymbolId::NONE, b_s, b_v, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE, SymbolId::NONE],
            binding_count: 3,
            body: blk_body,
            span: sp,
        },
        MatchArm {
            enum_name: multi_sym,
            variant_name: oct_sym,
            is_wildcard: false,
            bindings: [k0, k1, k2, k3, k4, k5, k6, k7],
            binding_count: 8,
            body: oct_sum3,
            span: sp,
        },
        MatchArm { enum_name: multi_sym, variant_name: empty_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let e_m_var = table.pod.push_expr(ExprView::Var(m_var), sp);
    let match_m = table.pod.push_expr(ExprView::Match { scrutinee: e_m_var, arm_start: m_as, arm_count: m_ac }, sp);
    let e_m8_var = table.pod.push_expr(ExprView::Var(m8_var), sp);
    let match_m8 = table.pod.push_expr(ExprView::Match { scrutinee: e_m8_var, arm_start: m_as, arm_count: m_ac }, sp);

    let items_0 = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: lit0 }, sp);
    let items_0_id = table.pod.push_expr(ExprView::FieldAccess { base: items_0, field: id_sym }, sp);
    let (ls_st, ll_st) = table.pod.push_expr_list(&[vec_new]);
    let init_store = table.pod.push_expr(ExprView::StructInit { struct_name: store_sym, list_start: ls_st, list_len: ll_st }, sp);
    let e_store = table.pod.push_expr(ExprView::Var(store), sp);
    let st_items = table.pod.push_expr(ExprView::FieldAccess { base: e_store, field: items_sym }, sp);
    let st_items_0 = table.pod.push_expr(ExprView::SliceIndex { base: st_items, index: lit0 }, sp);
    let st_items_0_id = table.pod.push_expr(ExprView::FieldAccess { base: st_items_0, field: id_sym }, sp);

    // Valid borrowed match on Option<DropProbe> followed by second borrowed match.
    let opt_ro = table.symbols.intern("opt_ro");
    let p_ro = table.symbols.intern("p_ro");
    let (ls_opt, ll_opt) = table.pod.push_expr_list(&[init_probe]);
    let init_opt = table.pod.push_expr(ExprView::EnumInit { enum_name: opt_sym, variant: some_sym, list_start: ls_opt, payload_len: ll_opt as u8 }, sp);
    let bor_opt = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: opt_ro }, sp);
    let e_p_ro = table.pod.push_expr(ExprView::Var(p_ro), sp);
    let p_ro_id = table.pod.push_expr(ExprView::FieldAccess { base: e_p_ro, field: id_sym }, sp);
    let (ro_as, ro_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(p_ro), binding_count: 1, body: p_ro_id, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let match_ro1 = table.pod.push_expr(ExprView::Match { scrutinee: bor_opt, arm_start: ro_as, arm_count: ro_ac }, sp);
    let e_opt_ro = table.pod.push_expr(ExprView::Var(opt_ro), sp);
    let match_ro2 = table.pod.push_expr(ExprView::Match { scrutinee: e_opt_ro, arm_start: ro_as, arm_count: ro_ac }, sp);

    add_fn(
        &mut table,
        "valid_r6_all",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: m_var, mutable: false, ty: TypeId::enum_type(multi_eidx as u32), init: init_multi }, sp),
            (StmtView::Expr(match_m), sp),
            (StmtView::Let { name: m8_var, mutable: false, ty: TypeId::enum_type(multi_eidx as u32), init: init_multi }, sp),
            (StmtView::Expr(match_m8), sp),
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::PathFieldAssign { target_expr: items_0_id, value: lit42 }, sp),
            (StmtView::Let { name: store, mutable: true, ty: TypeId::struct_type(store_idx as u32), init: init_store }, sp),
            (StmtView::PathFieldAssign { target_expr: st_items_0_id, value: lit42 }, sp),
            (StmtView::Let { name: opt_ro, mutable: false, ty: TypeId::enum_type(opt_eidx as u32), init: init_opt }, sp),
            (StmtView::Expr(match_ro1), sp),
            (StmtView::Expr(match_ro2), sp),
        ],
    );

    let valid_rep = SemaAnalyzer::analyze(&table);
    assert!(
        valid_rep.is_ok(),
        "Valid R6 scenarios must pass Sema with zero errors, got: {:?}",
        valid_rep.diagnostics
    );

    // Negative function:
    // 1. E0382 (R5-5): match opt { Some(p) => p.id, None => 0 } followed by second match opt
    // 2. E0384 (R5-4): immutable items_imm[0].id = 42
    // 3. E0609 (R5-4): items[0].missing = 42
    // 4. E0506 (R5-4): items[0].id = 42 while r_imm = &items is live
    // 5. E0425 (R5-4): items[unknown_idx].id = 42
    let opt_mv = table.symbols.intern("opt_mv");
    let p_mv = table.symbols.intern("p_mv");
    let e_p_mv = table.pod.push_expr(ExprView::Var(p_mv), sp);
    let p_mv_id = table.pod.push_expr(ExprView::FieldAccess { base: e_p_mv, field: id_sym }, sp);
    let (mv_as, mv_ac) = table.pod.push_match_arms(&[
        MatchArm { enum_name: opt_sym, variant_name: some_sym, is_wildcard: false, bindings: bind1(p_mv), binding_count: 1, body: p_mv_id, span: sp },
        MatchArm { enum_name: opt_sym, variant_name: none_sym, is_wildcard: false, bindings: [SymbolId::NONE; 8], binding_count: 0, body: lit0, span: sp },
    ]);
    let v_opt_mv = table.pod.push_expr(ExprView::Var(opt_mv), sp);
    let match_mv1 = table.pod.push_expr(ExprView::Match { scrutinee: v_opt_mv, arm_start: mv_as, arm_count: mv_ac }, sp);
    let match_mv2 = table.pod.push_expr(ExprView::Match { scrutinee: v_opt_mv, arm_start: mv_as, arm_count: mv_ac }, sp);

    let items_imm = table.symbols.intern("items_imm");
    let items_imm_0 = table.pod.push_expr(ExprView::ArrayIndex { base: items_imm, index: lit0 }, sp);
    let items_imm_0_id = table.pod.push_expr(ExprView::FieldAccess { base: items_imm_0, field: id_sym }, sp);
    let items_0_missing = table.pod.push_expr(ExprView::FieldAccess { base: items_0, field: missing_sym }, sp);
    let r_imm = table.symbols.intern("r_imm");
    let bor_items = table.pod.push_expr(ExprView::Borrow { kind: BorrowKind::Shared, target: items }, sp);
    let e_r_imm = table.pod.push_expr(ExprView::Var(r_imm), sp);
    let r_imm_len = push_call(&mut table, "Vec::len", &[e_r_imm], sp);
    let unk_idx = table.symbols.intern("unknown_idx");
    let e_unk_idx = table.pod.push_expr(ExprView::Var(unk_idx), sp);
    let items_unk_0 = table.pod.push_expr(ExprView::ArrayIndex { base: items, index: e_unk_idx }, sp);
    let items_unk_id = table.pod.push_expr(ExprView::FieldAccess { base: items_unk_0, field: id_sym }, sp);

    add_fn(
        &mut table,
        "bad_r6_checks",
        vec![],
        vec![],
        vec![],
        vec![
            (StmtView::Let { name: opt_mv, mutable: false, ty: TypeId::enum_type(opt_eidx as u32), init: init_opt }, sp),
            (StmtView::Expr(match_mv1), sp),
            (StmtView::Expr(match_mv2), sp),
            (StmtView::Let { name: items_imm, mutable: false, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::PathFieldAssign { target_expr: items_imm_0_id, value: lit42 }, sp),
            (StmtView::Let { name: items, mutable: true, ty: TypeId::vec_of(TypeId::struct_type(item_idx as u32)), init: vec_new }, sp),
            (StmtView::PathFieldAssign { target_expr: items_0_missing, value: lit42 }, sp),
            (StmtView::Let { name: r_imm, mutable: false, ty: TypeId::UNKNOWN, init: bor_items }, sp),
            (StmtView::PathFieldAssign { target_expr: items_0_id, value: lit42 }, sp),
            (StmtView::Expr(r_imm_len), sp),
            (StmtView::PathFieldAssign { target_expr: items_unk_id, value: lit42 }, sp),
        ],
    );

    let rep = SemaAnalyzer::analyze(&table);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0382"),
        "Expected E0382 for second match after non-Copy payload field read (c09/c09b): {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0384"),
        "Expected E0384 for immutable items_imm[0].id = 42: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0609"),
        "Expected E0609 for missing field items[0].missing = 42: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0506"),
        "Expected E0506 for items[0].id = 42 while borrowed: {:?}",
        rep.diagnostics
    );
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "E0425"),
        "Expected E0425 for undefined index in items[unknown_idx].id = 42: {:?}",
        rep.diagnostics
    );
}
