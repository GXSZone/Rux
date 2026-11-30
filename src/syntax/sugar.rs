//! Zero-bloat standard Rust Prelude ADT (`Option` / `Result`), method desugaring, and
//! `if let` / `while let` pattern-lowering helpers.
//!
//! Boundary invariant: depends strictly on `crate::core` (never referencing `parser` upward).

use crate::core::pod_ast::{AstTable, EnumDef, EnumVariantDef, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::TokenKind;
use std::collections::HashMap;

/// Lazily registers built-in `Option` (`None = 0`, `Some(i32) = 1`) or `Result`
/// (`Err(i32) = 0`, `Ok(i32) = 1`) in `table.enums` on first use.
///
/// Discriminant invariant: failure/empty (`None` / `Err`) is always `0`, and success
/// (`Some` / `Ok`) is always `1`, enabling uniform single-branch `?` (`ExprView::Try`) lowering.
pub(super) fn ensure_builtin_enum(table: &mut AstTable, name: &str) -> usize {
    let sym = table.symbols.intern(name);
    if let Some(idx) = table.enums.iter().position(|e| e.name == sym) {
        return idx;
    }
    let zsp = Span::new(0, 0);
    let variants = if name == "Result" {
        let err_s = table.symbols.intern("Err");
        let ok_s = table.symbols.intern("Ok");
        vec![
            EnumVariantDef {
                name: err_s,
                name_span: zsp,
                discriminant: 0,
                payload_types: vec![TypeId::I32],
                span: zsp,
            },
            EnumVariantDef {
                name: ok_s,
                name_span: zsp,
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: zsp,
            },
        ]
    } else {
        let none_s = table.symbols.intern("None");
        let some_s = table.symbols.intern("Some");
        vec![
            EnumVariantDef {
                name: none_s,
                name_span: zsp,
                discriminant: 0,
                payload_types: Vec::new(),
                span: zsp,
            },
            EnumVariantDef {
                name: some_s,
                name_span: zsp,
                discriminant: 1,
                payload_types: vec![TypeId::I32],
                span: zsp,
            },
        ]
    };

    let idx = table.enums.len();
    table.enums.push(EnumDef {
        name: sym,
        name_span: zsp,
        variants,
        max_payload_slots: 1,
        total_slots: 2,
        span: zsp,
    });
    idx
}

/// Maps unqualified Rust Prelude constructors (`Some`, `None`, `Ok`, `Err`) to `(enum_name, variant_name, has_payload)`.
pub(super) fn resolve_prelude_variant(ident: &str) -> Option<(&'static str, &'static str, bool)> {
    match ident {
        "Some" => Some(("Option", "Some", true)),
        "None" => Some(("Option", "None", false)),
        "Ok" => Some(("Result", "Ok", true)),
        "Err" => Some(("Result", "Err", true)),
        _ => None,
    }
}

/// Desugars standard `Option` / `Result` combinator methods (`is_some`, `is_none`, `is_ok`,
/// `is_err`, `unwrap`, `unwrap_or`) directly into exhaustive `ExprView::Match` nodes.
pub(super) fn lower_adt_method_sugar(
    table: &mut AstTable,
    receiver: ExprId,
    method: &str,
    arg0: Option<ExprId>,
    is_result_hint: bool,
    span: Span,
    bind_sym: SymbolId,
) -> Option<ExprId> {
    let (enum_str, ok_var, fail_var, fail_binds) = match method {
        "is_some" | "is_none" => ("Option", "Some", "None", 0u8),
        "is_ok" | "is_err" => ("Result", "Ok", "Err", 1u8),
        "unwrap" | "unwrap_or" => {
            if is_result_hint {
                ("Result", "Ok", "Err", 1u8)
            } else {
                ("Option", "Some", "None", 0u8)
            }
        }
        _ => return None,
    };

    let _ = ensure_builtin_enum(table, enum_str);
    let enum_sym = table.symbols.intern(enum_str);
    let ok_sym = table.symbols.intern(ok_var);
    let fail_sym = table.symbols.intern(fail_var);

    let (ok_body, fail_body) = match method {
        "is_some" | "is_ok" => (
            table.pod.push_expr(ExprView::BoolLit(true), span),
            table.pod.push_expr(ExprView::BoolLit(false), span),
        ),
        "is_none" | "is_err" => (
            table.pod.push_expr(ExprView::BoolLit(false), span),
            table.pod.push_expr(ExprView::BoolLit(true), span),
        ),
        "unwrap" => (
            table.pod.push_expr(ExprView::Var(bind_sym), span),
            table.pod.push_expr(ExprView::IntLit(0), span),
        ),
        "unwrap_or" => {
            let def_e = arg0.unwrap_or_else(|| table.pod.push_expr(ExprView::IntLit(0), span));
            (table.pod.push_expr(ExprView::Var(bind_sym), span), def_e)
        }
        _ => return None,
    };

    let arms = [
        MatchArm {
            enum_name: enum_sym,
            variant_name: ok_sym,
            is_wildcard: false,
            bindings: [bind_sym, SymbolId::NONE],
            binding_count: 1,
            body: ok_body,
            span,
        },
        MatchArm {
            enum_name: enum_sym,
            variant_name: fail_sym,
            is_wildcard: false,
            bindings: [if fail_binds > 0 { bind_sym } else { SymbolId::NONE }, SymbolId::NONE],
            binding_count: fail_binds,
            body: fail_body,
            span,
        },
    ];
    let (arm_start, arm_count) = table.pod.push_match_arms(&arms);
    Some(table.pod.push_expr(
        ExprView::Match {
            scrutinee: receiver,
            arm_start,
            arm_count,
        },
        span,
    ))
}

/// Synthesizes the boolean condition expression (`match scrut { Pat => 1 != 0, _ => 0 != 0 }`)
/// and optional payload extractor for `if let` and `while let` statements.
pub(super) fn build_if_let_parts(
    table: &mut AstTable,
    scrut_sym: SymbolId,
    enum_name: SymbolId,
    variant_name: SymbolId,
    bindings: [SymbolId; 2],
    binding_count: u8,
    span: Span,
) -> (ExprId, Vec<(SymbolId, ExprId)>) {
    let scrut_var1 = table.pod.push_expr(ExprView::Var(scrut_sym), span);
    let one = table.pod.push_expr(ExprView::IntLit(1), span);
    let zero = table.pod.push_expr(ExprView::IntLit(0), span);
    let cond_arms = [
        MatchArm {
            enum_name,
            variant_name,
            is_wildcard: false,
            bindings,
            binding_count,
            body: one,
            span,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 2],
            binding_count: 0,
            body: zero,
            span,
        },
    ];
    let (c_start, c_count) = table.pod.push_match_arms(&cond_arms);
    let raw_match = table.pod.push_expr(
        ExprView::Match {
            scrutinee: scrut_var1,
            arm_start: c_start,
            arm_count: c_count,
        },
        span,
    );
    let zero_cmp = table.pod.push_expr(ExprView::IntLit(0), span);
    let bool_cond = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Ne,
            lhs: raw_match,
            rhs: zero_cmp,
        },
        span,
    );

    let mut extractors = Vec::new();
    for i in 0..(binding_count as usize).min(2) {
        let bsym = bindings[i];
        if bsym != SymbolId::NONE {
            let scrut_v = table.pod.push_expr(ExprView::Var(scrut_sym), span);
            let b_ref = table.pod.push_expr(ExprView::Var(bsym), span);
            let z_def = table.pod.push_expr(ExprView::IntLit(0), span);
            let ext_arms = [
                MatchArm {
                    enum_name,
                    variant_name,
                    is_wildcard: false,
                    bindings,
                    binding_count,
                    body: b_ref,
                    span,
                },
                MatchArm {
                    enum_name: SymbolId::NONE,
                    variant_name: SymbolId::NONE,
                    is_wildcard: true,
                    bindings: [SymbolId::NONE; 2],
                    binding_count: 0,
                    body: z_def,
                    span,
                },
            ];
            let (e_start, e_count) = table.pod.push_match_arms(&ext_arms);
            let ext_expr = table.pod.push_expr(
                ExprView::Match {
                    scrutinee: scrut_v,
                    arm_start: e_start,
                    arm_count: e_count,
                },
                span,
            );
            extractors.push((bsym, ext_expr));
        }
    }

    (bool_cond, extractors)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_for_range_loop(
    table: &mut AstTable,
    var_sym: SymbolId,
    cur_sym: SymbolId,
    end_sym: SymbolId,
    start_expr: ExprId,
    end_expr: ExprId,
    inclusive: bool,
    user_body: Vec<(StmtView, Span)>,
    var_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    out.push((
        StmtView::Let {
            name: cur_sym,
            mutable: true,
            ty: TypeId::I32,
            init: start_expr,
        },
        var_span,
    ));
    out.push((
        StmtView::Let {
            name: end_sym,
            mutable: false,
            ty: TypeId::I32,
            init: end_expr,
        },
        var_span,
    ));

    let cur_var_cond = table.pod.push_expr(ExprView::Var(cur_sym), var_span);
    let end_var_cond = table.pod.push_expr(ExprView::Var(end_sym), var_span);
    let cond = table.pod.push_expr(
        ExprView::Binary {
            op: if inclusive { BinaryOp::Le } else { BinaryOp::Lt },
            lhs: cur_var_cond,
            rhs: end_var_cond,
        },
        var_span,
    );

    let mut loop_stmts = Vec::with_capacity(user_body.len() + 2);
    let cur_var_bind = table.pod.push_expr(ExprView::Var(cur_sym), var_span);
    loop_stmts.push((
        StmtView::Let {
            name: var_sym,
            mutable: true,
            ty: TypeId::I32,
            init: cur_var_bind,
        },
        var_span,
    ));
    let cur_var_inc = table.pod.push_expr(ExprView::Var(cur_sym), var_span);
    let one = table.pod.push_expr(ExprView::IntLit(1), var_span);
    let inc_expr = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: cur_var_inc,
            rhs: one,
        },
        var_span,
    );
    loop_stmts.push((
        StmtView::Assign {
            target: cur_sym,
            value: inc_expr,
        },
        var_span,
    ));
    loop_stmts.extend(user_body);

    let (body_start, body_len) = table.pod.push_stmts(&loop_stmts);
    out.push((
        StmtView::While {
            cond,
            body_start,
            body_len,
        },
        full_span,
    ));
}

pub(super) fn token_binop_prec(kind: TokenKind) -> Option<(BinaryOp, u8)> {
    match kind {
        TokenKind::Pipe => Some((BinaryOp::BitOr, 3)),
        TokenKind::Caret => Some((BinaryOp::BitXor, 4)),
        TokenKind::Amp => Some((BinaryOp::BitAnd, 5)),
        TokenKind::EqEq => Some((BinaryOp::Eq, 6)),
        TokenKind::BangEq => Some((BinaryOp::Ne, 6)),
        TokenKind::Lt => Some((BinaryOp::Lt, 7)),
        TokenKind::LtEq => Some((BinaryOp::Le, 7)),
        TokenKind::Gt => Some((BinaryOp::Gt, 7)),
        TokenKind::GtEq => Some((BinaryOp::Ge, 7)),
        TokenKind::Shl => Some((BinaryOp::Shl, 8)),
        TokenKind::Shr => Some((BinaryOp::Shr, 8)),
        TokenKind::Plus => Some((BinaryOp::Add, 9)),
        TokenKind::Minus => Some((BinaryOp::Sub, 9)),
        TokenKind::Star => Some((BinaryOp::Mul, 10)),
        TokenKind::Slash => Some((BinaryOp::Div, 10)),
        TokenKind::Percent => Some((BinaryOp::Rem, 10)),
        _ => None,
    }
}

pub(super) fn normalize_std_path(path: &str, aliases: &HashMap<String, &'static str>) -> String {
    match path {
        "std::fs::write" | "fs::write" => "fs_write".to_string(),
        "std::fs::metadata_len" | "fs::metadata_len" => "fs_size".to_string(),
        "std::process::exit" | "process::exit" => "process_exit".to_string(),
        other => aliases
            .get(other)
            .map(|&s| s.to_string())
            .unwrap_or_else(|| other.to_string()),
    }
}

pub(super) fn ensure_bool_pod_expr(table: &mut AstTable, expr: ExprId) -> ExprId {
    match table.pod.expr_node(expr) {
        Some((
            ExprView::BoolLit(_)
            | ExprView::If { .. }
            | ExprView::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge,
                ..
            },
            _,
        )) => expr,
        Some((_, sp)) => {
            let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
            table.pod.push_expr(
                ExprView::Binary {
                    op: BinaryOp::Ne,
                    lhs: expr,
                    rhs: zero,
                },
                sp,
            )
        }
        None => expr,
    }
}

pub(super) fn build_short_circuit_expr(
    table: &mut AstTable,
    is_or: bool,
    lhs: ExprId,
    raw_rhs: ExprId,
    op_span: Span,
    full_span: Span,
) -> ExprId {
    let rhs = ensure_bool_pod_expr(table, raw_rhs);
    if is_or {
        let one = table.pod.push_expr(ExprView::IntLit(1), op_span);
        table.pod.push_expr(
            ExprView::If {
                cond: lhs,
                then_expr: one,
                else_expr: rhs,
                has_else: true,
            },
            full_span,
        )
    } else {
        let zero = table.pod.push_expr(ExprView::IntLit(0), op_span);
        table.pod.push_expr(
            ExprView::If {
                cond: lhs,
                then_expr: rhs,
                else_expr: zero,
                has_else: true,
            },
            full_span,
        )
    }
}

pub(super) fn build_assert_eq_stmt(
    table: &mut AstTable,
    lhs: ExprId,
    rhs: ExprId,
    kw_span: Span,
    full_span: Span,
) -> (StmtView, Span) {
    let cond = table
        .pod
        .push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs, rhs }, kw_span);
    let err_code = table.pod.push_expr(ExprView::IntLit(101), kw_span);
    let (t_start, _) = table.pod.push_stmts(&[(StmtView::Return(err_code), kw_span)]);
    (
        StmtView::IfStmt {
            cond,
            then_start: t_start,
            then_len: 1,
            else_len: 0,
        },
        full_span,
    )
}

pub(super) fn build_ordered_struct_init(
    table: &mut AstTable,
    struct_name: SymbolId,
    expected: &[SymbolId],
    provided: &[(SymbolId, ExprId)],
    tok_span: Span,
    full_span: Span,
) -> ExprId {
    let mut ordered = Vec::with_capacity(expected.len());
    for &ef in expected {
        if let Some(&(_, eid)) = provided.iter().find(|(k, _)| *k == ef) {
            ordered.push(eid);
        } else {
            ordered.push(table.pod.push_expr(ExprView::IntLit(0), tok_span));
        }
    }
    let (list_start, list_len) = table.pod.push_expr_list(&ordered);
    table.pod.push_expr(
        ExprView::StructInit {
            struct_name,
            list_start,
            list_len,
        },
        full_span,
    )
}

pub(super) fn build_elem_borrow_expr(
    table: &mut AstTable,
    kind: BorrowKind,
    target: SymbolId,
    index: ExprId,
    span: Span,
) -> ExprId {
    let callee = table.symbols.intern("__elem_borrow");
    let loan_arg = table.pod.push_expr(ExprView::Borrow { kind, target }, span);
    let idx_arg = table.pod.push_expr(ExprView::ArrayIndex { base: target, index }, span);
    let (list_start, arg_count) = table.pod.push_expr_list(&[loan_arg, idx_arg]);
    table.pod.push_expr(
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        },
        span,
    )
}

pub(super) fn emit_vec_push_stmt(
    table: &mut AstTable,
    vec_sym: SymbolId,
    elem: ExprId,
    span: Span,
) -> (StmtView, Span) {
    let push_callee = table.symbols.intern("Vec::push");
    let v_expr = table.pod.push_expr(ExprView::Var(vec_sym), span);
    let (list_start, arg_count) = table.pod.push_expr_list(&[v_expr, elem]);
    let call = table.pod.push_expr(
        ExprView::Call {
            callee: push_callee,
            list_start,
            arg_count,
        },
        span,
    );
    (StmtView::Expr(call), span)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_for_collection_loop(
    table: &mut AstTable,
    coll_sym: SymbolId,
    is_slice: bool,
    elem_ty: TypeId,
    var_sym: SymbolId,
    idx_sym: SymbolId,
    cur_sym: SymbolId,
    end_sym: SymbolId,
    mut user_body: Vec<(StmtView, Span)>,
    var_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    let zero = table.pod.push_expr(ExprView::IntLit(0), var_span);
    let coll_var = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
    let (end_expr, elem_expr) = if is_slice {
        let len_e = table.pod.push_expr(ExprView::SliceLen(coll_var), var_span);
        let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let c_v2 = table.pod.push_expr(ExprView::Var(coll_sym), var_span);
        let ld = table.pod.push_expr(ExprView::SliceIndex { base: c_v2, index: idx_v }, var_span);
        (len_e, ld)
    } else {
        let len_fn = table.symbols.intern("Vec::len");
        let (ls, lc) = table.pod.push_expr_list(&[coll_var]);
        let len_e = table.pod.push_expr(
            ExprView::Call { callee: len_fn, list_start: ls, arg_count: lc },
            var_span,
        );
        let idx_v = table.pod.push_expr(ExprView::Var(idx_sym), var_span);
        let ld = table.pod.push_expr(ExprView::ArrayIndex { base: coll_sym, index: idx_v }, var_span);
        (len_e, ld)
    };
    user_body.insert(
        0,
        (
            StmtView::Let {
                name: var_sym,
                mutable: true,
                ty: elem_ty,
                init: elem_expr,
            },
            var_span,
        ),
    );
    emit_for_range_loop(table, idx_sym, cur_sym, end_sym, zero, end_expr, false, user_body, var_span, full_span, out);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_while_let_loop(
    table: &mut AstTable,
    scrut_sym: SymbolId,
    scrut_expr: ExprId,
    enum_sym: SymbolId,
    var_sym: SymbolId,
    binds: [SymbolId; 2],
    b_cnt: u8,
    bind_ty: TypeId,
    user_body: Vec<(StmtView, Span)>,
    kw_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    let (cond_ok, extractors) = build_if_let_parts(table, scrut_sym, enum_sym, var_sym, binds, b_cnt, kw_span);
    let zero = table.pod.push_expr(ExprView::IntLit(0), kw_span);
    let not_ok = table.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: cond_ok, rhs: zero }, kw_span);
    let (brk_start, _) = table.pod.push_stmts(&[(StmtView::Break, kw_span)]);
    let mut body = Vec::with_capacity(2 + extractors.len() + user_body.len());
    body.push((StmtView::Let { name: scrut_sym, mutable: false, ty: TypeId::UNKNOWN, init: scrut_expr }, kw_span));
    body.push((StmtView::IfStmt { cond: not_ok, then_start: brk_start, then_len: 1, else_len: 0 }, kw_span));
    for (bsym, ext_e) in extractors {
        body.push((StmtView::Let { name: bsym, mutable: true, ty: bind_ty, init: ext_e }, kw_span));
    }
    body.extend(user_body);
    let (body_start, body_len) = table.pod.push_stmts(&body);
    let t_cond = table.pod.push_expr(ExprView::BoolLit(true), kw_span);
    out.push((StmtView::While { cond: t_cond, body_start, body_len }, full_span));
}


