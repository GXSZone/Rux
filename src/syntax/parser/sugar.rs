//! Zero-bloat standard Rust Prelude ADT (`Option` / `Result`), method desugaring, and
//! `if let` / `while let` pattern-lowering helpers.
//!
//! Boundary invariant: depends strictly on `crate::core` (never referencing `parser` upward).

use crate::core::pod_ast::{AstTable, EnumDef, EnumVariantDef, ExprView, MatchArm, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId, TypeKind};
use crate::syntax::lexer::TokenKind;
use crate::syntax::state::PodParser;
use std::collections::HashMap;

/// Lazily registers built-in `Option` (`None = 0`, `Some(i32) = 1`) or `Result`
/// (`Err(i32) = 0`, `Ok(i32) = 1`) in `table.enums` on first use.
///
pub(in crate::syntax) fn parse_from_str_radix_ok_ty(cname: &str) -> Option<TypeId> {
    let bare = cname
        .strip_prefix("core::num::")
        .or_else(|| cname.strip_prefix("std::num::"))
        .unwrap_or(cname);
    match bare {
        "u8::from_str_radix" => Some(TypeId::U8),
        "i8::from_str_radix" => Some(TypeId::I8),
        "u16::from_str_radix" => Some(TypeId::U16),
        "i16::from_str_radix" => Some(TypeId::I16),
        "u32::from_str_radix" => Some(TypeId::U32),
        "i32::from_str_radix" => Some(TypeId::I32),
        "u64::from_str_radix" => Some(TypeId::U64),
        "i64::from_str_radix" => Some(TypeId::I64),
        "usize::from_str_radix" => Some(TypeId::USIZE),
        "isize::from_str_radix" => Some(TypeId::ISIZE),
        _ => None,
    }
}

pub(in crate::syntax) fn is_char_from_u32_call_name(cname: &str) -> bool {
    matches!(
        cname,
        "char::from_u32" | "core::char::from_u32" | "std::char::from_u32"
    )
}

/// Discriminant invariant: failure/empty (`None` / `Err`) is always `0`, and success
/// (`Some` / `Ok`) is always `1`, enabling uniform single-branch `?` (`ExprView::Try`) lowering.
pub(in crate::syntax) fn ensure_builtin_enum(table: &mut AstTable, name: &str) -> usize {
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
pub(in crate::syntax) fn resolve_prelude_variant(ident: &str) -> Option<(&'static str, &'static str, bool)> {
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
pub(in crate::syntax) fn lower_adt_method_sugar(
    table: &mut AstTable,
    receiver: ExprId,
    method: &str,
    arg0: Option<ExprId>,
    enum_str: &str,
    span: Span,
    bind_sym: SymbolId,
) -> Option<ExprId> {
    let (ok_var, fail_var, fail_binds) = match method {
        "is_some" | "is_none" => ("Some", "None", 0u8),
        "is_ok" | "is_err" => ("Ok", "Err", 1u8),
        "unwrap" | "unwrap_or" | "expect" => {
            if enum_str == "Result" || enum_str.starts_with("__Result_") {
                ("Ok", "Err", 1u8)
            } else {
                ("Some", "None", 0u8)
            }
        }
        _ => return None,
    };

    if matches!(enum_str, "Option" | "Result") {
        let _ = ensure_builtin_enum(table, enum_str);
    }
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
        "expect" => {
            let abort_sym = table.symbols.intern("intrinsic::abort");
            let abort_call = table.pod.push_expr(ExprView::Call { callee: abort_sym, list_start: 0, arg_count: 0 }, span);
            (
                table.pod.push_expr(ExprView::Var(bind_sym), span),
                table.pod.push_expr(ExprView::UnsafeBlock(abort_call), span),
            )
        }
        "unwrap_or" => {
            let def_e = arg0.unwrap_or_else(|| table.pod.push_expr(ExprView::IntLit(0), span));
            (table.pod.push_expr(ExprView::Var(bind_sym), span), def_e)
        }
        _ => return None,
    };

    let mut ok_binds = [SymbolId::NONE; 8];
    ok_binds[0] = bind_sym;
    let mut fail_binds_arr = [SymbolId::NONE; 8];
    if fail_binds > 0 {
        fail_binds_arr[0] = bind_sym;
    }
    let arms = [
        MatchArm {
            enum_name: enum_sym,
            variant_name: ok_sym,
            is_wildcard: false,
            bindings: ok_binds,
            binding_count: 1,
            body: ok_body,
            span,
        },
        MatchArm {
            enum_name: enum_sym,
            variant_name: fail_sym,
            is_wildcard: false,
            bindings: fail_binds_arr,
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

#[allow(clippy::too_many_arguments)]
pub(in crate::syntax) fn emit_for_range_loop(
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

pub(in crate::syntax) fn token_binop_prec(kind: TokenKind) -> Option<(BinaryOp, u8)> {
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

pub(in crate::syntax) fn normalize_std_path(path: &str, aliases: &HashMap<String, &'static str>) -> String {
    match path {
        "std::fs::write" | "fs::write" => "fs_write".to_string(),
        "std::fs::metadata_len" | "fs::metadata_len" => "fs_size".to_string(),
        "std::process::exit" | "process::exit" => "process_exit".to_string(),
        "std::fs::read_to_string" | "fs::read_to_string" => "__rux_fs_read_to_string".to_string(),
        "std::fs::read" | "fs::read" => "__rux_fs_read".to_string(),
        "std::env::args" | "env::args" => "__rux_env_args".to_string(),
        other => aliases
            .get(other)
            .map(|&s| s.to_string())
            .unwrap_or_else(|| other.to_string()),
    }
}

pub(in crate::syntax) fn ensure_bool_pod_expr(table: &mut AstTable, expr: ExprId) -> ExprId {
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

pub(in crate::syntax) fn build_short_circuit_expr(
    table: &mut AstTable,
    is_or: bool,
    lhs: ExprId,
    raw_rhs: ExprId,
    op_span: Span,
    full_span: Span,
) -> ExprId {
    let rhs = ensure_bool_pod_expr(table, raw_rhs);
    if is_or {
        let one = table.pod.push_expr(ExprView::BoolLit(true), op_span);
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
        let zero = table.pod.push_expr(ExprView::BoolLit(false), op_span);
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

fn build_assert_cond_stmt(
    table: &mut AstTable,
    fail_cond: ExprId,
    line: i32,
    kw_span: Span,
    full_span: Span,
) -> (StmtView, Span) {
    let line_lit = table.pod.push_expr(ExprView::IntLit(line), kw_span);
    let (arg_start, arg_count) = table.pod.push_expr_list(&[line_lit]);
    let fail_fn = table.symbols.intern("__rux_assert_fail");
    let call_expr = table.pod.push_expr(
        ExprView::Call {
            callee: fail_fn,
            list_start: arg_start,
            arg_count,
        },
        kw_span,
    );
    let (t_start, _) = table.pod.push_stmts(&[(StmtView::Expr(call_expr), kw_span)]);
    (
        StmtView::IfStmt {
            cond: fail_cond,
            then_start: t_start,
            then_len: 1,
            else_len: 0,
        },
        full_span,
    )
}

pub(in crate::syntax) fn build_assert_stmt(
    table: &mut AstTable,
    cond_expr: ExprId,
    line: i32,
    kw_span: Span,
    full_span: Span,
) -> (StmtView, Span) {
    let zero = table.pod.push_expr(ExprView::IntLit(0), kw_span);
    let fail_cond = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: cond_expr,
            rhs: zero,
        },
        kw_span,
    );
    build_assert_cond_stmt(table, fail_cond, line, kw_span, full_span)
}

pub(in crate::syntax) fn build_assert_eq_stmt(
    table: &mut AstTable,
    lhs: ExprId,
    rhs: ExprId,
    line: i32,
    kw_span: Span,
    full_span: Span,
) -> (StmtView, Span) {
    let fail_cond = table
        .pod
        .push_expr(ExprView::Binary { op: BinaryOp::Ne, lhs, rhs }, kw_span);
    build_assert_cond_stmt(table, fail_cond, line, kw_span, full_span)
}

pub(in crate::syntax) fn build_assert_ne_stmt(
    table: &mut AstTable,
    lhs: ExprId,
    rhs: ExprId,
    line: i32,
    kw_span: Span,
    full_span: Span,
) -> (StmtView, Span) {
    let fail_cond = table
        .pod
        .push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs, rhs }, kw_span);
    build_assert_cond_stmt(table, fail_cond, line, kw_span, full_span)
}

pub(in crate::syntax) fn build_ordered_struct_init(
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

pub(in crate::syntax) fn build_elem_borrow_expr(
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

pub(in crate::syntax) fn emit_vec_push_stmt(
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
pub(in crate::syntax) fn emit_while_let_loop(
    table: &mut AstTable,
    cont_sym: SymbolId,
    scrut_pending: Vec<(StmtView, Span)>,
    scrut_expr: ExprId,
    enum_sym: SymbolId,
    var_sym: SymbolId,
    binds: [SymbolId; 8],
    b_cnt: u8,
    mut_mask: u8,
    ref_mask: u8,
    user_body: Vec<(StmtView, Span)>,
    pat_span: Span,
    kw_span: Span,
    full_span: Span,
    out: &mut Vec<(StmtView, Span)>,
) {
    let one = table.pod.push_expr(ExprView::IntLit(1), kw_span);
    let zero = table.pod.push_expr(ExprView::IntLit(0), kw_span);
    let pat_body = if user_body.is_empty() {
        one
    } else {
        let (ub_start, ub_len) = table.pod.push_stmts(&user_body);
        table.pod.push_expr(
            ExprView::Block {
                stmt_start: ub_start,
                stmt_len: ub_len as u16,
                tail: one,
            },
            pat_span,
        )
    };
    let arms = [
        MatchArm {
            enum_name: enum_sym,
            variant_name: var_sym,
            is_wildcard: false,
            bindings: binds,
            binding_count: b_cnt,
            body: pat_body,
            span: pat_span,
        },
        MatchArm {
            enum_name: SymbolId::NONE,
            variant_name: SymbolId::NONE,
            is_wildcard: true,
            bindings: [SymbolId::NONE; 8],
            binding_count: 0,
            body: zero,
            span: kw_span,
        },
    ];
    let (arm_start, arm_count) =
        table
            .pod
            .push_match_arms_with_muts_and_refs(&arms, &[mut_mask, 0], &[ref_mask, 0]);
    let match_e = table.pod.push_expr(
        ExprView::Match {
            scrutinee: scrut_expr,
            arm_start,
            arm_count,
        },
        pat_span,
    );

    let cont_v = table.pod.push_expr(ExprView::Var(cont_sym), kw_span);
    let zero_cmp = table.pod.push_expr(ExprView::IntLit(0), kw_span);
    let is_done = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Eq,
            lhs: cont_v,
            rhs: zero_cmp,
        },
        kw_span,
    );
    let (brk_start, _) = table.pod.push_stmts(&[(StmtView::Break, kw_span)]);

    let mut body = Vec::with_capacity(scrut_pending.len() + 2);
    body.extend(scrut_pending);
    body.push((
        StmtView::Let {
            name: cont_sym,
            mutable: false,
            ty: TypeId::I32,
            init: match_e,
        },
        pat_span,
    ));
    body.push((
        StmtView::IfStmt {
            cond: is_done,
            then_start: brk_start,
            then_len: 1,
            else_len: 0,
        },
        kw_span,
    ));

    let (body_start, body_len) = table.pod.push_stmts(&body);
    let t_cond = table.pod.push_expr(ExprView::BoolLit(true), kw_span);
    out.push((
        StmtView::While {
            cond: t_cond,
            body_start,
            body_len,
        },
        full_span,
    ));
}

pub(in crate::syntax) fn emit_cli_args_collect(
    table: &mut AstTable,
    pending_stmts: &mut Vec<(StmtView, Span)>,
    vec_vars: &mut HashMap<SymbolId, TypeId>,
    synth_counter: &mut u32,
    sp: Span,
) -> ExprId {
    let mut next_sym = |prefix: &str| {
        let id = *synth_counter;
        *synth_counter += 1;
        table.symbols.intern(&format!("__{}_{}", prefix, id))
    };
    let vec_sym = next_sym("cli_args");
    let idx_sym = next_sym("cli_i");
    let len_sym = next_sym("cli_n");
    let item_sym = next_sym("cli_s");

    let vec_new = table.symbols.intern("Vec::new");
    let init_vec = table.pod.push_expr(
        ExprView::Call {
            callee: vec_new,
            list_start: 0,
            arg_count: 0,
        },
        sp,
    );
    pending_stmts.push((
        StmtView::Let {
            name: vec_sym,
            mutable: true,
            ty: TypeId::vec_of(TypeId::STRING),
            init: init_vec,
        },
        sp,
    ));
    vec_vars.insert(vec_sym, TypeId::STRING);

    let argc_sym = table.symbols.intern("__rux_cli_argc");
    let argc_call = table.pod.push_expr(
        ExprView::Call {
            callee: argc_sym,
            list_start: 0,
            arg_count: 0,
        },
        sp,
    );
    pending_stmts.push((
        StmtView::Let {
            name: len_sym,
            mutable: false,
            ty: TypeId::I32,
            init: argc_call,
        },
        sp,
    ));

    let zero = table.pod.push_expr(ExprView::IntLit(0), sp);
    pending_stmts.push((
        StmtView::Let {
            name: idx_sym,
            mutable: true,
            ty: TypeId::I32,
            init: zero,
        },
        sp,
    ));

    let idx_cond = table.pod.push_expr(ExprView::Var(idx_sym), sp);
    let len_cond = table.pod.push_expr(ExprView::Var(len_sym), sp);
    let cond = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Lt,
            lhs: idx_cond,
            rhs: len_cond,
        },
        sp,
    );

    let idx_arg = table.pod.push_expr(ExprView::Var(idx_sym), sp);
    let cli_at = table.symbols.intern("__rux_cli_arg");
    let (ls, ac) = table.pod.push_expr_list(&[idx_arg]);
    let arg_call = table.pod.push_expr(
        ExprView::Call {
            callee: cli_at,
            list_start: ls,
            arg_count: ac,
        },
        sp,
    );
    let vec_v = table.pod.push_expr(ExprView::Var(vec_sym), sp);
    let item_v = table.pod.push_expr(ExprView::Var(item_sym), sp);
    let push_sym = table.symbols.intern("Vec::push");
    let (pls, pac) = table.pod.push_expr_list(&[vec_v, item_v]);
    let push_call = table.pod.push_expr(
        ExprView::Call {
            callee: push_sym,
            list_start: pls,
            arg_count: pac,
        },
        sp,
    );
    let idx_inc = table.pod.push_expr(ExprView::Var(idx_sym), sp);
    let one = table.pod.push_expr(ExprView::IntLit(1), sp);
    let next_idx = table.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: idx_inc,
            rhs: one,
        },
        sp,
    );
    let body = [
        (
            StmtView::Let {
                name: item_sym,
                mutable: false,
                ty: TypeId::STRING,
                init: arg_call,
            },
            sp,
        ),
        (StmtView::Expr(push_call), sp),
        (
            StmtView::Assign {
                target: idx_sym,
                value: next_idx,
            },
            sp,
        ),
    ];
    let (body_start, body_len) = table.pod.push_stmts(&body);
    pending_stmts.push((
        StmtView::While {
            cond,
            body_start,
            body_len,
        },
        sp,
    ));
    table.pod.push_expr(ExprView::Var(vec_sym), sp)
}

impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn collect_expr_untyped_arg_roots(
        &self,
        expr: ExprId,
        out: &mut Vec<SymbolId>,
        depth: usize,
    ) {
        if expr == ExprId::NONE || depth >= 16 {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr) else {
            return;
        };
        match view {
            ExprView::Var(sym)
            | ExprView::Borrow { target: sym, .. }
            | ExprView::BorrowField { base: sym, .. } => {
                if (self.untyped_vec_vars.contains(&sym)
                    || self.untyped_vec_links.contains_key(&sym)
                    || self.untyped_push_links.contains_key(&sym))
                    && !out.contains(&sym)
                {
                    out.push(sym);
                }
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
            }
            ExprView::ArrayIndex { base: sym, .. } => {
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
                if let Some(entries) = self.untyped_push_links.get(&sym) {
                    for (_, linked) in entries {
                        for &r in linked {
                            if !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                }
            }
            ExprView::FieldAccess { base, .. }
            | ExprView::SliceIndex { base, .. }
            | ExprView::Deref(base) => {
                self.collect_expr_untyped_arg_roots(base, out, depth + 1);
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::StructInit {
                list_start,
                list_len,
                ..
            } => {
                for &elem in self.table.pod.expr_list(list_start, list_len) {
                    self.collect_expr_untyped_arg_roots(elem, out, depth + 1);
                }
            }
            _ => {}
        }
    }

    pub(in crate::syntax) fn record_untyped_push_link(&mut self, recv: ExprId, arg: ExprId) {
        let mut arg_roots = Vec::new();
        self.collect_expr_untyped_arg_roots(arg, &mut arg_roots, 0);
        if arg_roots.is_empty() {
            return;
        }
        let mut cur = recv;
        let mut recv_sym = None;
        for _ in 0..8 {
            match self.table.pod.expr_node(cur).map(|(v, _)| v) {
                Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => {
                    recv_sym = Some(sym);
                    break;
                }
                Some(ExprView::Deref(inner)) => cur = inner,
                _ => break,
            }
        }
        if let Some(rsym) = recv_sym {
            if self.untyped_vec_vars.contains(&rsym) || self.inferred_let_vars.contains(&rsym) {
                self.untyped_push_links
                    .entry(rsym)
                    .or_default()
                    .push((arg, arg_roots));
            }
        }
    }

    fn collect_expr_target_vec_syms(
        &self,
        expr: ExprId,
        out: &mut Vec<SymbolId>,
        depth: usize,
    ) {
        if expr == ExprId::NONE || depth >= 16 {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(expr) else {
            return;
        };
        match view {
            ExprView::Var(sym)
            | ExprView::Borrow { target: sym, .. }
            | ExprView::BorrowField { base: sym, .. } => {
                if !out.contains(&sym) {
                    out.push(sym);
                }
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
            }
            ExprView::ArrayIndex { base: sym, .. } => {
                if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                    for &r in linked {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    }
                }
                if let Some(entries) = self.untyped_push_links.get(&sym) {
                    for (_, linked) in entries {
                        for &r in linked {
                            if !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let mut inner = Vec::new();
                self.collect_expr_target_vec_syms(base, &mut inner, depth + 1);
                for sym in inner {
                    if let Some((_, linked)) = self.untyped_vec_links.get(&sym) {
                        for &r in linked {
                            if !out.contains(&r) {
                                out.push(r);
                            }
                        }
                    }
                    if let Some(entries) = self.untyped_push_links.get(&sym) {
                        for (_, linked) in entries {
                            for &r in linked {
                                if !out.contains(&r) {
                                    out.push(r);
                                }
                            }
                        }
                    }
                }
            }
            ExprView::FieldAccess { base, .. } | ExprView::Deref(base) => {
                self.collect_expr_target_vec_syms(base, out, depth + 1);
            }
            ExprView::ArrayLit {
                list_start,
                list_len,
            }
            | ExprView::StructInit {
                list_start,
                list_len,
                ..
            } => {
                for &elem in self.table.pod.expr_list(list_start, list_len) {
                    self.collect_expr_target_vec_syms(elem, out, depth + 1);
                }
            }
            _ => {}
        }
    }

    pub(in crate::syntax) fn collect_expr_untyped_vec_roots(
        &self,
        expr: ExprId,
        out: &mut Vec<SymbolId>,
        depth: usize,
    ) {
        let mut syms = Vec::new();
        self.collect_expr_target_vec_syms(expr, &mut syms, depth);
        for s in syms {
            if self.untyped_vec_vars.contains(&s) && !out.contains(&s) {
                out.push(s);
            }
        }
    }

    pub(in crate::syntax) fn backpatch_untyped_vec_vars(
        &mut self,
        targets: &[SymbolId],
        elem_ty: TypeId,
        resolve_ty: fn(&PodParser<'a>, ExprId) -> Option<TypeId>,
        resolve_elem_ty: fn(&PodParser<'a>, ExprId) -> Option<TypeId>,
    ) {
        let mut updated = Vec::new();
        for &vsym in targets {
            if self.untyped_vec_vars.remove(&vsym) {
                self.vec_vars.insert(vsym, elem_ty);
                updated.push(vsym);
            }
        }
        if updated.is_empty() {
            return;
        }
        for _ in 0..8 {
            let mut changed = false;
            let link_entries: Vec<(SymbolId, ExprId, Vec<SymbolId>)> = self
                .untyped_vec_links
                .iter()
                .map(|(&sym, &(init, ref roots))| (sym, init, roots.clone()))
                .collect();
            for (sym, init, roots) in link_entries {
                if !self.inferred_let_vars.contains(&sym)
                    || !roots.iter().any(|r| updated.contains(r))
                {
                    continue;
                }
                if let Some(new_ty) = resolve_ty(self, init).filter(|&t| t != TypeId::UNKNOWN) {
                    if self.vec_vars.contains_key(&sym) {
                        if let TypeKind::Vec(e) = new_ty.classify() {
                            if self.vec_vars.get(&sym) != Some(&e) {
                                self.vec_vars.insert(sym, e);
                                if !updated.contains(&sym) {
                                    updated.push(sym);
                                }
                                changed = true;
                            }
                        }
                    } else if self.scalar_var_types.get(&sym) != Some(&new_ty) {
                        self.scalar_var_types.insert(sym, new_ty);
                        if !updated.contains(&sym) {
                            updated.push(sym);
                        }
                        changed = true;
                    }
                }
            }
            let push_entries: Vec<(SymbolId, ExprId, Vec<SymbolId>)> = self
                .untyped_push_links
                .iter()
                .flat_map(|(&sym, entries)| {
                    entries
                        .iter()
                        .map(move |(arg, roots)| (sym, *arg, roots.clone()))
                })
                .collect();
            for (sym, arg, roots) in push_entries {
                if !roots.iter().any(|r| updated.contains(r)) {
                    continue;
                }
                if let Some(elem_t) = resolve_elem_ty(self, arg).filter(|&t| t != TypeId::UNKNOWN)
                {
                    self.untyped_vec_vars.remove(&sym);
                    if self.vec_vars.get(&sym) != Some(&elem_t) {
                        self.vec_vars.insert(sym, elem_t);
                        if !updated.contains(&sym) {
                            updated.push(sym);
                        }
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}


