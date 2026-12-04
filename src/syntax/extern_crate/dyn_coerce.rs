//! Post-injection coercion pass wrapping `&T` arguments to cross-crate `extern`
//! functions expecting `&dyn Trait` / `&mut dyn Trait` fat pointers into `ExprView::DynCoerce`.

use crate::core::cold_meta::{TraitExtKey, VTableMeta};
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::HashMap;

pub(super) fn coerce_extern_dyn_calls(table: &mut AstTable) {
    let ext_dyn_params: HashMap<SymbolId, Vec<(usize, TypeId)>> = table
        .cold
        .pools()
        .ext
        .view()
        .extern_fns
        .iter()
        .filter_map(|ef| {
            let slots: Vec<(usize, TypeId)> = ef
                .params
                .iter()
                .enumerate()
                .filter(|(_, p)| p.is_dyn_fat_ptr())
                .map(|(idx, &p)| (idx, p))
                .collect();
            (!slots.is_empty()).then_some((ef.local_name, slots))
        })
        .collect();
    if ext_dyn_params.is_empty() {
        return;
    }

    let fn_count = table.functions.len();
    for fi in 0..fn_count {
        if table.functions[fi].is_generic || table.functions[fi].stmt_len == 0 {
            continue;
        }
        let (stmt_start, stmt_len) = (
            table.functions[fi].stmt_start,
            table.functions[fi].stmt_len,
        );
        let mut vars: HashMap<SymbolId, TypeId> =
            table.functions[fi].params.iter().copied().collect();
        let (ns, nl) = rewrite_stmt_slice(table, stmt_start, stmt_len, &mut vars, &ext_dyn_params, 0);
        table.functions[fi].stmt_start = ns;
        table.functions[fi].stmt_len = nl;
    }
}

fn rewrite_stmt_slice(
    table: &mut AstTable,
    start: u32,
    len: u32,
    vars: &mut HashMap<SymbolId, TypeId>,
    ext_dyn_params: &HashMap<SymbolId, Vec<(usize, TypeId)>>,
    depth: usize,
) -> (u32, u32) {
    if len == 0 || depth >= 32 {
        return (start, len);
    }
    let mut changed = false;
    let mut out = Vec::with_capacity(len as usize);
    for off in 0..len {
        let Some((sv, sp)) = table.pod.stmt_node(StmtId(start + off)) else {
            continue;
        };
        let mapped = match sv {
            StmtView::Let {
                name,
                mutable,
                ty,
                init,
            } => {
                let ni = rewrite_expr(table, init, vars, ext_dyn_params, depth + 1);
                if ni != init {
                    changed = true;
                }
                let resolved = if ty != TypeId::UNKNOWN {
                    ty
                } else {
                    infer_expr_ty(table, vars, ni, 0)
                };
                if resolved != TypeId::UNKNOWN {
                    vars.insert(name, resolved);
                }
                StmtView::Let {
                    name,
                    mutable,
                    ty,
                    init: ni,
                }
            }
            StmtView::Assign { target, value } => {
                let nv = rewrite_expr(table, value, vars, ext_dyn_params, depth + 1);
                if nv != value {
                    changed = true;
                }
                StmtView::Assign { target, value: nv }
            }
            StmtView::FieldAssign { base, field, value } => {
                let nv = rewrite_expr(table, value, vars, ext_dyn_params, depth + 1);
                if nv != value {
                    changed = true;
                }
                StmtView::FieldAssign { base, field, value: nv }
            }
            StmtView::Return(v) => {
                let nv = rewrite_expr(table, v, vars, ext_dyn_params, depth + 1);
                if nv != v {
                    changed = true;
                }
                StmtView::Return(nv)
            }
            StmtView::Expr(v) => {
                let nv = rewrite_expr(table, v, vars, ext_dyn_params, depth + 1);
                if nv != v {
                    changed = true;
                }
                StmtView::Expr(nv)
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                let nc = rewrite_expr(table, cond, vars, ext_dyn_params, depth + 1);
                let (bs, bl) = rewrite_stmt_slice(table, body_start, body_len, vars, ext_dyn_params, depth + 1);
                if nc != cond || bs != body_start || bl != body_len {
                    changed = true;
                }
                StmtView::While {
                    cond: nc,
                    body_start: bs,
                    body_len: bl,
                }
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                let nc = rewrite_expr(table, cond, vars, ext_dyn_params, depth + 1);
                let (ts, tl) = rewrite_stmt_slice(
                    table,
                    then_start,
                    then_len as u32,
                    vars,
                    ext_dyn_params,
                    depth + 1,
                );
                let else_start = then_start + then_len as u32;
                let (es, el) = rewrite_stmt_slice(
                    table,
                    else_start,
                    else_len as u32,
                    vars,
                    ext_dyn_params,
                    depth + 1,
                );
                if nc != cond || ts != then_start || tl != then_len as u32 || el != else_len as u32 {
                    changed = true;
                    let mut combined = Vec::with_capacity((tl + el) as usize);
                    for i in 0..tl {
                        if let Some(s) = table.pod.stmt_node(StmtId(ts + i)) {
                            combined.push(s);
                        }
                    }
                    for i in 0..el {
                        if let Some(s) = table.pod.stmt_node(StmtId(es + i)) {
                            combined.push(s);
                        }
                    }
                    let (new_ts, _) = table.pod.push_stmts(&combined);
                    StmtView::IfStmt {
                        cond: nc,
                        then_start: new_ts,
                        then_len: tl as u16,
                        else_len: el as u16,
                    }
                } else {
                    sv
                }
            }
            other => other,
        };
        out.push((mapped, sp));
    }
    if !changed {
        return (start, len);
    }
    table.pod.push_stmts(&out)
}

fn rewrite_expr(
    table: &mut AstTable,
    eid: ExprId,
    vars: &mut HashMap<SymbolId, TypeId>,
    ext_dyn_params: &HashMap<SymbolId, Vec<(usize, TypeId)>>,
    depth: usize,
) -> ExprId {
    if eid == ExprId::NONE || depth >= 32 {
        return eid;
    }
    let Some((view, sp)) = table.pod.expr_node(eid) else {
        return eid;
    };
    match view {
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let mut args = table.pod.expr_list(list_start, arg_count).to_vec();
            let mut changed = false;
            for a in &mut args {
                let na = rewrite_expr(table, *a, vars, ext_dyn_params, depth + 1);
                if na != *a {
                    *a = na;
                    changed = true;
                }
            }
            if let Some(dyn_slots) = ext_dyn_params.get(&callee) {
                for &(idx, target_ptr_ty) in dyn_slots {
                    if let Some(&arg_id) = args.get(idx) {
                        let wrapped = wrap_arg_dyn_coerce(table, vars, arg_id, target_ptr_ty, sp);
                        if wrapped != arg_id {
                            args[idx] = wrapped;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return eid;
            }
            let (ns, nc) = table.pod.push_expr_list(&args);
            table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start: ns,
                    arg_count: nc,
                },
                sp,
            )
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            let (ns, nl) = rewrite_stmt_slice(table, stmt_start, stmt_len as u32, vars, ext_dyn_params, depth + 1);
            let nt = rewrite_expr(table, tail, vars, ext_dyn_params, depth + 1);
            if ns == stmt_start && nl == stmt_len as u32 && nt == tail {
                eid
            } else {
                table.pod.push_expr(
                    ExprView::Block {
                        stmt_start: ns,
                        stmt_len: nl as u16,
                        tail: nt,
                    },
                    sp,
                )
            }
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            let nc = rewrite_expr(table, cond, vars, ext_dyn_params, depth + 1);
            let nt = rewrite_expr(table, then_expr, vars, ext_dyn_params, depth + 1);
            let ne = rewrite_expr(table, else_expr, vars, ext_dyn_params, depth + 1);
            if nc == cond && nt == then_expr && ne == else_expr {
                eid
            } else {
                table.pod.push_expr(
                    ExprView::If {
                        cond: nc,
                        then_expr: nt,
                        else_expr: ne,
                        has_else,
                    },
                    sp,
                )
            }
        }
        ExprView::UnsafeBlock(inner) => {
            let ni = rewrite_expr(table, inner, vars, ext_dyn_params, depth + 1);
            if ni == inner {
                eid
            } else {
                table.pod.push_expr(ExprView::UnsafeBlock(ni), sp)
            }
        }
        _ => eid,
    }
}

fn infer_expr_ty(
    table: &AstTable,
    vars: &HashMap<SymbolId, TypeId>,
    eid: ExprId,
    depth: usize,
) -> TypeId {
    if eid == ExprId::NONE || depth >= 16 {
        return TypeId::UNKNOWN;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return TypeId::UNKNOWN;
    };
    match view {
        ExprView::Var(s) => vars.get(&s).copied().unwrap_or(TypeId::UNKNOWN),
        ExprView::Borrow { kind, target } => {
            let inner = vars.get(&target).copied().unwrap_or(TypeId::UNKNOWN);
            if inner == TypeId::UNKNOWN {
                TypeId::UNKNOWN
            } else {
                TypeId::ref_of_elem(inner, kind)
            }
        }
        ExprView::StructInit { struct_name, .. } => table
            .structs
            .iter()
            .position(|s| s.name == struct_name)
            .map(|i| TypeId::struct_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::Call { callee, .. } => table
            .functions
            .iter()
            .find(|f| f.name == callee)
            .map(|f| f.return_ty)
            .or_else(|| {
                table
                    .cold
                    .pools()
                    .ext
                    .view()
                    .extern_fns
                    .iter()
                    .find(|ef| ef.local_name == callee)
                    .map(|ef| ef.return_ty)
            })
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::UnsafeBlock(inner) => infer_expr_ty(table, vars, inner, depth + 1),
        _ => TypeId::UNKNOWN,
    }
}

fn wrap_arg_dyn_coerce(
    table: &mut AstTable,
    vars: &HashMap<SymbolId, TypeId>,
    arg_id: ExprId,
    target_ptr_ty: TypeId,
    sp: Span,
) -> ExprId {
    if matches!(table.pod.expr_node(arg_id).map(|(v, _)| v), Some(ExprView::DynCoerce { .. })) {
        return arg_id;
    }
    let (target_dyn_ty, is_mut) = if target_ptr_ty.is_explicit_ref() {
        (
            target_ptr_ty.strip_one_ref(),
            target_ptr_ty.borrow_kind() == Some(BorrowKind::Mutable),
        )
    } else if let Some((inner, m)) = target_ptr_ty.strip_one_raw_ptr() {
        (inner, m)
    } else {
        return arg_id;
    };
    let arg_ty = infer_expr_ty(table, vars, arg_id, 0);
    if arg_ty.is_dyn_fat_ptr() {
        return arg_id;
    }
    let concrete_ty = if arg_ty.is_explicit_ref() {
        arg_ty.strip_one_ref()
    } else if let Some((inner, _)) = arg_ty.strip_one_raw_ptr() {
        inner
    } else {
        arg_ty
    };
    if concrete_ty == TypeId::UNKNOWN {
        return arg_id;
    }
    let Some(dyn_spec_idx) = target_dyn_ty.dyn_trait_idx() else {
        return arg_id;
    };
    let Some(spec) = table
        .cold
        .pools()
        .dyn_traits
        .get(dyn_spec_idx as usize)
        .cloned()
    else {
        return arg_id;
    };

    if let Some(existing) = table.cold.pools().vtable_specs.iter().position(|vt| {
        vt.concrete_ty == concrete_ty && vt.dyn_ty == target_dyn_ty && vt.trait_name == spec.trait_name
    }) {
        return table.pod.push_expr(
            ExprView::DynCoerce {
                expr: arg_id,
                vtable_spec_idx: existing as u32,
                is_mut,
            },
            sp,
        );
    }

    let TypeKind::Struct(sidx) = concrete_ty.classify() else {
        return arg_id;
    };
    let Some(sdef) = table.structs.get(sidx).cloned() else {
        return arg_id;
    };
    let target_prefix = table.symbols.resolve(sdef.name).to_string();
    let trait_short = table
        .symbols
        .resolve(spec.trait_name)
        .rsplit("::")
        .next()
        .unwrap_or("")
        .to_string();

    let methods_sigs = table
        .cold
        .find_trait_ext(TraitExtKey::Name(spec.trait_name))
        .map(|e| e.methods.clone())
        .unwrap_or_default();
    let mut method_fn_names = Vec::with_capacity(methods_sigs.len());
    for m_sig in &methods_sigs {
        let mname = table.symbols.resolve(m_sig.name);
        let full_name = format!("{}::{}", target_prefix, mname);
        let full_sym = table.symbols.intern(&full_name);
        if table.functions.iter().any(|f| f.name == full_sym) {
            method_fn_names.push(full_sym);
        } else if let Some(link_name) = table
            .cold
            .pools()
            .ext
            .view()
            .extern_fns
            .iter()
            .find(|ef| ef.local_name == full_sym)
            .map(|ef| ef.link_name.clone())
        {
            method_fn_names.push(table.symbols.intern(&link_name));
        }
    }

    let symbol_name = format!(
        "__vtable_ext_{}_{}_{}",
        sidx, trait_short, dyn_spec_idx
    );
    let vtable_spec_idx = table.cold.intern_vtable_spec(VTableMeta {
        symbol_name,
        concrete_ty,
        dyn_ty: target_dyn_ty,
        trait_name: spec.trait_name,
        drop_fn_name: None,
        method_fn_names,
        concrete_size: sdef.size_bytes,
        concrete_align: sdef.align_bytes.max(1),
        span: sp,
    });
    table.pod.push_expr(
        ExprView::DynCoerce {
            expr: arg_id,
            vtable_spec_idx,
            is_mut,
        },
        sp,
    )
}
