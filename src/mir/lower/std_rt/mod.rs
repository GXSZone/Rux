//! Wave C2 `std` runtime MIR lowering (`alloc`, `Box`, `Arc`, `Rc`, `thread_local!`,
//! `panic!`, `catch_unwind`, and `UnwindPush`/`UnwindPop` RAII chains).

mod alloc_rt;
mod os_rt;

use crate::core::ext_meta::StdTierMode;
use crate::core::pod_ast::{AstTable, ExprView, StmtView};
use crate::core::{ExprId, StmtId, SymbolId};
use crate::mir::b2_meta::find_closure_meta;
use crate::mir::fn_ctx::FnLowerer;
use std::collections::{HashMap, HashSet, VecDeque};

/// Returns `true` when `MirInst::StdRt` emission is enabled for this crate (`StdTiered`
/// with non-empty `StdModuleMask`, or synthetic `AstTable` with `std_mode == None`).
///
/// Guarantees ZERO overhead on `#![no_std]` (`StdTierMode::NoStd`) and minimal crates
/// with `StdModuleMask::NONE`.
#[inline]
pub(in crate::mir) fn is_std_rt_enabled(table: &AstTable) -> bool {
    let ext = table.cold.pools().ext.view();
    if ext.std_mode == Some(StdTierMode::NoStd) {
        return false;
    }
    if ext.std_mode == Some(StdTierMode::StdTiered) && ext.std_mask.is_empty() {
        return false;
    }
    true
}

#[inline]
pub(in crate::mir::lower) fn strip_std_path(cname: &str) -> &str {
    cname
        .strip_prefix("std::")
        .or_else(|| cname.strip_prefix("core::"))
        .or_else(|| cname.strip_prefix("alloc::"))
        .unwrap_or(cname)
}

#[inline]
fn is_catch_unwind_callee(cname: &str) -> bool {
    matches!(
        strip_std_path(cname),
        "panic::catch_unwind" | "catch_unwind" | "__rux_rt_catch_unwind"
    )
}

/// Computes the set of function names reachable from `catch_unwind` call sites so
/// `UnwindPush`/`UnwindPop` RAII drop chains are emitted ONLY where unwinding can occur.
pub(in crate::mir) fn compute_catch_unwind_reachable(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
) -> HashSet<String> {
    if !is_std_rt_enabled(table) {
        return HashSet::new();
    }

    let mut tables: Vec<(Option<&str>, &AstTable)> = Vec::new();
    if all_modules.is_empty() {
        tables.push((None, table));
    } else {
        for (pfx, mt) in all_modules {
            let opt_pfx = if std::ptr::eq(mt, table) {
                None
            } else {
                Some(pfx.as_str())
            };
            tables.push((opt_pfx, mt));
        }
    }

    let mut roots: Vec<String> = Vec::new();
    let mut has_opaque_catch = false;
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();

    for (pfx, mt) in &tables {
        for func in &mt.functions {
            if func.is_generic {
                continue;
            }
            let raw = mt.symbols.resolve(func.name);
            let qname = match pfx {
                Some(p) if !p.is_empty() && !raw.contains("::") => format!("{p}::{raw}"),
                _ => raw.to_string(),
            };
            let mut local_closures: HashMap<SymbolId, u32> = HashMap::new();
            let mut edges = Vec::new();
            scan_stmts_for_unwind(
                mt,
                all_modules,
                func.stmt_start as usize,
                func.stmt_len as usize,
                &mut local_closures,
                &mut edges,
                &mut roots,
                &mut has_opaque_catch,
            );
            adj.entry(qname).or_default().extend(edges);
        }
    }

    if roots.is_empty() && !has_opaque_catch {
        return HashSet::new();
    }

    if has_opaque_catch {
        // Low-level `catch_unwind(fn_ptr, env_ptr)` may invoke any non-entry function.
        for (pfx, mt) in &tables {
            for func in &mt.functions {
                if func.is_generic {
                    continue;
                }
                let raw = mt.symbols.resolve(func.name);
                if raw != "main" {
                    let qname = match pfx {
                        Some(p) if !p.is_empty() && !raw.contains("::") => format!("{p}::{raw}"),
                        _ => raw.to_string(),
                    };
                    roots.push(qname);
                }
            }
        }
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    for r in roots {
        if visited.insert(r.clone()) {
            queue.push_back(r);
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(nexts) = adj.get(&cur) {
            for n in nexts {
                if visited.insert(n.clone()) {
                    queue.push_back(n.clone());
                }
            }
        }
    }
    visited
}

fn push_closure_fn_names(
    mt: &AstTable,
    all_modules: &[(String, AstTable)],
    cidx: u32,
    out: &mut Vec<String>,
) {
    if let Some((ct, meta)) = find_closure_meta(mt, all_modules, cidx) {
        for sym in [
            meta.call_once_fn_name,
            meta.call_mut_fn_name,
            meta.call_fn_name,
            meta.fn_ptr_adapter_name,
        ] {
            if sym != SymbolId::NONE {
                out.push(ct.symbols.resolve(sym).to_string());
            }
        }
    }
}

fn collect_expr_unwind_target(
    mt: &AstTable,
    all_modules: &[(String, AstTable)],
    eid: ExprId,
    local_closures: &HashMap<SymbolId, u32>,
    out: &mut Vec<String>,
) -> bool {
    let Some((view, _)) = mt.pod.expr_node(eid) else {
        return false;
    };
    match view {
        ExprView::Closure { closure_idx, .. } => {
            push_closure_fn_names(mt, all_modules, closure_idx, out);
            true
        }
        ExprView::Var(sym) => {
            if let Some(&cidx) = local_closures.get(&sym) {
                push_closure_fn_names(mt, all_modules, cidx, out);
                return true;
            }
            let name = mt.symbols.resolve(sym);
            if mt.functions.iter().any(|f| mt.symbols.resolve(f.name) == name) {
                out.push(name.to_string());
                return true;
            }
            false
        }
        ExprView::Cast { expr, .. } => {
            collect_expr_unwind_target(mt, all_modules, expr, local_closures, out)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_stmts_for_unwind(
    mt: &AstTable,
    all_modules: &[(String, AstTable)],
    start: usize,
    len: usize,
    local_closures: &mut HashMap<SymbolId, u32>,
    edges: &mut Vec<String>,
    roots: &mut Vec<String>,
    has_opaque_catch: &mut bool,
) {
    for idx in start..(start + len) {
        let Some((stmt, _)) = mt.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, init, .. } => {
                if let Some((ExprView::Closure { closure_idx, .. }, _)) = mt.pod.expr_node(init) {
                    local_closures.insert(name, closure_idx);
                }
                scan_expr_for_unwind(
                    mt,
                    all_modules,
                    init,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
            }
            StmtView::Assign { value, .. }
            | StmtView::FieldAssign { value, .. }
            | StmtView::Expr(value)
            | StmtView::Return(value)
            | StmtView::Print { value, .. } => {
                scan_expr_for_unwind(
                    mt,
                    all_modules,
                    value,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
            }
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => {
                scan_expr_for_unwind(
                    mt,
                    all_modules,
                    cond,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
                scan_stmts_for_unwind(
                    mt,
                    all_modules,
                    body_start as usize,
                    body_len as usize,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
            }
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => {
                scan_expr_for_unwind(
                    mt,
                    all_modules,
                    cond,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
                scan_stmts_for_unwind(
                    mt,
                    all_modules,
                    then_start as usize,
                    then_len as usize,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
                if else_len > 0 {
                    scan_stmts_for_unwind(
                        mt,
                        all_modules,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        local_closures,
                        edges,
                        roots,
                        has_opaque_catch,
                    );
                }
            }
            _ => {}
        }
    }
}

fn scan_expr_for_unwind(
    mt: &AstTable,
    all_modules: &[(String, AstTable)],
    eid: ExprId,
    local_closures: &HashMap<SymbolId, u32>,
    edges: &mut Vec<String>,
    roots: &mut Vec<String>,
    has_opaque_catch: &mut bool,
) {
    if eid == ExprId::NONE {
        return;
    }
    let Some((view, _)) = mt.pod.expr_node(eid) else {
        return;
    };
    match view {
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => {
            let cname = mt.symbols.resolve(callee);
            edges.push(cname.to_string());
            let args = mt.pod.expr_list(list_start, arg_count).to_vec();
            if is_catch_unwind_callee(cname) {
                let resolved = args
                    .first()
                    .is_some_and(|&a| collect_expr_unwind_target(mt, all_modules, a, local_closures, roots));
                if !resolved {
                    *has_opaque_catch = true;
                }
            }
            for a in args {
                scan_expr_for_unwind(
                    mt,
                    all_modules,
                    a,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
            }
        }
        ExprView::Closure { closure_idx, env_init, .. } => {
            push_closure_fn_names(mt, all_modules, closure_idx, edges);
            scan_expr_for_unwind(
                mt,
                all_modules,
                env_init,
                local_closures,
                edges,
                roots,
                has_opaque_catch,
            );
        }
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            let mut sub_closures = local_closures.clone();
            scan_stmts_for_unwind(
                mt,
                all_modules,
                stmt_start as usize,
                stmt_len as usize,
                &mut sub_closures,
                edges,
                roots,
                has_opaque_catch,
            );
            scan_expr_for_unwind(
                mt,
                all_modules,
                tail,
                &sub_closures,
                edges,
                roots,
                has_opaque_catch,
            );
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            for sub in [cond, then_expr, else_expr] {
                scan_expr_for_unwind(
                    mt,
                    all_modules,
                    sub,
                    local_closures,
                    edges,
                    roots,
                    has_opaque_catch,
                );
            }
        }
        ExprView::Binary { lhs, rhs, .. } => {
            scan_expr_for_unwind(mt, all_modules, lhs, local_closures, edges, roots, has_opaque_catch);
            scan_expr_for_unwind(mt, all_modules, rhs, local_closures, edges, roots, has_opaque_catch);
        }
        ExprView::Cast { expr, .. }
        | ExprView::UnaryNeg(expr)
        | ExprView::Deref(expr)
        | ExprView::UnsafeBlock(expr)
        | ExprView::Try(expr) => {
            scan_expr_for_unwind(mt, all_modules, expr, local_closures, edges, roots, has_opaque_catch);
        }
        ExprView::StructInit {
            list_start,
            list_len,
            ..
        } => {
            for item in mt.pod.expr_list(list_start, list_len).to_vec() {
                scan_expr_for_unwind(mt, all_modules, item, local_closures, edges, roots, has_opaque_catch);
            }
        }
        ExprView::TupleLit {
            list_start,
            list_len,
        }
        | ExprView::ArrayLit {
            list_start,
            list_len,
        } => {
            for item in mt.pod.expr_list(list_start, list_len).to_vec() {
                scan_expr_for_unwind(mt, all_modules, item, local_closures, edges, roots, has_opaque_catch);
            }
        }
        _ => {}
    }
}

impl<'a> FnLowerer<'a> {
    /// Dispatches Wave C2 `std` runtime calls (`__rux_rt_*`, `Box`, `Arc`, `Rc`,
    /// `thread_local!`, `panic!`, `catch_unwind`).
    pub(in crate::mir::lower) fn try_lower_std_rt_call(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if !self.std_rt_enabled() {
            return None;
        }
        let short = strip_std_path(callee_name);
        if let Some(r) = self.try_lower_std_alloc_call(short, args, dest_base) {
            return Some(r);
        }
        self.try_lower_std_os_call(callee_name, short, args, dest_base)
    }
}
