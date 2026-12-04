//! AST- and Sema-driven compiler lint engine for `rux::sema`.
//!
//! Implements `unused_variables`, `unused_mut`, `dead_code`, `unreachable_code`,
//! and `unused_imports`, strictly honoring [`LintConfig`] (`#[allow/warn/deny/forbid]`,
//! CLI `-A`/`-W`/`-D`/`-F`, and `--cap-lints`).

use super::{CodeFix, DiagSeverity, DiagnosticLabel, LintConfig, SemaDiagnostic, SemaReport};
use crate::core::cold_meta::{CaptureMode, CrateAttrQuery};
use crate::core::ext_meta::CrateType;
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, MatchArm, StmtView};
use crate::core::rmeta::is_implicit_std_item_name;
use crate::core::{BorrowKind, ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet, VecDeque};

#[inline]
fn is_synthetic_name(name: &str) -> bool {
    name.is_empty()
        || name == "<unknown>"
        || name == "self"
        || name.starts_with("__")
        || name.contains("__hyg")
}

#[inline]
fn is_internal_or_std_fn(name: &str) -> bool {
    is_implicit_std_item_name(name) || name.starts_with("__")
}

#[inline]
fn is_test_fn(table: &AstTable, fn_idx: usize) -> bool {
    let attrs = table.fn_attrs(fn_idx);
    attrs.is_test || attrs.is_cfg_test || table.cold.fn_test_attr(fn_idx).is_some()
}

fn is_mutating_method_name(cname: &str) -> bool {
    let short = cname.rsplit("::").next().unwrap_or(cname);
    ["push", "push_str", "push_byte", "pop", "clear", "insert", "remove", "write", "write_all", "flush", "read", "read_to_end", "read_to_string", "lock", "write_lock", "send", "sort", "retain", "extend", "append", "truncate", "drain", "split_off", "swap_remove", "set", "store", "fetch_add", "fetch_sub", "fetch_and", "fetch_or", "fetch_xor", "compare_exchange", "compare_exchange_weak", "get_mut", "get_unchecked_mut", "as_mut_ptr", "as_mut_slice", "make_mut"].contains(&short)
}

fn root_var_of_expr(table: &AstTable, mut eid: ExprId) -> Option<SymbolId> {
    for _ in 0..32 {
        let (view, _) = table.pod.expr_node(eid)?;
        match view {
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => return Some(sym),
            ExprView::BorrowField { base, .. } | ExprView::ArrayIndex { base, .. } => {
                return Some(base)
            }
            ExprView::FieldAccess { base, .. }
            | ExprView::SliceIndex { base, .. }
            | ExprView::SubSlice { base, .. }
            | ExprView::Deref(base) => eid = base,
            _ => return None,
        }
    }
    None
}

fn for_each_expr_child(table: &AstTable, view: ExprView, mut f: impl FnMut(ExprId)) {
    match view {
        ExprView::Deref(a)
        | ExprView::FieldAccess { base: a, .. }
        | ExprView::SliceLen(a)
        | ExprView::Try(a)
        | ExprView::Cast { expr: a, .. }
        | ExprView::UnaryNeg(a)
        | ExprView::UnsafeBlock(a)
        | ExprView::RawAddrOf { target: a, .. }
        | ExprView::UnionInit { value: a, .. }
        | ExprView::Transmute { expr: a, .. }
        | ExprView::DynCoerce { expr: a, .. }
        | ExprView::Await { future_expr: a, .. }
        | ExprView::ArrayIndex { index: a, .. } => f(a),
        ExprView::SliceIndex { base: a, index: b } | ExprView::Binary { lhs: a, rhs: b, .. } => {
            f(a);
            f(b);
        }
        ExprView::SubSlice { base, start, end } => {
            f(base);
            f(start);
            f(end);
        }
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => {
            f(cond);
            f(then_expr);
            if has_else {
                f(else_expr);
            }
        }
        ExprView::StructInit { list_start, list_len, .. }
        | ExprView::ArrayLit { list_start, list_len }
        | ExprView::TupleLit { list_start, list_len }
        | ExprView::Call { list_start, arg_count: list_len, .. } => {
            for &id in table.pod.expr_list(list_start, list_len) {
                f(id);
            }
        }
        ExprView::EnumInit { list_start, payload_len, .. } => {
            for &id in table.pod.expr_list(list_start, payload_len as u16) {
                f(id);
            }
        }
        ExprView::FnPtrCall { fn_expr, list_start, arg_count }
        | ExprView::DynCall { receiver: fn_expr, list_start, arg_count, .. } => {
            f(fn_expr);
            for &id in table.pod.expr_list(list_start, arg_count) {
                f(id);
            }
        }
        ExprView::Closure { env_init, .. } | ExprView::AsyncBlock { env_init, .. } => f(env_init),
        ExprView::InlineAsm(idx) => {
            if let Some(spec) = table.cold.inline_asm(idx) {
                for op in &spec.operands {
                    f(op.expr);
                }
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone)]
struct BindingInfo {
    name: String,
    span: Span,
    is_mut: bool,
    used: bool,
    mutated: bool,
}

struct FnVarTracker<'a> {
    table: &'a AstTable,
    fn_by_name: &'a HashMap<String, usize>,
    bindings: Vec<BindingInfo>,
    scopes: Vec<HashMap<SymbolId, usize>>,
}

impl<'a> FnVarTracker<'a> {
    fn new(table: &'a AstTable, fn_by_name: &'a HashMap<String, usize>) -> Self {
        Self {
            table,
            fn_by_name,
            bindings: Vec::new(),
            scopes: vec![HashMap::new()],
        }
    }

    fn declare(&mut self, sym: SymbolId, span: Span, is_mut: bool) {
        if sym == SymbolId::NONE {
            return;
        }
        let name = self.table.symbols.resolve(sym);
        if is_synthetic_name(name) {
            return;
        }
        let id = self.bindings.len();
        self.bindings.push(BindingInfo {
            name: name.to_string(),
            span,
            is_mut,
            used: false,
            mutated: false,
        });
        if let Some(top) = self.scopes.last_mut() {
            top.insert(sym, id);
        }
    }

    fn lookup(&self, sym: SymbolId) -> Option<usize> {
        self.scopes.iter().rev().find_map(|s| s.get(&sym).copied())
    }

    fn mark_used(&mut self, sym: SymbolId) {
        if let Some(id) = self.lookup(sym) {
            self.bindings[id].used = true;
        }
    }

    fn mark_mutated(&mut self, sym: SymbolId) {
        if let Some(id) = self.lookup(sym) {
            self.bindings[id].mutated = true;
        }
    }

    fn visit_stmts(&mut self, start: usize, len: usize) {
        for idx in start..(start + len) {
            let Some((stmt, sp)) = self.table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let { name, mutable, init, .. } => {
                    self.visit_expr(init);
                    self.declare(name, sp, mutable);
                }
                StmtView::Assign { target, value } => {
                    self.visit_expr(value);
                    self.mark_mutated(target);
                }
                StmtView::FieldAssign { base, value, .. } => {
                    self.mark_used(base);
                    self.mark_mutated(base);
                    self.visit_expr(value);
                }
                StmtView::IndexAssign { base, index, value } => {
                    self.mark_used(base);
                    self.mark_mutated(base);
                    self.visit_expr(index);
                    self.visit_expr(value);
                }
                StmtView::DerefAssign { target, value } => {
                    self.mark_used(target);
                    self.visit_expr(value);
                }
                StmtView::PathFieldAssign { target_expr, value } => {
                    if let Some(root) = root_var_of_expr(self.table, target_expr) {
                        self.mark_used(root);
                        if !matches!(
                            self.table.pod.expr_node(target_expr).map(|(v, _)| v),
                            Some(ExprView::Deref(_))
                        ) {
                            self.mark_mutated(root);
                        }
                    }
                    self.visit_expr(target_expr);
                    self.visit_expr(value);
                }
                StmtView::RawDerefAssign { ptr_expr, value } => {
                    self.visit_expr(ptr_expr);
                    self.visit_expr(value);
                }
                StmtView::Move { source, dest } => {
                    self.mark_used(source);
                    self.declare(dest, sp, false);
                }
                StmtView::While { cond, body_start, body_len } => {
                    self.visit_expr(cond);
                    self.scopes.push(HashMap::new());
                    self.visit_stmts(body_start as usize, body_len as usize);
                    self.scopes.pop();
                }
                StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                    self.visit_expr(cond);
                    self.scopes.push(HashMap::new());
                    self.visit_stmts(then_start as usize, then_len as usize);
                    self.scopes.pop();
                    if else_len > 0 {
                        self.scopes.push(HashMap::new());
                        self.visit_stmts(then_start as usize + then_len as usize, else_len as usize);
                        self.scopes.pop();
                    }
                }
                other => for_each_simple_stmt_expr(other, |e| self.visit_expr(e)),
            }
        }
    }

    fn visit_call(&mut self, callee: SymbolId, list_start: u32, arg_count: u16) {
        self.mark_used(callee);
        let cname = self.table.symbols.resolve(callee);
        let args = self.table.pod.expr_list(list_start, arg_count);
        if is_mutating_method_name(cname) {
            if let Some(root) = args.first().and_then(|&a| root_var_of_expr(self.table, a)) {
                self.mark_mutated(root);
            }
        }
        if let Some(&fn_idx) = self.fn_by_name.get(cname) {
            let func = &self.table.functions[fn_idx];
            for (ai, &arg_eid) in args.iter().enumerate() {
                let mut_ref = (ai == 0 && func.receiver_struct.is_some() && func.receiver_borrow == Some(BorrowKind::Mutable))
                    || self.table.param_borrow(fn_idx, ai) == Some(BorrowKind::Mutable);
                if mut_ref {
                    if let Some(root) = root_var_of_expr(self.table, arg_eid) {
                        self.mark_mutated(root);
                    }
                }
            }
        }
        if let Some(id) = self.lookup(callee) {
            if self.bindings[id].is_mut {
                self.bindings[id].mutated = true;
            }
        }
    }

    fn visit_expr(&mut self, eid: ExprId) {
        if eid == ExprId::NONE {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(eid) else {
            return;
        };
        match view {
            ExprView::Var(sym) => self.mark_used(sym),
            ExprView::Borrow { kind, target } | ExprView::BorrowField { kind, base: target, .. } => {
                self.mark_used(target);
                if kind == BorrowKind::Mutable {
                    self.mark_mutated(target);
                }
            }
            ExprView::ArrayIndex { base, .. } => self.mark_used(base),
            ExprView::RawAddrOf { is_mut: true, target } => {
                if let Some(root) = root_var_of_expr(self.table, target) {
                    self.mark_mutated(root);
                }
            }
            ExprView::Call { callee, list_start, arg_count } => {
                self.visit_call(callee, list_start, arg_count);
            }
            ExprView::DynCall { dyn_call_idx, receiver, .. } => {
                if let Some(dc) = self.table.cold.pools().dyn_calls.get(dyn_call_idx as usize) {
                    if dc.receiver_borrow == BorrowKind::Mutable {
                        if let Some(root) = root_var_of_expr(self.table, receiver) {
                            self.mark_mutated(root);
                        }
                    }
                }
            }
            ExprView::Match { scrutinee, arm_start, arm_count } => {
                self.visit_expr(scrutinee);
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                let mm = self.table.pod.match_arm_mut_masks(arm_start, arm_count);
                let rm = self.table.pod.match_arm_ref_masks(arm_start, arm_count);
                for (i, arm) in arms.iter().enumerate() {
                    let m_mask = mm.get(i).copied().unwrap_or(0);
                    let r_mask = rm.get(i).copied().unwrap_or(0);
                    self.scopes.push(HashMap::new());
                    for bi in 0..(arm.binding_count as usize).min(arm.bindings.len()) {
                        let is_mut = (m_mask & (1u8 << bi)) != 0 && (r_mask & (1u8 << bi)) == 0;
                        self.declare(arm.bindings[bi], arm.span, is_mut);
                    }
                    self.visit_expr(arm.body);
                    self.scopes.pop();
                }
                return;
            }
            ExprView::Block { stmt_start, stmt_len, tail } => {
                self.scopes.push(HashMap::new());
                self.visit_stmts(stmt_start as usize, stmt_len as usize);
                self.visit_expr(tail);
                self.scopes.pop();
                return;
            }
            ExprView::Closure { closure_idx, .. } => {
                if let Some(cm) = self.table.cold.closure_meta(closure_idx) {
                    for cap in &cm.captures {
                        self.mark_used(cap.name);
                        if cap.mode == CaptureMode::ByMutRef {
                            self.mark_mutated(cap.name);
                        }
                    }
                }
            }
            ExprView::InlineAsm(idx) => {
                if let Some(spec) = self.table.cold.inline_asm(idx) {
                    for op in &spec.operands {
                        if let Some(sym) = op.out_target {
                            self.mark_used(sym);
                            self.mark_mutated(sym);
                        }
                    }
                }
            }
            _ => {}
        }
        for_each_expr_child(self.table, view, |child| self.visit_expr(child));
    }

    fn emit_diagnostics(
        &self,
        unused_var_sev: Option<DiagSeverity>,
        unused_mut_sev: Option<DiagSeverity>,
        report: &mut SemaReport,
    ) {
        for b in &self.bindings {
            if b.name.starts_with('_') {
                continue;
            }
            if !b.used {
                if let Some(sev) = unused_var_sev {
                    let fix = CodeFix {
                        title: format!("Prefix `{}` with `_`", b.name),
                        span: b.span,
                        replacement: format!("_{}", b.name),
                    };
                    report.push_lint(
                        "unused_variables", "unused_variables", sev,
                        format!("unused variable: `{}`", b.name), b.span,
                        Some(format!("if this is intentional, prefix it with an underscore: `_{}`", b.name)),
                        Some(fix),
                    );
                }
            }
            if b.is_mut && !b.mutated {
                if let Some(sev) = unused_mut_sev {
                    report.push_lint(
                        "unused_mut", "unused_mut", sev,
                        format!("variable does not need to be mutable: `{}`", b.name), b.span,
                        Some("remove this `mut`".to_string()), None,
                    );
                }
            }
        }
    }
}

fn for_each_simple_stmt_expr(stmt: StmtView, mut f: impl FnMut(ExprId)) {
    match stmt {
        StmtView::Assign { value, .. }
        | StmtView::FieldAssign { value, .. }
        | StmtView::DerefAssign { value, .. }
        | StmtView::Print { value, .. }
        | StmtView::Return(value)
        | StmtView::Expr(value) => f(value),
        StmtView::PathFieldAssign { target_expr, value }
        | StmtView::RawDerefAssign { ptr_expr: target_expr, value } => {
            f(target_expr);
            f(value);
        }
        StmtView::IndexAssign { index, value, .. } => {
            f(index);
            f(value);
        }
        _ => {}
    }
}

fn check_var_and_mut_lints(
    table: &AstTable,
    fn_by_name: &HashMap<String, usize>,
    base_cfg: &LintConfig,
    report: &mut SemaReport,
) {
    for (fn_idx, func) in table.functions.iter().enumerate() {
        if func.is_generic || is_internal_or_std_fn(table.symbols.resolve(func.name)) {
            continue;
        }
        let fn_attrs = table.cold.pools().fn_lint_attrs.get(fn_idx).map(Vec::as_slice).unwrap_or(&[]);
        let fn_cfg = base_cfg.scoped_with_cold_attrs(fn_attrs);
        let uv = fn_cfg.effective_severity("unused_variables");
        let um = fn_cfg.effective_severity("unused_mut");
        if uv.is_none() && um.is_none() {
            continue;
        }
        let mut tracker = FnVarTracker::new(table, fn_by_name);
        for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
            let p_borrow = table.param_borrow(fn_idx, p_idx).or_else(|| pty.borrow_kind());
            let explicit_mut = table.fn_param_muts.get(fn_idx).and_then(|v| v.get(p_idx)).copied().unwrap_or(false);
            tracker.declare(psym, func.name_span, explicit_mut && p_borrow.is_none());
        }
        tracker.visit_stmts(func.stmt_start as usize, func.stmt_len as usize);
        tracker.emit_diagnostics(uv, um, report);
    }
}

fn expr_diverges_lint(table: &AstTable, eid: ExprId, depth: usize) -> bool {
    if eid == ExprId::NONE || depth >= 16 {
        return false;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return false;
    };
    match view {
        ExprView::Call { callee, .. } => matches!(
            table.symbols.resolve(callee),
            "intrinsic::abort" | "process_exit" | "process::exit" | "std::process::exit"
                | "std::process::abort" | "__rux_rt_panic_abort"
        ),
        ExprView::UnsafeBlock(inner) => expr_diverges_lint(table, inner, depth + 1),
        ExprView::Block { stmt_start, stmt_len, tail } => {
            stmts_diverge_lint(table, stmt_start as usize, stmt_len as usize)
                || expr_diverges_lint(table, tail, depth + 1)
        }
        ExprView::If { then_expr, else_expr, has_else, .. } => {
            has_else && expr_diverges_lint(table, then_expr, depth + 1) && expr_diverges_lint(table, else_expr, depth + 1)
        }
        _ => false,
    }
}

fn stmts_diverge_lint(table: &AstTable, start: usize, len: usize) -> bool {
    for idx in start..(start + len) {
        let Some((stmt, _)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Return(_) | StmtView::Break | StmtView::Continue => return true,
            StmtView::Let { init, .. } | StmtView::Expr(init) if expr_diverges_lint(table, init, 0) => return true,
            StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                let then_div = stmts_diverge_lint(table, then_start as usize, then_len as usize);
                if else_len > 0 {
                    if then_div && stmts_diverge_lint(table, then_start as usize + then_len as usize, else_len as usize) {
                        return true;
                    }
                } else if then_div && matches!(table.pod.expr_node(cond).map(|(v, _)| v), Some(ExprView::BoolLit(true))) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn emit_unreachable(report: &mut SemaReport, sev: DiagSeverity, span: Span, cause_span: Span) {
    let mut diag = SemaDiagnostic::lint("unreachable_code", "unreachable_code", sev, "unreachable statement".to_string(), span)
        .with_help(Some("remove or move the unreachable code after the diverging statement".to_string()));
    if cause_span != Span::default() && cause_span != span {
        diag = diag.with_labels(vec![
            DiagnosticLabel { span: cause_span, message: "any code following this expression is unreachable".to_string() },
            DiagnosticLabel { span, message: "unreachable code".to_string() },
        ]);
    }
    report.push_diagnostic(diag);
}

fn scan_unreachable_in_expr(table: &AstTable, eid: ExprId, sev: DiagSeverity, report: &mut SemaReport) {
    if eid == ExprId::NONE {
        return;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return;
    };
    match view {
        ExprView::Block { stmt_start, stmt_len, tail } => {
            if let Some(cause_sp) = scan_unreachable_in_stmts(table, stmt_start as usize, stmt_len as usize, sev, report) {
                if let Some((_, tsp)) = (tail != ExprId::NONE).then(|| table.pod.expr_node(tail)).flatten() {
                    if tsp != Span::default() {
                        emit_unreachable(report, sev, tsp, cause_sp);
                    }
                }
            } else {
                scan_unreachable_in_expr(table, tail, sev, report);
            }
        }
        ExprView::Match { scrutinee, arm_start, arm_count } => {
            scan_unreachable_in_expr(table, scrutinee, sev, report);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_unreachable_in_expr(table, arm.body, sev, report);
            }
        }
        _ => for_each_expr_child(table, view, |c| scan_unreachable_in_expr(table, c, sev, report)),
    }
}

fn scan_unreachable_in_stmts(
    table: &AstTable,
    start: usize,
    len: usize,
    sev: DiagSeverity,
    report: &mut SemaReport,
) -> Option<Span> {
    let mut diverged_at: Option<Span> = None;
    for idx in start..(start + len) {
        let Some((stmt, sp)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        if let Some(cause_sp) = diverged_at {
            if sp != Span::default() {
                emit_unreachable(report, sev, sp, cause_sp);
            }
            return diverged_at;
        }
        match stmt {
            StmtView::Return(e) => {
                scan_unreachable_in_expr(table, e, sev, report);
                diverged_at = Some(sp);
            }
            StmtView::Break | StmtView::Continue => diverged_at = Some(sp),
            StmtView::Let { init, .. } | StmtView::Expr(init) => {
                scan_unreachable_in_expr(table, init, sev, report);
                if expr_diverges_lint(table, init, 0) {
                    diverged_at = Some(sp);
                }
            }
            StmtView::While { cond, body_start, body_len } => {
                scan_unreachable_in_expr(table, cond, sev, report);
                let _ = scan_unreachable_in_stmts(table, body_start as usize, body_len as usize, sev, report);
            }
            StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                scan_unreachable_in_expr(table, cond, sev, report);
                let then_div = scan_unreachable_in_stmts(table, then_start as usize, then_len as usize, sev, report);
                let else_div = (else_len > 0)
                    .then(|| scan_unreachable_in_stmts(table, then_start as usize + then_len as usize, else_len as usize, sev, report))
                    .flatten();
                let cond_true = matches!(table.pod.expr_node(cond).map(|(v, _)| v), Some(ExprView::BoolLit(true)));
                if (else_len > 0 && then_div.is_some() && else_div.is_some()) || (else_len == 0 && cond_true && then_div.is_some()) {
                    diverged_at = Some(sp);
                }
            }
            other => for_each_simple_stmt_expr(other, |e| scan_unreachable_in_expr(table, e, sev, report)),
        }
    }
    diverged_at
}

struct ModuleRefCollector<'a> {
    table: &'a AstTable,
    fn_by_name: &'a HashMap<String, usize>,
    live_fns: HashSet<usize>,
    live_structs: HashSet<usize>,
    live_enums: HashSet<usize>,
    used_symbols: HashSet<String>,
    queue: VecDeque<usize>,
}

impl<'a> ModuleRefCollector<'a> {
    fn new(table: &'a AstTable, fn_by_name: &'a HashMap<String, usize>) -> Self {
        Self {
            table,
            fn_by_name,
            live_fns: HashSet::new(),
            live_structs: HashSet::new(),
            live_enums: HashSet::new(),
            used_symbols: HashSet::new(),
            queue: VecDeque::new(),
        }
    }

    fn mark_fn(&mut self, fn_idx: usize) {
        if self.live_fns.insert(fn_idx) {
            self.queue.push_back(fn_idx);
        }
    }

    fn mark_name_ref(&mut self, name: &str) {
        self.used_symbols.insert(name.to_string());
        if let Some(&idx) = self.fn_by_name.get(name) {
            self.mark_fn(idx);
        }
        if let Some((owner, _)) = name.split_once("::") {
            self.used_symbols.insert(owner.to_string());
            if let Some(i) = self.table.structs.iter().position(|s| self.table.symbols.resolve(s.name) == owner) {
                self.mark_struct(i);
            }
            if let Some(i) = self.table.enums.iter().position(|e| self.table.symbols.resolve(e.name) == owner) {
                self.mark_enum(i);
            }
        }
    }

    fn mark_type(&mut self, ty: TypeId) {
        let stripped = ty.strip_ref();
        if stripped != ty { self.mark_type(stripped); return; }
        match ty.classify() {
            TypeKind::Struct(i) => self.mark_struct(i),
            TypeKind::Enum(i) => self.mark_enum(i),
            TypeKind::Array(e, _) | TypeKind::Vec(e) | TypeKind::RawPtr { inner: e, .. } => self.mark_type(e),
            TypeKind::Map(k, v) => { self.mark_type(k); self.mark_type(v); }
            _ => {}
        }
        if let Some(tm) = ty.tuple_idx().and_then(|i| self.table.cold.tuple_meta(i)) {
            for &elem in &tm.elem_types { self.mark_type(elem); }
        }
        if let Some(fm) = ty.fn_ptr_idx().and_then(|i| self.table.cold.fn_ptr_sig(i)) {
            for &p in &fm.param_types { self.mark_type(p); }
            self.mark_type(fm.return_ty);
        }
    }

    fn mark_struct(&mut self, sidx: usize) {
        if self.live_structs.insert(sidx) {
            if let Some(sdef) = self.table.structs.get(sidx) {
                self.used_symbols.insert(self.table.symbols.resolve(sdef.name).to_string());
                let tys: Vec<TypeId> = sdef.fields.iter().map(|f| f.ty).collect();
                for ty in tys {
                    self.mark_type(ty);
                }
            }
        }
    }

    fn mark_enum(&mut self, eidx: usize) {
        if self.live_enums.insert(eidx) {
            if let Some(edef) = self.table.enums.get(eidx) {
                self.used_symbols.insert(self.table.symbols.resolve(edef.name).to_string());
                let tys: Vec<TypeId> = edef.variants.iter().flat_map(|v| v.payload_types.iter().copied()).collect();
                for ty in tys {
                    self.mark_type(ty);
                }
            }
        }
    }

    fn scan_stmts(&mut self, start: usize, len: usize) {
        for idx in start..(start + len) {
            let Some((stmt, _)) = self.table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let { ty, init, .. } => {
                    self.mark_type(ty);
                    self.scan_expr(init);
                }
                StmtView::While { cond, body_start, body_len } => {
                    self.scan_expr(cond);
                    self.scan_stmts(body_start as usize, body_len as usize);
                }
                StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                    self.scan_expr(cond);
                    self.scan_stmts(then_start as usize, then_len as usize);
                    if else_len > 0 {
                        self.scan_stmts(then_start as usize + then_len as usize, else_len as usize);
                    }
                }
                other => for_each_simple_stmt_expr(other, |e| self.scan_expr(e)),
            }
        }
    }

    fn scan_expr(&mut self, eid: ExprId) {
        if eid == ExprId::NONE {
            return;
        }
        let Some((view, _)) = self.table.pod.expr_node(eid) else {
            return;
        };
        match view {
            ExprView::Var(sym) | ExprView::Call { callee: sym, .. } => {
                let name = self.table.symbols.resolve(sym).to_string();
                self.mark_name_ref(&name);
            }
            ExprView::StructInit { struct_name, .. } => {
                let name = self.table.symbols.resolve(struct_name).to_string();
                self.used_symbols.insert(name.clone());
                if let Some(i) = self.table.structs.iter().position(|s| self.table.symbols.resolve(s.name) == name) {
                    self.mark_struct(i);
                }
            }
            ExprView::EnumInit { enum_name, .. } => {
                let name = self.table.symbols.resolve(enum_name).to_string();
                self.used_symbols.insert(name.clone());
                if let Some(i) = self.table.enums.iter().position(|e| self.table.symbols.resolve(e.name) == name) {
                    self.mark_enum(i);
                }
            }
            ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } | ExprView::SizeOf(ty) | ExprView::AlignOf(ty) => {
                self.mark_type(ty);
            }
            ExprView::Closure { closure_idx, .. } => {
                if let Some(cm) = self.table.cold.closure_meta(closure_idx).cloned() {
                    for s in [cm.call_fn_name, cm.call_mut_fn_name, cm.call_once_fn_name, cm.fn_ptr_adapter_name] {
                        if s != SymbolId::NONE {
                            let n = self.table.symbols.resolve(s).to_string();
                            self.mark_name_ref(&n);
                        }
                    }
                }
            }
            ExprView::AsyncBlock { machine_idx, .. } => {
                if let Some(am) = self.table.cold.async_machine_meta(machine_idx).cloned() {
                    if let Some(p) = am.poll_fn_idx {
                        self.mark_fn(p as usize);
                    }
                    let pn = self.table.symbols.resolve(am.poll_fn_name).to_string();
                    self.mark_name_ref(&pn);
                }
            }
            ExprView::Block { stmt_start, stmt_len, tail } => {
                self.scan_stmts(stmt_start as usize, stmt_len as usize);
                self.scan_expr(tail);
                return;
            }
            ExprView::Match { scrutinee, arm_start, arm_count } => {
                self.scan_expr(scrutinee);
                let arms: Vec<MatchArm> = self.table.pod.match_arms(arm_start, arm_count).to_vec();
                for arm in arms {
                    if arm.enum_name != SymbolId::NONE {
                        self.used_symbols.insert(self.table.symbols.resolve(arm.enum_name).to_string());
                    }
                    self.scan_expr(arm.body);
                }
                return;
            }
            _ => {}
        }
        for_each_expr_child(self.table, view, |child| self.scan_expr(child));
    }

    fn seed_roots_and_propagate(&mut self) {
        let ext = self.table.cold.pools().ext.view();
        let exported: HashSet<u32> = ext.fn_exports.iter().map(|e| e.fn_idx).collect();
        let proc_macros: HashSet<u32> = self.table.cold.pools().proc_macro_defs.iter().filter_map(|p| p.fn_idx).collect();
        let mut impl_methods = HashSet::new();
        for imp in &self.table.trait_impls {
            let sname = self.table.symbols.resolve(imp.struct_name).to_string();
            let tname = self.table.symbols.resolve(imp.trait_name).to_string();
            self.used_symbols.insert(sname.clone());
            self.used_symbols.insert(tname);
            for &m in &imp.implemented_methods {
                let mn = self.table.symbols.resolve(m);
                impl_methods.insert(mn.to_string());
                impl_methods.insert(format!("{}::{}", sname, mn));
            }
        }
        for (fn_idx, func) in self.table.functions.iter().enumerate() {
            let fname = self.table.symbols.resolve(func.name);
            let is_lang = self.table.cold.query_crate_attr(CrateAttrQuery::LangItemSymbol(func.name));
            if fname == "main"
                || is_test_fn(self.table, fn_idx)
                || exported.contains(&(fn_idx as u32))
                || proc_macros.contains(&(fn_idx as u32))
                || is_lang
                || impl_methods.contains(fname)
                || is_internal_or_std_fn(fname)
            {
                self.mark_fn(fn_idx);
            }
        }
        while let Some(fn_idx) = self.queue.pop_front() {
            let func: FunctionDef = self.table.functions[fn_idx].clone();
            for &(_, pty) in &func.params {
                self.mark_type(pty);
            }
            self.mark_type(func.return_ty);
            self.scan_stmts(func.stmt_start as usize, func.stmt_len as usize);
        }
    }

    fn emit_dead_code(&self, base_cfg: &LintConfig, report: &mut SemaReport) {
        let crate_type = self.table.cold.pools().ext.view().crate_type;
        let is_lib = matches!(
            crate_type,
            Some(CrateType::Lib | CrateType::Rlib | CrateType::Dylib | CrateType::Cdylib | CrateType::Staticlib | CrateType::ProcMacro)
        );
        let has_main = self.table.functions.iter().any(|f| self.table.symbols.resolve(f.name) == "main");
        if is_lib || (!has_main && crate_type != Some(CrateType::Bin)) {
            return;
        }
        for (fn_idx, func) in self.table.functions.iter().enumerate() {
            let fname = self.table.symbols.resolve(func.name);
            if func.is_generic || self.live_fns.contains(&fn_idx) || is_internal_or_std_fn(fname) || fname.starts_with('_') || fname.contains("::") {
                continue;
            }
            let fn_attrs = self.table.cold.pools().fn_lint_attrs.get(fn_idx).map(Vec::as_slice).unwrap_or(&[]);
            if let Some(sev) = base_cfg.scoped_with_cold_attrs(fn_attrs).effective_severity("dead_code") {
                report.push_lint(
                    "dead_code", "dead_code", sev, format!("function `{}` is never used", fname),
                    func.name_span, Some("if this is intentional, mark it `pub`, `#[test]`, or prefix with `_`".to_string()), None,
                );
            }
        }
        let Some(sev) = base_cfg.effective_severity("dead_code") else { return; };
        for (sidx, sdef) in self.table.structs.iter().enumerate() {
            let sname = self.table.symbols.resolve(sdef.name);
            if self.live_structs.contains(&sidx) || is_internal_or_std_fn(sname) || sname.starts_with('_') || sname.contains("::") {
                continue;
            }
            report.push_lint(
                "dead_code", "dead_code", sev, format!("struct `{}` is never constructed", sname),
                sdef.name_span, Some("remove the unused struct or mark it `pub`".to_string()), None,
            );
        }
        for cdef in &self.table.constants {
            let cname = self.table.symbols.resolve(cdef.name);
            if is_internal_or_std_fn(cname) || cname.starts_with('_') || cname.contains("::") || self.used_symbols.contains(cname) {
                continue;
            }
            report.push_lint(
                "dead_code", "dead_code", sev, format!("constant `{}` is never used", cname),
                cdef.span, Some("remove the unused constant or prefix it with `_`".to_string()), None,
            );
        }
    }

    fn emit_unused_imports(&self, sev: DiagSeverity, report: &mut SemaReport) {
        let mut used_spans: HashSet<(u32, u32)> = HashSet::new();
        let mut candidates = Vec::new();
        for imp in self.table.imports.iter().chain(self.table.cold.pools().inline_imports.iter()) {
            if imp.span == Span::default() {
                continue;
            }
            let mod_name = self.table.symbols.resolve(imp.module_name);
            if is_internal_or_std_fn(mod_name) {
                continue;
            }
            let used = match imp.item_name {
                Some(item_sym) => {
                    let iname = self.table.symbols.resolve(item_sym);
                    let qual = format!("{}::{}", mod_name, iname);
                    let pfx = format!("{}::", iname);
                    self.used_symbols.contains(iname)
                        || self.used_symbols.contains(&qual)
                        || self.used_symbols.iter().any(|u| u.starts_with(&pfx))
                }
                None => {
                    let pfx = format!("{}::", mod_name);
                    self.used_symbols.contains(mod_name)
                        || self.used_symbols.iter().any(|u| u.starts_with(&pfx))
                        || self.table.functions.iter().any(|f| self.table.symbols.resolve(f.name).starts_with(&pfx))
                }
            };
            if used {
                used_spans.insert((imp.span.start, imp.span.end));
            } else {
                candidates.push((imp, mod_name));
            }
        }
        let mut emitted: HashSet<(u32, u32)> = HashSet::new();
        for (imp, mod_name) in candidates {
            let key = (imp.span.start, imp.span.end);
            if used_spans.contains(&key) || !emitted.insert(key) {
                continue;
            }
            let desc = imp
                .item_name
                .map(|it| format!("{}::{}", mod_name, self.table.symbols.resolve(it)))
                .unwrap_or_else(|| mod_name.to_string());
            report.push_lint(
                "unused_imports", "unused_imports", sev, format!("unused import: `{}`", desc),
                imp.span, Some("remove this unused `use` import".to_string()), None,
            );
        }
    }
}

/// Runs all AST/Sema lints against `table`, honoring `lint_config`, crate/fn lint attributes, and `--cap-lints`.
pub fn run_lints(table: &AstTable, lint_config: &LintConfig, report: &mut SemaReport) {
    let pools = table.cold.pools();
    let base_cfg = lint_config.scoped_with_cold_attrs(pools.crate_lint_attrs);
    let has_fn_attrs = pools.fn_lint_attrs.iter().any(|a| !a.is_empty());
    let dead_code_sev = base_cfg.effective_severity("dead_code");
    let unused_imports_sev = base_cfg.effective_severity("unused_imports");
    if !has_fn_attrs
        && base_cfg.effective_severity("unused_variables").is_none()
        && base_cfg.effective_severity("unused_mut").is_none()
        && dead_code_sev.is_none()
        && base_cfg.effective_severity("unreachable_code").is_none()
        && unused_imports_sev.is_none()
    {
        return;
    }

    let fn_by_name: HashMap<String, usize> = table
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (table.symbols.resolve(f.name).to_string(), i))
        .collect();

    check_var_and_mut_lints(table, &fn_by_name, &base_cfg, report);
    for (fn_idx, func) in table.functions.iter().enumerate() {
        if func.is_generic || is_internal_or_std_fn(table.symbols.resolve(func.name)) {
            continue;
        }
        let fn_attrs = table.cold.pools().fn_lint_attrs.get(fn_idx).map(Vec::as_slice).unwrap_or(&[]);
        let fn_cfg = base_cfg.scoped_with_cold_attrs(fn_attrs);
        if let Some(sev) = fn_cfg.effective_severity("unreachable_code") {
            let _ = scan_unreachable_in_stmts(table, func.stmt_start as usize, func.stmt_len as usize, sev, report);
        }
    }
    if dead_code_sev.is_some() || unused_imports_sev.is_some() || has_fn_attrs {
        let mut collector = ModuleRefCollector::new(table, &fn_by_name);
        collector.seed_roots_and_propagate();
        if dead_code_sev.is_some() || has_fn_attrs {
            collector.emit_dead_code(&base_cfg, report);
        }
        if let Some(sev) = unused_imports_sev {
            collector.emit_unused_imports(sev, report);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::pod_ast::{ConstDef, ImportDecl, StructDef};
    use crate::core::{StructFieldDef, TypeId};
    use crate::sema::diag::json_diag::format_json_diagnostic;
    use crate::sema::diag::{DiagnosticRenderer, LintLevel};
    use crate::sema::{SemaAnalyzer, SemaOptions};

    fn make_fn(table: &mut AstTable, name: &str, params: Vec<(&str, TypeId, bool)>, stmts: Vec<(StmtView, Span)>, name_span: Span) -> usize {
        let (stmt_start, stmt_len) = table.pod.push_stmts(&stmts);
        let sym = table.symbols.intern(name);
        let ps: Vec<_> = params.iter().map(|(pn, pty, _)| (table.symbols.intern(pn), *pty)).collect();
        let muts: Vec<_> = params.iter().map(|(_, _, pm)| *pm).collect();
        let idx = table.functions.len();
        table.functions.push(FunctionDef {
            name: sym, name_span, params: ps, return_ty: TypeId::UNIT, is_generic: false,
            receiver_struct: None, receiver_borrow: None, self_read_mask: 0, self_write_mask: 0,
            stmt_start, stmt_len, span: name_span,
        });
        table.set_fn_param_muts(idx, muts);
        idx
    }

    #[test]
    fn detects_all_five_lint_categories_and_ignores_underscore_and_test_roots() {
        let mut t = AstTable::default();
        let (x, _ign, m, um) = (t.symbols.intern("x"), t.symbols.intern("_ignored"), t.symbols.intern("m"), t.symbols.intern("used_mut"));
        let e1 = t.pod.push_expr(ExprView::IntLit(1), Span::new(20, 21));
        let e2 = t.pod.push_expr(ExprView::IntLit(2), Span::new(30, 31));
        let em = t.pod.push_expr(ExprView::Var(m), Span::new(50, 51));
        let eum = t.pod.push_expr(ExprView::Var(um), Span::new(60, 68));
        let eret = t.pod.push_expr(ExprView::IntLit(0), Span::new(70, 71));
        let edead = t.pod.push_expr(ExprView::IntLit(99), Span::new(90, 92));

        let main_stmts = vec![
            (StmtView::Let { name: x, mutable: false, ty: TypeId::I32, init: e1 }, Span::new(15, 22)),
            (StmtView::Let { name: _ign, mutable: false, ty: TypeId::I32, init: e1 }, Span::new(23, 35)),
            (StmtView::Let { name: m, mutable: true, ty: TypeId::I32, init: e1 }, Span::new(36, 48)),
            (StmtView::Print { value: em, newline: true }, Span::new(49, 55)),
            (StmtView::Let { name: um, mutable: true, ty: TypeId::I32, init: e1 }, Span::new(56, 65)),
            (StmtView::Assign { target: um, value: e2 }, Span::new(66, 75)),
            (StmtView::Print { value: eum, newline: true }, Span::new(76, 80)),
            (StmtView::Return(eret), Span::new(81, 88)),
            (StmtView::Expr(edead), Span::new(89, 95)),
        ];
        make_fn(&mut t, "main", vec![], main_stmts, Span::new(0, 10));
        make_fn(&mut t, "unused_fn", vec![], vec![], Span::new(100, 115));
        let dead_s = t.symbols.intern("UnusedBox");
        let f_a = t.symbols.intern("a");
        t.structs.push(StructDef {
            name: dead_s, name_span: Span::new(120, 129),
            fields: vec![StructFieldDef { name: f_a, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: Span::new(130, 136) }],
            size_bytes: 4, align_bytes: 4, total_slots: 1, is_copy: true, span: Span::new(120, 140),
        });
        let dead_c = t.symbols.intern("DEAD_CONST");
        t.constants.push(ConstDef { name: dead_c, value: 7, span: Span::new(145, 160) });

        let th_sym = t.symbols.intern("test_helper");
        let e_call_th = t.pod.push_expr(ExprView::Call { callee: th_sym, list_start: 0, arg_count: 0 }, Span::new(170, 183));
        make_fn(&mut t, "test_helper", vec![], vec![], Span::new(161, 172));
        let test_idx = make_fn(&mut t, "my_unit_test", vec![], vec![(StmtView::Expr(e_call_th), Span::new(185, 198))], Span::new(175, 184));
        let mut attrs = t.fn_attrs(test_idx);
        attrs.is_test = true;
        t.set_fn_attrs(test_idx, attrs);

        let mod_foo = t.symbols.intern("foo");
        let item_bar = t.symbols.intern("Bar");
        t.imports.push(ImportDecl { module_name: mod_foo, item_name: Some(item_bar), span: Span::new(200, 215) });

        let report = SemaAnalyzer::analyze_with_options(&t, &SemaOptions::new());
        assert!(report.is_ok());
        assert_eq!(report.error_count(), 0);
        let names: Vec<&str> = report.diagnostics.iter().filter_map(|d| d.lint_name).collect();
        for expected in ["unused_variables", "unused_mut", "dead_code", "unreachable_code", "unused_imports"] {
            assert!(names.contains(&expected), "missing {} in {:?}", expected, names);
        }
        assert!(!report.diagnostics.iter().any(|d| d.message.contains("_ignored") || d.message.contains("used_mut") || d.message.contains("test_helper") || d.message.contains("my_unit_test")));

        let src = "fn main() {}\n".repeat(20);
        let first_warn = &report.diagnostics[0];
        let human = DiagnosticRenderer::render_sema("src/main.rs", &src, first_warn);
        assert!(human.starts_with("warning: ") && human.contains("#[warn("), "{}", human);
        let json = format_json_diagnostic("src/main.rs", &src, first_warn, "warning");
        assert!(json.contains("\"level\":\"warning\"") && json.contains("\"level\":\"note\"") && json.contains("#[warn("), "{}", json);
    }

    #[test]
    fn honors_lint_levels_cli_flags_and_cap_lints() {
        let mut t = AstTable::default();
        let x = t.symbols.intern("unused_x");
        let e1 = t.pod.push_expr(ExprView::IntLit(5), Span::new(10, 11));
        make_fn(&mut t, "main", vec![], vec![(StmtView::Let { name: x, mutable: false, ty: TypeId::I32, init: e1 }, Span::new(5, 15))], Span::new(0, 4));

        let mut deny_cfg = LintConfig::new();
        deny_cfg.apply_cli_flag(LintLevel::Deny, "unused_variables");
        let deny_rep = SemaAnalyzer::analyze_with_options(&t, &SemaOptions::new().with_lint_config(deny_cfg.clone()));
        assert!(!deny_rep.is_ok());
        assert_eq!(deny_rep.error_count(), 1);

        let mut cap_warn_cfg = deny_cfg.clone();
        cap_warn_cfg.set_cap_lints_str("warn").unwrap();
        let cap_warn_rep = SemaAnalyzer::analyze_with_options(&t, &SemaOptions::new().with_lint_config(cap_warn_cfg));
        assert!(cap_warn_rep.is_ok());
        assert_eq!(cap_warn_rep.warning_count(), 1);

        let mut cap_allow_cfg = deny_cfg;
        cap_allow_cfg.apply_cli_flag(LintLevel::Forbid, "warnings");
        cap_allow_cfg.set_cap_lints_str("allow").unwrap();
        let cap_allow_rep = SemaAnalyzer::analyze_with_options(&t, &SemaOptions::new().with_lint_config(cap_allow_cfg));
        assert!(cap_allow_rep.is_ok() && cap_allow_rep.diagnostics.is_empty());

        let mut allow_unused = LintConfig::new();
        allow_unused.apply_attr(LintLevel::Allow, "unused");
        let allow_rep = SemaAnalyzer::analyze_with_options(&t, &SemaOptions::new().with_lint_config(allow_unused));
        assert!(allow_rep.diagnostics.is_empty());

        let mut forbid_cfg = LintConfig::new();
        forbid_cfg.apply_attr(LintLevel::Forbid, "unused_variables");
        forbid_cfg.apply_attr(LintLevel::Allow, "unused_variables");
        assert_eq!(forbid_cfg.effective_level("unused_variables"), LintLevel::Forbid);
    }
}
