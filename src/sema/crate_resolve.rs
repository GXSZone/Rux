//! Cross-crate SVH (`E0460`), visibility (`E0603`), trait coherence (`E0117`/`E0210`/`E0119`),
//! and exported signature validation for `rux::sema`.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::sema`.

use crate::core::cold_meta::{GenericParamKind, TraitExtKey};
use crate::core::pod_ast::{AstTable, ExprView, StmtView, TraitImplDef};
use crate::core::rmeta::{CrateMetadataBlob, ExportItemKind};
use crate::core::{ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use crate::sema::diagnostic::{DiagnosticLabel, SemaReport};
use std::collections::{HashMap, HashSet};

fn up_sym(blob: &CrateMetadataBlob, sym: SymbolId) -> &str {
    if sym == SymbolId::NONE {
        return "";
    }
    blob.symbols.get(sym.0 as usize).map(String::as_str).unwrap_or("")
}

fn qual_in_crate(crate_name: &str, raw: &str) -> String {
    let pfx = format!("{}::", crate_name);
    if raw.starts_with(&pfx) { raw.to_string() } else { format!("{}{}", pfx, raw) }
}

/// Verifies transitive dependency `SVH` compatibility (`E0460`) across all loaded `.rmeta` blobs.
pub fn verify_svh_compatibility(blobs: &[CrateMetadataBlob]) -> SemaReport {
    verify_svh_with_expected(blobs, &[])
}

/// Verifies transitive `SVH` compatibility (`E0460`) against both inter-blob deps and optional expected SVHs.
pub fn verify_svh_with_expected(
    blobs: &[CrateMetadataBlob],
    expected: &[(String, u64)],
) -> SemaReport {
    let mut report = SemaReport::default();
    let mut loaded: HashMap<&str, &CrateMetadataBlob> = HashMap::new();

    for blob in blobs {
        if let Some(prev) = loaded.get(blob.crate_name.as_str()) {
            if prev.header.crate_svh != blob.header.crate_svh {
                report.push_rich(
                    "E0460",
                    format!(
                        "Conflicting SVH versions for crate `{}` (0x{:016x} vs 0x{:016x})",
                        blob.crate_name, prev.header.crate_svh, blob.header.crate_svh
                    ),
                    Span::default(),
                    Vec::new(),
                    Some(format!("ensure a single consistent build of crate `{}` is passed via `--extern`", blob.crate_name)),
                    None,
                );
            }
        } else {
            loaded.insert(blob.crate_name.as_str(), blob);
        }
    }

    for (name, exp_svh) in expected {
        if let Some(blob) = loaded.get(name.as_str()) {
            if blob.header.crate_svh != *exp_svh {
                report.push_rich(
                    "E0460",
                    format!(
                        "found possibly newer version of crate `{}` (expected SVH 0x{:016x}, found 0x{:016x})",
                        name, exp_svh, blob.header.crate_svh
                    ),
                    Span::default(),
                    Vec::new(),
                    Some(format!("recompile downstream crate against `{}` (0x{:016x})", name, blob.header.crate_svh)),
                    None,
                );
            }
        }
    }

    for blob in blobs {
        for dep in &blob.deps {
            if let Some(target) = loaded.get(dep.name.as_str()) {
                if target.header.crate_svh != dep.svh {
                    report.push_rich(
                        "E0460",
                        format!(
                            "found possibly newer version of crate `{}` which `{}` depends on (expected SVH 0x{:016x}, found 0x{:016x})",
                            dep.name, blob.crate_name, dep.svh, target.header.crate_svh
                        ),
                        Span::default(),
                        Vec::new(),
                        Some(format!("rebuild `{}` against the current `{}` artifact so SVHs match", blob.crate_name, dep.name)),
                        None,
                    );
                }
            }
        }
    }
    report
}

struct CrateVisibilityIndex<'a> {
    by_crate: HashMap<&'a str, &'a CrateMetadataBlob>,
    exported_names: HashMap<&'a str, HashSet<String>>,
    all_declared_names: HashMap<&'a str, HashSet<String>>,
}

impl<'a> CrateVisibilityIndex<'a> {
    fn build(blobs: &'a [CrateMetadataBlob]) -> Self {
        let mut by_crate = HashMap::new();
        let mut exported_names = HashMap::new();
        let mut all_declared_names = HashMap::new();
        for blob in blobs {
            by_crate.insert(blob.crate_name.as_str(), blob);
            let mut exp_set = HashSet::new();
            for e in &blob.exports {
                let raw = up_sym(blob, e.name_sym);
                if !raw.is_empty() {
                    exp_set.insert(raw.to_string());
                    exp_set.insert(qual_in_crate(&blob.crate_name, raw));
                }
            }
            for mr in &blob.macro_rules {
                exp_set.insert(mr.name.clone());
                exp_set.insert(qual_in_crate(&blob.crate_name, &mr.name));
            }
            let mut decl_set = HashSet::new();
            for f in &blob.functions {
                let raw = up_sym(blob, f.name);
                if !raw.is_empty() {
                    decl_set.insert(raw.to_string());
                    decl_set.insert(qual_in_crate(&blob.crate_name, raw));
                }
            }
            for s in &blob.structs {
                let raw = up_sym(blob, s.name);
                if !raw.is_empty() {
                    decl_set.insert(raw.to_string());
                    decl_set.insert(qual_in_crate(&blob.crate_name, raw));
                }
            }
            for e in &blob.enums {
                let raw = up_sym(blob, e.name);
                if !raw.is_empty() {
                    decl_set.insert(raw.to_string());
                    decl_set.insert(qual_in_crate(&blob.crate_name, raw));
                }
            }
            for t in &blob.traits {
                let raw = up_sym(blob, t.name);
                if !raw.is_empty() {
                    decl_set.insert(raw.to_string());
                    decl_set.insert(qual_in_crate(&blob.crate_name, raw));
                }
            }
            for c in &blob.constants {
                let raw = up_sym(blob, c.name);
                if !raw.is_empty() {
                    decl_set.insert(raw.to_string());
                    decl_set.insert(qual_in_crate(&blob.crate_name, raw));
                }
            }
            exported_names.insert(blob.crate_name.as_str(), exp_set);
            all_declared_names.insert(blob.crate_name.as_str(), decl_set);
        }
        Self { by_crate, exported_names, all_declared_names }
    }

    fn check_symbol_access(&self, path: &str, span: Span, kind_label: &str, report: &mut SemaReport) {
        let Some((crate_name, sub_path)) = path.split_once("::") else { return; };
        let Some(_) = self.by_crate.get(crate_name) else { return; };
        let Some(exp) = self.exported_names.get(crate_name) else { return; };
        let Some(decl) = self.all_declared_names.get(crate_name) else { return; };
        if exp.contains(path) || exp.contains(sub_path) {
            return;
        }
        if decl.contains(path) || decl.contains(sub_path) {
            report.push_rich(
                "E0603",
                format!("{} `{}` in crate `{}` is private", kind_label, sub_path, crate_name),
                span,
                Vec::new(),
                Some(format!("mark `{}` as `pub` in crate `{}`", sub_path, crate_name)),
                None,
            );
        }
    }
}

/// Enforces cross-crate visibility/privacy (`E0603`) for calls, structs, enums, imports, and types.
pub fn check_cross_crate_visibility(
    table: &AstTable,
    blobs: &[CrateMetadataBlob],
    report: &mut SemaReport,
) {
    if blobs.is_empty() {
        return;
    }
    let idx = CrateVisibilityIndex::build(blobs);
    let mut alias_map: HashMap<String, String> = HashMap::new();
    for imp in &table.imports {
        let mod_str = table.symbols.resolve(imp.module_name);
        if let Some(item_sym) = imp.item_name {
            let item_str = table.symbols.resolve(item_sym);
            let qual = if item_str.starts_with(&format!("{}::", mod_str)) {
                item_str.to_string()
            } else {
                format!("{}::{}", mod_str, item_str)
            };
            alias_map.insert(item_str.to_string(), qual.clone());
            idx.check_symbol_access(&qual, imp.span, "item", report);
        }
    }

    let mut local_injected: HashSet<String> = HashSet::new();
    for blob in blobs {
        for f in &blob.functions {
            local_injected.insert(qual_in_crate(&blob.crate_name, up_sym(blob, f.name)));
        }
    }

    for func in &table.functions {
        let fn_name = table.symbols.resolve(func.name);
        if local_injected.contains(fn_name) {
            continue;
        }
        scan_stmt_visibility(table, &idx, &alias_map, func.stmt_start, func.stmt_len, report, 0);
    }
}

fn resolve_via_alias<'a>(raw: &'a str, alias_map: &'a HashMap<String, String>) -> &'a str {
    alias_map.get(raw).map(String::as_str).unwrap_or(raw)
}

fn scan_stmt_visibility(
    table: &AstTable,
    idx: &CrateVisibilityIndex<'_>,
    alias_map: &HashMap<String, String>,
    start: u32,
    len: u32,
    report: &mut SemaReport,
    depth: usize,
) {
    if depth >= 64 {
        return;
    }
    for off in 0..len {
        let Some((sv, _)) = table.pod.stmt_node(StmtId(start + off)) else { continue; };
        match sv {
            StmtView::Let { init, .. } => scan_expr_visibility(table, idx, alias_map, init, report, depth + 1),
            StmtView::Assign { value, .. }
            | StmtView::FieldAssign { value, .. }
            | StmtView::DerefAssign { value, .. }
            | StmtView::Print { value, .. }
            | StmtView::Return(value)
            | StmtView::Expr(value) => scan_expr_visibility(table, idx, alias_map, value, report, depth + 1),
            StmtView::IndexAssign { index, value, .. } => {
                scan_expr_visibility(table, idx, alias_map, index, report, depth + 1);
                scan_expr_visibility(table, idx, alias_map, value, report, depth + 1);
            }
            StmtView::PathFieldAssign { target_expr, value }
            | StmtView::RawDerefAssign { ptr_expr: target_expr, value } => {
                scan_expr_visibility(table, idx, alias_map, target_expr, report, depth + 1);
                scan_expr_visibility(table, idx, alias_map, value, report, depth + 1);
            }
            StmtView::While { cond, body_start, body_len } => {
                scan_expr_visibility(table, idx, alias_map, cond, report, depth + 1);
                scan_stmt_visibility(table, idx, alias_map, body_start, body_len, report, depth + 1);
            }
            StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                scan_expr_visibility(table, idx, alias_map, cond, report, depth + 1);
                scan_stmt_visibility(table, idx, alias_map, then_start, (then_len + else_len) as u32, report, depth + 1);
            }
            StmtView::Move { .. } | StmtView::Break | StmtView::Continue | StmtView::LetElse(_) => {}
        }
    }
}

fn scan_expr_visibility(
    table: &AstTable,
    idx: &CrateVisibilityIndex<'_>,
    alias_map: &HashMap<String, String>,
    eid: ExprId,
    report: &mut SemaReport,
    depth: usize,
) {
    if eid == ExprId::NONE || depth >= 64 {
        return;
    }
    let Some((view, span)) = table.pod.expr_node(eid) else { return; };
    match view {
        ExprView::Call { callee, list_start, arg_count } => {
            let cname = resolve_via_alias(table.symbols.resolve(callee), alias_map);
            idx.check_symbol_access(cname, span, "function", report);
            for &arg in table.pod.expr_list(list_start, arg_count) {
                scan_expr_visibility(table, idx, alias_map, arg, report, depth + 1);
            }
        }
        ExprView::StructInit { struct_name, list_start, list_len } => {
            let sname = resolve_via_alias(table.symbols.resolve(struct_name), alias_map);
            idx.check_symbol_access(sname, span, "struct", report);
            for &arg in table.pod.expr_list(list_start, list_len) {
                scan_expr_visibility(table, idx, alias_map, arg, report, depth + 1);
            }
        }
        ExprView::EnumInit { enum_name, list_start, payload_len, .. } => {
            let ename = resolve_via_alias(table.symbols.resolve(enum_name), alias_map);
            idx.check_symbol_access(ename, span, "enum", report);
            for &arg in table.pod.expr_list(list_start, payload_len as u16) {
                scan_expr_visibility(table, idx, alias_map, arg, report, depth + 1);
            }
        }
        ExprView::UnionInit { union_name, value, .. } => {
            let uname = resolve_via_alias(table.symbols.resolve(union_name), alias_map);
            idx.check_symbol_access(uname, span, "union", report);
            scan_expr_visibility(table, idx, alias_map, value, report, depth + 1);
        }
        ExprView::Var(sym) => {
            let vname = resolve_via_alias(table.symbols.resolve(sym), alias_map);
            if vname.contains("::") {
                idx.check_symbol_access(vname, span, "item", report);
            }
        }
        ExprView::Binary { lhs, rhs, .. } | ExprView::SliceIndex { base: lhs, index: rhs } => {
            scan_expr_visibility(table, idx, alias_map, lhs, report, depth + 1);
            scan_expr_visibility(table, idx, alias_map, rhs, report, depth + 1);
        }
        ExprView::Deref(inner)
        | ExprView::FieldAccess { base: inner, .. }
        | ExprView::ArrayIndex { index: inner, .. }
        | ExprView::SliceLen(inner)
        | ExprView::Try(inner)
        | ExprView::Cast { expr: inner, .. }
        | ExprView::UnaryNeg(inner)
        | ExprView::UnsafeBlock(inner)
        | ExprView::RawAddrOf { target: inner, .. }
        | ExprView::Transmute { expr: inner, .. }
        | ExprView::DynCoerce { expr: inner, .. }
        | ExprView::Await { future_expr: inner, .. } => {
            scan_expr_visibility(table, idx, alias_map, inner, report, depth + 1);
        }
        ExprView::If { cond, then_expr, else_expr, has_else } => {
            scan_expr_visibility(table, idx, alias_map, cond, report, depth + 1);
            scan_expr_visibility(table, idx, alias_map, then_expr, report, depth + 1);
            if has_else {
                scan_expr_visibility(table, idx, alias_map, else_expr, report, depth + 1);
            }
        }
        ExprView::Block { stmt_start, stmt_len, tail } => {
            scan_stmt_visibility(table, idx, alias_map, stmt_start, stmt_len as u32, report, depth + 1);
            scan_expr_visibility(table, idx, alias_map, tail, report, depth + 1);
        }
        ExprView::Match { scrutinee, arm_start, arm_count } => {
            scan_expr_visibility(table, idx, alias_map, scrutinee, report, depth + 1);
            for arm in table.pod.match_arms(arm_start, arm_count) {
                scan_expr_visibility(table, idx, alias_map, arm.body, report, depth + 1);
            }
        }
        ExprView::ArrayLit { list_start, list_len } | ExprView::TupleLit { list_start, list_len } => {
            for &it in table.pod.expr_list(list_start, list_len) {
                scan_expr_visibility(table, idx, alias_map, it, report, depth + 1);
            }
        }
        ExprView::SubSlice { base, start, end } => {
            scan_expr_visibility(table, idx, alias_map, base, report, depth + 1);
            scan_expr_visibility(table, idx, alias_map, start, report, depth + 1);
            scan_expr_visibility(table, idx, alias_map, end, report, depth + 1);
        }
        ExprView::DynCall { receiver, list_start, arg_count, .. }
        | ExprView::FnPtrCall { fn_expr: receiver, list_start, arg_count } => {
            scan_expr_visibility(table, idx, alias_map, receiver, report, depth + 1);
            for &it in table.pod.expr_list(list_start, arg_count) {
                scan_expr_visibility(table, idx, alias_map, it, report, depth + 1);
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone)]
struct CrossCrateImplKey {
    owner_crate: Option<String>,
    trait_name: String,
    target_name: String,
    span: Span,
}

fn strip_path(s: &str) -> &str {
    s.rsplit("::").next().unwrap_or(s)
}

fn is_foreign_trait_cross_crate(
    table: &AstTable,
    trait_sym: SymbolId,
    upstream_traits: &HashSet<String>,
) -> bool {
    let tname = table.symbols.resolve(trait_sym);
    if upstream_traits.contains(tname) || upstream_traits.contains(strip_path(tname)) {
        return true;
    }
    if table.imports.iter().any(|imp| imp.item_name == Some(trait_sym)) {
        return true;
    }
    !table.traits.iter().any(|t| t.name == trait_sym)
        && table.cold.find_trait_ext(TraitExtKey::Name(trait_sym)).is_none()
}

fn is_local_type_cross_crate(
    table: &AstTable,
    target_ty: TypeId,
    target_sym: SymbolId,
    upstream_types: &HashSet<String>,
) -> bool {
    if target_ty == TypeId::UNKNOWN {
        if target_sym == SymbolId::NONE {
            return false;
        }
        let s = table.symbols.resolve(target_sym);
        if upstream_types.contains(s) || table.imports.iter().any(|imp| imp.item_name == Some(target_sym)) {
            return false;
        }
        return table.structs.iter().any(|st| st.name == target_sym)
            || table.enums.iter().any(|en| en.name == target_sym)
            || table.cold.pools().unions.iter().any(|un| un.name == target_sym);
    }
    match target_ty.classify() {
        TypeKind::Struct(idx) => table.structs.get(idx).is_some_and(|st| {
            let s = table.symbols.resolve(st.name);
            !upstream_types.contains(s) && !table.imports.iter().any(|imp| imp.item_name == Some(st.name))
        }),
        TypeKind::Enum(idx) => table.enums.get(idx).is_some_and(|en| {
            let s = table.symbols.resolve(en.name);
            !upstream_types.contains(s) && !table.imports.iter().any(|imp| imp.item_name == Some(en.name))
        }),
        TypeKind::Union(idx) => table.cold.union_def(idx).is_some_and(|un| {
            let s = table.symbols.resolve(un.name);
            !upstream_types.contains(s) && !table.imports.iter().any(|imp| imp.item_name == Some(un.name))
        }),
        TypeKind::Vec(e) | TypeKind::Array(e, _) | TypeKind::RawPtr { inner: e, .. } => {
            is_local_type_cross_crate(table, e, SymbolId::NONE, upstream_types)
        }
        TypeKind::Map(k, v) => {
            is_local_type_cross_crate(table, k, SymbolId::NONE, upstream_types)
                || is_local_type_cross_crate(table, v, SymbolId::NONE, upstream_types)
        }
        _ => false,
    }
}

/// Enforces cross-crate trait impl coherence: RFC 2451 orphan rules (`E0117`/`E0210`)
/// and cross-crate overlapping implementation checks (`E0119`).
pub fn check_cross_crate_coherence(
    table: &AstTable,
    blobs: &[CrateMetadataBlob],
    report: &mut SemaReport,
) {
    let mut upstream_traits: HashSet<String> = HashSet::new();
    let mut upstream_types: HashSet<String> = HashSet::new();
    let mut all_impls: Vec<CrossCrateImplKey> = Vec::new();

    for blob in blobs {
        for tr in &blob.traits {
            let raw = up_sym(blob, tr.name);
            upstream_traits.insert(raw.to_string());
            upstream_traits.insert(qual_in_crate(&blob.crate_name, raw));
        }
        for st in &blob.structs {
            let raw = up_sym(blob, st.name);
            upstream_types.insert(raw.to_string());
            upstream_types.insert(qual_in_crate(&blob.crate_name, raw));
        }
        for en in &blob.enums {
            let raw = up_sym(blob, en.name);
            upstream_types.insert(raw.to_string());
            upstream_types.insert(qual_in_crate(&blob.crate_name, raw));
        }
        for ti in &blob.trait_impls {
            let raw_tr = up_sym(blob, ti.trait_name);
            let raw_ty = up_sym(blob, ti.struct_name);
            if crate::core::rmeta::is_implicit_std_item_name(raw_tr)
                || crate::core::rmeta::is_implicit_std_item_name(raw_ty)
            {
                continue;
            }
            all_impls.push(CrossCrateImplKey {
                owner_crate: Some(blob.crate_name.clone()),
                trait_name: qual_in_crate(&blob.crate_name, raw_tr),
                target_name: qual_in_crate(&blob.crate_name, raw_ty),
                span: ti.span,
            });
        }
    }

    for (idx, ti) in table.trait_impls.iter().enumerate() {
        let ext = table.cold.pools().trait_impl_exts.iter().find(|e| e.impl_idx as usize == idx);
        let trait_str = table.symbols.resolve(ti.trait_name).to_string();
        let target_str = table.symbols.resolve(ti.struct_name).to_string();
        if crate::core::rmeta::is_implicit_std_item_name(&trait_str)
            || crate::core::rmeta::is_implicit_std_item_name(&target_str)
        {
            continue;
        }
        let target_ty = ext.map_or(TypeId::UNKNOWN, |e| e.target_ty);

        if is_foreign_trait_cross_crate(table, ti.trait_name, &upstream_traits) {
            let uncovered_param = ext.is_some_and(|e| {
                target_ty == TypeId::GENERIC_T
                    || e.generic_params
                        .iter()
                        .any(|gp| gp.kind == GenericParamKind::Type && gp.name == e.target_name)
            });
            if uncovered_param {
                report.push_simple(
                    "E0210",
                    format!(
                        "Type parameter must be covered by a local type in foreign trait `impl {} for {}`",
                        trait_str, target_str
                    ),
                    ti.span,
                );
            } else if !is_local_type_cross_crate(table, target_ty, ti.struct_name, &upstream_types) {
                report.push_simple(
                    "E0117",
                    format!(
                        "Only traits defined in the current crate can be implemented for foreign types (`impl {} for {}`)",
                        trait_str, target_str
                    ),
                    ti.span,
                );
            }
        }

        all_impls.push(CrossCrateImplKey {
            owner_crate: None,
            trait_name: trait_str,
            target_name: target_str,
            span: ti.span,
        });
    }

    for i in 0..all_impls.len() {
        for j in (i + 1)..all_impls.len() {
            let a = &all_impls[i];
            let b = &all_impls[j];
            if a.owner_crate.is_some() && a.owner_crate == b.owner_crate {
                continue;
            }
            if strip_path(&a.trait_name) == strip_path(&b.trait_name)
                && strip_path(&a.target_name) == strip_path(&b.target_name)
                && !a.trait_name.is_empty()
                && !a.target_name.is_empty()
            {
                let span = if b.owner_crate.is_none() { b.span } else { a.span };
                report.push_rich(
                    "E0119",
                    format!(
                        "Conflicting implementations of trait `{}` for type `{}` across crates",
                        b.trait_name, b.target_name
                    ),
                    span,
                    vec![DiagnosticLabel {
                        span: a.span,
                        message: format!("first implementation of `{}` here", a.trait_name),
                    }],
                    Some("remove the duplicate cross-crate trait implementation".to_string()),
                    None,
                );
            }
        }
    }
}

/// Validates exported signatures in `blobs` and cross-crate call sites in `table`.
pub fn validate_exported_signatures(
    table: &AstTable,
    blobs: &[CrateMetadataBlob],
    report: &mut SemaReport,
) {
    let mut fn_by_qual: HashMap<String, (&CrateMetadataBlob, usize)> = HashMap::new();
    for blob in blobs {
        for exp in &blob.exports {
            if exp.kind != ExportItemKind::Function {
                continue;
            }
            let idx = exp.item_idx as usize;
            let Some(fdef) = blob.functions.get(idx) else {
                report.push_simple(
                    "E0463",
                    format!("Corrupted export entry in crate `{}`: function index {} out of range", blob.crate_name, idx),
                    Span::default(),
                );
                continue;
            };
            if exp.link_name.is_empty() && !exp.is_generic {
                report.push_simple(
                    "E0463",
                    format!(
                        "Exported non-generic function `{}` in crate `{}` has an empty link symbol",
                        up_sym(blob, fdef.name),
                        blob.crate_name
                    ),
                    fdef.name_span,
                );
            }
            let qual = qual_in_crate(&blob.crate_name, up_sym(blob, fdef.name));
            fn_by_qual.insert(qual, (blob, idx));
        }
    }

    for func in &table.functions {
        for off in 0..func.stmt_len {
            let Some((StmtView::Expr(eid) | StmtView::Return(eid) | StmtView::Let { init: eid, .. }, sp)) =
                table.pod.stmt_node(StmtId(func.stmt_start + off))
            else {
                continue;
            };
            if let Some((ExprView::Call { callee, arg_count, .. }, csp)) = table.pod.expr_node(eid) {
                let cname = table.symbols.resolve(callee);
                if let Some(&(blob, fidx)) = fn_by_qual.get(cname) {
                    let expected_len = blob.functions[fidx].params.len();
                    if arg_count as usize != expected_len {
                        report.push_simple(
                            "E0061",
                            format!(
                                "External function `{}` expects {} argument(s), but {} were supplied",
                                cname, expected_len, arg_count
                            ),
                            if csp.end > csp.start { csp } else { sp },
                        );
                    }
                }
            }
        }
    }
}

/// Runs all cross-crate semantic checks: SVH (`E0460`), visibility (`E0603`),
/// coherence (`E0117`/`E0210`/`E0119`), and exported signature validation.
pub fn analyze_cross_crate(table: &AstTable, blobs: &[CrateMetadataBlob]) -> SemaReport {
    let mut report = verify_svh_compatibility(blobs);
    check_cross_crate_visibility(table, blobs, &mut report);
    check_cross_crate_coherence(table, blobs, &mut report);
    validate_exported_signatures(table, blobs, &mut report);
    report
}

/// Cross-crate helper validating coherence over an explicit downstream `TraitImplDef` list.
pub fn is_valid_cross_crate_impl(
    table: &AstTable,
    blobs: &[CrateMetadataBlob],
    ti: &TraitImplDef,
) -> bool {
    let mut tmp = AstTable::default();
    tmp.symbols = table.symbols.clone();
    tmp.traits = table.traits.clone();
    tmp.structs = table.structs.clone();
    tmp.enums = table.enums.clone();
    tmp.imports = table.imports.clone();
    tmp.trait_impls.push(ti.clone());
    let mut rep = SemaReport::default();
    check_cross_crate_coherence(&tmp, blobs, &mut rep);
    rep.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ext_meta::ExternAbi;
    use crate::core::pod_ast::{FunctionDef, StructDef, TraitDef};
    use crate::core::rmeta::{
        compute_crate_svh, mangle_crate_pub_symbol, CrateExportEntry, ExternCrateRef, RmetaHeader,
        RUXM01_MAGIC, RUXM01_VERSION,
    };
    use crate::core::{StructFieldDef, SymbolInterner};

    fn make_blob(
        name: &str,
        svh: u64,
        deps: Vec<ExternCrateRef>,
        pub_fn: &str,
        priv_fn: Option<&str>,
    ) -> CrateMetadataBlob {
        let mut syms = SymbolInterner::default();
        let pub_sym = syms.intern(pub_fn);
        let tr_sym = syms.intern("UpTrait");
        let st_sym = syms.intern("UpStruct");
        let m_sym = syms.intern("up_method");
        let mut functions = vec![FunctionDef {
            name: pub_sym,
            name_span: Span::default(),
            params: vec![(syms.intern("x"), TypeId::I32)],
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: 0,
            stmt_len: 0,
            span: Span::default(),
        }];
        let exports = vec![
            CrateExportEntry {
                kind: ExportItemKind::Function,
                item_idx: 0,
                name_sym: pub_sym,
                link_name: mangle_crate_pub_symbol(svh, name, "", pub_fn),
                abi: ExternAbi::Rust,
                inline_hint: crate::core::cold_meta::InlineHint::None,
                is_generic: false,
                sig_hash: 1,
            },
            CrateExportEntry {
                kind: ExportItemKind::Struct,
                item_idx: 0,
                name_sym: st_sym,
                link_name: String::new(),
                abi: ExternAbi::Rust,
                inline_hint: crate::core::cold_meta::InlineHint::None,
                is_generic: false,
                sig_hash: 2,
            },
            CrateExportEntry {
                kind: ExportItemKind::Trait,
                item_idx: 0,
                name_sym: tr_sym,
                link_name: String::new(),
                abi: ExternAbi::Rust,
                inline_hint: crate::core::cold_meta::InlineHint::None,
                is_generic: false,
                sig_hash: 3,
            },
        ];
        let _ = exports.len();
        if let Some(pf) = priv_fn {
            let pf_sym = syms.intern(pf);
            functions.push(FunctionDef {
                name: pf_sym,
                name_span: Span::default(),
                params: Vec::new(),
                return_ty: TypeId::I32,
                is_generic: false,
                receiver_struct: None,
                receiver_borrow: None,
                self_read_mask: 0,
                self_write_mask: 0,
                stmt_start: 0,
                stmt_len: 0,
                span: Span::default(),
            });
        }
        CrateMetadataBlob {
            header: RmetaHeader {
                magic: RUXM01_MAGIC,
                version: RUXM01_VERSION,
                target_id: 0,
                crate_type: 2,
                edition: 21,
                flags: 0,
                crate_svh: svh,
                crate_name_off: 64,
                crate_name_len: name.len() as u32,
                exports_off: 0,
                exports_len: 0,
                ruxast_off: 0,
                ruxast_len: 0,
                cold_off: 0,
                cold_len: 0,
                header_checksum: 0,
            },
            crate_name: name.to_string(),
            deps,
            link_libs: Vec::new(),
            symbols: syms.iter_strings().to_vec(),
            exports,
            functions,
            fn_attrs: Vec::new(),
            structs: vec![StructDef {
                name: st_sym,
                name_span: Span::default(),
                fields: vec![StructFieldDef {
                    name: syms.intern("v"),
                    ty: TypeId::I32,
                    offset_bytes: 0,
                    slot_index: 0,
                    span: Span::default(),
                }],
                size_bytes: 4,
                align_bytes: 4,
                total_slots: 1,
                is_copy: true,
                span: Span::default(),
            }],
            enums: Vec::new(),
            traits: vec![TraitDef {
                name: tr_sym,
                name_span: Span::default(),
                required_methods: vec![m_sym],
                span: Span::default(),
            }],
            trait_impls: vec![TraitImplDef {
                trait_name: tr_sym,
                struct_name: st_sym,
                implemented_methods: vec![m_sym],
                span: Span::default(),
            }],
            constants: Vec::new(),
            imports: Vec::new(),
            macro_rules: Vec::new(),
            fn_param_borrows: Vec::new(),
            fn_param_muts: Vec::new(),
            fn_ret_borrows: Vec::new(),
            struct_has_drop: Vec::new(),
            struct_field_borrows: Vec::new(),
            ruxast_bytes: Vec::new(),
            cold_bytes: Vec::new(),
            type_arena: Vec::new(),
        }
    }

    #[test]
    fn svh_mismatch_e0460_privacy_e0603_and_coherence_e0117_e0119() {
        let svh_a_v1 = compute_crate_svh("crate_a", Some("v1"), b"a", &[]);
        let svh_a_v2 = compute_crate_svh("crate_a", Some("v2"), b"a", &[]);
        let svh_b = compute_crate_svh(
            "crate_b",
            Some("v1"),
            b"b",
            &[ExternCrateRef { name: "crate_a".to_string(), svh: svh_a_v1 }],
        );

        let blob_a_v2 = make_blob("crate_a", svh_a_v2, Vec::new(), "pub_fn", Some("secret_fn"));
        let blob_b = make_blob(
            "crate_b",
            svh_b,
            vec![ExternCrateRef { name: "crate_a".to_string(), svh: svh_a_v1 }],
            "b_fn",
            None,
        );

        let svh_rep = verify_svh_compatibility(&[blob_a_v2.clone(), blob_b.clone()]);
        assert!(svh_rep.diagnostics.iter().any(|d| d.code == "E0460"));

        let mut table = AstTable::default();
        let priv_sym = table.symbols.intern("crate_a::secret_fn");
        let call_e = table.pod.push_expr(
            ExprView::Call { callee: priv_sym, list_start: 0, arg_count: 0 },
            Span::new(1, 10),
        );
        let (sl, s_len) = table.pod.push_stmts(&[(StmtView::Expr(call_e), Span::new(1, 11))]);
        let main_sym = table.symbols.intern("main");
        table.functions.push(FunctionDef {
            name: main_sym,
            name_span: Span::default(),
            params: Vec::new(),
            return_ty: TypeId::UNIT,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: sl,
            stmt_len: s_len,
            span: Span::default(),
        });

        let tr_sym = table.symbols.intern("crate_a::UpTrait");
        let st_sym = table.symbols.intern("crate_a::UpStruct");
        table.trait_impls.push(TraitImplDef {
            trait_name: tr_sym,
            struct_name: st_sym,
            implemented_methods: Vec::new(),
            span: Span::new(20, 40),
        });

        let full_rep = analyze_cross_crate(&table, &[blob_a_v2, blob_b]);
        assert!(full_rep.diagnostics.iter().any(|d| d.code == "E0460"));
        assert!(full_rep.diagnostics.iter().any(|d| d.code == "E0603"));
        assert!(full_rep.diagnostics.iter().any(|d| d.code == "E0117"));
        assert!(full_rep.diagnostics.iter().any(|d| d.code == "E0119"));
    }
}
