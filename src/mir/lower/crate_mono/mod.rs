//! Cross-crate generic and `#[inline]` AST-to-MIR monomorphization (`_RM_<sig_hash16>_<ident>`)
//! and external `pub` symbol lowering (`MirExternImport`) for `rux::mir::lower`.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::mir`.

mod registry;
mod remap;
mod remap_body;
#[cfg(test)]
mod tests;
mod walk;

pub use registry::{
    compute_mono_sig_hash, ExternCrateRegistry, MonoInstantiationRequest, UpstreamCrateUnit,
};

use self::registry::{build_alias_map, qual_name, up_sym};
use self::remap::MonoAstRemapper;
use self::walk::CallWalkCtx;
use crate::core::cold_meta::{FnColdAttr, InlineHint};
use crate::core::pod_ast::{AstTable, FnAttrFlags, FunctionDef};
use crate::core::rmeta::{mangle_crate_pub_symbol, CrateExportEntry, ExportItemKind};
use crate::core::{BorrowKind, OptLevel, Span, SymbolId, TargetTriple, TypeId};
use crate::mir::agg_help::resolve_type_layout_mir;
use crate::mir::ir::{MirFunction, MirModule, MirVTable};
use crate::mir::opt::optimize_mir_module;
use std::collections::{HashMap, HashSet};

fn find_upstream_fn<'a>(
    unit: &'a UpstreamCrateUnit,
    item_name: &str,
) -> Option<(usize, &'a FunctionDef, Option<&'a CrateExportEntry>)> {
    let crate_name = &unit.blob.crate_name;
    let target_qual = qual_name(crate_name, item_name);
    for (idx, f) in unit.blob.functions.iter().enumerate() {
        let raw = up_sym(&unit.blob, f.name);
        if raw == item_name || qual_name(crate_name, raw) == target_qual {
            let exp = unit
                .blob
                .exports
                .iter()
                .find(|e| e.kind == ExportItemKind::Function && e.item_idx as usize == idx);
            return Some((idx, f, exp));
        }
    }
    None
}

/// Prepares a downstream [`AstTable`] by monomorphizing cross-crate generic and `#[inline]`
/// calls into `_RM_<sig_hash16>_<ident>` functions and registering non-generic `pub`
/// upstream imports as `ExternFnDecl` entries.
pub fn prepare_extern_mono_ast(
    downstream: &AstTable,
    registry: &ExternCrateRegistry,
    extra_requests: &[MonoInstantiationRequest],
) -> AstTable {
    let mut work = downstream.clone();
    let alias_map = build_alias_map(&work);
    let upstream_qual_names = registry.collect_upstream_fn_names();
    let upstream_syms: std::collections::HashSet<SymbolId> = work
        .functions
        .iter()
        .filter(|f| upstream_qual_names.contains(work.symbols.resolve(f.name)))
        .map(|f| f.name)
        .collect();
    work.retain_functions(|f| !upstream_syms.contains(&f.name));

    let mut collector = CallWalkCtx {
        alias_map: &alias_map,
        registry,
        collected: Vec::new(),
        rewrites: None,
    };
    for i in 0..work.functions.len() {
        let f = &work.functions[i];
        if f.is_generic {
            continue;
        }
        let (stmt_start, stmt_len) = (f.stmt_start, f.stmt_len);
        let mut vars: HashMap<SymbolId, TypeId> = f.params.iter().copied().collect();
        collector.walk_stmts(&mut work, stmt_start, stmt_len, &mut vars, 0);
    }
    let mut worklist = collector.collected;
    for req in extra_requests {
        worklist.push((
            req.crate_name.clone(),
            req.item_name.clone(),
            req.concrete_type_args.clone(),
        ));
    }

    let mut instantiated: HashSet<(String, String, Vec<TypeId>)> = HashSet::new();
    let mut rewrites: HashMap<(String, Vec<TypeId>), SymbolId> = HashMap::new();
    let mut mono_fns: Vec<(
        FunctionDef,
        FnAttrFlags,
        bool,
        InlineHint,
        Vec<Option<BorrowKind>>,
        Option<BorrowKind>,
    )> = Vec::new();

    while let Some((cn, item, arg_tys)) = worklist.pop() {
        let Some(unit) = registry.get(&cn) else {
            continue;
        };
        let Some((up_idx, up_fn, exp_opt)) = find_upstream_fn(unit, &item) else {
            continue;
        };
        let cold_attrs = unit.cold.fn_attrs(up_idx);
        let inline_hint = exp_opt
            .map(|e| e.inline_hint)
            .filter(|&h| h != InlineHint::None)
            .unwrap_or(cold_attrs.inline_hint);
        let is_generic = up_fn.is_generic || exp_opt.is_some_and(|e| e.is_generic);
        let is_inline = inline_hint == InlineHint::Always;

        let qname = qual_name(&cn, &item);
        let qsym = work.symbols.intern(&qname);

        if !is_generic && !is_inline {
            let Some(exp) = exp_opt else {
                continue;
            };
            let link_name = if !exp.link_name.is_empty() {
                exp.link_name.clone()
            } else {
                mangle_crate_pub_symbol(
                    unit.blob.header.crate_svh,
                    &unit.blob.crate_name,
                    "",
                    &item,
                )
            };
            let mut tmp = MonoAstRemapper::new(
                &cn,
                unit,
                &mut work,
                TypeId::UNKNOWN,
                &rewrites,
                &alias_map,
                registry,
            );
            tmp.register_extern_fn_from_upstream(
                qsym,
                link_name,
                exp.abi,
                up_idx,
                up_fn,
                cold_attrs.is_unsafe,
            );
            continue;
        }

        if !instantiated.insert((cn.clone(), item.clone(), arg_tys.clone())) {
            continue;
        }
        let subst_ty = arg_tys.first().copied().unwrap_or(TypeId::I32);
        let mut remapper = MonoAstRemapper::new(
            &cn,
            unit,
            &mut work,
            subst_ty,
            &rewrites,
            &alias_map,
            registry,
        );
        let (def, mono_sym, extra) =
            remapper.instantiate_fn(&item, &qname, qsym, &arg_tys, up_fn);
        worklist.extend(extra);
        rewrites.insert((qname, arg_tys), mono_sym);

        let param_borrows = unit
            .blob
            .fn_param_borrows
            .get(up_idx)
            .cloned()
            .unwrap_or_default();
        let ret_borrow = unit.blob.fn_ret_borrows.get(up_idx).copied().flatten();
        mono_fns.push((
            def,
            unit.blob.fn_attrs.get(up_idx).copied().unwrap_or_default(),
            cold_attrs.is_unsafe,
            inline_hint,
            param_borrows,
            ret_borrow,
        ));
    }

    let mut rewriter = CallWalkCtx {
        alias_map: &alias_map,
        registry,
        collected: Vec::new(),
        rewrites: Some(&rewrites),
    };
    for i in 0..work.functions.len() {
        if work.functions[i].is_generic {
            continue;
        }
        let (stmt_start, stmt_len) = (work.functions[i].stmt_start, work.functions[i].stmt_len);
        let mut vars: HashMap<SymbolId, TypeId> =
            work.functions[i].params.iter().copied().collect();
        let (ns, nl) = rewriter.walk_stmts(&mut work, stmt_start, stmt_len, &mut vars, 0);
        work.functions[i].stmt_start = ns;
        work.functions[i].stmt_len = nl;
    }

    for (def, attrs, is_unsafe, inline_hint, param_borrows, ret_borrow) in mono_fns {
        let fn_idx = work.functions.len();
        work.functions.push(def);
        work.set_fn_attrs(fn_idx, attrs);
        if !param_borrows.is_empty() {
            work.set_fn_param_borrows(fn_idx, param_borrows);
        }
        if ret_borrow.is_some() {
            work.set_fn_ret_borrow(fn_idx, ret_borrow);
        }
        if is_unsafe {
            work.cold.set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
        }
        if inline_hint != InlineHint::None {
            work.cold.set_fn_attr(fn_idx, FnColdAttr::Inline(inline_hint));
        }
    }
    work
}

fn lower_prepared_module(table: &AstTable, opt: OptLevel, target: TargetTriple) -> MirModule {
    let mut functions = Vec::with_capacity(table.functions.len());
    let mut sym_to_fn = HashMap::new();
    let mut name_to_fn = HashMap::new();
    let mut entry_index = 0usize;
    let mut c_abi_ctx = super::c_abi::CAbiLowerCtx::new(target);
    c_abi_ctx.prepopulate_module(table, &[]);
    c_abi_ctx.preregister_module_c_fns(table, &[], None);

    let unwind_fns = super::std_rt::compute_catch_unwind_reachable(table, &[]);
    let mut extra_fns: Vec<MirFunction> = Vec::new();
    for func in &table.functions {
        if func.is_generic {
            continue;
        }
        let idx = functions.len();
        let raw_name = table.symbols.resolve(func.name);
        if raw_name == "main" {
            entry_index = idx;
        }
        let is_unwind = unwind_fns.contains(raw_name);
        let mf = super::compile_fn_with_unwind(
            table,
            &[],
            None,
            func,
            TypeId::I32,
            opt,
            true,
            0,
            Some(&mut c_abi_ctx),
            is_unwind,
            Some(&mut extra_fns),
        );
        sym_to_fn.insert(func.name, idx);
        name_to_fn.insert(mf.symbol_name.clone(), idx);
        functions.push(mf);
    }
    for ef in extra_fns {
        if !name_to_fn.contains_key(&ef.symbol_name) {
            let idx = functions.len();
            name_to_fn.insert(ef.symbol_name.clone(), idx);
            functions.push(ef);
        }
    }
    let vtables: Vec<MirVTable> = table
        .cold
        .pools()
        .vtable_specs
        .iter()
        .map(|spec| {
            let (sz, al) = if spec.concrete_align > 0 {
                (spec.concrete_size as u64, spec.concrete_align as u64)
            } else {
                let (s, a) = resolve_type_layout_mir(table, &[], spec.concrete_ty);
                (s as u64, a.max(1) as u64)
            };
            MirVTable {
                symbol_name: spec.symbol_name.clone(),
                concrete_size: sz,
                concrete_align: al,
                drop_fn: spec
                    .drop_fn_name
                    .map(|s| table.symbols.resolve(s).to_string()),
                methods: spec
                    .method_fn_names
                    .iter()
                    .map(|&s| table.symbols.resolve(s).to_string())
                    .collect(),
            }
        })
        .collect();
    let mut module = MirModule {
        functions,
        entry_index,
        sym_to_fn,
        name_to_fn,
        vtables,
        extern_imports: c_abi_ctx.extern_imports,
        c_abi_sigs: c_abi_ctx.c_abi_sigs, source_files: None,
    };
    if opt == OptLevel::O2 {
        optimize_mir_module(&mut module);
    }
    module
}

/// Instantiates cross-crate generic functions/methods/structs & `#[inline]` functions into
/// monomorphized `MirFunction`s with deterministic `_RM_<sig_hash16>_<ident>` symbols, while
/// ensuring non-generic `pub` upstream functions lower as `MirExternImport` calls.
pub fn lower_with_extern_crates(
    downstream: &AstTable,
    registry: &ExternCrateRegistry,
    extra_requests: &[MonoInstantiationRequest],
    opt: OptLevel,
    target: TargetTriple,
) -> MirModule {
    let work = prepare_extern_mono_ast(downstream, registry, extra_requests);
    lower_prepared_module(&work, opt, target)
}

/// Convenience helper compiling a single cross-crate generic/`#[inline]` [`FunctionDef`]
/// directly into a standalone [`MirFunction`] named `_RM_<sig_hash16>_<ident>`.
pub fn instantiate_cross_crate_fn(
    unit: &UpstreamCrateUnit,
    item_name: &str,
    concrete_type_args: &[TypeId],
    opt: OptLevel,
) -> Option<MirFunction> {
    let mut table = AstTable::default();
    let reg = ExternCrateRegistry::from_blobs(&[unit.blob.clone()]).ok()?;
    let req = MonoInstantiationRequest {
        crate_name: unit.blob.crate_name.clone(),
        item_name: item_name.to_string(),
        concrete_type_args: concrete_type_args.to_vec(),
    };
    let dummy_sym = table.symbols.intern("__mono_probe");
    table.functions.push(FunctionDef {
        name: dummy_sym,
        name_span: Span::default(),
        params: Vec::new(),
        return_ty: TypeId::UNIT,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: 0,
        stmt_len: 0,
        span: Span::default(),
    });
    let mir = lower_with_extern_crates(&table, &reg, &[req], opt, TargetTriple::host());
    mir.functions
        .into_iter()
        .find(|f| f.symbol_name.starts_with("_RM_"))
}
