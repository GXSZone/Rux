//! # DP4 `mir` — Platform-Independent Three-Address MIR, AST Lowering, and Reference VM
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax`, `sema`, `isa`, and `emit`).

mod agg_help;
mod b2_meta;
mod drop_lower;
mod fn_ctx;
mod ir;
mod lower;
pub mod opt;
pub mod regalloc;
mod rt;
mod sret_scan;
#[cfg(test)]
mod tests;
pub mod vm;

pub use ir::*;
pub use lower::crate_mono::{
    compute_mono_sig_hash, instantiate_cross_crate_fn, lower_with_extern_crates,
    prepare_extern_mono_ast, ExternCrateRegistry, MonoInstantiationRequest, UpstreamCrateUnit,
};
pub use vm::{HeapAudit, MirVm};

use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{OptLevel, SymbolId, TypeId};
use std::collections::{HashMap, HashSet};

fn qualify_vtable_fn_name(
    table: &AstTable,
    module_prefix: Option<&str>,
    sym: SymbolId,
) -> String {
    if !table.functions.iter().any(|f| f.name == sym) {
        if let Some(ef) = table
            .cold
            .pools()
            .ext
            .view()
            .extern_fns
            .iter()
            .find(|ef| ef.local_name == sym)
        {
            return ef.link_name.clone();
        }
    }
    let raw = table.symbols.resolve(sym);
    if let Some(pfx) = module_prefix.filter(|p| !p.is_empty()) {
        if !raw.contains("::")
            && table
                .functions
                .iter()
                .any(|f| !f.is_generic && (f.name == sym || table.symbols.resolve(f.name) == raw))
        {
            return format!("{}::{}", pfx, raw);
        }
    }
    raw.to_string()
}

fn build_mir_vtables(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    module_prefix: Option<&str>,
) -> Vec<MirVTable> {
    let specs = table.cold.pools().vtable_specs;
    if specs.is_empty() {
        return Vec::new();
    }
    specs
        .iter()
        .map(|spec| {
            let (concrete_size, concrete_align) = if spec.concrete_align > 0 {
                (spec.concrete_size as u64, spec.concrete_align as u64)
            } else {
                let (sz, al) =
                    agg_help::resolve_type_layout_mir(table, all_modules, spec.concrete_ty);
                (sz as u64, al.max(1) as u64)
            };
            let drop_fn = spec
                .drop_fn_name
                .map(|sym| qualify_vtable_fn_name(table, module_prefix, sym));
            let methods = spec
                .method_fn_names
                .iter()
                .map(|&sym| qualify_vtable_fn_name(table, module_prefix, sym))
                .collect();
            MirVTable {
                symbol_name: spec.symbol_name.clone(),
                concrete_size,
                concrete_align,
                drop_fn,
                methods,
            }
        })
        .collect()
}

fn estimate_rodata_bytes(functions: &[MirFunction]) -> usize {
    let mut raw_set: HashSet<&str> = HashSet::new();
    let mut nl_set: HashSet<&str> = HashSet::new();
    for mf in functions {
        for inst in &mf.insts {
            match *inst {
                MirInst::PrintStr { str_idx, newline } => {
                    if let Some(s) = mf.strings.get(str_idx as usize) {
                        if newline {
                            nl_set.insert(s.as_str());
                        } else {
                            raw_set.insert(s.as_str());
                        }
                    }
                }
                MirInst::LoadByteSlice { str_idx, .. }
                | MirInst::VecOp(MirVecOp::InitStaticStr { str_idx, .. }) => {
                    if let Some(s) = mf.strings.get(str_idx as usize) {
                        raw_set.insert(s.as_str());
                    }
                }
                MirInst::SysCall { op, .. } => match op {
                    SysIntrinsic::FsWrite {
                        path_str,
                        content_str,
                    } => {
                        if let Some(s) = mf.strings.get(path_str as usize) {
                            raw_set.insert(s.as_str());
                        }
                        if let Some(s) = mf.strings.get(content_str as usize) {
                            raw_set.insert(s.as_str());
                        }
                    }
                    SysIntrinsic::FsSize { path_str }
                    | SysIntrinsic::FsReadByte { path_str, .. } => {
                        if let Some(s) = mf.strings.get(path_str as usize) {
                            raw_set.insert(s.as_str());
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }
    let raw_bytes: usize = raw_set.into_iter().map(|s| s.len() + 1).sum();
    let nl_bytes: usize = nl_set.into_iter().map(|s| s.len() + 2).sum();
    raw_bytes + nl_bytes
}

pub struct MirLowerer;

impl MirLowerer {
    /// Lowers a single `AstTable` module at the requested `OptLevel`.
    pub fn lower_module(table: &AstTable, opt: OptLevel) -> MirModule {
        Self::lower_module_with_prefix(table, None, opt)
    }

    /// Lowers a single `AstTable` module targeting an explicit C-ABI `TargetTriple`.
    pub fn lower_module_for_target(
        table: &AstTable,
        opt: OptLevel,
        target: crate::core::TargetTriple,
    ) -> MirModule {
        Self::lower_module_inner(table, None, opt, target)
    }

    /// Lowers a module with an optional namespace prefix (used for separate per-module compilation in DAG builds).
    pub fn lower_module_with_prefix(
        table: &AstTable,
        module_prefix: Option<&str>,
        opt: OptLevel,
    ) -> MirModule {
        let target = lower::c_abi::CAbiLowerCtx::resolve_target_from_module(table);
        Self::lower_module_inner(table, module_prefix, opt, target)
    }

    fn lower_module_inner(
        table: &AstTable,
        module_prefix: Option<&str>,
        opt: OptLevel,
        target: crate::core::TargetTriple,
    ) -> MirModule {
        let mut functions = Vec::with_capacity(table.functions.len());
        let mut fn_sources: Vec<&FunctionDef> = Vec::with_capacity(table.functions.len());
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;
        let mut c_abi_ctx = lower::c_abi::CAbiLowerCtx::new(target);
        c_abi_ctx.prepopulate_module(table, &[]);
        c_abi_ctx.preregister_module_c_fns(table, &[], module_prefix);

        let unwind_fns = lower::std_rt::compute_catch_unwind_reachable(table, &[]);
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
            let qname = match module_prefix {
                Some(p) if !p.is_empty() && !raw_name.contains("::") => format!("{p}::{raw_name}"),
                _ => raw_name.to_string(),
            };
            let is_unwind = unwind_fns.contains(&qname) || unwind_fns.contains(raw_name);
            let mf = lower::compile_fn_with_unwind(
                table,
                &[],
                module_prefix,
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
            fn_sources.push(func);
        }

        if estimate_rodata_bytes(&functions) > 60_000 {
            for (idx, func) in fn_sources.iter().enumerate() {
                if functions[idx]
                    .insts
                    .iter()
                    .any(|i| matches!(i, MirInst::LoadByteSlice { .. }))
                {
                    let raw_name = table.symbols.resolve(func.name);
                    let qname = match module_prefix {
                        Some(p) if !p.is_empty() && !raw_name.contains("::") => {
                            format!("{p}::{raw_name}")
                        }
                        _ => raw_name.to_string(),
                    };
                    let is_unwind = unwind_fns.contains(&qname) || unwind_fns.contains(raw_name);
                    functions[idx] = lower::compile_fn_with_unwind(
                        table,
                        &[],
                        module_prefix,
                        func,
                        TypeId::I32,
                        opt,
                        false,
                        0,
                        Some(&mut c_abi_ctx),
                        is_unwind,
                        None,
                    );
                }
            }
        }

        for ef in extra_fns {
            if !name_to_fn.contains_key(&ef.symbol_name) {
                let idx = functions.len();
                name_to_fn.insert(ef.symbol_name.clone(), idx);
                functions.push(ef);
            }
        }

        let vtables = build_mir_vtables(table, &[], module_prefix);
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
            opt::optimize_mir_module(&mut module);
        }
        module
    }

    /// Lowers a multi-module DAG program into a unified `MirModule`.
    pub fn lower_program(
        entry_module: &str,
        modules: &[(String, AstTable)],
        opt: OptLevel,
    ) -> MirModule {
        let target = lower::c_abi::CAbiLowerCtx::resolve_target_from_program(modules);
        Self::lower_program_for_target(entry_module, modules, opt, target)
    }

    /// Lowers a multi-module DAG program targeting an explicit C-ABI `TargetTriple`.
    pub fn lower_program_for_target(
        entry_module: &str,
        modules: &[(String, AstTable)],
        opt: OptLevel,
        target: crate::core::TargetTriple,
    ) -> MirModule {
        let mut functions = Vec::new();
        let mut fn_sources: Vec<(&AstTable, Option<&str>, &FunctionDef, u32)> = Vec::new();
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut vtables = Vec::new();
        let mut entry_index = 0usize;
        let mut c_abi_ctx = lower::c_abi::CAbiLowerCtx::new(target);

        for (mod_name, table) in modules {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
            c_abi_ctx.prepopulate_module(table, modules);
            c_abi_ctx.preregister_module_c_fns(table, modules, prefix);
        }

        let entry_table_opt = modules
            .iter()
            .find(|(m, _)| m == entry_module)
            .or_else(|| modules.first())
            .map(|(_, t)| t);
        let unwind_fns = entry_table_opt
            .map(|t| lower::std_rt::compute_catch_unwind_reachable(t, modules))
            .unwrap_or_default();
        let mut extra_fns: Vec<MirFunction> = Vec::new();
        for (mod_name, table) in modules {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
            let vt_base = vtables.len() as u32;
            vtables.extend(build_mir_vtables(table, modules, prefix));
            for func in &table.functions {
                if func.is_generic {
                    continue;
                }
                let idx = functions.len();
                let raw_name = table.symbols.resolve(func.name);
                if is_entry && raw_name == "main" {
                    entry_index = idx;
                }
                let qname = match prefix {
                    Some(p) if !p.is_empty() && !raw_name.contains("::") => format!("{p}::{raw_name}"),
                    _ => raw_name.to_string(),
                };
                let is_unwind = unwind_fns.contains(&qname) || unwind_fns.contains(raw_name);
                let mf = lower::compile_fn_with_unwind(
                    table,
                    modules,
                    prefix,
                    func,
                    TypeId::I32,
                    opt,
                    true,
                    vt_base,
                    Some(&mut c_abi_ctx),
                    is_unwind,
                    Some(&mut extra_fns),
                );
                if is_entry {
                    sym_to_fn.insert(func.name, idx);
                }
                name_to_fn.insert(mf.symbol_name.clone(), idx);
                functions.push(mf);
                fn_sources.push((table, prefix, func, vt_base));
            }
        }

        if estimate_rodata_bytes(&functions) > 60_000 {
            for (idx, &(table, prefix, func, vt_base)) in fn_sources.iter().enumerate() {
                if functions[idx]
                    .insts
                    .iter()
                    .any(|i| matches!(i, MirInst::LoadByteSlice { .. }))
                {
                    let raw_name = table.symbols.resolve(func.name);
                    let qname = match prefix {
                        Some(p) if !p.is_empty() && !raw_name.contains("::") => {
                            format!("{p}::{raw_name}")
                        }
                        _ => raw_name.to_string(),
                    };
                    let is_unwind = unwind_fns.contains(&qname) || unwind_fns.contains(raw_name);
                    functions[idx] = lower::compile_fn_with_unwind(
                        table,
                        modules,
                        prefix,
                        func,
                        TypeId::I32,
                        opt,
                        false,
                        vt_base,
                        Some(&mut c_abi_ctx),
                        is_unwind,
                        None,
                    );
                }
            }
        }

        for ef in extra_fns {
            if !name_to_fn.contains_key(&ef.symbol_name) {
                let idx = functions.len();
                name_to_fn.insert(ef.symbol_name.clone(), idx);
                functions.push(ef);
            }
        }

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
            opt::optimize_mir_module(&mut module);
        }
        module
    }

    pub fn lower_function(
        table: &AstTable,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
    ) -> MirFunction {
        lower::compile_fn(table, &[], None, func, concrete_ty, opt, true, 0, None)
    }

    /// Lowers a downstream `AstTable` against an [`ExternCrateRegistry`], monomorphizing
    /// cross-crate generic/`#[inline]` functions into `_RM_*` symbols and lowering
    /// non-generic `pub` imports as `MirExternImport` external calls.
    pub fn lower_module_with_extern_crates(
        table: &AstTable,
        registry: &ExternCrateRegistry,
        opt: OptLevel,
        target: crate::core::TargetTriple,
    ) -> MirModule {
        let prepared = prepare_extern_mono_ast(table, registry, &[]);
        Self::lower_module_for_target(&prepared, opt, target)
    }
}
