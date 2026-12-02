//! # DP4 `mir` — Platform-Independent Three-Address MIR, AST Lowering, and Reference VM
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax`, `sema`, `isa`, and `emit`).

mod agg_help;
mod ctfe_inline;
mod drop_lower;
mod fn_ctx;
mod hashmap;
mod ir;
mod lower;
pub mod opt;
mod opt_passes;
pub mod regalloc;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_r10;
#[cfg(test)]
#[path = "lower/tests_r12.rs"]
mod tests_r12;
mod vec_str;
pub mod vm;

pub use ir::*;
pub use vm::{HeapAudit, MirVm};

use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{OptLevel, TypeId};
use std::collections::{HashMap, HashSet};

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

    /// Lowers a module with an optional namespace prefix (used for separate per-module compilation in DAG builds).
    pub fn lower_module_with_prefix(
        table: &AstTable,
        module_prefix: Option<&str>,
        opt: OptLevel,
    ) -> MirModule {
        let mut functions = Vec::with_capacity(table.functions.len());
        let mut fn_sources: Vec<&FunctionDef> = Vec::with_capacity(table.functions.len());
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for func in &table.functions {
            if func.is_generic {
                continue;
            }
            let idx = functions.len();
            if table.symbols.resolve(func.name) == "main" {
                entry_index = idx;
            }
            let mf = lower::compile_fn(table, &[], module_prefix, func, TypeId::I32, opt, true);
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
                    functions[idx] = lower::compile_fn(
                        table,
                        &[],
                        module_prefix,
                        func,
                        TypeId::I32,
                        opt,
                        false,
                    );
                }
            }
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
        };
        if opt == OptLevel::O2 {
            ctfe_inline::optimize_mir_module(&mut module);
        }
        module
    }

    /// Lowers a multi-module DAG program into a unified `MirModule`.
    pub fn lower_program(
        entry_module: &str,
        modules: &[(String, AstTable)],
        opt: OptLevel,
    ) -> MirModule {
        let mut functions = Vec::new();
        let mut fn_sources: Vec<(&AstTable, Option<&str>, &FunctionDef)> = Vec::new();
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (mod_name, table) in modules {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
            for func in &table.functions {
                if func.is_generic {
                    continue;
                }
                let idx = functions.len();
                if is_entry && table.symbols.resolve(func.name) == "main" {
                    entry_index = idx;
                }
                let mf = lower::compile_fn(table, modules, prefix, func, TypeId::I32, opt, true);
                if is_entry {
                    sym_to_fn.insert(func.name, idx);
                }
                name_to_fn.insert(mf.symbol_name.clone(), idx);
                functions.push(mf);
                fn_sources.push((table, prefix, func));
            }
        }

        if estimate_rodata_bytes(&functions) > 60_000 {
            for (idx, &(table, prefix, func)) in fn_sources.iter().enumerate() {
                if functions[idx]
                    .insts
                    .iter()
                    .any(|i| matches!(i, MirInst::LoadByteSlice { .. }))
                {
                    functions[idx] = lower::compile_fn(
                        table,
                        modules,
                        prefix,
                        func,
                        TypeId::I32,
                        opt,
                        false,
                    );
                }
            }
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
        };
        if opt == OptLevel::O2 {
            ctfe_inline::optimize_mir_module(&mut module);
        }
        module
    }

    pub fn lower_function(
        table: &AstTable,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
    ) -> MirFunction {
        lower::compile_fn(table, &[], None, func, concrete_ty, opt, true)
    }
}
