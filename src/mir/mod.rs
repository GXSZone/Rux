//! # DP4 `mir` — Platform-Independent Three-Address MIR, AST Lowering, and Reference VM
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax`, `sema`, `isa`, and `emit`).

mod agg_help;
mod ctfe_inline;
mod fn_ctx;
mod hashmap;
mod ir;
mod lower;
pub mod opt;
pub mod regalloc;
mod vec_str;
pub mod vm;

pub use ir::*;
pub use vm::MirVm;

use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{OptLevel, TypeId};
use std::collections::HashMap;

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
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (idx, func) in table.functions.iter().enumerate() {
            if table.symbols.resolve(func.name) == "main" {
                entry_index = idx;
            }
            let mf = lower::compile_fn(table, &[], module_prefix, func, TypeId::I32, opt);
            sym_to_fn.insert(func.name, idx);
            name_to_fn.insert(mf.symbol_name.clone(), idx);
            functions.push(mf);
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
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (mod_name, table) in modules {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
            for func in &table.functions {
                let idx = functions.len();
                if is_entry && table.symbols.resolve(func.name) == "main" {
                    entry_index = idx;
                }
                let mf = lower::compile_fn(table, modules, prefix, func, TypeId::I32, opt);
                if is_entry {
                    sym_to_fn.insert(func.name, idx);
                }
                name_to_fn.insert(mf.symbol_name.clone(), idx);
                functions.push(mf);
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
        lower::compile_fn(table, &[], None, func, concrete_ty, opt)
    }
}
