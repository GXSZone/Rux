//! Static-linker debug metadata merging, line relocation, and GUID derivation.

use crate::core::debug_info::{
    DebugFunctionInfo, DebugImageInfo, DebugInfoLevel, LineCol, SourceFileTable,
};
use crate::core::{IsaKind, OptLevel, TargetTriple};
use crate::isa::{emit_function_object_with_c_abi, CAbiEmitContext, ObjectCode};
use crate::link::LinkedImage;
use crate::mir::{MirFunction, MirModule};
use std::collections::HashMap;

/// Compiles every function in `mir_mod` into `ObjectCode`, propagating `source_files` when present.
pub(crate) fn compile_module_objects_with_debug(
    mir_mod: &MirModule,
    target: TargetTriple,
    opt: OptLevel,
) -> Vec<ObjectCode> {
    let ctx = CAbiEmitContext {
        c_abi_sigs: &mir_mod.c_abi_sigs,
        extern_imports: &mir_mod.extern_imports,
    };
    let mut objects = Vec::with_capacity(mir_mod.functions.len());
    let Some(sf) = mir_mod.source_files.as_ref() else {
        for mf in &mir_mod.functions {
            objects.push(emit_function_object_with_c_abi(mf, target, opt, ctx));
        }
        return objects;
    };
    for mf in &mir_mod.functions {
        let obj = match target.isa() {
            IsaKind::X86_64 => crate::isa::x86_64::emit_object_with_debug(
                mf,
                target.abi(),
                opt == OptLevel::O2,
                ctx,
                Some(sf),
            ),
            IsaKind::AArch64 => crate::isa::aarch64::emit_object_with_debug(
                mf,
                target,
                opt == OptLevel::O2,
                ctx,
                Some(sf),
            ),
        };
        objects.push(obj);
    }
    objects
}

/// Infers the active `DebugInfoLevel` from a `MirModule` when not explicitly specified.
pub(crate) fn infer_module_debug_level(mir_mod: &MirModule) -> DebugInfoLevel {
    let has_meta = mir_mod.functions.iter().any(|f| f.debug_meta.is_some());
    if mir_mod.source_files.is_none() && !has_meta {
        return DebugInfoLevel::None;
    }
    let has_locals = mir_mod
        .functions
        .iter()
        .any(|f| f.debug_meta.as_ref().is_some_and(|m| !m.locals.is_empty()));
    if has_locals {
        DebugInfoLevel::Full
    } else {
        DebugInfoLevel::LineTablesOnly
    }
}

/// Merges `mir_mod` source metadata and ISA `ObjectCode` line/unwind tables into `image.debug_info`.
///
/// Leaves `image.debug_info` as `None` when `level == DebugInfoLevel::None` or no debug data exists.
pub fn attach_debug_info(
    image: &mut LinkedImage,
    mir_mod: &MirModule,
    objects: &[ObjectCode],
    level: DebugInfoLevel,
) {
    if !level.is_enabled() {
        image.debug_info = None;
        return;
    }

    let has_any_mir_meta = mir_mod.functions.iter().any(|f| f.debug_meta.is_some());
    let has_any_obj_dbg = objects
        .iter()
        .any(|o| !o.debug_lines.is_empty() || o.frame_unwind.is_some());
    if mir_mod.source_files.is_none() && !has_any_mir_meta && !has_any_obj_dbg {
        image.debug_info = None;
        return;
    }

    let source_files = mir_mod
        .source_files
        .clone()
        .unwrap_or_else(SourceFileTable::new);
    let fn_by_sym: HashMap<&str, &MirFunction> = mir_mod
        .functions
        .iter()
        .map(|mf| (mf.symbol_name.as_str(), mf))
        .collect();
    let obj_by_sym: HashMap<&str, &ObjectCode> = objects
        .iter()
        .map(|obj| (obj.symbol_name.as_str(), obj))
        .collect();

    let mut functions = Vec::with_capacity(image.sections.function_spans.len());
    for (sym_name, start_off, byte_len) in &image.sections.function_spans {
        let obj_opt = obj_by_sym.get(sym_name.as_str()).copied();
        let mf_opt = fn_by_sym.get(sym_name.as_str()).copied();
        let meta_opt = mf_opt.and_then(|mf| mf.debug_meta.as_deref());

        let has_obj_lines = obj_opt.is_some_and(|o| !o.debug_lines.is_empty());
        let has_obj_unwind = obj_opt.is_some_and(|o| o.frame_unwind.is_some());
        if meta_opt.is_none() && !has_obj_lines && !has_obj_unwind {
            continue;
        }

        let (file_id, decl_lc, locals) = match meta_opt {
            Some(meta) => {
                let lc = if meta.decl_span.end > meta.decl_span.start {
                    source_files.resolve_span(meta.decl_span)
                } else {
                    LineCol::new(1, 1)
                };
                let vars = if level.has_variables() {
                    meta.locals.clone()
                } else {
                    Vec::new()
                };
                (meta.file_id, lc, vars)
            }
            None => (0, LineCol::new(1, 1), Vec::new()),
        };

        let code_size = (*byte_len).min(u32::MAX as usize) as u32;
        let mut lines = obj_opt
            .map(|o| {
                o.debug_lines
                    .iter()
                    .copied()
                    .filter(|l| l.code_offset < code_size)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        lines.sort_by_key(|l| l.code_offset);

        let unwind = obj_opt.and_then(|o| o.frame_unwind.clone());
        functions.push(DebugFunctionInfo {
            symbol_name: sym_name.clone(),
            code_offset: (*start_off).min(u32::MAX as usize) as u32,
            code_size,
            file_id,
            decl_line: decl_lc.line,
            decl_col: decl_lc.col,
            lines,
            locals,
            unwind,
        });
    }

    if functions.is_empty() && source_files.is_empty() {
        image.debug_info = None;
        return;
    }

    let image_guid = DebugImageInfo::derive_guid(&image.code, &source_files);
    let mut info = DebugImageInfo {
        level,
        dwarf_version: 4,
        source_files,
        functions,
        image_guid,
        pdb_age: 1,
    };
    info.sort_functions_by_offset();
    image.debug_info = Some(info);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cold_meta::InlineHint;
    use crate::core::debug_info::{DebugLocalVar, DebugSpanRef, MirFnDebugMeta};
    use crate::core::{BinaryOp, SymbolId};
    use crate::link::{IcfReport, ImageLayoutStats};
    use crate::mir::{MirInst, MirOptStats};

    fn sample_debug_mir_module() -> MirModule {
        let src = "fn helper(n: i32) -> i32 {\n    n * 2\n}\nfn main() -> i32 {\n    let val: i32 = helper(21);\n    val\n}\n";
        let mut sf = SourceFileTable::new();
        let f0 = sf.register_file("src/app.rs", src);

        let mut h_meta = MirFnDebugMeta {
            file_id: f0,
            decl_span: DebugSpanRef::new(f0, 0, 39),
            locs: Vec::new(),
            locals: vec![DebugLocalVar {
                name: "n".into(),
                slot: 0,
                type_name: "i32".into(),
                is_param: true,
                span: DebugSpanRef::new(f0, 10, 11),
            }],
        };
        let h_body = src.find("n * 2").unwrap() as u32;
        h_meta.record_loc(0, DebugSpanRef::new(f0, h_body, h_body + 5));

        let mut m_meta = MirFnDebugMeta {
            file_id: f0,
            decl_span: DebugSpanRef::new(f0, 40, src.len() as u32),
            locs: Vec::new(),
            locals: vec![DebugLocalVar {
                name: "val".into(),
                slot: 0,
                type_name: "i32".into(),
                is_param: false,
                span: DebugSpanRef::new(f0, 63, 88),
            }],
        };
        let m_call = src.find("let val").unwrap() as u32;
        let m_ret = src.rfind("val").unwrap() as u32;
        m_meta.record_loc(0, DebugSpanRef::new(f0, m_call, m_call + 24));
        m_meta.record_loc(2, DebugSpanRef::new(f0, m_ret, m_ret + 3));

        let helper_fn = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "helper".into(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts: vec![
                MirInst::LoadParam { dst: 0, param_idx: 0 },
                MirInst::LoadImm { dst: 1, imm: 2 },
                MirInst::BinOp { op: BinaryOp::Mul, dst: 2, lhs: 0, rhs: 1 },
                MirInst::Ret { src: 2 },
            ],
            opt_stats: MirOptStats::default(),
            inline_hint: InlineHint::None,
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            debug_meta: Some(Box::new(h_meta)),
        };

        let main_fn = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".into(),
            agg_slots: 1,
            strings: Vec::new(),
            callees: vec!["helper".into()],
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts: vec![
                MirInst::LoadImm { dst: 0, imm: 21 },
                MirInst::Call { dst: 1, callee_idx: 0, arg_start: 0, arg_count: 0, ret_flags: 0 },
                MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 1 },
                MirInst::Ret { src: 1 },
            ],
            opt_stats: MirOptStats::default(),
            inline_hint: InlineHint::None,
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            debug_meta: Some(Box::new(m_meta)),
        };

        let mut sym_to_fn = HashMap::new();
        sym_to_fn.insert(SymbolId(0), 0);
        sym_to_fn.insert(SymbolId(1), 1);
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("helper".into(), 0);
        name_to_fn.insert("main".into(), 1);

        MirModule {
            functions: vec![helper_fn, main_fn],
            entry_index: 1,
            sym_to_fn,
            name_to_fn,
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(),
            source_files: Some(sf),
        }
    }

    #[test]
    fn compiles_objects_and_attaches_debug_info_for_both_isas() {
        let mir = sample_debug_mir_module();
        for target in [TargetTriple::X86_64Windows, TargetTriple::AArch64MacOS] {
            let objects = compile_module_objects_with_debug(&mir, target, OptLevel::O0);
            assert_eq!(objects.len(), 2);
            assert!(!objects[1].debug_lines.is_empty());
            assert!(objects[1].frame_unwind.is_some());

            let mut code = Vec::new();
            let mut spans = Vec::new();
            for obj in &objects {
                let start = code.len();
                code.extend_from_slice(&obj.code);
                spans.push((obj.symbol_name.clone(), start, obj.code.len()));
            }
            let mut image = LinkedImage {
                target,
                opt_level: OptLevel::O0,
                code,
                entry_offset: spans[1].1,
                has_console_io: false,
                has_sys_io: false,
                uses_cli_args: false,
                win64_iat_patches: Vec::new(),
                symbol_offsets: HashMap::new(),
                icf: IcfReport::default(),
                sections: ImageLayoutStats {
                    user_code_bytes: spans[0].2 + spans[1].2,
                    runtime_stub_bytes: 0,
                    rodata_bytes: 0,
                    function_spans: spans,
                },
                ext_dyn_imports: Vec::new(),
                rw_data: Vec::new(),
                bss_size: 0,
                rw_relocs: Vec::new(),
                exports: Vec::new(),
                std_rt_mask: 0,
                debug_info: None,
            };

            attach_debug_info(&mut image, &mir, &objects, DebugInfoLevel::None);
            assert!(image.debug_info.is_none());

            attach_debug_info(&mut image, &mir, &objects, DebugInfoLevel::Full);
            let dbg = image.debug_info.as_ref().expect("debug_info attached");
            assert_eq!(dbg.functions.len(), 2);
            assert!(
                dbg.functions[0].code_offset + dbg.functions[0].code_size
                    <= dbg.functions[1].code_offset
            );
            let main_dbg = dbg.functions.iter().find(|f| f.symbol_name == "main").unwrap();
            assert!(!main_dbg.lines.is_empty());
            assert!(main_dbg.locals.iter().any(|l| l.name == "val"));
        }
    }
}
