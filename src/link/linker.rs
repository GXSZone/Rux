//! Unified static relocation linker, exact Identical Code Folding (ICF), and read-only pool layout.
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, `crate::isa`, and
//! `crate::link` (including sibling `super::runtime`), never referencing `syntax`, `sema`,
//! `emit`, or `service`.

use crate::core::debug_info::DebugInfoLevel;
use crate::core::{IsaKind, OptLevel, SymbolInterner, TargetTriple};
use crate::isa::{emit_function_object_with_c_abi, CAbiEmitContext, ObjectCode, RelocTarget};
use crate::link::debug_merge::{
    attach_debug_info as merge_attach_debug_info, compile_module_objects_with_debug,
    infer_module_debug_level,
};
use crate::link::ext::reloc::{
    patch_byte_slice_handle, patch_call_reloc, patch_float_const_reloc, patch_pc_rel_addr,
};
use crate::link::ext::{
    has_ext_features, link_objects_with_ext, ExtExportSpec, ExtLinkOptions, PoolStrEntry,
};
use crate::link::icf::{fold_and_layout_objects, fold_and_layout_objects_with_vtables};
use crate::link::rt_std::{scan_std_rt_needs, synthesize_std_rt};
use crate::link::runtime::{RuntimeKind, RuntimeNeeds, SynthesizedRuntime};
use crate::link::vtable::{append_vtable_pool, link_vtables_from_mir, resolve_user_fn};
use crate::link::{HostRuntimeCallbacks, IcfReport, ImageLayoutStats, LinkVTable, LinkedImage};
use crate::mir::{MirInst, MirModule};
use std::collections::{BTreeSet, HashMap};

pub struct StaticLinker;

impl StaticLinker {
    /// Emits unlinked per-function `ObjectCode` units for every function in `mir_mod`.
    pub fn compile_module_objects(
        mir_mod: &MirModule,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Vec<ObjectCode> {
        let ctx = CAbiEmitContext {
            c_abi_sigs: &mir_mod.c_abi_sigs,
            extern_imports: &mir_mod.extern_imports,
        };
        let mut objects = Vec::with_capacity(mir_mod.functions.len());
        for mf in &mir_mod.functions {
            objects.push(emit_function_object_with_c_abi(mf, target, opt, ctx));
        }
        objects
    }

    fn build_mir_ext_opts(mir_mod: &MirModule, base: Option<&ExtLinkOptions>) -> ExtLinkOptions {
        let mut opts = base.cloned().unwrap_or_default();
        if !mir_mod.extern_imports.is_empty() {
            let extra = std::mem::take(&mut opts.extern_imports);
            opts.extern_imports = mir_mod.extern_imports.clone();
            for imp in extra {
                if !opts.extern_imports.iter().any(|e| e.link_name == imp.link_name) {
                    opts.extern_imports.push(imp);
                }
            }
        }
        for mf in &mir_mod.functions {
            if let Some(ref exp_name) = mf.export_symbol {
                opts.exports.push(ExtExportSpec {
                    export_name: exp_name.clone(),
                    internal_symbol: mf.symbol_name.clone(),
                    is_data: false,
                });
            }
        }
        opts
    }

    fn link_objects_dispatch(
        objects: &[ObjectCode],
        vtables: &[LinkVTable],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
        rt_kind: RuntimeKind,
        entry_uses_params: bool,
        ext_opts: &ExtLinkOptions,
    ) -> Result<LinkedImage, String> {
        if has_ext_features(objects, ext_opts) {
            link_objects_with_ext(
                objects,
                vtables,
                entry_index,
                target,
                opt,
                rt_kind,
                entry_uses_params,
                ext_opts,
                Self::scan_runtime_needs,
                Self::append_string_pool,
                Self::append_float_pool,
            )
        } else {
            Self::link_objects_impl(
                objects,
                vtables,
                entry_index,
                target,
                opt,
                rt_kind,
                entry_uses_params,
            )
        }
    }

    /// Links pre-compiled `ObjectCode` units into a standalone native `LinkedImage`.
    pub fn link_standalone_objects(
        objects: &[ObjectCode],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        let opts = ExtLinkOptions::default();
        Self::link_objects_dispatch(
            objects,
            &[],
            entry_index,
            target,
            opt,
            RuntimeKind::Standalone,
            true,
            &opts,
        )
    }

    /// Links pre-compiled `ObjectCode` units alongside `.rodata` PIC vtables into a `LinkedImage`.
    pub fn link_standalone_objects_with_vtables(
        objects: &[ObjectCode],
        vtables: &[LinkVTable],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        let opts = ExtLinkOptions::default();
        Self::link_objects_dispatch(
            objects,
            vtables,
            entry_index,
            target,
            opt,
            RuntimeKind::Standalone,
            true,
            &opts,
        )
    }

    /// Links pre-compiled `ObjectCode` units with external `.obj`/`.o`/`.lib`/`.a` inputs and imports.
    pub fn link_standalone_objects_with_ext(
        objects: &[ObjectCode],
        vtables: &[LinkVTable],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
        ext_opts: &ExtLinkOptions,
    ) -> Result<LinkedImage, String> {
        Self::link_objects_dispatch(
            objects,
            vtables,
            entry_index,
            target,
            opt,
            RuntimeKind::Standalone,
            true,
            ext_opts,
        )
    }

    /// Compiles and links a `MirModule` into a standalone OS-native `LinkedImage`.
    pub fn link_standalone(
        mir_mod: &MirModule,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        Self::link_standalone_with_ext(mir_mod, target, opt, &ExtLinkOptions::default())
    }

    /// Compiles and links a `MirModule` alongside external `.obj`/`.o`/`.lib`/`.a` inputs.
    pub fn link_standalone_with_ext(
        mir_mod: &MirModule,
        target: TargetTriple,
        opt: OptLevel,
        ext_opts: &ExtLinkOptions,
    ) -> Result<LinkedImage, String> {
        if mir_mod.functions.is_empty() {
            return Err("Cannot link empty MirModule: no functions defined".to_string());
        }
        if mir_mod.entry_index >= mir_mod.functions.len() {
            return Err(format!(
                "Invalid MirModule entry_index {} (total functions: {})",
                mir_mod.entry_index,
                mir_mod.functions.len()
            ));
        }
        let entry_uses_params = mir_mod.functions[mir_mod.entry_index]
            .insts
            .iter()
            .any(|inst| matches!(inst, MirInst::LoadParam { .. }));
        let objects = if mir_mod.source_files.is_some()
            && mir_mod.functions.iter().any(|f| f.debug_meta.is_some())
        {
            compile_module_objects_with_debug(mir_mod, target, opt)
        } else {
            Self::compile_module_objects(mir_mod, target, opt)
        };
        let mut image = Self::link_mir_objects_with_ext(
            mir_mod,
            &objects,
            target,
            opt,
            entry_uses_params,
            ext_opts,
        )?;
        let level = infer_module_debug_level(mir_mod);
        if level.is_enabled() {
            merge_attach_debug_info(&mut image, mir_mod, &objects, level);
        }
        Ok(image)
    }

    pub(crate) fn link_mir_objects_with_ext(
        mir_mod: &MirModule,
        objects: &[ObjectCode],
        target: TargetTriple,
        opt: OptLevel,
        entry_uses_params: bool,
        ext_opts: &ExtLinkOptions,
    ) -> Result<LinkedImage, String> {
        let vtables = link_vtables_from_mir(&mir_mod.vtables);
        let merged_opts = Self::build_mir_ext_opts(mir_mod, Some(ext_opts));
        Self::link_objects_dispatch(
            objects,
            &vtables,
            mir_mod.entry_index,
            target,
            opt,
            RuntimeKind::Standalone,
            entry_uses_params,
            &merged_opts,
        )
    }

    /// Compiles and links a `MirModule` with an explicit [`DebugInfoLevel`].
    pub fn link_with_debug_level(
        mir_mod: &MirModule,
        target: TargetTriple,
        opt: OptLevel,
        level: DebugInfoLevel,
    ) -> Result<LinkedImage, String> {
        link_with_debug_level(mir_mod, target, opt, level)
    }

    /// Merges MIR and ISA debug metadata onto a linked image in place.
    pub fn attach_debug_info(
        image: &mut LinkedImage,
        mir_mod: &MirModule,
        objects: &[ObjectCode],
        level: DebugInfoLevel,
    ) {
        merge_attach_debug_info(image, mir_mod, objects, level);
    }

    /// Backward-compatible standalone compile-and-link entry point.
    pub fn compile_and_link_standalone(
        mir_mod: &MirModule,
        _interner: &SymbolInterner,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        Self::link_standalone(mir_mod, target, opt)
    }

    /// Compiles and links a `MirModule` for in-memory host JIT execution with full runtime callbacks.
    pub fn link_host_jit(
        mir_mod: &MirModule,
        opt: OptLevel,
        callbacks: HostRuntimeCallbacks,
    ) -> Result<LinkedImage, String> {
        Self::link_host_jit_with_ext(mir_mod, opt, callbacks, &ExtLinkOptions::default())
    }

    /// Compiles and links a `MirModule` with external objects/archives for host JIT execution.
    pub fn link_host_jit_with_ext(
        mir_mod: &MirModule,
        opt: OptLevel,
        callbacks: HostRuntimeCallbacks,
        ext_opts: &ExtLinkOptions,
    ) -> Result<LinkedImage, String> {
        if mir_mod.functions.is_empty() {
            return Err("Cannot link empty MirModule: no functions defined".to_string());
        }
        if mir_mod.entry_index >= mir_mod.functions.len() {
            return Err(format!(
                "Invalid MirModule entry_index {} (total functions: {})",
                mir_mod.entry_index,
                mir_mod.functions.len()
            ));
        }
        let target = TargetTriple::host();
        let objects = if mir_mod.source_files.is_some()
            && mir_mod.functions.iter().any(|f| f.debug_meta.is_some())
        {
            compile_module_objects_with_debug(mir_mod, target, opt)
        } else {
            Self::compile_module_objects(mir_mod, target, opt)
        };
        let vtables = link_vtables_from_mir(&mir_mod.vtables);
        let merged_opts = Self::build_mir_ext_opts(mir_mod, Some(ext_opts));
        let mut image = Self::link_objects_dispatch(
            &objects,
            &vtables,
            mir_mod.entry_index,
            target,
            opt,
            RuntimeKind::HostJit(callbacks),
            true,
            &merged_opts,
        )?;
        let level = infer_module_debug_level(mir_mod);
        if level.is_enabled() {
            merge_attach_debug_info(&mut image, mir_mod, &objects, level);
        }
        Ok(image)
    }

    /// Legacy host-JIT entry point populating console callbacks (OS callbacks default to zero and error if invoked).
    pub fn compile_and_link_host_jit(
        mir_mod: &MirModule,
        _interner: &SymbolInterner,
        opt: OptLevel,
        host_print_i32_fn: u64,
        host_print_str_fn: u64,
    ) -> Result<LinkedImage, String> {
        let callbacks = HostRuntimeCallbacks {
            print_i32_fn: host_print_i32_fn as usize,
            print_str_fn: host_print_str_fn as usize,
            ..HostRuntimeCallbacks::default()
        };
        Self::link_host_jit(mir_mod, opt, callbacks)
    }

    /// Performs exact Identical Code Folding (FNV-1a 64-bit bucketing + exact code/reloc/string comparison)
    /// across both relocation-free functions and canonicalized functions with relocations/strings.
    pub fn fold_identical_objects(
        objects: &[ObjectCode],
        align: usize,
    ) -> (Vec<u8>, HashMap<String, usize>, IcfReport) {
        let layout = fold_and_layout_objects(objects, align, true, None);
        (layout.code, layout.symbol_offsets, layout.report)
    }

    pub(super) fn link_objects_impl(
        objects: &[ObjectCode],
        vtables: &[LinkVTable],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
        rt_kind: RuntimeKind,
        entry_uses_params: bool,
    ) -> Result<LinkedImage, String> {
        if objects.is_empty() {
            return Err("Cannot link empty ObjectCode slice".to_string());
        }
        if entry_index >= objects.len() {
            return Err(format!(
                "Invalid entry_index {} (total objects: {})",
                entry_index,
                objects.len()
            ));
        }

        let fn_align = match target.isa() {
            IsaKind::X86_64 => 1,
            IsaKind::AArch64 => 4,
        };

        let gc_entry = (opt == OptLevel::O2).then_some(entry_index);
        let layout = fold_and_layout_objects_with_vtables(objects, vtables, fn_align, opt == OptLevel::O2, gc_entry);
        let mut code = layout.code;
        let emitted_offsets = layout.emitted_offsets;
        let mut symbol_offsets = layout.symbol_offsets;
        let icf = layout.report;
        let function_spans = layout.function_spans;
        let user_code_bytes = code.len();

        let entry_offset = *symbol_offsets
            .get(&objects[entry_index].symbol_name)
            .ok_or_else(|| "Entry function offset missing in symbol table".to_string())?;

        // Scan active (non-folded) objects to determine exact runtime subroutine requirements.
        let needs = Self::scan_runtime_needs(objects, &emitted_offsets);
        let std_needs = scan_std_rt_needs(objects, &emitted_offsets);
        let mut win64_iat_patches = Vec::new();
        let rt_start = code.len();
        let rt = SynthesizedRuntime::synthesize(
            &mut code,
            target,
            rt_kind,
            needs,
            &mut win64_iat_patches,
            &mut symbol_offsets,
        )?;
        let std_dyn_imports =
            synthesize_std_rt(&mut code, target, rt_kind, std_needs, &mut symbol_offsets)?;
        let runtime_stub_bytes = code.len().saturating_sub(rt_start);

        // Append suffix-merged, deduplicated NUL-terminated string pool, 8B-aligned float pool, and PIC vtables.
        let rodata_start = code.len();
        let fn_strings = Self::append_string_pool(&mut code, objects, &emitted_offsets)?;
        let float_pool = Self::append_float_pool(&mut code, objects, &emitted_offsets);
        let vtable_offsets = append_vtable_pool(
            &mut code,
            vtables,
            objects,
            &emitted_offsets,
            opt == OptLevel::O2,
            gc_entry.is_some(),
            &mut symbol_offsets,
        )?;
        let rodata_bytes = code.len().saturating_sub(rodata_start);

        // Apply inter-procedural, runtime, byte-slice handle, and image-base relocations.
        let isa = target.isa();
        for (fn_idx, maybe_base) in emitted_offsets.iter().copied().enumerate() {
            let Some(fn_base) = maybe_base else {
                continue;
            };
            let obj = &objects[fn_idx];
            for reloc in &obj.relocs {
                match &reloc.target {
                    RelocTarget::UserFn(callee_name) => {
                        let target_off =
                            resolve_user_fn(callee_name, objects, &symbol_offsets)
                                .ok_or_else(|| {
                                    format!(
                                        "Undefined function symbol `{}` referenced in `{}`",
                                        callee_name, obj.symbol_name
                                    )
                                })?;
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            target_off,
                        )?;
                    }

                    RelocTarget::UserFnAddr { fn_name } => {
                        let target_off =
                            resolve_user_fn(fn_name, objects, &symbol_offsets)
                                .ok_or_else(|| {
                                    format!(
                                        "Undefined function address symbol `{}` referenced in `{}`",
                                        fn_name, obj.symbol_name
                                    )
                                })?;
                        let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, target_off)?;
                    }

                    RelocTarget::RuntimePrintInt => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_i32()?,
                        )?;
                    }

                    RelocTarget::RuntimePrintIntLn => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_i32_ln()?,
                        )?;
                    }

                    RelocTarget::RuntimePrintStr { str_idx, newline } => {
                        let entry = Self::lookup_str(&fn_strings, fn_idx, *str_idx, &obj.symbol_name)?;
                        let str_off = if *newline {
                            entry.nl_off.ok_or_else(|| {
                                format!(
                                    "Missing newline string variant for index {} in `{}`",
                                    str_idx, obj.symbol_name
                                )
                            })?
                        } else {
                            entry.raw_off
                        };
                        let load_rel = reloc.addr_load_offset.ok_or_else(|| {
                            format!(
                                "Missing addr_load_offset for RuntimePrintStr in `{}`",
                                obj.symbol_name
                            )
                        })?;
                        patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, str_off)?;
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_str()?,
                        )?;
                    }

                    RelocTarget::ByteSliceHandle { str_idx } => {
                        let entry = Self::lookup_str(&fn_strings, fn_idx, *str_idx, &obj.symbol_name)?;
                        let rel_off = entry.raw_off.saturating_sub(rodata_start);
                        patch_byte_slice_handle(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rel_off,
                            entry.raw_len,
                        )?;
                    }

                    RelocTarget::RodataAddr { str_idx } => {
                        let entry = Self::lookup_str(&fn_strings, fn_idx, *str_idx, &obj.symbol_name)?;
                        let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, entry.raw_off)?;
                    }
                    RelocTarget::VTableAddr { vtable_idx } => {
                        let target_off = vtable_offsets
                            .get(*vtable_idx as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| {
                                format!(
                                    "Undefined vtable index {} in `{}`",
                                    vtable_idx, obj.symbol_name
                                )
                            })?;
                        let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, target_off)?;
                    }

                    RelocTarget::ImageBaseAddr => {
                        let rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        patch_pc_rel_addr(&mut code, isa, fn_base + rel, rodata_start)?;
                    }

                    RelocTarget::RuntimeFsWrite {
                        path_str,
                        content_str,
                    } => {
                        let path_entry =
                            Self::lookup_str(&fn_strings, fn_idx, *path_str, &obj.symbol_name)?;
                        let content_entry =
                            Self::lookup_str(&fn_strings, fn_idx, *content_str, &obj.symbol_name)?;
                        let path_rel = reloc.addr_load_offset.ok_or_else(|| {
                            format!(
                                "Missing addr_load_offset for RuntimeFsWrite in `{}`",
                                obj.symbol_name
                            )
                        })?;
                        let content_rel = reloc.aux_addr_load_offset.ok_or_else(|| {
                            format!(
                                "Missing aux_addr_load_offset for RuntimeFsWrite in `{}`",
                                obj.symbol_name
                            )
                        })?;
                        patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + path_rel,
                            path_entry.raw_off,
                        )?;
                        patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + content_rel,
                            content_entry.raw_off,
                        )?;
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.fs_write()?,
                        )?;
                    }

                    RelocTarget::RuntimeFsSize { path_str } => {
                        let path_entry =
                            Self::lookup_str(&fn_strings, fn_idx, *path_str, &obj.symbol_name)?;
                        let path_rel = reloc.addr_load_offset.ok_or_else(|| {
                            format!(
                                "Missing addr_load_offset for RuntimeFsSize in `{}`",
                                obj.symbol_name
                            )
                        })?;
                        patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + path_rel,
                            path_entry.raw_off,
                        )?;
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.fs_size()?,
                        )?;
                    }

                    RelocTarget::RuntimeFsReadByte { path_str } => {
                        let path_entry =
                            Self::lookup_str(&fn_strings, fn_idx, *path_str, &obj.symbol_name)?;
                        let path_rel = reloc.addr_load_offset.ok_or_else(|| {
                            format!(
                                "Missing addr_load_offset for RuntimeFsReadByte in `{}`",
                                obj.symbol_name
                            )
                        })?;
                        patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + path_rel,
                            path_entry.raw_off,
                        )?;
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.fs_read_byte()?,
                        )?;
                    }

                    RelocTarget::RuntimeOsAllocPage => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.os_alloc_page()?,
                        )?;
                    }

                    RelocTarget::RuntimeVecGrow => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.vec_grow()?,
                        )?;
                    }

                    RelocTarget::RuntimeVecFree => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.vec_free()?,
                        )?;
                    }

                    RelocTarget::RuntimePrintDynStr => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_str()?,
                        )?;
                    }

                    RelocTarget::RuntimeFsReadAll => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.fs_read_all()?,
                        )?;
                    }

                    RelocTarget::RuntimeCliArgs => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.cli_args()?,
                        )?;
                    }

                    RelocTarget::RuntimeAssertFail => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.assert_fail()?,
                        )?;
                    }

                    RelocTarget::FloatConst { bits, is_f64 } => {
                        let key = (Self::norm_float_bits(*bits, *is_f64), *is_f64);
                        let const_off = *float_pool.get(&key).ok_or_else(|| {
                            format!(
                                "Missing float constant pool slot for (0x{:016X}, is_f64={}) in `{}`",
                                key.0, key.1, obj.symbol_name
                            )
                        })?;
                        patch_float_const_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            reloc.addr_load_offset.map(|o| fn_base + o),
                            const_off,
                        )?;
                    }

                    RelocTarget::RuntimePrintFloat { is_f64, newline } => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_float(*is_f64, *newline)?,
                        )?;
                    }

                    RelocTarget::RuntimePrintInt64 { signed, newline } => {
                        patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_int64(*signed, *newline)?,
                        )?;
                    }

                    RelocTarget::DynImport { .. } => {}
                }
            }
        }

        Ok(LinkedImage {
            target,
            opt_level: opt,
            code,
            entry_offset,
            has_console_io: needs.has_console_io(),
            has_sys_io: needs.has_sys_io(),
            uses_cli_args: entry_uses_params,
            win64_iat_patches,
            symbol_offsets,
            icf,
            sections: ImageLayoutStats {
                user_code_bytes,
                runtime_stub_bytes,
                rodata_bytes,
                function_spans,
            },
            ext_dyn_imports: std_dyn_imports,
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
            std_rt_mask: std_needs.std_rt_mask(), debug_info: None,
        })
    }

    fn scan_runtime_needs(objects: &[ObjectCode], emitted_offsets: &[Option<usize>]) -> RuntimeNeeds {
        let mut console_io = false;
        let mut print_f32 = false;
        let mut print_f32_ln = false;
        let mut print_f64 = false;
        let mut print_f64_ln = false;
        let mut print_i64 = false;
        let mut print_i64_ln = false;
        let mut print_u64 = false;
        let mut print_u64_ln = false;
        let mut fs_write = false;
        let mut fs_size = false;
        let mut fs_read_byte = false;
        let mut os_alloc_page = false;
        let mut vec_grow = false;
        let mut vec_free = false;
        let mut fs_read_all = false;
        let mut cli_args = false;
        let mut assert_fail = false;

        for (idx, obj) in objects.iter().enumerate() {
            if emitted_offsets[idx].is_none() {
                continue;
            }
            for reloc in &obj.relocs {
                match &reloc.target {
                    RelocTarget::RuntimePrintInt
                    | RelocTarget::RuntimePrintIntLn
                    | RelocTarget::RuntimePrintStr { .. }
                    | RelocTarget::RuntimePrintDynStr => console_io = true,
                    RelocTarget::RuntimePrintFloat { is_f64, newline } => match (is_f64, newline) {
                        (false, false) => print_f32 = true,
                        (false, true) => print_f32_ln = true,
                        (true, false) => print_f64 = true,
                        (true, true) => print_f64_ln = true,
                    },
                    RelocTarget::RuntimeFsWrite { .. } => fs_write = true,
                    RelocTarget::RuntimeFsSize { .. } => fs_size = true,
                    RelocTarget::RuntimeFsReadByte { .. } => fs_read_byte = true,
                    RelocTarget::RuntimeOsAllocPage => os_alloc_page = true,
                    RelocTarget::RuntimeVecGrow => vec_grow = true,
                    RelocTarget::RuntimeVecFree => vec_free = true,
                    RelocTarget::RuntimeFsReadAll => fs_read_all = true,
                    RelocTarget::RuntimeCliArgs => cli_args = true,
                    RelocTarget::RuntimeAssertFail => assert_fail = true,
                    RelocTarget::RuntimePrintInt64 { signed, newline } => {
                        match (signed, newline) {
                            (true, false) => print_i64 = true,
                            (true, true) => print_i64_ln = true,
                            (false, false) => print_u64 = true,
                            (false, true) => print_u64_ln = true,
                        }
                    }
                    RelocTarget::UserFn(_)
                    | RelocTarget::UserFnAddr { .. }
                    | RelocTarget::ByteSliceHandle { .. }
                    | RelocTarget::RodataAddr { .. }
                    | RelocTarget::VTableAddr { .. }
                    | RelocTarget::ImageBaseAddr
                    | RelocTarget::FloatConst { .. }
                    | RelocTarget::DynImport { .. } => {}
                }
            }
        }

        RuntimeNeeds::new(
            console_io,
            fs_write,
            fs_size,
            fs_read_byte,
            os_alloc_page,
            vec_grow,
            vec_free,
            fs_read_all,
            cli_args,
            assert_fail,
        )
        .with_float_prints(print_f32, print_f32_ln, print_f64, print_f64_ln)
        .with_int64_prints(print_i64, print_i64_ln, print_u64, print_u64_ln)
    }

    #[inline]
    fn norm_float_bits(bits: u64, is_f64: bool) -> u64 {
        if is_f64 {
            bits
        } else {
            bits & 0xFFFF_FFFF
        }
    }

    /// Appends an 8-byte-aligned, bit-exact deduplicated float constant pool to `.rodata`.
    /// Appends zero bytes when no active function references `RelocTarget::FloatConst`.
    fn append_float_pool(
        code: &mut Vec<u8>,
        objects: &[ObjectCode],
        emitted_offsets: &[Option<usize>],
    ) -> HashMap<(u64, bool), usize> {
        let mut pool = HashMap::new();
        for (idx, obj) in objects.iter().enumerate() {
            if emitted_offsets[idx].is_none() {
                continue;
            }
            for reloc in &obj.relocs {
                if let RelocTarget::FloatConst { bits, is_f64 } = reloc.target {
                    let key = (Self::norm_float_bits(bits, is_f64), is_f64);
                    if pool.contains_key(&key) {
                        continue;
                    }
                    if pool.is_empty() {
                        crate::link::runtime::align_buf(code, 8);
                    }
                    let off = code.len();
                    debug_assert_eq!(off % 8, 0);
                    if is_f64 {
                        code.extend_from_slice(&key.0.to_le_bytes());
                    } else {
                        code.extend_from_slice(&(key.0 as u32).to_le_bytes());
                        code.extend_from_slice(&[0u8; 4]);
                    }
                    pool.insert(key, off);
                }
            }
        }
        pool
    }

    pub(super) fn append_string_pool(
        code: &mut Vec<u8>,
        objects: &[ObjectCode],
        emitted_offsets: &[Option<usize>],
    ) -> Result<Vec<Vec<PoolStrEntry>>, String> {
        let mut per_fn_needs: Vec<Vec<(bool, bool)>> = Vec::with_capacity(objects.len());
        let mut unique_set: BTreeSet<Vec<u8>> = BTreeSet::new();

        for (idx, obj) in objects.iter().enumerate() {
            if emitted_offsets[idx].is_none() || obj.strings.is_empty() {
                per_fn_needs.push(Vec::new());
                continue;
            }
            let mut fn_needs = Vec::with_capacity(obj.strings.len());
            for (sidx, s) in obj.strings.iter().enumerate() {
                let needs_nl = obj.relocs.iter().any(|r| {
                    matches!(
                        r.target,
                        RelocTarget::RuntimePrintStr {
                            str_idx,
                            newline: true
                        } if str_idx as usize == sidx
                    )
                });
                let needs_raw = !needs_nl
                    || obj.relocs.iter().any(|r| match r.target {
                        RelocTarget::RuntimePrintStr {
                            str_idx,
                            newline: false,
                        }
                        | RelocTarget::ByteSliceHandle { str_idx }
                        | RelocTarget::RodataAddr { str_idx }
                        | RelocTarget::RuntimeFsSize { path_str: str_idx }
                        | RelocTarget::RuntimeFsReadByte { path_str: str_idx } => {
                            str_idx as usize == sidx
                        }
                        RelocTarget::RuntimeFsWrite {
                            path_str,
                            content_str,
                        } => path_str as usize == sidx || content_str as usize == sidx,
                        _ => false,
                    });

                let raw_bytes = s.as_bytes();
                if needs_raw {
                    unique_set.insert(raw_bytes.to_vec());
                }
                if needs_nl {
                    let mut nl_bytes = Vec::with_capacity(raw_bytes.len() + 1);
                    nl_bytes.extend_from_slice(raw_bytes);
                    nl_bytes.push(b'\n');
                    unique_set.insert(nl_bytes);
                }
                fn_needs.push((needs_raw, needs_nl));
            }
            per_fn_needs.push(fn_needs);
        }

        // Sort descending by byte length (ascending lexicographical tie-break) for deterministic suffix merging.
        let mut sorted_strings: Vec<Vec<u8>> = unique_set.into_iter().collect();
        sorted_strings.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut placed: Vec<(Vec<u8>, usize)> = Vec::new();
        let mut offsets: HashMap<Vec<u8>, usize> = HashMap::with_capacity(sorted_strings.len());
        for cur in sorted_strings {
            if let Some((long_bytes, long_off)) = placed
                .iter()
                .find(|(long_bytes, _)| long_bytes.ends_with(&cur))
            {
                let shared_off = long_off + (long_bytes.len() - cur.len());
                offsets.insert(cur, shared_off);
            } else {
                let off = code.len();
                code.extend_from_slice(&cur);
                code.push(0);
                placed.push((cur.clone(), off));
                offsets.insert(cur, off);
            }
        }

        let mut fn_entries = Vec::with_capacity(objects.len());
        for (idx, obj) in objects.iter().enumerate() {
            if emitted_offsets[idx].is_none() || obj.strings.is_empty() {
                fn_entries.push(Vec::new());
                continue;
            }
            let mut entries = Vec::with_capacity(obj.strings.len());
            for (sidx, s) in obj.strings.iter().enumerate() {
                let (needs_raw, needs_nl) = per_fn_needs[idx][sidx];
                let raw_bytes = s.as_bytes();
                let raw_off = if needs_raw {
                    *offsets.get(raw_bytes).ok_or_else(|| {
                        format!(
                            "Missing rodata pool offset for string index {} in `{}`",
                            sidx, obj.symbol_name
                        )
                    })?
                } else {
                    0
                };
                let nl_off = if needs_nl {
                    let mut nl_bytes = Vec::with_capacity(raw_bytes.len() + 1);
                    nl_bytes.extend_from_slice(raw_bytes);
                    nl_bytes.push(b'\n');
                    Some(*offsets.get(&nl_bytes).ok_or_else(|| {
                        format!(
                            "Missing newline rodata pool offset for string index {} in `{}`",
                            sidx, obj.symbol_name
                        )
                    })?)
                } else {
                    None
                };
                entries.push(PoolStrEntry {
                    raw_off,
                    raw_len: raw_bytes.len(),
                    nl_off,
                });
            }
            fn_entries.push(entries);
        }

        Ok(fn_entries)
    }

    #[inline]
    fn lookup_str(
        fn_strings: &[Vec<PoolStrEntry>],
        fn_idx: usize,
        str_idx: u16,
        sym_name: &str,
    ) -> Result<PoolStrEntry, String> {
        fn_strings[fn_idx]
            .get(str_idx as usize)
            .copied()
            .ok_or_else(|| {
                format!(
                    "String pool index {} out of bounds in `{}`",
                    str_idx, sym_name
                )
            })
    }
}

/// Compiles and links `mir_mod` with an explicit [`DebugInfoLevel`].
///
/// When `level == DebugInfoLevel::None`, skips debug compilation and leaves `debug_info == None`.
pub fn link_with_debug_level(
    mir_mod: &MirModule,
    target: TargetTriple,
    opt: OptLevel,
    level: DebugInfoLevel,
) -> Result<LinkedImage, String> {
    if mir_mod.functions.is_empty() {
        return Err("Cannot link empty MirModule: no functions defined".to_string());
    }
    if mir_mod.entry_index >= mir_mod.functions.len() {
        return Err(format!(
            "Invalid MirModule entry_index {} (total functions: {})",
            mir_mod.entry_index,
            mir_mod.functions.len()
        ));
    }

    let entry_uses_params = mir_mod.functions[mir_mod.entry_index]
        .insts
        .iter()
        .any(|inst| matches!(inst, MirInst::LoadParam { .. }));
    let objects = if level.is_enabled() {
        compile_module_objects_with_debug(mir_mod, target, opt)
    } else {
        StaticLinker::compile_module_objects(mir_mod, target, opt)
    };
    let mut image = StaticLinker::link_mir_objects_with_ext(
        mir_mod,
        &objects,
        target,
        opt,
        entry_uses_params,
        &ExtLinkOptions::default(),
    )?;
    if level.is_enabled() {
        merge_attach_debug_info(&mut image, mir_mod, &objects, level);
    }
    Ok(image)
}

#[cfg(test)]
mod debug_link_tests {
    use super::*;
    use crate::core::cold_meta::InlineHint;
    use crate::core::debug_info::{DebugImageInfo, DebugSpanRef, LineCol, MirFnDebugMeta, SourceFileTable};
    use crate::core::SymbolId;
    use crate::mir::{MirFunction, MirOptStats};

    #[test]
    fn link_with_debug_level_none_vs_full_across_targets() {
        let src = "fn main() -> i32 {\n    let x: i32 = 42;\n    x\n}\n";
        let mut sf = SourceFileTable::new();
        let f0 = sf.register_file("src/main.rs", src);
        let let_x = src.find("let x").unwrap() as u32;
        let mut meta = MirFnDebugMeta {
            file_id: f0,
            decl_span: DebugSpanRef::new(f0, 0, src.len() as u32),
            locs: Vec::new(),
            locals: Vec::new(),
        };
        meta.record_loc(0, DebugSpanRef::new(f0, let_x, let_x + 16));

        let main_fn = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".into(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts: vec![MirInst::LoadImm { dst: 0, imm: 42 }, MirInst::Ret { src: 0 }],
            opt_stats: MirOptStats::default(),
            inline_hint: InlineHint::None,
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            debug_meta: Some(Box::new(meta)),
        };
        let mut sym_to_fn = HashMap::new();
        sym_to_fn.insert(SymbolId(0), 0);
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".into(), 0);
        let mir_dbg = MirModule {
            functions: vec![main_fn],
            entry_index: 0,
            sym_to_fn,
            name_to_fn,
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(),
            source_files: Some(sf),
        };

        let img_none = link_with_debug_level(&mir_dbg, TargetTriple::X86_64Windows, OptLevel::O2, DebugInfoLevel::None)
            .expect("none link");
        assert!(img_none.debug_info.is_none());

        for target in [
            TargetTriple::X86_64Windows,
            TargetTriple::X86_64Linux,
            TargetTriple::AArch64Linux,
            TargetTriple::AArch64MacOS,
        ] {
            let img = link_with_debug_level(&mir_dbg, target, OptLevel::O0, DebugInfoLevel::Full)
                .expect("full link");
            let dbg = img.debug_info.as_ref().expect("debug_info");
            assert_eq!(dbg.image_guid, DebugImageInfo::derive_guid(&img.code, &dbg.source_files));
            let main_dbg = &dbg.functions[0];
            assert_eq!(main_dbg.code_offset as usize, img.entry_offset);
            let first = main_dbg.lines[0];
            assert_eq!(
                dbg.resolve_code_location(main_dbg.code_offset + first.code_offset),
                Some((0, LineCol::new(2, 5)))
            );
        }
    }
}
