//! Unified static relocation linker, exact Identical Code Folding (ICF), and read-only pool layout.
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, `crate::isa`, and
//! `crate::link` (including sibling `super::runtime`), never referencing `syntax`, `sema`,
//! `emit`, or `service`.

use crate::core::{IsaKind, OptLevel, SymbolInterner, TargetTriple};
use crate::isa::{emit_function_object, ObjectCode, RelocTarget};
use crate::link::icf::{fold_and_layout_objects, fold_and_layout_objects_with_vtables};
use crate::link::runtime::{RuntimeKind, RuntimeNeeds, SynthesizedRuntime};
use crate::link::vtable::{append_vtable_pool, link_vtables_from_mir, resolve_user_fn};
use crate::link::{HostRuntimeCallbacks, IcfReport, ImageLayoutStats, LinkVTable, LinkedImage};
use crate::mir::{MirInst, MirModule};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Copy)]
pub(super) struct PoolStrEntry {
    pub(super) raw_off: usize,
    pub(super) raw_len: usize,
    pub(super) nl_off: Option<usize>,
}

pub struct StaticLinker;

impl StaticLinker {
    /// Emits unlinked per-function `ObjectCode` units for every function in `mir_mod`.
    pub fn compile_module_objects(
        mir_mod: &MirModule,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Vec<ObjectCode> {
        let mut objects = Vec::with_capacity(mir_mod.functions.len());
        for mf in &mir_mod.functions {
            objects.push(emit_function_object(mf, target, opt));
        }
        objects
    }

    /// Links pre-compiled `ObjectCode` units into a standalone native `LinkedImage`.
    pub fn link_standalone_objects(
        objects: &[ObjectCode],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        // Without MIR metadata, conservatively preserve CLI parsing for standalone object links.
        Self::link_objects_impl(objects, &[], entry_index, target, opt, RuntimeKind::Standalone, true)
    }

    /// Links pre-compiled `ObjectCode` units alongside `.rodata` PIC vtables into a `LinkedImage`.
    pub fn link_standalone_objects_with_vtables(
        objects: &[ObjectCode],
        vtables: &[LinkVTable],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        Self::link_objects_impl(objects, vtables, entry_index, target, opt, RuntimeKind::Standalone, true)
    }

    /// Compiles and links a `MirModule` into a standalone OS-native `LinkedImage`.
    pub fn link_standalone(
        mir_mod: &MirModule,
        target: TargetTriple,
        opt: OptLevel,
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
        let objects = Self::compile_module_objects(mir_mod, target, opt);
        let vtables = link_vtables_from_mir(&mir_mod.vtables);
        Self::link_objects_impl(
            &objects,
            &vtables,
            mir_mod.entry_index,
            target,
            opt,
            RuntimeKind::Standalone,
            entry_uses_params,
        )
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
        let objects = Self::compile_module_objects(mir_mod, target, opt);
        let vtables = link_vtables_from_mir(&mir_mod.vtables);
        Self::link_objects_impl(
            &objects,
            &vtables,
            mir_mod.entry_index,
            target,
            opt,
            RuntimeKind::HostJit(callbacks),
            true,
        )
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
                        Self::patch_call_reloc(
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
                        Self::patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, target_off)?;
                    }

                    RelocTarget::RuntimePrintInt => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_i32()?,
                        )?;
                    }

                    RelocTarget::RuntimePrintIntLn => {
                        Self::patch_call_reloc(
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
                        Self::patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, str_off)?;
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_str()?,
                        )?;
                    }

                    RelocTarget::ByteSliceHandle { str_idx } => {
                        let entry = Self::lookup_str(&fn_strings, fn_idx, *str_idx, &obj.symbol_name)?;
                        Self::patch_byte_slice_handle(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            entry.raw_off,
                            entry.raw_len,
                        )?;
                    }

                    RelocTarget::RodataAddr { str_idx } => {
                        let entry = Self::lookup_str(&fn_strings, fn_idx, *str_idx, &obj.symbol_name)?;
                        let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        Self::patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, entry.raw_off)?;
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
                        Self::patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, target_off)?;
                    }

                    RelocTarget::ImageBaseAddr => {
                        let rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        Self::patch_pc_rel_addr(&mut code, isa, fn_base + rel, 0)?;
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
                        Self::patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + path_rel,
                            path_entry.raw_off,
                        )?;
                        Self::patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + content_rel,
                            content_entry.raw_off,
                        )?;
                        Self::patch_call_reloc(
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
                        Self::patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + path_rel,
                            path_entry.raw_off,
                        )?;
                        Self::patch_call_reloc(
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
                        Self::patch_pc_rel_addr(
                            &mut code,
                            isa,
                            fn_base + path_rel,
                            path_entry.raw_off,
                        )?;
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.fs_read_byte()?,
                        )?;
                    }

                    RelocTarget::RuntimeOsAllocPage => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.os_alloc_page()?,
                        )?;
                    }

                    RelocTarget::RuntimeVecGrow => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.vec_grow()?,
                        )?;
                    }

                    RelocTarget::RuntimeVecFree => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.vec_free()?,
                        )?;
                    }

                    RelocTarget::RuntimePrintDynStr => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_str()?,
                        )?;
                    }

                    RelocTarget::RuntimeFsReadAll => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.fs_read_all()?,
                        )?;
                    }

                    RelocTarget::RuntimeCliArgs => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.cli_args()?,
                        )?;
                    }

                    RelocTarget::RuntimeAssertFail => {
                        Self::patch_call_reloc(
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
                        Self::patch_float_const_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            reloc.addr_load_offset.map(|o| fn_base + o),
                            const_off,
                        )?;
                    }

                    RelocTarget::RuntimePrintFloat { is_f64, newline } => {
                        Self::patch_call_reloc(
                            &mut code,
                            isa,
                            fn_base + reloc.call_offset,
                            rt.print_float(*is_f64, *newline)?,
                        )?;
                    }

                    RelocTarget::RuntimePrintInt64 { signed, newline } => {
                        Self::patch_call_reloc(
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
            ext_dyn_imports: Vec::new(),
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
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
                match reloc.target {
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

    fn patch_byte_slice_handle(
        code: &mut [u8],
        isa: IsaKind,
        patch_pos: usize,
        str_off: usize,
        str_len: usize,
    ) -> Result<(), String> {
        if str_off > 0xFFFF {
            return Err(format!(
                "Read-only string pool offset {} exceeds 16-bit slice handle limit (65535)",
                str_off
            ));
        }
        if str_len > 0xFFFF {
            return Err(format!(
                "Read-only string length {} exceeds 16-bit slice handle limit (65535)",
                str_len
            ));
        }

        match isa {
            IsaKind::X86_64 => {
                if patch_pos + 4 > code.len() {
                    return Err(format!(
                        "x86_64 ByteSliceHandle relocation at {} exceeds code size {}",
                        patch_pos,
                        code.len()
                    ));
                }
                let packed: u32 = (((str_off & 0xFFFF) << 16) | (str_len & 0xFFFF)) as u32;
                code[patch_pos..patch_pos + 4].copy_from_slice(&packed.to_le_bytes());
                Ok(())
            }
            IsaKind::AArch64 => {
                if patch_pos + 8 > code.len() {
                    return Err(format!(
                        "AArch64 ByteSliceHandle movz/movk pair at {} exceeds code size {}",
                        patch_pos,
                        code.len()
                    ));
                }
                let orig = u32::from_le_bytes([
                    code[patch_pos],
                    code[patch_pos + 1],
                    code[patch_pos + 2],
                    code[patch_pos + 3],
                ]);
                let rd = orig & 0x1F;
                let movz = 0x5280_0000 | (((str_len as u32) & 0xFFFF) << 5) | rd;
                let movk = 0x72A0_0000 | (((str_off as u32) & 0xFFFF) << 5) | rd;
                code[patch_pos..patch_pos + 4].copy_from_slice(&movz.to_le_bytes());
                code[patch_pos + 4..patch_pos + 8].copy_from_slice(&movk.to_le_bytes());
                Ok(())
            }
        }
    }

    fn patch_call_reloc(
        code: &mut [u8],
        isa: IsaKind,
        call_pos: usize,
        target_off: usize,
    ) -> Result<(), String> {
        match isa {
            IsaKind::X86_64 => {
                if call_pos + 5 > code.len() {
                    return Err(format!(
                        "x86_64 CALL relocation at {} exceeds code size {}",
                        call_pos,
                        code.len()
                    ));
                }
                let rel64 = (target_off as i64) - ((call_pos + 5) as i64);
                let rel32 = i32::try_from(rel64)
                    .map_err(|_| format!("x86_64 CALL rel32 displacement overflow: {}", rel64))?;
                code[call_pos] = 0xE8;
                code[call_pos + 1..call_pos + 5].copy_from_slice(&rel32.to_le_bytes());
                Ok(())
            }
            IsaKind::AArch64 => {
                if call_pos + 4 > code.len() {
                    return Err(format!(
                        "AArch64 BL relocation at {} exceeds code size {}",
                        call_pos,
                        code.len()
                    ));
                }
                let delta = (target_off as i64) - (call_pos as i64);
                if delta % 4 != 0 {
                    return Err(format!(
                        "AArch64 BL target misalignment: call_pos={}, target_off={}",
                        call_pos, target_off
                    ));
                }
                let rel_words = delta / 4;
                if !(-(1 << 25)..(1 << 25)).contains(&rel_words) {
                    return Err(format!(
                        "AArch64 BL imm26 displacement overflow: {} words",
                        rel_words
                    ));
                }
                let inst = 0x9400_0000 | (((rel_words as i32) as u32) & 0x03FF_FFFF);
                code[call_pos..call_pos + 4].copy_from_slice(&inst.to_le_bytes());
                Ok(())
            }
        }
    }

    fn patch_pc_rel_addr(
        code: &mut [u8],
        isa: IsaKind,
        load_pos: usize,
        target_off: usize,
    ) -> Result<(), String> {
        match isa {
            IsaKind::X86_64 => {
                // 7-byte RIP-relative LEA: `<REX> 8D <ModRM> <disp32>`
                if load_pos + 7 > code.len() {
                    return Err(format!(
                        "x86_64 LEA PC-relative relocation at {} exceeds code size {}",
                        load_pos,
                        code.len()
                    ));
                }
                let disp64 = (target_off as i64) - ((load_pos + 7) as i64);
                let disp32 = i32::try_from(disp64).map_err(|_| {
                    format!("x86_64 LEA RIP disp32 displacement overflow: {}", disp64)
                })?;
                code[load_pos + 3..load_pos + 7].copy_from_slice(&disp32.to_le_bytes());
                Ok(())
            }
            IsaKind::AArch64 => {
                // 4-byte PC-relative ADR preserving `Rd`, with `ADRP + ADD` fallback for offsets >= +/-1MB.
                if load_pos + 4 > code.len() {
                    return Err(format!(
                        "AArch64 ADR PC-relative relocation at {} exceeds code size {}",
                        load_pos,
                        code.len()
                    ));
                }
                let orig = u32::from_le_bytes([
                    code[load_pos],
                    code[load_pos + 1],
                    code[load_pos + 2],
                    code[load_pos + 3],
                ]);
                let rd = orig & 0x1F;
                let delta = (target_off as i64) - (load_pos as i64);
                if (-(1 << 20)..(1 << 20)).contains(&delta) {
                    let u = (delta as i32) as u32;
                    let inst = 0x1000_0000 | ((u & 3) << 29) | (((u >> 2) & 0x7FFFF) << 5) | rd;
                    code[load_pos..load_pos + 4].copy_from_slice(&inst.to_le_bytes());
                    return Ok(());
                }
                if load_pos + 8 <= code.len() {
                    let next_inst = u32::from_le_bytes([
                        code[load_pos + 4],
                        code[load_pos + 5],
                        code[load_pos + 6],
                        code[load_pos + 7],
                    ]);
                    let is_nop = next_inst == 0xD503_201F;
                    let is_add_self =
                        (next_inst & 0xFFC0_03FF) == (0x9100_0000 | (rd << 5) | rd);
                    if is_nop || is_add_self {
                        let pc_page = (load_pos as i64) >> 12;
                        let target_page = (target_off as i64) >> 12;
                        let page_delta = target_page - pc_page;
                        if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                            return Err(format!(
                                "AArch64 ADRP page displacement overflow: {} pages",
                                page_delta
                            ));
                        }
                        let pu = (page_delta as i32) as u32;
                        let adrp = 0x9000_0000
                            | ((pu & 3) << 29)
                            | (((pu >> 2) & 0x7FFFF) << 5)
                            | rd;
                        let imm12 = (target_off & 0xFFF) as u32;
                        let add = 0x9100_0000 | (imm12 << 10) | (rd << 5) | rd;
                        code[load_pos..load_pos + 4].copy_from_slice(&adrp.to_le_bytes());
                        code[load_pos + 4..load_pos + 8].copy_from_slice(&add.to_le_bytes());
                        return Ok(());
                    }
                }
                Err(format!(
                    "AArch64 ADR imm21 displacement overflow: {} bytes",
                    delta
                ))
            }
        }
    }

    fn patch_float_const_reloc(
        code: &mut [u8],
        isa: IsaKind,
        call_pos: usize,
        addr_load_pos: Option<usize>,
        target_off: usize,
    ) -> Result<(), String> {
        let pos = addr_load_pos.unwrap_or(call_pos);
        match isa {
            IsaKind::X86_64 => {
                if pos + 4 > code.len() {
                    return Err(format!(
                        "x86_64 FloatConst disp32 at {} exceeds code size {}",
                        pos,
                        code.len()
                    ));
                }
                let disp64 = (target_off as i64) - ((pos + 4) as i64);
                let disp32 = i32::try_from(disp64).map_err(|_| {
                    format!("x86_64 FloatConst RIP disp32 overflow: {}", disp64)
                })?;
                code[pos..pos + 4].copy_from_slice(&disp32.to_le_bytes());
                Ok(())
            }
            IsaKind::AArch64 => {
                if pos + 4 > code.len() {
                    return Err(format!(
                        "AArch64 FloatConst instruction at {} exceeds code size {}",
                        pos,
                        code.len()
                    ));
                }
                let orig = u32::from_le_bytes([
                    code[pos],
                    code[pos + 1],
                    code[pos + 2],
                    code[pos + 3],
                ]);
                if (orig & 0x9F00_0000) == 0x1000_0000 {
                    Self::patch_pc_rel_addr(code, isa, pos, target_off)
                } else if (orig & 0x3F00_0000) == 0x1C00_0000 {
                    let delta = (target_off as i64) - (pos as i64);
                    if delta % 4 != 0 {
                        return Err(format!(
                            "AArch64 LDR literal target misalignment: pos={}, target_off={}",
                            pos, target_off
                        ));
                    }
                    let words = delta / 4;
                    if !(-(1 << 18)..(1 << 18)).contains(&words) {
                        return Err(format!(
                            "AArch64 LDR literal imm19 overflow: {} words",
                            words
                        ));
                    }
                    let patched = (orig & 0xFF00_001F) | ((((words as i32) as u32) & 0x7FFFF) << 5);
                    code[pos..pos + 4].copy_from_slice(&patched.to_le_bytes());
                    Ok(())
                } else {
                    Err(format!(
                        "Unsupported AArch64 FloatConst instruction 0x{:08X} at {}",
                        orig, pos
                    ))
                }
            }
        }
    }
}
