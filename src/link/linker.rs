//! Unified static relocation linker, exact Identical Code Folding (ICF), and read-only pool layout.
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, `crate::isa`, and
//! `crate::link` (including sibling `super::runtime`), never referencing `syntax`, `sema`,
//! `emit`, or `service`.

use crate::core::hash::fnv1a_64;
use crate::core::{IsaKind, OptLevel, SymbolInterner, TargetTriple};
use crate::isa::{emit_function_object, ObjectCode, RelocTarget};
use crate::link::runtime::{RuntimeKind, RuntimeNeeds, SynthesizedRuntime};
use crate::link::{HostRuntimeCallbacks, IcfReport, LinkedImage};
use crate::mir::MirModule;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct PoolStrEntry {
    raw_off: usize,
    raw_len: usize,
    nl_off: Option<usize>,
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
        Self::link_objects_impl(objects, entry_index, target, opt, RuntimeKind::Standalone)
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
        let objects = Self::compile_module_objects(mir_mod, target, opt);
        Self::link_standalone_objects(&objects, mir_mod.entry_index, target, opt)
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
        Self::link_objects_impl(
            &objects,
            mir_mod.entry_index,
            target,
            opt,
            RuntimeKind::HostJit(callbacks),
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
            fs_write_fn: 0,
            fs_size_fn: 0,
            fs_read_byte_fn: 0,
            os_alloc_page_fn: 0,
            vec_grow_fn: 0,
            vec_free_fn: 0,
        };
        Self::link_host_jit(mir_mod, opt, callbacks)
    }

    /// Performs exact Identical Code Folding (FNV-1a 64-bit bucketing + byte-exact comparison)
    /// over pure relocation-free functions.
    pub fn fold_identical_objects(
        objects: &[ObjectCode],
        align: usize,
    ) -> (Vec<u8>, HashMap<String, usize>, IcfReport) {
        let (code, _emitted_offsets, symbol_offsets, report) =
            Self::layout_objects(objects, align, true, None);
        (code, symbol_offsets, report)
    }

    fn compute_reachable_objects(objects: &[ObjectCode], entry_index: usize) -> Vec<bool> {
        let mut reachable = vec![false; objects.len()];
        if entry_index >= objects.len() {
            return reachable;
        }
        let mut worklist = vec![entry_index];
        reachable[entry_index] = true;

        while let Some(cur) = worklist.pop() {
            for reloc in &objects[cur].relocs {
                if let RelocTarget::UserFn(callee_name) = &reloc.target {
                    let mono_prefix = format!("{}$mono_", callee_name);
                    for (idx, cand) in objects.iter().enumerate() {
                        if !reachable[idx]
                            && (cand.symbol_name == *callee_name
                                || cand.symbol_name.starts_with(&mono_prefix))
                        {
                            reachable[idx] = true;
                            worklist.push(idx);
                        }
                    }
                }
            }
        }
        reachable
    }

    fn link_objects_impl(
        objects: &[ObjectCode],
        entry_index: usize,
        target: TargetTriple,
        opt: OptLevel,
        rt_kind: RuntimeKind,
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

        let gc_mask = if opt == OptLevel::O2 {
            Some(Self::compute_reachable_objects(objects, entry_index))
        } else {
            None
        };

        let (mut code, emitted_offsets, mut symbol_offsets, icf) =
            Self::layout_objects(objects, fn_align, opt == OptLevel::O2, gc_mask.as_deref());

        let entry_offset = *symbol_offsets
            .get(&objects[entry_index].symbol_name)
            .ok_or_else(|| "Entry function offset missing in symbol table".to_string())?;

        // Scan active (non-folded) objects to determine exact runtime subroutine requirements.
        let needs = Self::scan_runtime_needs(objects, &emitted_offsets);
        let mut win64_iat_patches = Vec::new();
        let rt = SynthesizedRuntime::synthesize(
            &mut code,
            target,
            rt_kind,
            needs,
            &mut win64_iat_patches,
            &mut symbol_offsets,
        )?;

        // Append deduplicated NUL-terminated string pool after all executable instructions.
        let fn_strings = Self::append_string_pool(&mut code, objects, &emitted_offsets)?;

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
                            Self::resolve_user_fn(callee_name, objects, &symbol_offsets)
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
            win64_iat_patches,
            symbol_offsets,
            icf,
        })
    }

    fn scan_runtime_needs(objects: &[ObjectCode], emitted_offsets: &[Option<usize>]) -> RuntimeNeeds {
        let mut console_io = false;
        let mut fs_write = false;
        let mut fs_size = false;
        let mut fs_read_byte = false;
        let mut os_alloc_page = false;
        let mut vec_grow = false;
        let mut vec_free = false;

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
                    RelocTarget::RuntimeFsWrite { .. } => fs_write = true,
                    RelocTarget::RuntimeFsSize { .. } => fs_size = true,
                    RelocTarget::RuntimeFsReadByte { .. } => fs_read_byte = true,
                    RelocTarget::RuntimeOsAllocPage => os_alloc_page = true,
                    RelocTarget::RuntimeVecGrow => vec_grow = true,
                    RelocTarget::RuntimeVecFree => vec_free = true,
                    RelocTarget::UserFn(_)
                    | RelocTarget::ByteSliceHandle { .. }
                    | RelocTarget::ImageBaseAddr => {}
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
        )
    }

    fn append_string_pool(
        code: &mut Vec<u8>,
        objects: &[ObjectCode],
        emitted_offsets: &[Option<usize>],
    ) -> Result<Vec<Vec<PoolStrEntry>>, String> {
        let mut pool_dedup: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut fn_entries = Vec::with_capacity(objects.len());

        for (idx, obj) in objects.iter().enumerate() {
            if emitted_offsets[idx].is_none() || obj.strings.is_empty() {
                fn_entries.push(Vec::new());
                continue;
            }
            let mut entries = Vec::with_capacity(obj.strings.len());
            for (sidx, s) in obj.strings.iter().enumerate() {
                let raw_bytes = s.as_bytes();
                let raw_off = Self::intern_nul_terminated(code, &mut pool_dedup, raw_bytes);

                let needs_nl = obj.relocs.iter().any(|r| {
                    matches!(
                        r.target,
                        RelocTarget::RuntimePrintStr {
                            str_idx,
                            newline: true
                        } if str_idx as usize == sidx
                    )
                });
                let nl_off = if needs_nl {
                    let mut nl_bytes = Vec::with_capacity(raw_bytes.len() + 1);
                    nl_bytes.extend_from_slice(raw_bytes);
                    nl_bytes.push(b'\n');
                    Some(Self::intern_nul_terminated(code, &mut pool_dedup, &nl_bytes))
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
    fn intern_nul_terminated(
        code: &mut Vec<u8>,
        pool_dedup: &mut HashMap<Vec<u8>, usize>,
        payload: &[u8],
    ) -> usize {
        if let Some(&existing) = pool_dedup.get(payload) {
            return existing;
        }
        let off = code.len();
        code.extend_from_slice(payload);
        code.push(0);
        pool_dedup.insert(payload.to_vec(), off);
        off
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

    fn layout_objects(
        objects: &[ObjectCode],
        align: usize,
        enable_icf: bool,
        reachable: Option<&[bool]>,
    ) -> (Vec<u8>, Vec<Option<usize>>, HashMap<String, usize>, IcfReport) {
        let step = align.max(1);
        let mut code = Vec::new();
        let mut emitted_offsets = Vec::with_capacity(objects.len());
        let mut symbol_offsets = HashMap::with_capacity(objects.len());
        let mut report = IcfReport {
            total_functions: objects.len(),
            ..IcfReport::default()
        };

        // FNV-1a 64-bit bucket map: hash -> Vec<(object_index, code_offset)>
        let mut icf_buckets: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();

        for (idx, obj) in objects.iter().enumerate() {
            report.raw_code_bytes += obj.code.len();
            if let Some(mask) = reachable {
                if !mask.get(idx).copied().unwrap_or(true) {
                    emitted_offsets.push(None);
                    report.folded_functions += 1;
                    continue;
                }
            }
            let eligible = enable_icf && obj.strings.is_empty() && obj.relocs.is_empty();

            if eligible {
                let hash = fnv1a_64(&obj.code);
                if let Some(candidates) = icf_buckets.get(&hash) {
                    if let Some(&(_, existing_offset)) = candidates
                        .iter()
                        .find(|&&(prev_idx, _)| objects[prev_idx].code == obj.code)
                    {
                        symbol_offsets.insert(obj.symbol_name.clone(), existing_offset);
                        emitted_offsets.push(None);
                        report.folded_functions += 1;
                        continue;
                    }
                }

                align_code_buffer(&mut code, step);
                let offset = code.len();
                code.extend_from_slice(&obj.code);
                symbol_offsets.insert(obj.symbol_name.clone(), offset);
                emitted_offsets.push(Some(offset));
                report.unique_functions += 1;
                report.folded_code_bytes += obj.code.len();
                icf_buckets.entry(hash).or_default().push((idx, offset));
            } else {
                align_code_buffer(&mut code, step);
                let offset = code.len();
                code.extend_from_slice(&obj.code);
                symbol_offsets.insert(obj.symbol_name.clone(), offset);
                emitted_offsets.push(Some(offset));
                report.unique_functions += 1;
                report.folded_code_bytes += obj.code.len();
            }
        }

        (code, emitted_offsets, symbol_offsets, report)
    }

    fn resolve_user_fn(
        callee_name: &str,
        objects: &[ObjectCode],
        symbol_offsets: &HashMap<String, usize>,
    ) -> Option<usize> {
        // 1. Exact symbol match
        if let Some(&off) = symbol_offsets.get(callee_name) {
            return Some(off);
        }

        // 2. Monomorphized prefix match (`<callee>$mono_*`) in deterministic object order
        let mono_prefix = format!("{}$mono_", callee_name);
        for obj in objects {
            if obj.symbol_name.starts_with(&mono_prefix) {
                if let Some(&off) = symbol_offsets.get(&obj.symbol_name) {
                    return Some(off);
                }
            }
        }

        // 3. Module-prefix-stripped fallback (both caller-qualified and definition-qualified)
        let short_name = callee_name.rsplit("::").next().unwrap_or(callee_name);
        if let Some(&off) = symbol_offsets.get(short_name) {
            return Some(off);
        }
        let short_mono = format!("{}$mono_", short_name);
        for obj in objects {
            if obj.symbol_name.starts_with(&short_mono) {
                if let Some(&off) = symbol_offsets.get(&obj.symbol_name) {
                    return Some(off);
                }
            }
        }
        for obj in objects {
            let obj_short = obj
                .symbol_name
                .rsplit("::")
                .next()
                .unwrap_or(obj.symbol_name.as_str());
            if obj_short == short_name || obj_short.starts_with(&short_mono) {
                if let Some(&off) = symbol_offsets.get(&obj.symbol_name) {
                    return Some(off);
                }
            }
        }

        None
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
                // 4-byte PC-relative ADR preserving the encoded destination register `Rd`
                if load_pos + 4 > code.len() {
                    return Err(format!(
                        "AArch64 ADR PC-relative relocation at {} exceeds code size {}",
                        load_pos,
                        code.len()
                    ));
                }
                let delta = (target_off as i64) - (load_pos as i64);
                if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                    return Err(format!(
                        "AArch64 ADR imm21 displacement overflow: {} bytes",
                        delta
                    ));
                }
                let orig = u32::from_le_bytes([
                    code[load_pos],
                    code[load_pos + 1],
                    code[load_pos + 2],
                    code[load_pos + 3],
                ]);
                let rd = orig & 0x1F;
                let u = (delta as i32) as u32;
                let inst = 0x1000_0000 | ((u & 3) << 29) | (((u >> 2) & 0x7FFFF) << 5) | rd;
                code[load_pos..load_pos + 4].copy_from_slice(&inst.to_le_bytes());
                Ok(())
            }
        }
    }
}

#[inline]
fn align_code_buffer(code: &mut Vec<u8>, align: usize) {
    let step = align.max(1);
    if !code.is_empty() {
        let rem = code.len() % step;
        if rem != 0 {
            code.resize(code.len() + (step - rem), 0);
        }
    }
}
