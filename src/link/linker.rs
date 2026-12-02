//! Unified static relocation linker, exact Identical Code Folding (ICF), and read-only pool layout.
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, `crate::isa`, and
//! `crate::link` (including sibling `super::runtime`), never referencing `syntax`, `sema`,
//! `emit`, or `service`.

use crate::core::hash::fnv1a_64;
use crate::core::{IsaKind, OptLevel, SymbolInterner, TargetTriple};
use crate::isa::{emit_function_object, ObjectCode, RelocTarget};
use crate::link::runtime::{RuntimeKind, RuntimeNeeds, SynthesizedRuntime};
use crate::link::{HostRuntimeCallbacks, IcfReport, ImageLayoutStats, LinkedImage};
use crate::mir::{MirInst, MirModule};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Copy)]
struct PoolStrEntry {
    raw_off: usize,
    raw_len: usize,
    nl_off: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CanonicalTarget {
    UserFnSelf,
    UserFnIndex(usize),
    UserFnSymbol(String),
    RuntimePrintInt,
    RuntimePrintIntLn,
    RuntimePrintStr {
        str_bytes: Vec<u8>,
        newline: bool,
    },
    RuntimePrintDynStr,
    ByteSliceHandle {
        str_bytes: Vec<u8>,
    },
    RodataAddr {
        str_bytes: Vec<u8>,
    },
    ImageBaseAddr,
    RuntimeFsWrite {
        path_bytes: Vec<u8>,
        content_bytes: Vec<u8>,
    },
    RuntimeFsSize {
        path_bytes: Vec<u8>,
    },
    RuntimeFsReadByte {
        path_bytes: Vec<u8>,
    },
    RuntimeOsAllocPage,
    RuntimeVecGrow,
    RuntimeVecFree,
    RuntimeFsReadAll,
    RuntimeCliArgs,
    RuntimeAssertFail,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CanonicalReloc {
    call_offset: usize,
    addr_load_offset: Option<usize>,
    aux_addr_load_offset: Option<usize>,
    target: CanonicalTarget,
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
        Self::link_objects_impl(objects, entry_index, target, opt, RuntimeKind::Standalone, true)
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
        Self::link_objects_impl(
            &objects,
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
        Self::link_objects_impl(
            &objects,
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
        let (code, _emitted_offsets, symbol_offsets, report, _spans) =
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

        let gc_mask = if opt == OptLevel::O2 {
            Some(Self::compute_reachable_objects(objects, entry_index))
        } else {
            None
        };

        let (mut code, emitted_offsets, mut symbol_offsets, icf, function_spans) =
            Self::layout_objects(objects, fn_align, opt == OptLevel::O2, gc_mask.as_deref());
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

        // Append suffix-merged, deduplicated NUL-terminated string pool after all executable instructions.
        let rodata_start = code.len();
        let fn_strings = Self::append_string_pool(&mut code, objects, &emitted_offsets)?;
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

                    RelocTarget::RodataAddr { str_idx } => {
                        let entry = Self::lookup_str(&fn_strings, fn_idx, *str_idx, &obj.symbol_name)?;
                        let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                        Self::patch_pc_rel_addr(&mut code, isa, fn_base + load_rel, entry.raw_off)?;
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
                    RelocTarget::RuntimeFsWrite { .. } => fs_write = true,
                    RelocTarget::RuntimeFsSize { .. } => fs_size = true,
                    RelocTarget::RuntimeFsReadByte { .. } => fs_read_byte = true,
                    RelocTarget::RuntimeOsAllocPage => os_alloc_page = true,
                    RelocTarget::RuntimeVecGrow => vec_grow = true,
                    RelocTarget::RuntimeVecFree => vec_free = true,
                    RelocTarget::RuntimeFsReadAll => fs_read_all = true,
                    RelocTarget::RuntimeCliArgs => cli_args = true,
                    RelocTarget::RuntimeAssertFail => assert_fail = true,
                    RelocTarget::UserFn(_)
                    | RelocTarget::ByteSliceHandle { .. }
                    | RelocTarget::RodataAddr { .. }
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
            fs_read_all,
            cli_args,
            assert_fail,
        )
    }

    fn append_string_pool(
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

    fn canonicalize_relocs(
        fn_idx: usize,
        objects: &[ObjectCode],
        rep_of: &[Option<usize>],
    ) -> Option<Vec<CanonicalReloc>> {
        let obj = &objects[fn_idx];
        let mut out = Vec::with_capacity(obj.relocs.len());
        for reloc in &obj.relocs {
            let target = match &reloc.target {
                RelocTarget::UserFn(callee_name) => {
                    if let Some(target_idx) = Self::resolve_user_fn_index(callee_name, objects, rep_of) {
                        if target_idx == fn_idx {
                            CanonicalTarget::UserFnSelf
                        } else {
                            let canon_idx = rep_of[target_idx].unwrap_or(target_idx);
                            if canon_idx == fn_idx {
                                CanonicalTarget::UserFnSelf
                            } else {
                                CanonicalTarget::UserFnIndex(canon_idx)
                            }
                        }
                    } else {
                        CanonicalTarget::UserFnSymbol(callee_name.clone())
                    }
                }
                RelocTarget::RuntimePrintInt => CanonicalTarget::RuntimePrintInt,
                RelocTarget::RuntimePrintIntLn => CanonicalTarget::RuntimePrintIntLn,
                RelocTarget::RuntimePrintStr { str_idx, newline } => {
                    let s = obj.strings.get(*str_idx as usize)?;
                    CanonicalTarget::RuntimePrintStr {
                        str_bytes: s.as_bytes().to_vec(),
                        newline: *newline,
                    }
                }
                RelocTarget::RuntimePrintDynStr => CanonicalTarget::RuntimePrintDynStr,
                RelocTarget::ByteSliceHandle { str_idx } => {
                    let s = obj.strings.get(*str_idx as usize)?;
                    CanonicalTarget::ByteSliceHandle {
                        str_bytes: s.as_bytes().to_vec(),
                    }
                }
                RelocTarget::RodataAddr { str_idx } => {
                    let s = obj.strings.get(*str_idx as usize)?;
                    CanonicalTarget::RodataAddr {
                        str_bytes: s.as_bytes().to_vec(),
                    }
                }
                RelocTarget::ImageBaseAddr => CanonicalTarget::ImageBaseAddr,
                RelocTarget::RuntimeFsWrite {
                    path_str,
                    content_str,
                } => {
                    let p = obj.strings.get(*path_str as usize)?;
                    let c = obj.strings.get(*content_str as usize)?;
                    CanonicalTarget::RuntimeFsWrite {
                        path_bytes: p.as_bytes().to_vec(),
                        content_bytes: c.as_bytes().to_vec(),
                    }
                }
                RelocTarget::RuntimeFsSize { path_str } => {
                    let p = obj.strings.get(*path_str as usize)?;
                    CanonicalTarget::RuntimeFsSize {
                        path_bytes: p.as_bytes().to_vec(),
                    }
                }
                RelocTarget::RuntimeFsReadByte { path_str } => {
                    let p = obj.strings.get(*path_str as usize)?;
                    CanonicalTarget::RuntimeFsReadByte {
                        path_bytes: p.as_bytes().to_vec(),
                    }
                }
                RelocTarget::RuntimeOsAllocPage => CanonicalTarget::RuntimeOsAllocPage,
                RelocTarget::RuntimeVecGrow => CanonicalTarget::RuntimeVecGrow,
                RelocTarget::RuntimeVecFree => CanonicalTarget::RuntimeVecFree,
                RelocTarget::RuntimeFsReadAll => CanonicalTarget::RuntimeFsReadAll,
                RelocTarget::RuntimeCliArgs => CanonicalTarget::RuntimeCliArgs,
                RelocTarget::RuntimeAssertFail => CanonicalTarget::RuntimeAssertFail,
            };
            out.push(CanonicalReloc {
                call_offset: reloc.call_offset,
                addr_load_offset: reloc.addr_load_offset,
                aux_addr_load_offset: reloc.aux_addr_load_offset,
                target,
            });
        }
        Some(out)
    }

    fn hash_canonical_fn(code: &[u8], relocs: &[CanonicalReloc]) -> u64 {
        const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
        let mut h = fnv1a_64(code);
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
        };
        mix(&relocs.len().to_le_bytes());
        for r in relocs {
            mix(&r.call_offset.to_le_bytes());
            match r.addr_load_offset {
                Some(v) => {
                    mix(&[1]);
                    mix(&v.to_le_bytes());
                }
                None => mix(&[0]),
            }
            match r.aux_addr_load_offset {
                Some(v) => {
                    mix(&[1]);
                    mix(&v.to_le_bytes());
                }
                None => mix(&[0]),
            }
            match &r.target {
                CanonicalTarget::UserFnSelf => mix(&[1]),
                CanonicalTarget::UserFnIndex(idx) => {
                    mix(&[2]);
                    mix(&idx.to_le_bytes());
                }
                CanonicalTarget::UserFnSymbol(sym) => {
                    mix(&[3]);
                    mix(&sym.len().to_le_bytes());
                    mix(sym.as_bytes());
                }
                CanonicalTarget::RuntimePrintInt => mix(&[4]),
                CanonicalTarget::RuntimePrintIntLn => mix(&[5]),
                CanonicalTarget::RuntimePrintStr { str_bytes, newline } => {
                    mix(&[6, u8::from(*newline)]);
                    mix(&str_bytes.len().to_le_bytes());
                    mix(str_bytes);
                }
                CanonicalTarget::RuntimePrintDynStr => mix(&[7]),
                CanonicalTarget::ByteSliceHandle { str_bytes } => {
                    mix(&[8]);
                    mix(&str_bytes.len().to_le_bytes());
                    mix(str_bytes);
                }
                CanonicalTarget::RodataAddr { str_bytes } => {
                    mix(&[16]);
                    mix(&str_bytes.len().to_le_bytes());
                    mix(str_bytes);
                }
                CanonicalTarget::ImageBaseAddr => mix(&[9]),
                CanonicalTarget::RuntimeFsWrite {
                    path_bytes,
                    content_bytes,
                } => {
                    mix(&[10]);
                    mix(&path_bytes.len().to_le_bytes());
                    mix(path_bytes);
                    mix(&content_bytes.len().to_le_bytes());
                    mix(content_bytes);
                }
                CanonicalTarget::RuntimeFsSize { path_bytes } => {
                    mix(&[11]);
                    mix(&path_bytes.len().to_le_bytes());
                    mix(path_bytes);
                }
                CanonicalTarget::RuntimeFsReadByte { path_bytes } => {
                    mix(&[12]);
                    mix(&path_bytes.len().to_le_bytes());
                    mix(path_bytes);
                }
                CanonicalTarget::RuntimeOsAllocPage => mix(&[13]),
                CanonicalTarget::RuntimeVecGrow => mix(&[14]),
                CanonicalTarget::RuntimeVecFree => mix(&[15]),
                CanonicalTarget::RuntimeFsReadAll => mix(&[16]),
                CanonicalTarget::RuntimeCliArgs => mix(&[17]),
                CanonicalTarget::RuntimeAssertFail => mix(&[18]),
            }
        }
        h
    }

    fn layout_objects(
        objects: &[ObjectCode],
        align: usize,
        enable_icf: bool,
        reachable: Option<&[bool]>,
    ) -> (
        Vec<u8>,
        Vec<Option<usize>>,
        HashMap<String, usize>,
        IcfReport,
        Vec<(String, usize, usize)>,
    ) {
        let step = align.max(1);
        let mut rep_of: Vec<Option<usize>> = Vec::with_capacity(objects.len());
        let mut raw_code_bytes = 0usize;

        for (idx, obj) in objects.iter().enumerate() {
            raw_code_bytes += obj.code.len();
            let is_live = reachable
                .map(|mask| mask.get(idx).copied().unwrap_or(true))
                .unwrap_or(true);
            rep_of.push(if is_live { Some(idx) } else { None });
        }

        if enable_icf {
            // Fixed-point equivalence clustering so transitive call-chain isomorphism folds too.
            for _pass in 0..4 {
                let mut changed = false;
                let mut icf_buckets: HashMap<u64, Vec<(usize, Vec<CanonicalReloc>)>> = HashMap::new();
                for idx in 0..objects.len() {
                    if rep_of[idx] != Some(idx) {
                        continue;
                    }
                    let Some(canon_relocs) = Self::canonicalize_relocs(idx, objects, &rep_of) else {
                        continue;
                    };
                    let hash = Self::hash_canonical_fn(&objects[idx].code, &canon_relocs);
                    if let Some(candidates) = icf_buckets.get(&hash) {
                        if let Some((prev_idx, _)) = candidates.iter().find(|(prev_idx, prev_relocs)| {
                            objects[*prev_idx].code == objects[idx].code
                                && *prev_relocs == canon_relocs
                        }) {
                            let target_rep = *prev_idx;
                            for slot in &mut rep_of {
                                if *slot == Some(idx) {
                                    *slot = Some(target_rep);
                                }
                            }
                            changed = true;
                            continue;
                        }
                    }
                    icf_buckets
                        .entry(hash)
                        .or_default()
                        .push((idx, canon_relocs));
                }
                if !changed {
                    break;
                }
            }
        }

        let mut code = Vec::new();
        let mut emitted_offsets = vec![None; objects.len()];
        let mut symbol_offsets = HashMap::with_capacity(objects.len());
        let mut function_spans = Vec::new();
        let mut report = IcfReport {
            total_functions: objects.len(),
            raw_code_bytes,
            ..IcfReport::default()
        };

        for (idx, obj) in objects.iter().enumerate() {
            match rep_of[idx] {
                None => {
                    report.folded_functions += 1;
                }
                Some(rep_idx) if rep_idx == idx => {
                    align_code_buffer(&mut code, step);
                    let offset = code.len();
                    code.extend_from_slice(&obj.code);
                    symbol_offsets.insert(obj.symbol_name.clone(), offset);
                    emitted_offsets[idx] = Some(offset);
                    function_spans.push((obj.symbol_name.clone(), offset, obj.code.len()));
                    report.unique_functions += 1;
                    report.folded_code_bytes += obj.code.len();
                }
                Some(rep_idx) => {
                    let existing_offset = emitted_offsets[rep_idx]
                        .expect("ICF canonical representative must precede folded aliases");
                    symbol_offsets.insert(obj.symbol_name.clone(), existing_offset);
                    report.folded_functions += 1;
                }
            }
        }

        (code, emitted_offsets, symbol_offsets, report, function_spans)
    }

    fn resolve_user_fn_index(
        callee_name: &str,
        objects: &[ObjectCode],
        rep_of: &[Option<usize>],
    ) -> Option<usize> {
        let is_alive = |idx: usize| rep_of.get(idx).and_then(|&x| x).is_some();

        for (idx, obj) in objects.iter().enumerate() {
            if is_alive(idx) && obj.symbol_name == callee_name {
                return Some(idx);
            }
        }

        let mono_prefix = format!("{}$mono_", callee_name);
        for (idx, obj) in objects.iter().enumerate() {
            if is_alive(idx) && obj.symbol_name.starts_with(&mono_prefix) {
                return Some(idx);
            }
        }

        let short_name = callee_name.rsplit("::").next().unwrap_or(callee_name);
        for (idx, obj) in objects.iter().enumerate() {
            if is_alive(idx) && obj.symbol_name == short_name {
                return Some(idx);
            }
        }
        let short_mono = format!("{}$mono_", short_name);
        for (idx, obj) in objects.iter().enumerate() {
            if is_alive(idx) && obj.symbol_name.starts_with(&short_mono) {
                return Some(idx);
            }
        }
        for (idx, obj) in objects.iter().enumerate() {
            if is_alive(idx) {
                let obj_short = obj
                    .symbol_name
                    .rsplit("::")
                    .next()
                    .unwrap_or(obj.symbol_name.as_str());
                if obj_short == short_name || obj_short.starts_with(&short_mono) {
                    return Some(idx);
                }
            }
        }

        None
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SymbolId;
    use crate::isa::CodeReloc;
    use crate::link::Win64Import;
    use crate::mir::regalloc::RegAllocPlan;
    use crate::mir::{MirFunction, MirOptStats};

    fn make_dummy_obj(
        name: &str,
        code: Vec<u8>,
        strings: Vec<&str>,
        relocs: Vec<CodeReloc>,
    ) -> ObjectCode {
        ObjectCode {
            symbol_name: name.to_string(),
            code,
            relocs,
            strings: strings.into_iter().map(String::from).collect(),
            regalloc: RegAllocPlan::default(),
        }
    }

    fn read_cstr(buf: &[u8], off: usize) -> Vec<u8> {
        let end = buf[off..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| off + p)
            .unwrap_or(buf.len());
        buf[off..end].to_vec()
    }

    #[test]
    fn test_suffix_merging_shares_tail_and_nul_terminator() {
        // Long string `alpha_beta_gamma` contains suffixes `beta_gamma`, `gamma`, and `""`.
        // `gamma\n` differs in its trailing byte and must be placed separately.
        let mut code = vec![0x90; 16];
        let obj = make_dummy_obj(
            "main",
            vec![0xC3],
            vec!["gamma", "alpha_beta_gamma", "beta_gamma", "", "gamma"],
            vec![
                CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::ByteSliceHandle { str_idx: 0 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::ByteSliceHandle { str_idx: 1 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::ByteSliceHandle { str_idx: 2 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::ByteSliceHandle { str_idx: 3 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::RuntimePrintStr {
                        str_idx: 4,
                        newline: true,
                    },
                    addr_load_offset: Some(0),
                    aux_addr_load_offset: None,
                },
            ],
        );

        let objects = [obj];
        let emitted = [Some(0)];
        let rodata_start = code.len();
        let entries = StaticLinker::append_string_pool(&mut code, &objects, &emitted).unwrap();
        let rodata_len = code.len() - rodata_start;

        // Only `"alpha_beta_gamma\0"` (17B) + `"gamma\n\0"` (7B) = 24B are emitted.
        assert_eq!(rodata_len, 24);
        assert_eq!(read_cstr(&code, entries[0][1].raw_off), b"alpha_beta_gamma");
        assert_eq!(
            entries[0][2].raw_off,
            entries[0][1].raw_off + ("alpha_beta_gamma".len() - "beta_gamma".len())
        );
        assert_eq!(read_cstr(&code, entries[0][2].raw_off), b"beta_gamma");
        assert_eq!(
            entries[0][0].raw_off,
            entries[0][1].raw_off + ("alpha_beta_gamma".len() - "gamma".len())
        );
        assert_eq!(read_cstr(&code, entries[0][0].raw_off), b"gamma");
        assert_eq!(
            entries[0][3].raw_off,
            entries[0][1].raw_off + "alpha_beta_gamma".len()
        );
        assert_eq!(read_cstr(&code, entries[0][3].raw_off), b"");
        let nl_off = entries[0][4].nl_off.expect("newline offset");
        assert_eq!(read_cstr(&code, nl_off), b"gamma\n");
    }

    #[test]
    fn test_icf_folds_reloc_and_string_isomorphic_functions_safely() {
        // Two monomorphized functions with identical instructions, Vec relocs, and reordered string tables
        // resolving to the exact same string literal `"ok"`, plus self-recursion.
        let code_bytes = vec![0xB8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3];
        let o_a = make_dummy_obj(
            "vec_fn$mono_i32",
            code_bytes.clone(),
            vec!["unused", "ok"],
            vec![
                CodeReloc {
                    call_offset: 1,
                    target: RelocTarget::ByteSliceHandle { str_idx: 1 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 5,
                    target: RelocTarget::RuntimeVecGrow,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 10,
                    target: RelocTarget::UserFn("vec_fn$mono_i32".to_string()),
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
            ],
        );
        let o_b = make_dummy_obj(
            "vec_fn$mono_u32",
            code_bytes.clone(),
            vec!["ok"],
            vec![
                CodeReloc {
                    call_offset: 1,
                    target: RelocTarget::ByteSliceHandle { str_idx: 0 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 5,
                    target: RelocTarget::RuntimeVecGrow,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 10,
                    target: RelocTarget::UserFn("vec_fn$mono_u32".to_string()),
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
            ],
        );
        // Distinct string literal `"diff"` must NOT fold with `o_a`/`o_b`.
        let o_diff = make_dummy_obj(
            "vec_fn$mono_diff",
            code_bytes,
            vec!["diff"],
            vec![
                CodeReloc {
                    call_offset: 1,
                    target: RelocTarget::ByteSliceHandle { str_idx: 0 },
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 5,
                    target: RelocTarget::RuntimeVecGrow,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
                CodeReloc {
                    call_offset: 10,
                    target: RelocTarget::UserFn("vec_fn$mono_diff".to_string()),
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                },
            ],
        );

        let (_code, sym_offs, icf) = StaticLinker::fold_identical_objects(&[o_a, o_b, o_diff], 1);
        assert_eq!(icf.total_functions, 3);
        assert_eq!(icf.unique_functions, 2);
        assert_eq!(icf.folded_functions, 1);
        assert_eq!(sym_offs["vec_fn$mono_i32"], sym_offs["vec_fn$mono_u32"]);
        assert_ne!(sym_offs["vec_fn$mono_i32"], sym_offs["vec_fn$mono_diff"]);
    }

    #[test]
    fn test_image_layout_stats_and_active_win64_imports() {
        let mut mod_no_cli = MirModule {
            functions: vec![MirFunction {
                name_sym: SymbolId(0),
                symbol_name: "main".to_string(),
                agg_slots: 0,
                strings: vec!["hi".to_string()],
                callees: Vec::new(),
                insts: vec![
                    MirInst::PrintStr {
                        str_idx: 0,
                        newline: true,
                    },
                    MirInst::LoadImm { dst: 0, imm: 0 },
                    MirInst::Ret { src: 0 },
                ],
                opt_stats: MirOptStats::default(),
            }],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn: HashMap::new(),
        };

        let img_no_cli =
            StaticLinker::link_standalone(&mod_no_cli, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        assert!(!img_no_cli.uses_cli_args);
        assert_eq!(
            img_no_cli.sections.user_code_bytes
                + img_no_cli.sections.runtime_stub_bytes
                + img_no_cli.sections.rodata_bytes,
            img_no_cli.code.len()
        );
        assert_eq!(img_no_cli.sections.function_spans.len(), 1);
        assert_eq!(
            img_no_cli.active_win64_imports(),
            vec![
                Win64Import::ExitProcess,
                Win64Import::GetStdHandle,
                Win64Import::WriteFile
            ]
        );

        mod_no_cli.functions[0].insts.insert(
            0,
            MirInst::LoadParam {
                dst: 1,
                param_idx: 0,
            },
        );
        let img_with_cli =
            StaticLinker::link_standalone(&mod_no_cli, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap();
        assert!(img_with_cli.uses_cli_args);
        assert_eq!(
            img_with_cli.active_win64_imports(),
            vec![
                Win64Import::ExitProcess,
                Win64Import::GetCommandLineA,
                Win64Import::GetStdHandle,
                Win64Import::WriteFile
            ]
        );
    }

    #[test]
    fn test_static_linker_init_static_str_four_targets_over_64kb_and_arm64_exec() {
        use crate::core::BinaryOp;
        use crate::isa::aarch64::Arm64VerifierVm;
        use crate::mir::MirVecOp;

        let big_prefix = "K".repeat(70_000);
        let helper = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "keep_big_prefix".to_string(),
            agg_slots: 4,
            strings: vec![big_prefix],
            callees: Vec::new(),
            insts: vec![
                MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: 0,
                    str_idx: 0,
                }),
                MirInst::LoadImm { dst: 0, imm: 0 },
                MirInst::VecOp(MirVecOp::GetByte {
                    dst: 1,
                    base_slot: 0,
                    index_reg: 0,
                }),
                MirInst::Ret { src: 1 },
            ],
            opt_stats: MirOptStats::default(),
        };
        let main_fn = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".to_string(),
            agg_slots: 12,
            strings: vec!["StaticHello!".to_string()],
            callees: vec!["keep_big_prefix".to_string()],
            insts: vec![
                MirInst::Call {
                    dst: 0,
                    callee_idx: 0,
                    args: [0; crate::mir::MAX_CALL_ARGS],
                    arg_count: 0,
                    ptr_arg_mask: 0,
                    deref_arg_mask: 0,
                },
                MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: 0,
                    str_idx: 0,
                }),
                MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 0 }),
                MirInst::LoadImm { dst: 1, imm: 0 },
                MirInst::VecOp(MirVecOp::GetByte {
                    dst: 2,
                    base_slot: 0,
                    index_reg: 1,
                }),
                MirInst::LoadImm { dst: 3, imm: 11 },
                MirInst::VecOp(MirVecOp::GetByte {
                    dst: 4,
                    base_slot: 0,
                    index_reg: 3,
                }),
                MirInst::LoadImm { dst: 5, imm: 99 },
                MirInst::VecOp(MirVecOp::GetByte {
                    dst: 6,
                    base_slot: 0,
                    index_reg: 5,
                }),
                // Copy static descriptor to slot 4..8 and free both (cap == 0 must not free).
                MirInst::StackLoad { dst: 7, base_slot: 0, index_reg: 0, has_index: false },
                MirInst::StackStore { base_slot: 4, index_reg: 0, has_index: false, src: 7 },
                MirInst::StackLoad { dst: 8, base_slot: 1, index_reg: 0, has_index: false },
                MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 8 },
                MirInst::StackLoad { dst: 9, base_slot: 2, index_reg: 0, has_index: false },
                MirInst::StackStore { base_slot: 6, index_reg: 0, has_index: false, src: 9 },
                MirInst::StackLoad { dst: 10, base_slot: 3, index_reg: 0, has_index: false },
                MirInst::StackStore { base_slot: 7, index_reg: 0, has_index: false, src: 10 },
                MirInst::VecOp(MirVecOp::Free { base_slot: 0, elem_bytes: 1 }),
                MirInst::VecOp(MirVecOp::Free { base_slot: 4, elem_bytes: 1 }),
                // Heap-backed string push + print + free to verify real heap release alongside cap == 0.
                MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
                MirInst::LoadImm { dst: 11, imm: b'!' as i32 },
                MirInst::VecOp(MirVecOp::PushByte { base_slot: 8, byte_reg: 11 }),
                MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 8 }),
                MirInst::VecOp(MirVecOp::Free { base_slot: 8, elem_bytes: 1 }),
                MirInst::BinOp { op: BinaryOp::Add, dst: 12, lhs: 0, rhs: 2 },
                MirInst::BinOp { op: BinaryOp::Add, dst: 13, lhs: 12, rhs: 4 },
                MirInst::BinOp { op: BinaryOp::Add, dst: 14, lhs: 13, rhs: 6 },
                MirInst::Ret { src: 14 },
            ],
            opt_stats: MirOptStats::default(),
        };

        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        name_to_fn.insert("keep_big_prefix".to_string(), 1);
        let module = MirModule {
            functions: vec![main_fn, helper],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        };

        for target in [
            TargetTriple::X86_64Windows,
            TargetTriple::X86_64Linux,
            TargetTriple::AArch64Linux,
            TargetTriple::AArch64MacOS,
        ] {
            let img = StaticLinker::link_standalone(&module, target, OptLevel::O2)
                .unwrap_or_else(|e| panic!("link_standalone failed for {:?}: {}", target, e));
            assert!(img.sections.rodata_bytes > 70_000);
            if target == TargetTriple::X86_64Windows {
                // Win64 `__rux_rt_vec_free` must inspect `cap = [rcx + 12]` and skip `VirtualFree` if zero.
                assert!(img.code.windows(4).any(|w| w == [0x44, 0x8B, 0x41, 0x0C]));
                assert!(img.code.windows(3).any(|w| w == [0x45, 0x85, 0xC0]));
            }
            if matches!(target, TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS) {
                let (ret, stdout) =
                    Arm64VerifierVm::execute_with_stdout(&img.code, img.entry_offset, 0, 0)
                        .expect("Arm64VerifierVm failed on linked image");
                // 'K'(75) + 'S'(83) + '!'(33) + oob(0) = 191
                assert_eq!(ret, 191, "target={:?}", target);
                assert_eq!(stdout, "StaticHello!!", "target={:?}", target);
            }
        }
    }

    #[test]
    fn test_icf_folds_rodata_addr_by_string_content() {
        let code_bytes = vec![0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
        let o_a = make_dummy_obj(
            "static_fn$mono_a",
            code_bytes.clone(),
            vec!["unused", "same_rodata"],
            vec![CodeReloc {
                call_offset: 0,
                target: RelocTarget::RodataAddr { str_idx: 1 },
                addr_load_offset: Some(0),
                aux_addr_load_offset: None,
            }],
        );
        let o_b = make_dummy_obj(
            "static_fn$mono_b",
            code_bytes.clone(),
            vec!["same_rodata"],
            vec![CodeReloc {
                call_offset: 0,
                target: RelocTarget::RodataAddr { str_idx: 0 },
                addr_load_offset: Some(0),
                aux_addr_load_offset: None,
            }],
        );
        let o_diff = make_dummy_obj(
            "static_fn$mono_c",
            code_bytes,
            vec!["diff_rodata"],
            vec![CodeReloc {
                call_offset: 0,
                target: RelocTarget::RodataAddr { str_idx: 0 },
                addr_load_offset: Some(0),
                aux_addr_load_offset: None,
            }],
        );

        let (_code, sym_offs, icf) = StaticLinker::fold_identical_objects(&[o_a, o_b, o_diff], 1);
        assert_eq!(icf.unique_functions, 2);
        assert_eq!(icf.folded_functions, 1);
        assert_eq!(sym_offs["static_fn$mono_a"], sym_offs["static_fn$mono_b"]);
        assert_ne!(sym_offs["static_fn$mono_a"], sym_offs["static_fn$mono_c"]);
    }

    #[test]
    fn test_m2b_arm64_linux_and_macos_fs_read_all_cli_args_assert_fail_zero_leak() {
        use crate::core::SymbolId;
        use crate::isa::aarch64::Arm64VerifierVm;
        use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats, MirVecOp, SysIntrinsic};

        let tmp_path = std::env::temp_dir().join("rux_m2b_backend_test.txt");
        std::fs::write(&tmp_path, b"hello_m2b").unwrap();
        let tmp_str = tmp_path.to_string_lossy().into_owned();

        let main_fn = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".to_string(),
            agg_slots: 12,
            strings: vec![tmp_str],
            callees: vec![],
            insts: vec![
                MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: 0,
                    str_idx: 0,
                }),
                MirInst::VecOp(MirVecOp::Init { base_slot: 4 }),
                MirInst::SysCall {
                    dst: 0,
                    op: SysIntrinsic::FsReadAll {
                        path_slot: 0,
                        dst_vec_slot: 4,
                        is_string: true,
                    },
                },
                MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 4 }),
                MirInst::VecOp(MirVecOp::Free {
                    base_slot: 4,
                    elem_bytes: 1,
                }),
                MirInst::SysCall {
                    dst: 1,
                    op: SysIntrinsic::CliArgCount { dst: 1 },
                },
                MirInst::LoadImm { dst: 2, imm: 1 },
                MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
                MirInst::SysCall {
                    dst: 3,
                    op: SysIntrinsic::CliArgAt {
                        idx_reg: 2,
                        dst_str_slot: 8,
                    },
                },
                MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 8 }),
                MirInst::VecOp(MirVecOp::Free {
                    base_slot: 8,
                    elem_bytes: 1,
                }),
                MirInst::Ret { src: 1 },
            ],
            opt_stats: MirOptStats::default(),
        };

        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        let main_mod = MirModule {
            functions: vec![main_fn],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn: name_to_fn.clone(),
        };

        let assert_fn = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".to_string(),
            agg_slots: 0,
            strings: vec![],
            callees: vec![],
            insts: vec![
                MirInst::SysCall {
                    dst: 0,
                    op: SysIntrinsic::AssertFail { line: 99 },
                },
                MirInst::LoadImm { dst: 1, imm: 0 },
                MirInst::Ret { src: 1 },
            ],
            opt_stats: MirOptStats::default(),
        };
        let assert_mod = MirModule {
            functions: vec![assert_fn],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        };

        let cli_args = vec!["prog".to_string(), ":arg1".to_string()];
        for target in [TargetTriple::AArch64Linux, TargetTriple::AArch64MacOS] {
            let img = StaticLinker::link_standalone(&main_mod, target, OptLevel::O2).unwrap();
            let rep =
                Arm64VerifierVm::execute_with_report(&img.code, img.entry_offset, 0, 0, &cli_args)
                    .unwrap();
            assert_eq!(rep.exit_code, 2, "target={:?}", target);
            assert_eq!(rep.stdout, "hello_m2b:arg1", "target={:?}", target);
            assert_eq!(rep.live_mmap_allocs, 0, "leak on target={:?}", target);

            let a_img = StaticLinker::link_standalone(&assert_mod, target, OptLevel::O2).unwrap();
            let a_rep =
                Arm64VerifierVm::execute_with_report(&a_img.code, a_img.entry_offset, 0, 0, &[])
                    .unwrap();
            assert_eq!(a_rep.exit_code, 101, "assert target={:?}", target);
        }

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_m2b_unused_runtime_zero_bloat_on_four_targets() {
        use crate::core::SymbolId;
        use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats};

        let pure_fn = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "main".to_string(),
            agg_slots: 0,
            strings: vec![],
            callees: vec![],
            insts: vec![
                MirInst::LoadImm { dst: 0, imm: 42 },
                MirInst::Ret { src: 0 },
            ],
            opt_stats: MirOptStats::default(),
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        let module = MirModule {
            functions: vec![pure_fn],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        };

        for target in [
            TargetTriple::X86_64Windows,
            TargetTriple::X86_64Linux,
            TargetTriple::AArch64Linux,
            TargetTriple::AArch64MacOS,
        ] {
            let img = StaticLinker::link_standalone(&module, target, OptLevel::O2).unwrap();
            assert_eq!(img.sections.runtime_stub_bytes, 0, "target={:?}", target);
            assert!(!img.has_sys_io, "target={:?}", target);
            assert!(img.win64_iat_patches.is_empty(), "target={:?}", target);
        }
    }
}
